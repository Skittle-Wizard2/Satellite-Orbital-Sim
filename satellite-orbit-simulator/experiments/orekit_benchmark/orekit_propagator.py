"""Orekit side of the external propagation benchmark (invoked as a subprocess)."""
from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import sys
from importlib.metadata import version


def propagate(config_path: pathlib.Path, output_path: pathlib.Path, rtol: float,
              position_atol_m: float, velocity_atol_m_s: float, max_step_s: float) -> None:
    import jdk4py
    import orekit_jpype as orekit

    java_home = pathlib.Path(jdk4py.JAVA_HOME)
    os.environ["JAVA_HOME"] = str(java_home)
    os.environ["PATH"] = str(java_home / "bin") + os.pathsep + os.environ.get("PATH", "")
    jvm = java_home / "bin" / "server" / "jvm.dll"
    if not jvm.is_file():
        raise RuntimeError(f"Bundled Java VM library not found: {jvm}")
    orekit.initVM(vmargs="--enable-native-access=ALL-UNNAMED", jvmpath=str(jvm))

    from org.hipparchus.geometry.euclidean.threed import Vector3D
    from org.hipparchus.ode.nonstiff import DormandPrince853Integrator
    from org.orekit.forces.gravity import J2OnlyPerturbation
    from org.orekit.frames import Frame, FramesFactory, Transform
    from org.orekit.orbits import CartesianOrbit, OrbitType
    from org.orekit.propagation import SpacecraftState
    from org.orekit.propagation.numerical import NumericalPropagator
    from org.orekit.time import AbsoluteDate, DateComponents, TimeComponents, TimeScalesFactory
    from org.orekit.utils import PVCoordinates

    config = json.loads(config_path.read_text(encoding="utf-8"))
    constants = config["constants"]
    mu = float(constants["mu_km3_s2"]) * 1e9
    radius = float(constants["j2_reference_radius_km"]) * 1000.0
    j2 = float(constants["j2"])
    base_frame = FramesFactory.getGCRF()
    frame = Frame(base_frame, Transform.IDENTITY, "SimulatorECI", True)
    epoch = AbsoluteDate(DateComponents.J2000_EPOCH, TimeComponents.H00, TimeScalesFactory.getTAI())

    rows: list[dict[str, object]] = []
    acceleration_checks: list[dict[str, object]] = []
    for case in config["cases"]:
        initial_km = case["initial_state_km_km_s"]
        position = Vector3D(*(float(value) * 1000.0 for value in initial_km[:3]))
        velocity = Vector3D(*(float(value) * 1000.0 for value in initial_km[3:]))
        orbit = CartesianOrbit(PVCoordinates(position, velocity), frame, epoch, mu)

        period_s = float(case["period_s"])
        duration_s = period_s * float(case["orbits"])
        step = float(case.get("orekit_max_step_s", max_step_s))
        # Orekit's integrated spacecraft state includes mass as component seven.
        tolerances_abs = [position_atol_m] * 3 + [velocity_atol_m_s] * 3 + [1e-6]
        tolerances_rel = [rtol] * 7
        integrator = DormandPrince853Integrator(1e-3, step, tolerances_abs, tolerances_rel)
        propagator = NumericalPropagator(integrator)
        propagator.setOrbitType(OrbitType.CARTESIAN)
        propagator.setMu(mu)
        propagator.setInitialState(SpacecraftState(orbit))
        if case["force_model"] == "j2":
            j2_model = J2OnlyPerturbation(mu, radius, j2, frame)
            propagator.addForceModel(j2_model)
            j2_acceleration = j2_model.acceleration(
                SpacecraftState(orbit), j2_model.getParameters(epoch)
            )
            acceleration_checks.append({
                "case_id": case["case_id"],
                "ax_km_s2": j2_acceleration.getX() / 1000.0,
                "ay_km_s2": j2_acceleration.getY() / 1000.0,
                "az_km_s2": j2_acceleration.getZ() / 1000.0,
            })

        times = [float(value) for value in case["output_times_s"]]
        for elapsed_s in times:
            state = propagator.propagate(epoch.shiftedBy(float(elapsed_s)))
            pv = state.getPVCoordinates(frame)
            p, v = pv.getPosition(), pv.getVelocity()
            rows.append({
                "case_id": case["case_id"], "time_s": elapsed_s,
                "x_km": p.getX() / 1000.0, "y_km": p.getY() / 1000.0,
                "z_km": p.getZ() / 1000.0, "vx_km_s": v.getX() / 1000.0,
                "vy_km_s": v.getY() / 1000.0, "vz_km_s": v.getZ() / 1000.0,
            })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output_path.with_name("j2_acceleration_check.json")).write_text(
        json.dumps(acceleration_checks, indent=2), encoding="utf-8"
    )
    orekit_version = next(path.stem.removeprefix("orekit-") for path in (pathlib.Path(orekit.__file__).parent / "jars").glob("orekit-*.jar"))
    (output_path.with_suffix(".metadata.json")).write_text(json.dumps({
        "orekit_wrapper": version("orekit-jpype"), "orekit_java_library": orekit_version,
        "java_runtime": f"jdk4py {version('jdk4py')} / Java {'.'.join(map(str, jdk4py.JAVA_VERSION))}",
        "python": sys.version.split()[0], "numpy": __import__("numpy").__version__,
        "integrator": "DormandPrince853Integrator",
        "relative_tolerance": rtol, "position_absolute_tolerance_m": position_atol_m,
        "velocity_absolute_tolerance_m_s": velocity_atol_m_s, "max_step_s": max_step_s,
        "frame": "identity child of Orekit GCRF; fixed simulator symmetry-axis convention",
        "epoch": "J2000 00:00:00 TAI", "data_files_required": False,
    }, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=pathlib.Path)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    parser.add_argument("--rtol", type=float, default=2e-13)
    parser.add_argument("--position-atol-m", type=float, default=1e-7)
    parser.add_argument("--velocity-atol-m-s", type=float, default=1e-10)
    parser.add_argument("--max-step-s", type=float, default=30.0)
    args = parser.parse_args()
    propagate(args.config, args.output, args.rtol, args.position_atol_m,
              args.velocity_atol_m_s, args.max_step_s)


if __name__ == "__main__":
    main()
