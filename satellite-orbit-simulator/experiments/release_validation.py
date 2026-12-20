"""Run with python -m experiments.release_validation from the application folder."""
import numpy as np

from simulation.atmosphere import DragProperties, atmospheric_drag_acceleration
from simulation.integrator import propagate_orbit
from simulation.orbital_elements import orbital_elements_to_state
from simulation.physics import EARTH_J2_REFERENCE_RADIUS as R, MU_EARTH as MU, J2_EARTH
from telemetry.features import orbital_features
from tests.reference.kepler import propagate_keplerian_ellipse


def measure():
    a, e, inc = 7000., .02, 51.6
    angles = (inc, 25., 40., 15.)
    initial = orbital_elements_to_state(a, e, *angles)
    n = np.sqrt(MU / a**3)
    period = 2*np.pi / n
    options = dict(method="DOP853", atol=1e-13, rtol=1e-11)
    metrics = {}
    for tol in (1e-8, 1e-11):
        t, y = propagate_orbit(initial, 5*period, 30, **{**options, "rtol": tol})
        ref = propagate_keplerian_ellipse(a, e, *np.radians(angles), t)[-1]
        metrics[f"Peak position error (m), rtol {tol:g}"] = 1000*np.linalg.norm(
            y[:, :3]-ref[:, :3], axis=1).max()
    metrics["Peak speed-vector error (m/s)"] = 1000*np.linalg.norm(
        y[:, 3:]-ref[:, 3:], axis=1).max()
    h = np.cross(y[:, :3], y[:, 3:])
    metrics["Peak relative h vector drift"] = np.linalg.norm(
        h-h[0], axis=1).max()/np.linalg.norm(h[0])
    energy = np.sum(y[:, 3:]**2, axis=1)/2-MU/np.linalg.norm(y[:, :3], axis=1)
    metrics["Peak relative energy drift"] = np.max(abs(energy/energy[0]-1))

    t, y = propagate_orbit(initial, 30*period, 90, force_model="j2", **options)
    features = [orbital_features(row, "j2") for row in y]
    for name in ("specific_energy_km2_s2", "specific_angular_momentum_z_km2_s"):
        values = np.array([row[name] for row in features])
        metrics["J2 peak relative drift in "+name] = np.max(abs(values/values[0]-1))
    nodes = np.unwrap(np.radians([row["raan_deg"] for row in features]))
    slope = np.polyfit(t, nodes, 1)[0]
    theory = -1.5*n*J2_EARTH*(R/(a*(1-e**2)))**2*np.cos(np.radians(inc))
    metrics["J2 fitted node rate (deg/day)"] = np.degrees(slope)*86400
    metrics["J2 first-order rate (deg/day)"] = np.degrees(theory)*86400
    metrics["J2 rate disagreement (%)"] = 100*abs(slope/theory-1)

    props = DragProperties(mass_kg=100, reference_area_m2=2, drag_coefficient=2.2)
    initial = orbital_elements_to_state(R+400, 0, inc, 0, 0, 0)
    t, y = propagate_orbit(initial, 5400, 5, drag_properties=props, **options)
    power = [row[3:] @ atmospheric_drag_acceleration(row[:3], row[3:], props) for row in y]
    energy = np.sum(y[:, 3:]**2, axis=1)/2-MU/np.linalg.norm(y[:, :3], axis=1)
    change = energy[-1]-energy[0]
    metrics["Drag energy change (km²/s²)"] = change
    metrics["Relative drag work residual"] = abs(np.trapezoid(power, t)/change-1)
    return metrics


if __name__ == "__main__":
    for name, value in measure().items():
        print(f"| {name} | {value:.7g} |")
