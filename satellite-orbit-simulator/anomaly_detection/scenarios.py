"""Fixed, reproducible scenario matrix split by complete simulator run."""
from __future__ import annotations

from telemetry.pipeline import PipelineConfig

# Each row is an independent orbit configuration. Four groups are assigned to
# each partition, and every clean/fault variant for a source run stays together.
_ROWS = [
    ("train", 300, .001, 28.5, "two_body", False, 5400, 30, "low"),
    ("train", 400, .020, 51.6, "j2", False, 7200, 45, "nominal"),
    ("train", 500, .005, 70.0, "two_body", True, 9000, 60, "high"),
    ("train", 350, .030, 98.0, "j2", True, 5400, 30, "low"),
    ("validation", 450, .010, 42.0, "two_body", True, 7200, 45, "nominal"),
    ("validation", 550, .020, 63.0, "j2", False, 9000, 60, "high"),
    ("validation", 320, .001, 88.0, "two_body", False, 5400, 30, "low"),
    ("validation", 480, .015, 115.0, "j2", True, 7200, 45, "nominal"),
    ("test", 380, .005, 25.0, "two_body", False, 9000, 60, "high"),
    ("test", 520, .030, 55.0, "j2", True, 5400, 30, "low"),
    ("test", 340, .010, 75.0, "two_body", True, 7200, 45, "nominal"),
    ("test", 600, .020, 105.0, "j2", False, 9000, 60, "high"),
]


def scenario_configs() -> list[dict]:
    scenarios = []
    for index, (split, altitude, ecc, inc, gravity, drag, duration, cadence, noise) in enumerate(_ROWS):
        scenarios.append({
            "scenario_family_id": f"orbit-{index:02d}", "dataset_split": split,
            "noise_level": noise, "noise_scale": {"low": .5, "nominal": 1.0, "high": 2.0}[noise],
            "config": PipelineConfig(
                semimajor_axis_km=(6371.0 + altitude) / (1.0 - ecc),
                eccentricity=ecc, inclination_deg=inc, raan_deg=(23.0 * index) % 360,
                argument_of_periapsis_deg=(17.0 * index) % 360, true_anomaly_deg=0,
                duration_s=duration, output_step_s=cadence, force_model=gravity,
                drag_enabled=drag, mass_kg=100.0, reference_area_m2=1.5,
                drag_coefficient=2.1, rtol=1e-9, atol=1e-12,
                max_step_s=min(120.0, cadence * 2),
            ),
        })
    return scenarios
