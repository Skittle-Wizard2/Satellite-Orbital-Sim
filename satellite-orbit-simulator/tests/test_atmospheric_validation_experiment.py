"""Focused reproducibility checks for the empirical-atmosphere experiment."""

import csv

from experiments.atmospheric_validation.run_atmospheric_validation import (
    _write_csv,
    sample_density_comparison,
)


def test_density_comparison_is_deterministic_with_explicit_environment():
    first = sample_density_comparison()
    second = sample_density_comparison()

    assert first == second
    assert len(first) == 11
    assert all(row["nrlmsise00_total_mass_density_kg_m3"] > 0.0 for row in first)
    assert all(row["epoch_utc"].endswith("+00:00") for row in first)
    assert all(row["f107_sfu"] == 140.0 and row["ap_daily"] == 4.0 for row in first)


def test_csv_writer_serializes_rows_with_optional_fields(tmp_path):
    output = tmp_path / "summary.csv"
    _write_csv(output, [{"case": "one", "value": 1}, {"case": "two", "note": "optional"}])

    with output.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))

    assert rows == [
        {"case": "one", "value": "1", "note": ""},
        {"case": "two", "value": "", "note": "optional"},
    ]
