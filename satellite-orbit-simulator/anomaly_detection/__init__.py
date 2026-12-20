"""Synthetic telemetry anomaly research built on the local orbit simulator."""

from anomaly_detection.injection import ANOMALY_TYPES, inject_fault
from anomaly_detection.features import extract_features

__all__ = ["ANOMALY_TYPES", "inject_fault", "extract_features"]
