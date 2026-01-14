"""
Monitoring utilities

Exports Prometheus metrics that can be used by FastAPI.

We keep this minimal and self-hosted:
- request counters
- latency histograms
- last model version gauge (optional)
"""

from __future__ import annotations

from typing import Optional

from prometheus_client import Counter, Histogram, Gauge


REQUESTS_TOTAL = Counter("docverif_requests_total", "Total number of verification requests", ["endpoint"])
REQUEST_ERRORS_TOTAL = Counter("docverif_request_errors_total", "Total number of request errors", ["endpoint"])
INFERENCE_LATENCY = Histogram("docverif_inference_latency_seconds", "Time spent in verification pipeline", ["stage"])

MODEL_VERSION = Gauge("docverif_model_version", "Currently loaded model version", ["model_name", "stage"])


def set_model_version(model_name: str, stage: str, version: str | int) -> None:
    # Prometheus gauges require numeric values; we store a stable integer version.
    try:
        MODEL_VERSION.labels(model_name=model_name, stage=stage).set(float(version))
    except Exception:
        pass

