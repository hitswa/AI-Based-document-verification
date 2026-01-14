"""
Experiment Tracker (MLflow)

Thin wrapper around MLflow to standardize:
- tracking URI / experiment name
- logging params/metrics/artifacts
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional
import logging

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MlflowConfig:
    tracking_uri: str
    experiment_name: str = "default"


class ExperimentTracker:
    def __init__(self, cfg: MlflowConfig):
        self.cfg = cfg
        self._mlflow = None

        try:
            import mlflow  # type: ignore

            self._mlflow = mlflow
            self._mlflow.set_tracking_uri(cfg.tracking_uri)
            self._mlflow.set_experiment(cfg.experiment_name)
        except Exception as e:
            logger.warning(f"MLflow not available/initialized: {e}")
            self._mlflow = None

    @property
    def enabled(self) -> bool:
        return self._mlflow is not None

    def start_run(self, run_name: Optional[str] = None):
        if not self._mlflow:
            return None
        return self._mlflow.start_run(run_name=run_name)

    def log_params(self, params: Dict[str, Any]) -> None:
        if not self._mlflow:
            return
        self._mlflow.log_params(params)

    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None) -> None:
        if not self._mlflow:
            return
        for k, v in metrics.items():
            self._mlflow.log_metric(k, float(v), step=step)

    def log_artifact(self, path: str) -> None:
        if not self._mlflow:
            return
        self._mlflow.log_artifact(path)

    def end_run(self) -> None:
        if not self._mlflow:
            return
        self._mlflow.end_run()

