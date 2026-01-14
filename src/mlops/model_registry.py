"""
Model Registry (MLflow)

Provides:
- register_model(run_model_uri, name)
- transition_model_version_stage(name, version, stage)
- get_latest(name, stage)

All operations are best-effort and designed for self-hosted MLflow.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional
import logging

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RegistryConfig:
    tracking_uri: str


class ModelRegistry:
    def __init__(self, cfg: RegistryConfig):
        self.cfg = cfg
        self._client = None
        self._mlflow = None

        try:
            import mlflow  # type: ignore
            from mlflow.tracking import MlflowClient  # type: ignore

            self._mlflow = mlflow
            self._mlflow.set_tracking_uri(cfg.tracking_uri)
            self._client = MlflowClient()
        except Exception as e:
            logger.warning(f"MLflow registry not available: {e}")
            self._client = None

    @property
    def enabled(self) -> bool:
        return self._client is not None

    def register_model(self, model_uri: str, name: str) -> Optional[Dict[str, Any]]:
        """
        Register a model artifact (e.g. runs:/<run_id>/model) under a name.
        """
        if not self._mlflow:
            return None
        try:
            mv = self._mlflow.register_model(model_uri, name)
            return {"name": mv.name, "version": mv.version, "status": mv.status}
        except Exception as e:
            logger.warning(f"register_model_failed: {e}")
            return None

    def transition_stage(self, name: str, version: str | int, stage: str, archive_existing: bool = True) -> bool:
        if not self._client:
            return False
        try:
            self._client.transition_model_version_stage(
                name=name,
                version=str(version),
                stage=stage,
                archive_existing_versions=archive_existing,
            )
            return True
        except Exception as e:
            logger.warning(f"transition_stage_failed: {e}")
            return False

    def get_latest(self, name: str, stage: str = "Production") -> Optional[Dict[str, Any]]:
        if not self._client:
            return None
        try:
            versions = self._client.get_latest_versions(name, stages=[stage])
            if not versions:
                return None
            v = versions[0]
            return {
                "name": v.name,
                "version": v.version,
                "stage": v.current_stage,
                "run_id": v.run_id,
                "source": v.source,
                "status": v.status,
            }
        except Exception as e:
            logger.warning(f"get_latest_failed: {e}")
            return None

