"""
Model Serving utilities

This module provides a simple loader for MLflow-registered models.
For now we focus on loading PyTorch checkpoints or MLflow pyfunc models.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional
import logging

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelRef:
    uri: str  # e.g. "models:/DocumentClassifier/Production" or "runs:/<id>/model"


class ModelLoader:
    def __init__(self, tracking_uri: Optional[str] = None):
        self.tracking_uri = tracking_uri

    def load_pyfunc(self, model_uri: str):
        """
        Load an MLflow PyFunc model for inference.
        """
        import mlflow  # type: ignore

        if self.tracking_uri:
            mlflow.set_tracking_uri(self.tracking_uri)
        return mlflow.pyfunc.load_model(model_uri)

