"""
MLflow-backed image classifier inference helper.

Loads a registered MLflow PyTorch model and predicts document_type from an image.
Falls back gracefully if MLflow/model is unavailable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import logging

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MlflowClassifierConfig:
    tracking_uri: str
    model_name: str = "DocumentClassifier"
    stage: str = "Production"  # or "Staging"
    image_size: int = 384
    device: Optional[str] = None  # "cpu" | "cuda" | "mps" | None(auto)


class MlflowImageClassifier:
    def __init__(self, cfg: MlflowClassifierConfig):
        self.cfg = cfg
        self._model = None
        self._classes: Optional[List[str]] = None
        self._device = None
        self._torch = None
        self._transforms = None

    @property
    def enabled(self) -> bool:
        return self._model is not None and self._classes is not None

    def load(self) -> bool:
        """
        Load model from MLflow Model Registry.
        """
        try:
            import torch  # type: ignore
            import mlflow  # type: ignore
            import mlflow.pytorch  # type: ignore
            from torchvision import transforms  # type: ignore

            self._torch = torch
            mlflow.set_tracking_uri(self.cfg.tracking_uri)

            model_uri = f"models:/{self.cfg.model_name}/{self.cfg.stage}"
            model = mlflow.pytorch.load_model(model_uri)

            # Resolve device
            device = self.cfg.device
            if device is None:
                if torch.cuda.is_available():
                    device = "cuda"
                elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                    device = "mps"
                else:
                    device = "cpu"

            self._device = device
            model = model.to(device)
            model.eval()

            # Class labels embedded during training
            classes = getattr(model, "classes", None)
            if not classes or not isinstance(classes, (list, tuple)):
                logger.warning("MLflow model loaded but has no embedded `classes` list; disabling MLflow classifier.")
                self._model = None
                self._classes = None
                return False

            self._model = model
            self._classes = list(classes)
            self._transforms = transforms.Compose(
                [
                    transforms.ToPILImage(),
                    transforms.Resize((self.cfg.image_size, self.cfg.image_size)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ]
            )
            logger.info(f"Loaded MLflow model {model_uri} on device={device} classes={len(self._classes)}")
            return True
        except Exception as e:
            logger.warning(f"Failed to load MLflow model: {e}")
            self._model = None
            self._classes = None
            return False

    def predict(self, image_bgr: np.ndarray) -> Dict[str, Any]:
        """
        Predict document type from an image.
        Returns {'document_type', 'confidence', 'logits', 'method'}.
        """
        if not self.enabled:
            ok = self.load()
            if not ok:
                return {"error": "mlflow_classifier_unavailable", "method": "mlflow"}

        assert self._model is not None
        assert self._classes is not None
        assert self._torch is not None
        assert self._transforms is not None
        assert self._device is not None

        # Convert BGR -> RGB
        rgb = image_bgr[:, :, ::-1].copy() if image_bgr.ndim == 3 else image_bgr
        x = self._transforms(rgb).unsqueeze(0).to(self._device)

        with self._torch.no_grad():
            logits = self._model(x)
            probs = self._torch.softmax(logits, dim=1).cpu().numpy()[0]

        idx = int(np.argmax(probs))
        conf = float(probs[idx])
        label = self._classes[idx] if 0 <= idx < len(self._classes) else "unknown"

        return {
            "document_type": label,
            "confidence": conf,
            "method": "mlflow_model_registry",
            "details": {
                "model_name": self.cfg.model_name,
                "stage": self.cfg.stage,
                "num_classes": len(self._classes),
            },
        }

