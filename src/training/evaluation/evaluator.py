"""
Evaluator

Runs evaluation for a trained classifier on a manifest.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import DataLoader
from PIL import Image

from torchvision import transforms

from src.training.data_preparation.dataset_builder import DatasetManifest
from src.training.data_preparation.augmentation import build_eval_transforms
from .metrics import classification_metrics


class ManifestEvalDataset(torch.utils.data.Dataset):
    def __init__(self, manifest: DatasetManifest, class_to_idx: Dict[str, int], transform):
        self.samples = manifest.samples
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        img = Image.open(s.image_path).convert("RGB")
        x = self.transform(img)
        y = self.class_to_idx.get(s.label, -1)
        return x, y


@dataclass
class EvalConfig:
    batch_size: int = 16
    image_size: int = 384
    device: Optional[str] = None


class Evaluator:
    def __init__(self, cfg: EvalConfig):
        self.cfg = cfg

    def _resolve_device(self, requested: Optional[str]) -> str:
        if requested:
            return requested
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    @torch.no_grad()
    def evaluate_classifier(
        self,
        model: torch.nn.Module,
        manifest: DatasetManifest,
        classes: List[str],
    ) -> Dict[str, Any]:
        device = self._resolve_device(self.cfg.device)
        class_to_idx = {c: i for i, c in enumerate(classes)}

        ds = ManifestEvalDataset(manifest, class_to_idx, build_eval_transforms(self.cfg.image_size))
        loader = DataLoader(ds, batch_size=self.cfg.batch_size, shuffle=False, num_workers=0)

        model = model.to(device)
        model.eval()

        y_true: List[int] = []
        y_pred: List[int] = []

        for xb, yb in loader:
            # filter unknown labels (-1)
            mask = yb >= 0
            if mask.sum().item() == 0:
                continue
            xb = xb[mask].to(device)
            yb = yb[mask].tolist()
            logits = model(xb)
            preds = logits.argmax(dim=1).cpu().tolist()
            y_true.extend(yb)
            y_pred.extend(preds)

        if not y_true:
            return {"error": "no_labeled_samples_for_eval"}

        labels = list(range(len(classes)))
        return classification_metrics(y_true, y_pred, labels=labels)

