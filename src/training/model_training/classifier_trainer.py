"""
Baseline Image Classifier Trainer

Trains a simple image classifier (ResNet18) for document type classification.
This is intentionally a baseline: easy to train, easy to debug.

Later upgrades:
- layout-aware models (LayoutLM/Donut)
- multi-task heads (field extraction)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import logging
import math

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from PIL import Image

from src.training.data_preparation.dataset_builder import DatasetManifest
from src.training.data_preparation.augmentation import build_train_transforms, build_eval_transforms
from .trainer_base import TrainerBase, TrainConfig

logger = logging.getLogger(__name__)


class ManifestDataset(Dataset):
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
        y = self.class_to_idx[s.label]
        return x, y


class ClassifierTrainer(TrainerBase):
    def __init__(
        self,
        *,
        train_manifest: DatasetManifest,
        val_manifest: Optional[DatasetManifest],
        cfg: TrainConfig,
        mlflow_run: bool = False,
        experiment_name: str = "training",
        model_name: str = "DocumentClassifier",
        register_model: bool = True,
        promote_stage: Optional[str] = None,  # e.g. "Staging" | "Production"
    ):
        super().__init__(cfg)
        self.train_manifest = train_manifest
        self.val_manifest = val_manifest
        self.mlflow_run = mlflow_run
        self.experiment_name = experiment_name
        self.model_name = model_name
        self.register_model = register_model
        self.promote_stage = promote_stage

        self.classes = train_manifest.classes
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.idx_to_class = {i: c for c, i in self.class_to_idx.items()}

        self.device = self._resolve_device(cfg.device)

        self.model = self._build_model(num_classes=len(self.classes)).to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=cfg.learning_rate)

        self.train_loader = DataLoader(
            ManifestDataset(train_manifest, self.class_to_idx, build_train_transforms(cfg.image_size)),
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=0,
        )

        self.val_loader = None
        if val_manifest and val_manifest.samples:
            # ensure val classes align (unknown classes -> ignore)
            val_manifest2 = DatasetManifest(name=val_manifest.name, classes=self.classes, samples=val_manifest.samples)
            self.val_loader = DataLoader(
                ManifestDataset(val_manifest2, self.class_to_idx, build_eval_transforms(cfg.image_size)),
                batch_size=cfg.batch_size,
                shuffle=False,
                num_workers=0,
            )

    def _resolve_device(self, requested: Optional[str]) -> str:
        if requested:
            return requested
        if torch.cuda.is_available():
            return "cuda"
        # macOS acceleration
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _build_model(self, num_classes: int) -> nn.Module:
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        # replace final layer
        in_features = m.fc.in_features
        m.fc = nn.Linear(in_features, num_classes)
        return m

    def train(self) -> Dict[str, Any]:
        import time

        mlflow = None
        if self.mlflow_run:
            try:
                import mlflow as _mlflow

                mlflow = _mlflow
                mlflow.set_experiment(self.experiment_name)
            except Exception as e:
                logger.warning(f"mlflow_disabled: {e}")
                mlflow = None

        run_ctx = mlflow.start_run() if mlflow else None
        if mlflow:
            mlflow.log_params(
                {
                    "epochs": self.cfg.epochs,
                    "batch_size": self.cfg.batch_size,
                    "learning_rate": self.cfg.learning_rate,
                    "image_size": self.cfg.image_size,
                    "device": self.device,
                    "num_classes": len(self.classes),
                    "model_name": self.model_name,
                }
            )

        best_val_acc = -1.0
        start = time.time()

        for epoch in range(1, self.cfg.epochs + 1):
            self.model.train()
            total_loss = 0.0
            correct = 0
            total = 0

            for xb, yb in self.train_loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)

                self.optimizer.zero_grad(set_to_none=True)
                logits = self.model(xb)
                loss = self.criterion(logits, yb)
                loss.backward()
                self.optimizer.step()

                total_loss += float(loss.item()) * xb.size(0)
                preds = logits.argmax(dim=1)
                correct += int((preds == yb).sum().item())
                total += int(xb.size(0))

            train_loss = total_loss / max(1, total)
            train_acc = correct / max(1, total)

            val_acc = None
            if self.val_loader:
                val_metrics = self.evaluate()
                val_acc = float(val_metrics.get("accuracy", 0.0))
                best_val_acc = max(best_val_acc, val_acc)

            if mlflow:
                mlflow.log_metric("train_loss", train_loss, step=epoch)
                mlflow.log_metric("train_acc", train_acc, step=epoch)
                if val_acc is not None:
                    mlflow.log_metric("val_acc", val_acc, step=epoch)

            logger.info(
                f"epoch {epoch}/{self.cfg.epochs} train_loss={train_loss:.4f} train_acc={train_acc:.3f}"
                + (f" val_acc={val_acc:.3f}" if val_acc is not None else "")
            )

        elapsed = time.time() - start
        out = {
            "classes": self.classes,
            "device": self.device,
            "best_val_acc": best_val_acc if self.val_loader else None,
            "elapsed_sec": elapsed,
        }

        if mlflow:
            mlflow.log_metric("elapsed_sec", elapsed)

            # Log + register model
            try:
                import mlflow.pytorch  # type: ignore

                # Embed class labels into the model object so inference can map logits -> labels.
                # This survives torch serialization in practice for simple attributes.
                try:
                    setattr(self.model, "classes", list(self.classes))
                except Exception:
                    pass

                # Log the trained model as an MLflow artifact
                mlflow.pytorch.log_model(self.model, artifact_path="model")
                run_id = mlflow.active_run().info.run_id if mlflow.active_run() else None
                if run_id:
                    out["mlflow_run_id"] = run_id
                    model_uri = f"runs:/{run_id}/model"
                    out["mlflow_model_uri"] = model_uri

                    if self.register_model:
                        mv = mlflow.register_model(model_uri, self.model_name)
                        out["registered_model"] = {"name": mv.name, "version": mv.version, "status": mv.status}

                        # Optional promotion to a stage
                        if self.promote_stage:
                            try:
                                from mlflow.tracking import MlflowClient  # type: ignore

                                client = MlflowClient()
                                client.transition_model_version_stage(
                                    name=mv.name,
                                    version=str(mv.version),
                                    stage=self.promote_stage,
                                    archive_existing_versions=True,
                                )
                                out["promoted_to_stage"] = self.promote_stage
                            except Exception as e:
                                out["promotion_failed"] = str(e)
            except Exception as e:
                out["mlflow_model_log_failed"] = str(e)

            mlflow.end_run()
        elif run_ctx:
            run_ctx.__exit__(None, None, None)

        return out

    @torch.no_grad()
    def evaluate(self) -> Dict[str, Any]:
        if not self.val_loader:
            return {"error": "no_val_loader"}

        self.model.eval()
        correct = 0
        total = 0
        for xb, yb in self.val_loader:
            xb = xb.to(self.device)
            yb = yb.to(self.device)
            logits = self.model(xb)
            preds = logits.argmax(dim=1)
            correct += int((preds == yb).sum().item())
            total += int(xb.size(0))

        acc = correct / max(1, total)
        return {"accuracy": float(acc), "samples": total}

