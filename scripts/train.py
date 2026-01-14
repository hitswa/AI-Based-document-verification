#!/usr/bin/env python3

"""
Train script (baseline image classifier).

Example:
  source venv/bin/activate
  python scripts/train.py --train data/training/aadhaar --val data/validation/aadhaar --epochs 5
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.training.data_preparation.dataset_builder import DatasetBuilder
from src.training.model_training.trainer_base import TrainConfig
from src.training.model_training.classifier_trainer import ClassifierTrainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, help="Training dataset root (has images/ and annotations/)")
    ap.add_argument("--val", required=False, help="Validation dataset root (optional)")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--image-size", type=int, default=384)
    ap.add_argument("--mlflow", action="store_true", help="Enable MLflow logging")
    ap.add_argument("--experiment", default="training", help="MLflow experiment name")
    ap.add_argument("--model-name", default="DocumentClassifier", help="MLflow Model Registry name")
    ap.add_argument("--promote-stage", default=None, help="Optional: promote registered model to stage (Staging/Production)")
    args = ap.parse_args()

    train_manifest = DatasetBuilder(args.train).build(name="train")
    val_manifest = DatasetBuilder(args.val).build(name="val") if args.val else None

    cfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.lr, image_size=args.image_size)
    trainer = ClassifierTrainer(
        train_manifest=train_manifest,
        val_manifest=val_manifest,
        cfg=cfg,
        mlflow_run=args.mlflow,
        experiment_name=args.experiment,
        model_name=args.model_name,
        register_model=True,
        promote_stage=args.promote_stage,
    )
    out = trainer.train()
    print(out)


if __name__ == "__main__":
    main()

