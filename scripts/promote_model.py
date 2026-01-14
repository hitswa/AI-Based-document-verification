#!/usr/bin/env python3

"""
Promote an MLflow model version to a stage.

Example:
  source venv/bin/activate
  python scripts/promote_model.py --name DocumentClassifier --version 3 --stage Production
"""

from __future__ import annotations

import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="Registered model name")
    ap.add_argument("--version", required=True, help="Model version")
    ap.add_argument("--stage", required=True, help="Target stage (Staging/Production/Archived)")
    ap.add_argument("--archive-existing", action="store_true", help="Archive existing versions in target stage")
    args = ap.parse_args()

    from mlflow.tracking import MlflowClient  # type: ignore

    client = MlflowClient()
    client.transition_model_version_stage(
        name=args.name,
        version=str(args.version),
        stage=args.stage,
        archive_existing_versions=bool(args.archive_existing),
    )
    print({"name": args.name, "version": str(args.version), "stage": args.stage, "archived_existing": bool(args.archive_existing)})


if __name__ == "__main__":
    main()

