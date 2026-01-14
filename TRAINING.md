# Training Infrastructure (Phase 7)

This project includes a baseline training stack so the system can **improve over time** using more labeled documents.

## What’s implemented (baseline)

- **Dataset format + manifest builder**: `src/training/data_preparation/dataset_builder.py`
- **Augmentations**: `src/training/data_preparation/augmentation.py`
- **Baseline classifier trainer (ResNet18)**: `src/training/model_training/classifier_trainer.py`
- **Evaluator + metrics**: `src/training/evaluation/evaluator.py`, `src/training/evaluation/metrics.py`
- **CLI scripts**:
  - `scripts/train.py`
  - `scripts/evaluate.py` (scaffold)
  - `scripts/promote_model.py` (MLflow model stage promotion)

This baseline is intentionally simple so you can collect data and iterate quickly. It also supports **MLflow model logging + registry registration**, so you can promote models to `Staging`/`Production` and optionally load them at runtime.

## Dataset structure

Create training data like:

```
data/training/aadhaar/
├── images/
│   ├── sample_001.jpg
│   └── sample_002.jpg
└── annotations/
    ├── sample_001.json
    └── sample_002.json
```

Annotation JSON (minimum):

```json
{
  "document_type": "aadhaar",
  "label": "aadhaar"
}
```

For multi-class later, set `label` to different class names (e.g. `aadhaar`, `pan`, `passport`).

## Train (baseline)

```bash
source venv/bin/activate
python scripts/train.py --train data/training/aadhaar --epochs 5
```

With validation:

```bash
python scripts/train.py --train data/training/aadhaar --val data/validation/aadhaar --epochs 10
```

Enable MLflow logging:

```bash
python scripts/train.py --train data/training/aadhaar --val data/validation/aadhaar --epochs 10 --mlflow --experiment aadhaar
```

Register + promote model to a stage in the same run:

```bash
python scripts/train.py --train data/training/aadhaar --val data/validation/aadhaar --epochs 10 \
  --mlflow --experiment aadhaar --model-name DocumentClassifier --promote-stage Staging
```

## MLOps quickstart (self-hosted MLflow)

Start MLflow UI (local file store):

```bash
source venv/bin/activate
mlflow ui --backend-store-uri file://./mlruns --host 0.0.0.0 --port 5000
```

Then open MLflow UI at `http://localhost:5000`.

Model registry notes:
- We’ve added helpers in `src/mlops/` for model registry + stage transitions.
- Next step (when you want): log and register trained models as MLflow artifacts, then promote to **Staging/Production**.

Manual promotion helper:

```bash
python scripts/promote_model.py --name DocumentClassifier --version 1 --stage Production --archive-existing
```

## Notes / Next improvements

- Add a **checkpoint export** to disk (in addition to MLflow artifacts) and implement `scripts/evaluate.py` to evaluate a saved model.
- Add **data split utility** (train/val/test split).
- Add **field extraction training** (NER-style) once annotations include bounding boxes.
- Add **active learning loop**: store low-confidence samples from production for annotation.

