# Extending to More Document Types (Add → Train → Use)

This guide explains the practical workflow to scale the project from **Aadhaar only** to **many document types** (PAN, Voter ID, Passport, etc.).

The system is designed so you can:
- **Add** a new document type via a YAML template + a handler class
- **Train** a classifier to recognize the new document types
- **Use** the trained model at runtime via **MLflow Model Registry** (optional, fallback available)

## 0) Mental model (what changes when you add a doc type)

There are 3 layers:

1. **Template layer (YAML)**: expected fields, regex patterns, layout regions, expected aspect ratio/dimensions  
   - File: `config/document_templates.yaml`

2. **Rule/handler layer (Python)**: document-specific logic to identify/extract/validate  
   - Folder: `src/classification/documents/`

3. **ML layer (optional but recommended for many docs)**: trained multi-class classifier for document type  
   - Training: `scripts/train.py` → logs + registers to MLflow
   - Inference: `DocumentClassifier` can load from MLflow registry (Production) if enabled

## 1) Add a new document type (Template)

### 1.1 Create a template entry

Edit: `config/document_templates.yaml`

Add a new document entry under `documents:` (example: PAN):
- **dimensions / aspect_ratio**: for basic format validation
- **layout.regions**: normalized bboxes for photo/qr/text areas (optional but useful)
- **required_fields**: used for completeness scoring
- **field_patterns**: regex patterns used by OCR extraction and handler cross-checks

## 2) Add a new document type (Handler)

### 2.1 Create handler file

Create: `src/classification/documents/<doc>.py` (example: `pan.py`)

The handler should implement:
- `identify(image)` → `{is_match, confidence, features}`
- `extract_fields(image)` → structured dict (`name`, `dob`, `pan_number`, …)
- `validate(extracted_data)` → `{is_valid, errors, warnings, validated_fields}`

### 2.2 Register handler in classifier

Update: `src/classification/document_classifier.py`

Add your handler to `_initialize_handlers()` so the system can recognize it in handler-based mode.

## 3) Add training data for the new document type

### 3.1 Folder layout

Create:

```
data/training/<doc_type>/
├── images/
│   ├── sample_001.jpg
│   └── ...
└── annotations/
    ├── sample_001.json
    └── ...
```

Minimal annotation JSON:

```json
{ "document_type": "pan", "label": "pan" }
```

Notes:
- Keep `label` equal to the document type string you want the classifier to output (`aadhaar`, `pan`, `passport`, …).
- You can add extra metadata under `fields` later (future: field-model training).

## 4) Train a multi-class document classifier (baseline)

### 4.1 Combine multiple document types

The baseline trainer trains on *one dataset root* at a time. For multi-class, you have two options:

- **Option A (recommended)**: create a single combined dataset folder:

```
data/training/multiclass/
├── images/
│   ├── aadhaar_001.jpg
│   ├── pan_001.jpg
│   └── ...
└── annotations/
    ├── aadhaar_001.json   # label: "aadhaar"
    ├── pan_001.json       # label: "pan"
    └── ...
```

- **Option B**: keep separate folders per doc type and later add a small “merge-manifests” utility (future enhancement).

### 4.2 Train + register to MLflow

```bash
source venv/bin/activate
python scripts/train.py --train data/training/multiclass --val data/validation/multiclass --epochs 10 \
  --mlflow --experiment multiclass --model-name DocumentClassifier --promote-stage Staging
```

This will:
- log metrics + model to MLflow (`mlruns/`)
- register the model in MLflow Model Registry under `DocumentClassifier`
- (optionally) promote to `Staging`

### 4.3 Promote to Production after validation

```bash
python scripts/promote_model.py --name DocumentClassifier --version 1 --stage Production --archive-existing
```

## 5) Use the new document type in runtime verification

### 5.1 Enable MLflow classifier (optional)

Edit `config/config.yaml`:

- `model.use_mlflow_classifier: true`
- `model.registry_model_name: DocumentClassifier`
- `model.registry_stage: Production`
- `mlflow.tracking_uri: file://./mlruns`

Now runtime classification will:
- try MLflow Production model first
- fallback to handler-based classification if MLflow model is unavailable

### 5.2 Verify via API

```bash
source venv/bin/activate
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

Open `http://localhost:8000/docs` → `POST /verify`.

## 6) Checklist for adding each new document type

- **Template**
  - Add entry in `config/document_templates.yaml`
  - Add required fields + regex patterns
  - Add QR region if document has QR
- **Handler**
  - Implement `identify/extract_fields/validate`
  - Register in `DocumentClassifier`
- **Training**
  - Add labeled data under `data/training/...`
  - Train multiclass model and register to MLflow
  - Promote to `Staging` → validate → `Production`
- **Runtime**
  - Enable MLflow classifier in `config/config.yaml` (optional)
  - Run pipeline or API and verify sample documents
- **Tests**
  - Add at least one integration test sample flow (like `tests/integration/test_pipeline_smoke.py`)

## 7) Recommended next document types

To expand from Aadhaar smoothly, next easiest document types (similar card layout):
- **PAN**
- **Voter ID**
- **Driving License**

Then move to more varied formats:
- **Passport**
- **Bank statement / passbook**
- **Certificates (birth/marriage/caste/domicile)**

