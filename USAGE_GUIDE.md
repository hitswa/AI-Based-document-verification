# Usage Guide — How to Use Each Component

This guide explains how to use the project end-to-end and how the major components fit together.

## 1) Verification Pipeline (core)

**Component**: `src/pipeline/verification_pipeline.py` (`VerificationPipeline`)

### Verify a local file (image or PDF)

```bash
source venv/bin/activate
python -c "from src.pipeline import VerificationPipeline; vp=VerificationPipeline(); print(vp.verify_file('PATH_TO_IMAGE_OR_PDF')['overall_score'])"
```

### What the pipeline does

`verify_file()` orchestrates:
- **Preprocessing**: normalize, skew correction, contrast enhancement
- **Quality**: blur/brightness/contrast/skew/noise/DPI/aspect checks
- **Classification**:
  - handler-based classification (default)
  - optional MLflow registry classifier (if enabled in config)
- **Extraction**:
  - document handler extraction (Aadhaar handler today)
  - OCR extraction using template regex patterns
- **QR extraction**: decode QR + parse Aadhaar XML if present
- **Forensics**: EXIF, FFT patterns, ELA+copy-move, PDF structure, signature presence (PDFs)
- **Scoring**: weighted category scores + overall score
- **Report**: JSON report generation

## 2) REST API

**Component**: `src/api/main.py`

### Run the API

```bash
source venv/bin/activate
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

### Endpoints

- **`GET /health`**: basic health + enabled modules
- **`POST /verify`**: upload image/PDF → JSON report
- **`GET /metrics`**: Prometheus metrics (request counts + latency)

### Verify using Swagger UI

Open: `http://localhost:8000/docs` → `POST /verify` → upload file.

## 3) Configuration

**Files**:
- `config/config.yaml` (active)
- `config/config.example.yaml` (template)
- `config/document_templates.yaml` (document templates + regex patterns)

### Enable MLflow classifier (optional)

In `config/config.yaml`:
- `model.use_mlflow_classifier: true`
- `model.registry_model_name: DocumentClassifier`
- `model.registry_stage: Production`
- `mlflow.tracking_uri: file://./mlruns`

If MLflow model load fails, the system falls back to handler-based classification.

## 4) Document Templates + Adding Document Types

**Template**: `config/document_templates.yaml`

**How it’s used today**:
- Aadhaar handler uses template for required fields, regions, and regex extraction
- OCR extraction uses `field_patterns` as regexes to extract text fields

To add a new document type:
1. Add a template entry under `documents:` in `config/document_templates.yaml`
2. Create a handler in `src/classification/documents/<doc>.py`
3. Register it in `src/classification/document_classifier.py`

See: `DOCUMENT_TEMPLATE_GUIDE.md`

## 5) Training (Phase 7)

### Dataset format (baseline)

```
data/training/<dataset_name>/
├── images/
│   ├── sample_001.jpg
│   └── ...
└── annotations/
    ├── sample_001.json
    └── ...
```

Minimal annotation JSON:

```json
{ "document_type": "aadhaar", "label": "aadhaar" }
```

### Train baseline classifier

```bash
source venv/bin/activate
python scripts/train.py --train data/training/aadhaar --val data/validation/aadhaar --epochs 10
```

Enable MLflow logging + registry registration:

```bash
python scripts/train.py --train data/training/aadhaar --val data/validation/aadhaar --epochs 10 \
  --mlflow --experiment aadhaar --model-name DocumentClassifier --promote-stage Staging
```

See: `TRAINING.md`

## 6) MLflow (MLOps)

### Start MLflow UI (self-hosted)

```bash
source venv/bin/activate
mlflow ui --backend-store-uri file://./mlruns --host 0.0.0.0 --port 5000
```

### Promote a model version

```bash
source venv/bin/activate
python scripts/promote_model.py --name DocumentClassifier --version 1 --stage Production --archive-existing
```

## 7) Monitoring

### Prometheus scraping

- API exposes `/metrics`
- Prometheus config: `monitoring/prometheus/prometheus.yml`

If you run via docker-compose (below), Prometheus is available at `http://localhost:9090`.

## 8) Docker Compose (local stack)

**Files**:
- `docker/Dockerfile.api`
- `docker/docker-compose.yml`

Run:

```bash
docker compose -f docker/docker-compose.yml up --build
```

Services:
- API: `http://localhost:8000`
- MLflow UI: `http://localhost:5000`
- Prometheus: `http://localhost:9090`

## 9) Tests

Run:

```bash
source venv/bin/activate
pytest -q
```

- Unit tests: `tests/unit/`
- Integration tests: `tests/integration/`

