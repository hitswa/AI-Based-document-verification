# Dependencies & Installation Guide

## System Dependencies

### Required System Packages

**Ubuntu/Debian**:
```bash
sudo apt-get update
sudo apt-get install -y \
    tesseract-ocr \
    tesseract-ocr-eng \
    tesseract-ocr-hin \
    libtesseract-dev \
    poppler-utils \
    libpoppler-cpp-dev \
    libopencv-dev \
    python3-dev \
    python3-pip \
    build-essential \
    libssl-dev \
    libffi-dev
```

**macOS**:
```bash
brew install tesseract
brew install tesseract-lang  # For Hindi support
brew install poppler
brew install opencv
```

**Windows**:
- Install Tesseract: https://github.com/UB-Mannheim/tesseract/wiki
- Install Poppler: https://github.com/oschwartz10612/poppler-windows/releases
- Install Visual C++ Build Tools

## Python Dependencies

### Source of truth (recommended)

Use `requirements.txt` as the authoritative dependency list for this repository:

```bash
pip install -r requirements.txt
```

> If you need pinned versions for a specific environment (Dev/Staging/Prod), generate them from the active venv with `pip freeze` and store them separately.

### Notes (system-level)

- **Tesseract** is required for OCR.
- **Poppler** is required for some PDF-to-image workflows.
- **pyzbar barcode decoding** may require the system **`zbar`** library on some OSes. QR decoding works via OpenCV even without `zbar`.

### Implemented components that rely on these dependencies

- **API**: `src/api/main.py` (`GET /health`, `POST /verify`)
- **Verification pipeline**: `src/pipeline/verification_pipeline.py`
- **Training**: `scripts/train.py`
- **MLOps/registry promotion**: `scripts/promote_model.py`

> The version lists below are kept for reference, but may drift from what is installed in your venv. Prefer `requirements.txt`.

### Testing
```
pytest==7.4.3
pytest-asyncio==0.21.1
pytest-cov==4.1.0
```

### Development
```
black==23.11.0
flake8==6.1.0
mypy==1.7.1
```

### MLOps & Training
```
mlflow==2.8.1
dvc==3.38.1
wandb==0.16.0  # Optional, for experiment tracking
datasets==2.14.7
accelerate==0.25.0
tensorboard==2.15.1
```

### Monitoring (Optional)
```
prometheus-client==0.19.0
grafana-api==1.0.3
```

## Installation Steps

### 1. Create Virtual Environment
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 2. Install Python Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Download Pre-trained Models

**Document Classification Model**:
```python
from transformers import AutoModel, AutoTokenizer

# LayoutLM for document understanding
model_name = "microsoft/layoutlm-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

# Save to models/document_classifier/
```

**EasyOCR Models** (auto-downloaded on first use):
- English model
- Hindi model (if needed)

### 4. Setup Configuration
```bash
cp config/config.example.yaml config/config.yaml
# Edit config.yaml with your settings
```

### 5. Initialize Redis (for Celery)
```bash
# Using Docker:
docker run -d -p 6379:6379 redis:alpine

# Or install locally:
# Ubuntu: sudo apt-get install redis-server
# macOS: brew install redis
```

## Model Training Requirements

The system includes built-in training infrastructure. Training is **required** for:
- Document classification models
- Field extraction models
- Quality threshold calibration

### Training Dependencies
Training dependencies are included in `requirements.txt` in this repository (single-file dependency management for now).

### Training Data Setup

**Initial Setup (Aadhaar)**:
1. Collect minimum 50-100 Aadhaar samples
2. Use annotation tool to label documents
3. Organize in `data/training/aadhaar/` directory

**Data Structure**:
```
data/training/aadhaar/
├── images/
│   ├── sample_001.jpg
│   ├── sample_002.jpg
│   └── ...
├── annotations/
│   ├── sample_001.json
│   ├── sample_002.json
│   └── ...
└── metadata.json
```

**Annotation Format**:
```json
{
  "document_type": "aadhaar",
  "fields": {
    "name": "John Doe",
    "dob": "01/01/1990",
    "gender": "MALE",
    "aadhaar_number": "1234 5678 9012",
    "address": "123 Main St, City, State"
  },
  "quality": {
    "dpi": 300,
    "blur": 120,
    "brightness": 0.52
  }
}
```

### MLflow Setup

**Local Setup**:
```bash
# Start MLflow tracking server
mlflow ui --backend-store-uri file:///path/to/mlruns

# Or use Docker
docker run -p 5000:5000 -v $(pwd)/mlruns:/mlflow/mlruns \
  ghcr.io/mlflow/mlflow:latest
```

**Access MLflow UI**: http://localhost:5000

### DVC Setup

**Initialize DVC**:
```bash
# Initialize DVC repository
dvc init

# Add data directory to DVC
dvc add data/training/aadhaar/

# Commit to Git
git add data/training/aadhaar.dvc .dvcignore
git commit -m "Add Aadhaar training dataset"
```

### Training Workflow

1. **Prepare Data**:
   ```bash
   python scripts/data_prep.py --document-type aadhaar
   ```

2. **Train Model**:
   ```bash
   python scripts/train.py --document-type aadhaar --env dev
   ```

3. **Evaluate**:
   ```bash
   python scripts/evaluate.py --model-version latest
   ```

4. **Deploy to Staging**:
   ```bash
   python scripts/deploy.py --env staging --model-version latest
   ```

## GPU Support (Optional)

### NVIDIA GPU
```bash
# Install CUDA toolkit
# Then install:
pip install tensorflow-gpu==2.15.0
# OR
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### CPU Optimization
```bash
# Use ONNX Runtime for faster CPU inference
pip install onnxruntime
# Convert models to ONNX format
```

## Verification

### Test Installation
```python
# test_installation.py
import cv2
import numpy as np
import pytesseract
from PIL import Image
import fitz  # PyMuPDF

print("OpenCV:", cv2.__version__)
print("Tesseract:", pytesseract.get_tesseract_version())
print("PyMuPDF:", fitz.version)

# Test basic operations
img = np.zeros((100, 100, 3), dtype=np.uint8)
print("OpenCV test: OK")

pdf = fitz.open()
print("PyMuPDF test: OK")
```

## Troubleshooting

### Tesseract Not Found
```bash
# Find Tesseract path
which tesseract  # Linux/macOS
# Set in code:
pytesseract.pytesseract.tesseract_cmd = '/usr/bin/tesseract'
```

### OpenCV Issues
```bash
# If opencv-python fails, try:
pip uninstall opencv-python opencv-contrib-python
pip install opencv-python-headless
```

### PDF Processing Issues
```bash
# Ensure Poppler is installed
pdftoppm -h  # Should show help
```

### Memory Issues
- Reduce batch size in config
- Use model quantization
- Process documents sequentially

## Docker Setup (Alternative)

### Dockerfile Example
```dockerfile
FROM python:3.9-slim

# Install system dependencies
RUN apt-get update && apt-get install -y \
    tesseract-ocr \
    tesseract-ocr-eng \
    tesseract-ocr-hin \
    poppler-utils \
    libopencv-dev \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY . /app
WORKDIR /app

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

## Environment Variables

Create `.env` file:
```env
# Redis
REDIS_HOST=localhost
REDIS_PORT=6379
REDIS_DB=0

# Model Paths
MODEL_DIR=./models
CLASSIFIER_MODEL_PATH=./models/document_classifier

# Logging
LOG_LEVEL=INFO
LOG_FILE=./logs/app.log

# API
API_HOST=0.0.0.0
API_PORT=8000

# MLflow
MLFLOW_TRACKING_URI=file://./mlruns
MLFLOW_EXPERIMENT_NAME=default

# Environment
ENVIRONMENT=development  # development, staging, production

# Training
TRAINING_DATA_DIR=./data/training
MODEL_OUTPUT_DIR=./models
```
