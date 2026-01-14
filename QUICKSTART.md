# Quick Start Guide

## Virtual Environment Setup

The virtual environment has been created. To activate it:

```bash
# Activate virtual environment
source venv/bin/activate

# You should see (venv) in your terminal prompt
```

To deactivate:
```bash
deactivate
```

## Initial Setup

### Option 1: Use Setup Script (Recommended)
```bash
./setup.sh
```

This will:
- Verify virtual environment
- Install Python dependencies
- Create .env file from example
- Create config.yaml from example

### Option 2: Manual Setup

1. **Activate virtual environment**:
   ```bash
   source venv/bin/activate
   ```

2. **Upgrade pip**:
   ```bash
   pip install --upgrade pip
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Create configuration files**:
   ```bash
   # Copy example files
   cp config/config.example.yaml config/config.yaml
   # Update config.yaml with your settings
   ```

## System Dependencies

Before installing Python packages, ensure system dependencies are installed:

### macOS
```bash
brew install tesseract
brew install tesseract-lang  # For Hindi support
brew install poppler
brew install opencv
```

### Ubuntu/Debian
```bash
sudo apt-get update
sudo apt-get install -y \
    tesseract-ocr \
    tesseract-ocr-eng \
    tesseract-ocr-hin \
    poppler-utils \
    libopencv-dev
```

See [DEPENDENCIES.md](DEPENDENCIES.md) for detailed instructions.

## Verify Installation

```bash
# Activate virtual environment
source venv/bin/activate

# Test Python packages
python -c "import cv2; print('OpenCV:', cv2.__version__)"
python -c "import pytesseract; print('Tesseract available')"
python -c "import mlflow; print('MLflow:', mlflow.__version__)"
```

## Project Structure

```
govt-doc-verification/
├── venv/                    # Virtual environment (created)
├── config/                  # Configuration files
├── src/                     # Source code
├── data/                    # Data directories
├── models/                  # Trained models
├── scripts/                 # Utility scripts
├── tests/                   # Test files
└── requirements.txt         # Python dependencies
```

## Next Steps

1. ✅ Virtual environment created
2. ✅ Core system dependencies verified (Tesseract, Poppler)
3. ✅ Python dependencies installed
4. ✅ Core modules implemented (pipeline + API)
5. ✅ Ready to run verification locally

## Run the REST API

```bash
source venv/bin/activate
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

Then open:
- Swagger UI: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/health`

## Run verification without API (Python)

```bash
source venv/bin/activate
python -c "from src.pipeline import VerificationPipeline; vp=VerificationPipeline(); print(vp.verify_file('PATH_TO_IMAGE_OR_PDF')['overall_score'])"
```

## Development Workflow

```bash
# Always activate virtual environment first
source venv/bin/activate

# Install new packages
pip install package_name
pip freeze > requirements.txt  # Update requirements

# Run tests
pytest tests/

# Run scripts
python scripts/train.py
```

## Troubleshooting

### Virtual environment not activating
- Make sure you're in the project root directory
- Check that `venv/bin/activate` exists
- Try: `source ./venv/bin/activate`

### Permission denied on setup.sh
```bash
chmod +x setup.sh
```

### Python version issues
- Ensure Python 3.9+ is installed: `python3 --version`
- Create venv with specific version: `python3.9 -m venv venv`

## Getting Help

- See [README.md](README.md) for project overview
- See [DEPENDENCIES.md](DEPENDENCIES.md) for installation details
- See [PROJECT_PLAN.md](PROJECT_PLAN.md) for architecture
- See [MLOPS.md](MLOPS.md) for MLOps setup
