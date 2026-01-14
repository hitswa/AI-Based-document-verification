# Government Document Verification System

An AI-powered, self-hosted document verification system for Indian government documents with comprehensive forensic analysis capabilities. This system automates eKYC-style verification by detecting document authenticity, quality, and potential tampering.

## 🎯 Features

### Core Capabilities
- **Multi-Format Support**: Accepts PNG, JPG, JPEG images and PDF files
- **Modular Document Support**: Start with Aadhaar, easily extend to 14+ document types (Voter ID, Passport, Ration Card, Driving License, PAN Card, Birth Certificate, Marriage Certificate, Caste & Domicile Certificate, Bank Passbook, Bank Statement, Pension Card, MGNREGA job card, Mother & Child Protection Card)
- **Pipeline Architecture**: Modular, configurable processing pipeline
- **Comprehensive Reporting**: JSON-based detailed analysis with scoring
- **Training Infrastructure**: Baseline training stack to train on more documents (dataset format + trainer + evaluation)
- **MLOps Integration**: Self-hosted MLflow tracking + model registry (register + promote to stages), plus optional runtime loading from registry

### Supported / Planned Document Types (Training Checklist)

- [x] **Aadhaar Card** (implemented: handler + template + pipeline support)
- [ ] **PAN Card**
- [ ] **Voter ID**
- [ ] **Passport**
- [ ] **Ration Card**
- [ ] **Driving License**
- [ ] **Birth Certificate**
- [ ] **Marriage Certificate**
- [ ] **Caste Certificate**
- [ ] **Domicile Certificate**
- [ ] **Bank Passbook**
- [ ] **Bank Statement**
- [ ] **Pension Card**
- [ ] **MGNREGA Job Card**
- [ ] **Mother & Child Protection Card**

> Mark a document type as “done” when it has: (1) template entry, (2) handler implementation, (3) training data, (4) trained model registered (optional), and (5) verified end-to-end via API/pipeline.

### Document Quality Assessment
- **Size & Resolution**: DPI detection and autofix
- **Image Quality**: Blur, brightness, contrast analysis
- **Technical Metrics**: Compression artifacts, skew, noise, aspect ratio, color depth

### Document Processing
- **Type Identification**:
  - Handler-based classification (implemented)
  - Optional MLflow Model Registry classifier for multi-class (implemented, opt-in)
- **Text Extraction**: Multi-language OCR (English, Hindi)
- **Image Extraction**: Face, signature, stamp, logo extraction
- **QR/Barcode Verification**: Detection and cross-verification

### Forensic Analysis
- **EXIF Analysis**: Edit detection, metadata inconsistencies
- **Micro Pattern Analysis**: Printer/scan artifacts, frequency domain analysis
- **PDF Analysis**: Layer detection, text overwriting, structure integrity
- **Tampering Detection**:
  - Cut-paste detection (Error Level Analysis)
  - Copy-move heuristic detection (feature matching)
- **Digital Signature Verification**: PDF signature **presence** checks (signature fields / ByteRange). Full cryptographic verification is planned.

### Scoring System
- **Quality Score** (30%): Document quality metrics
- **Authenticity Score** (40%): Forensic analysis results
- **Completeness Score** (20%): Field extraction completeness
- **Verification Score** (10%): QR/barcode and checksum validation
- **Overall Score**: Weighted combination (0-100)

## 🏗️ Architecture

The system follows a modular pipeline architecture:

```
Input → Preprocessing → Quality Assessment → Classification → 
Extraction → QR Verification → Forensic Analysis → Scoring → Report
```

Each module is:
- **Independent**: Can be enabled/disabled via configuration
- **Configurable**: All thresholds and parameters are configurable
- **Extensible**: Easy to add new document types or analysis methods
- **Trainable**: Built-in training infrastructure for continuous improvement
- **Modular**: Document-specific handlers allow easy addition of new document types

## 📋 Technology Stack

### Core
- **Python**: Primary language (tested with Python 3.13 in this workspace)
- **FastAPI**: REST API framework
  - Implemented endpoints: `GET /health`, `POST /verify`
- **Celery + Redis**: Optional async orchestration (planned; core pipeline currently runs synchronously)

### Computer Vision & Image Processing
- **OpenCV**: Image processing and analysis
- **Pillow (PIL)**: Image manipulation
- **scikit-image**: Advanced image analysis

### OCR & Text Extraction
- **Tesseract OCR**: Primary OCR engine
- **EasyOCR**: Alternative OCR (better for degraded images)
- **pdf2image / PyMuPDF**: PDF processing

### Machine Learning
- **TensorFlow / PyTorch**: Model frameworks
- **Hugging Face Transformers**: Pre-trained models
- **LayoutLM**: Document understanding model

### Forensic Analysis
- **ImageHash**: Perceptual hashing
- **NumPy / SciPy**: Scientific computing
- **PyMuPDF**: PDF layer analysis

**All technologies are open-source and self-hostable.**

## 📁 Project Structure

```
govt-doc-verification/
├── config/                 # Configuration files
│   ├── config.yaml
│   ├── config.dev.yaml     # Development config
│   ├── config.staging.yaml # Staging config
│   ├── config.prod.yaml    # Production config
│   ├── document_templates.yaml
│   └── scoring_weights.yaml
├── src/
│   ├── preprocessing/      # PDF/image preprocessing
│   ├── quality/            # Quality assessment
│   ├── classification/     # Document type identification
│   │   └── documents/      # Document-specific handlers
│   │       ├── aadhaar.py  # Aadhaar handler
│   │       └── ...         # Other document types
│   ├── extraction/         # Text/image extraction
│   ├── forensic/           # Forensic analysis
│   ├── training/           # Training infrastructure
│   │   ├── data_preparation/
│   │   ├── model_training/
│   │   └── evaluation/
│   ├── mlops/              # MLOps components
│   ├── scoring/            # Scoring and reporting
│   ├── pipeline/           # Pipeline orchestration
│   └── api/                # REST API
├── data/                   # Data directories
│   ├── training/           # Training datasets
│   ├── validation/         # Validation datasets
│   └── test/               # Test datasets
├── models/                 # Trained models
├── mlruns/                 # MLflow experiments
├── tests/                  # Unit and integration tests
├── scripts/                # Utility scripts
│   ├── train.py            # Training script
│   ├── evaluate.py         # Evaluation script
│   └── promote_model.py     # MLflow model stage promotion
├── requirements.txt        # Python dependencies
├── PROJECT_PLAN.md         # Detailed project plan
├── TECHNICAL_SPEC.md       # Technical specifications
├── DEPENDENCIES.md         # Installation guide
├── MLOPS.md                # MLOps documentation
├── DOCUMENT_TEMPLATE_GUIDE.md # Guide for adding documents
└── README.md               # This file
```

## 🚀 Getting Started

### Prerequisites
- Python 3.9+ (recommended: Python 3.13)
- Tesseract OCR
- Poppler (for PDF processing)
- (Optional) Redis (for task queue / async pipeline in future)

### Installation

1. **Clone the repository** (when available)

2. **Install system dependencies**:
   ```bash
   # Ubuntu/Debian
   sudo apt-get install tesseract-ocr poppler-utils libopencv-dev
   
   # macOS
   brew install tesseract poppler opencv
   ```

3. **Create virtual environment**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

4. **Install Python dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

5. **Download pre-trained models** (see DEPENDENCIES.md)

6. **Configure the system**:
   ```bash
   cp config/config.example.yaml config/config.yaml
   # Edit config.yaml with your settings
   ```

7. **Start Redis** (for Celery):
   ```bash
   redis-server
   # Or using Docker:
   docker run -d -p 6379:6379 redis:alpine
   ```

8. **Run the API**:
   ```bash
   uvicorn src.api.main:app --reload
   ```

For detailed installation instructions, see [DEPENDENCIES.md](DEPENDENCIES.md).

## ✅ Current Implementation Status (as of now)

- ✅ Modules 1–12 implemented: preprocessing, quality, document handlers (Aadhaar), classification, extraction (text/image/QR), forensic analysis, scoring/reporting, verification pipeline, REST API
- ✅ Phase‑7 Training Infrastructure implemented (baseline ResNet18 trainer + manifest-based dataset + MLflow logging/registry)
- ✅ MLOps code implemented: MLflow tracker + registry + optional runtime MLflow classifier + Prometheus metric primitives

## 🧪 Quick usage

### Run the API

```bash
source venv/bin/activate
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

### Verify a document

- Open Swagger UI at `http://localhost:8000/docs`
- Use `POST /verify` and upload an image/PDF

## 📖 Documentation

- **[PROJECT_PLAN.md](PROJECT_PLAN.md)**: Comprehensive project plan and architecture
- **[TECHNICAL_SPEC.md](TECHNICAL_SPEC.md)**: Detailed technical specifications and algorithms
- **[DEPENDENCIES.md](DEPENDENCIES.md)**: Installation and dependency management
- **[MLOPS.md](MLOPS.md)**: MLOps architecture, training, and deployment workflows
- **[DOCUMENT_TEMPLATE_GUIDE.md](DOCUMENT_TEMPLATE_GUIDE.md)**: Guide for adding new document types
- **[USAGE_GUIDE.md](USAGE_GUIDE.md)**: How to run and use each component (pipeline, API, training, MLflow, monitoring, docker)
- **[EXTENDING_DOCUMENT_TYPES.md](EXTENDING_DOCUMENT_TYPES.md)**: How to add, train, and use more document types at scale

## 🔧 Configuration

All settings are configurable via `config/config.yaml`:

```yaml
pipeline:
  enable_modules:
    - preprocessing
    - quality
    - classification
    - extraction
    - forensic
    - scoring
  
  quality:
    min_dpi: 300
    max_blur_threshold: 100
    brightness_range: [0.4, 0.6]
  
  forensic:
    enable_exif_check: true
    enable_pattern_analysis: true
    enable_tampering_detection: true
  
  scoring:
    weights:
      quality: 0.3
      authenticity: 0.4
      completeness: 0.2
      verification: 0.1
```

## 📊 Output Format

The system generates a comprehensive JSON report:

```json
{
  "document_id": "uuid",
  "timestamp": "2024-01-01T12:00:00Z",
  "document_type": "aadhaar",
  "overall_score": 85.5,
  "category_scores": {
    "quality": 90.0,
    "authenticity": 80.0,
    "completeness": 95.0,
    "verification": 75.0
  },
  "quality_metrics": {
    "dpi": 300,
    "blur": 120,
    "brightness": 0.52,
    "contrast": 0.45
  },
  "extracted_data": {
    "name": "John Doe",
    "dob": "01/01/1990",
    "aadhaar_number": "1234 5678 9012"
  },
  "forensic_analysis": {
    "exif_anomalies": [],
    "tampering_detected": false,
    "warnings": []
  },
  "recommendations": [
    "Document quality is good",
    "No tampering detected"
  ]
}
```

## 🔒 Security & Privacy

- **100% Self-Hosted**: All processing happens locally
- **No External APIs**: No data sent to external services
- **Configurable Retention**: Control data storage policies
- **Optional Encryption**: Encrypt stored documents if needed

## 🧪 Testing

```bash
# Run unit tests
pytest tests/unit/

# Run integration tests
pytest tests/integration/

# Run with coverage
pytest --cov=src tests/
```

## 🚧 Development Status

This project has a working end-to-end pipeline and API. Some advanced components are still planned (e.g., full PDF signature cryptographic validation, deep-learning document understanding models like LayoutLM/Donut, async orchestration with Celery).

## 🎓 Key Features

### Training & Continuous Improvement
- **Built-in Training Pipeline**: Train models on new documents
- **Data Collection**: Automated collection from production (with consent)
- **Annotation Tools**: Built-in tools for labeling documents
- **Model Versioning**: MLflow-based model registry
- **Incremental Learning**: Add more training data over time

### Modular Document Architecture
- **Initial Focus**: Aadhaar document (complete implementation)
- **Easy Extension**: Add new document types via templates and handlers
- **Document Handlers**: Each document type has its own handler class
- **Template System**: YAML-based configuration for document structure

### MLOps & Orchestration
- **Dev/Staging/Prod**: Separate environments with proper workflows
- **CI/CD**: Automated testing, training, and deployment
- **Model Registry**: Centralized model storage and versioning
- **Monitoring**: Prometheus + Grafana for metrics and alerts
- **Orchestration**: Kubernetes or Docker Compose support

## 📝 Implementation Phases

1. **Phase 1**: Foundation (Preprocessing, Quality Assessment)
2. **Phase 2**: Core Features (Classification, Extraction)
3. **Phase 3**: Forensic Analysis (Basic methods)
4. **Phase 4**: Advanced Forensics (All detection methods)
5. **Phase 5**: Integration & Testing (API, Pipeline, Optimization)

## 🤝 Contributing

This is a learning project. Contributions and suggestions are welcome!

## 📄 License

This project uses only open-source technologies. All dependencies are open-source licensed.

## 🙏 Acknowledgments

- OpenCV community
- Tesseract OCR
- Hugging Face for pre-trained models
- All open-source contributors

## 📧 Contact

For questions or suggestions, please open an issue in the repository.

---

**Note**: This system is designed for educational and legitimate verification purposes. Always comply with local laws and regulations regarding document verification and data privacy.
