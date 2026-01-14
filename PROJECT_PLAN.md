# Government Document Verification System - Project Plan

## Overview
An AI-based, self-hosted document verification system for Indian government documents with comprehensive forensic analysis capabilities. The system includes built-in training mechanisms for continuous improvement and a modular architecture that allows easy addition of new document types. It follows MLOps best practices with separate Dev/Staging/Production environments and full orchestration capabilities.

## Current Status (Implemented in this repository)

### End-to-end pipeline + API
- ✅ Verification pipeline: `src/pipeline/verification_pipeline.py`
- ✅ REST API: `src/api/main.py`
  - `GET /health`
  - `POST /verify` (upload image/PDF → JSON report)

### Core modules (implemented)
- ✅ Preprocessing: `src/preprocessing/`
- ✅ Quality assessment: `src/quality/`
- ✅ Aadhaar handler + templates: `src/classification/documents/aadhaar.py`, `config/document_templates.yaml`
- ✅ Classification (handler-based) + optional MLflow classifier: `src/classification/`
- ✅ Extraction: `src/extraction/` (OCR, image extraction, QR decoding + Aadhaar XML parse)
- ✅ Forensics: `src/forensic/` (EXIF, FFT patterns, PDF structure, ELA/copy-move, signature presence)
- ✅ Scoring + report: `src/scoring/`

### Training + MLOps (implemented baseline)
- ✅ Training stack (dataset builder + ResNet18 trainer + eval): `src/training/`, `scripts/train.py`
- ✅ MLflow model logging + registry registration + stage promotion:
  - trainer: `src/training/model_training/classifier_trainer.py`
  - promotion: `scripts/promote_model.py`
- ✅ Optional runtime loading from MLflow registry:
  - `src/classification/models/mlflow_image_classifier.py`
  - config: `model.use_mlflow_classifier` in `config/config.yaml`

## Technology Stack (Open Source Only)

### Core Framework
- **Python 3.9+**
- **FastAPI** - REST API framework
- **Pydantic** - Data validation and settings management
- **Celery** - Asynchronous task processing (for pipeline)
- **Redis** - Task queue and caching

### Computer Vision & Image Processing
- **OpenCV (cv2)** - Image processing, quality analysis, preprocessing
- **Pillow (PIL)** - Image manipulation and metadata extraction
- **scikit-image** - Advanced image analysis
- **imutils** - Image utilities

### OCR & Text Extraction
- **Tesseract OCR (pytesseract)** - Text extraction from images
- **EasyOCR** - Alternative OCR engine (better for Indian languages)
- **pdf2image** - PDF to image conversion
- **PyPDF2 / pdfplumber** - PDF text extraction and analysis

### Document Analysis
- **PyMuPDF (fitz)** - PDF analysis, layer detection, metadata
- **exifread / PIL.ExifTags** - EXIF metadata extraction
- **qrcode / pyzbar** - QR code and barcode detection/verification
- **opencv-contrib-python** - Advanced CV features

### Machine Learning / Deep Learning
- **TensorFlow / PyTorch** - Model frameworks
- **Hugging Face Transformers** - Pre-trained models (document classification)
- **scikit-learn** - Traditional ML models
- **ONNX Runtime** - Model inference optimization

### Document Classification Models (Pre-trained, Open Source)
- **LayoutLM / LayoutLMv2** - Document understanding (Microsoft)
- **TrOCR** - Text recognition (Microsoft)
- **Donut** - Document understanding (Naver)
- **YOLOv8** - Object detection for document elements

### Forensic Analysis
- **ImageHash** - Perceptual hashing for tampering detection
- **numpy** - Numerical operations for pattern analysis
- **scipy** - Scientific computing for signal processing

### Configuration & Utilities
- **PyYAML / TOML** - Configuration files
- **python-dotenv** - Environment variables
- **loguru** - Logging
- **pytest** - Testing

### MLOps & Orchestration
- **MLflow** - Model versioning, tracking, and registry
- **DVC (Data Version Control)** - Dataset versioning
- **Kubernetes** (optional) - Container orchestration
- **Docker** - Containerization
- **Git** - Version control
- **CI/CD**: GitHub Actions / GitLab CI - Automated testing and deployment
- **Prometheus + Grafana** - Monitoring and metrics
- **Weights & Biases (wandb)** - Experiment tracking (optional, open-source alternative available)

## System Architecture

### Pipeline Structure

```
Input (Image/PDF)
    ↓
[1] Preprocessing Module
    - Format conversion (PDF → Image)
    - Image normalization
    - DPI extraction/fix
    ↓
[2] Document Quality Assessment Module
    - Size, Resolution (DPI), Aspect Ratio
    - Blur detection (Laplacian variance)
    - Brightness/Contrast analysis
    - Compression artifacts detection
    - Skew detection/correction
    - Noise analysis
    - Color depth analysis
    ↓
[3] Document Type Identification Module
    - Classification model (LayoutLM/CNN)
    - Template matching
    - Feature extraction
    ↓
[4] Image Extraction Module
    - Face extraction (if applicable)
    - Photo extraction
    - Signature extraction
    - Stamp extraction
    ↓
[5] Text Extraction Module
    - OCR (Tesseract/EasyOCR)
    - Structured data extraction
    - Field mapping (Name, DOB, ID number, etc.)
    ↓
[6] QR/Barcode Verification Module
    - QR code detection and extraction
    - Barcode detection
    - Verification against extracted text
    - Checksum validation
    ↓
[7] Forensic Analysis Module
    - EXIF metadata analysis
    - Micro pattern analysis
    - PDF layer analysis
    - Text overwriting detection
    - Cut-paste detection (ELA - Error Level Analysis)
    - QR replacement detection
    - Fake scan detection
    - Stamp copy-paste detection
    - Layer flattening detection
    - Screenshot forgery detection
    - Digital signature verification
    ↓
[8] Scoring & Reporting Module
    - Weighted scoring system
    - JSON report generation
    - Detailed analysis output
```

## Module Specifications

### 1. Preprocessing Module
**Purpose**: Normalize input formats
- PDF to image conversion (maintain DPI)
- Image format standardization
- DPI extraction and normalization
- Color space conversion

### 2. Document Quality Assessment Module
**Metrics**:
- **Size**: Physical dimensions (mm/inches) and pixel dimensions
- **DPI/Resolution**: Dots per inch (target: 300+ DPI)
- **Blur**: Laplacian variance, gradient magnitude
- **Brightness**: Histogram analysis (target: 0.4-0.6 normalized)
- **Contrast**: RMS contrast, standard deviation
- **Compression**: JPEG quality estimation, artifacts detection
- **Skew**: Hough transform, projection profile
- **Noise**: Signal-to-noise ratio estimation
- **Aspect Ratio**: Document-specific validation
- **Color Depth**: Bit depth analysis (8-bit, 16-bit, etc.)

### 3. Document Type Identification Module
**Approach**:
- Fine-tuned LayoutLM model for document classification
- Template matching for known document layouts
- Feature-based classification (color, layout, text patterns)
- **Modular Design**: Each document type has its own configuration and handler
- **Initial Focus**: Aadhaar document (can be extended to 14+ document types)
- **Extensibility**: Easy addition of new document types via configuration and training

### 4. Image Extraction Module
**Extractions**:
- Face/Photo extraction (using face detection)
- Signature regions
- Stamp/seal regions
- Logo extraction

### 5. Text Extraction Module
**Features**:
- Multi-language OCR (English, Hindi, regional languages)
- Structured field extraction
- Regex-based validation (ID numbers, dates, etc.)
- Confidence scoring per field

### 6. QR/Barcode Verification Module
**Features**:
- QR code detection and decoding
- Barcode detection (if applicable)
- Cross-verification with extracted text
- Checksum validation
- QR code tampering detection (visual analysis)

### 7. Forensic Analysis Module
**Detection Methods**:

**a. EXIF Edit Detection**:
- Missing/inconsistent EXIF data
- Software signature analysis
- Timestamp anomalies

**b. Micro Pattern Analysis**:
- Frequency domain analysis (FFT)
- Pattern consistency checking
- Printer/scan artifacts detection

**c. PDF Analysis**:
- Layer detection (PyMuPDF)
- Text overlay detection
- Font consistency analysis
- PDF structure integrity

**d. Text Overwriting Detection**:
- Font mismatch detection
- Color inconsistency
- Alignment anomalies
- OCR confidence drop in suspicious areas

**e. Cut-Paste Detection**:
- Error Level Analysis (ELA)
- Edge detection anomalies
- Lighting inconsistency
- Shadow analysis

**f. QR Replacement Detection**:
- Visual quality mismatch
- Position alignment
- Background consistency

**g. Fake Scan Detection**:
- Scan line artifacts analysis
- Compression pattern analysis
- Resolution consistency

**h. Stamp Copy-Paste Detection**:
- Layer analysis
- Resolution mismatch
- Color profile analysis

**i. Layer Flattening Detection**:
- PDF layer count
- Transparency analysis
- Merge artifacts

**j. Screenshot Forgery Detection**:
- UI element detection
- Compression artifacts (screenshot-specific)
- Color profile analysis

**k. Digital Signature Verification**:
- PDF signature validation (PyPDF2/cryptography)
- Certificate chain validation
- Timestamp verification

### 8. Scoring & Reporting Module
**Scoring System**:
- Weighted scoring (0-100)
- Category-wise scores:
  - Quality Score (30%)
  - Authenticity Score (40%)
  - Completeness Score (20%)
  - Verification Score (10%)
- Overall confidence score

**Report Structure** (JSON):
```json
{
  "document_id": "uuid",
  "timestamp": "ISO8601",
  "document_type": "detected_type",
  "overall_score": 85.5,
  "category_scores": {
    "quality": 90.0,
    "authenticity": 80.0,
    "completeness": 95.0,
    "verification": 75.0
  },
  "quality_metrics": {...},
  "extracted_data": {...},
  "forensic_analysis": {...},
  "warnings": [...],
  "recommendations": [...]
}
```

## Project Structure

```
govt-doc-verification/
├── config/
│   ├── config.yaml              # Main configuration
│   ├── config.dev.yaml          # Development environment config
│   ├── config.staging.yaml      # Staging environment config
│   ├── config.prod.yaml         # Production environment config
│   ├── document_templates.yaml   # Document templates
│   └── scoring_weights.yaml     # Scoring weights
├── src/
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── pdf_handler.py
│   │   └── image_handler.py
│   ├── quality/
│   │   ├── __init__.py
│   │   ├── quality_analyzer.py
│   │   └── metrics.py
│   ├── classification/
│   │   ├── __init__.py
│   │   ├── document_classifier.py
│   │   ├── base_classifier.py   # Base class for document types
│   │   ├── documents/           # Document-specific handlers
│   │   │   ├── __init__.py
│   │   │   ├── base_document.py # Base document handler
│   │   │   ├── aadhaar.py       # Aadhaar-specific handler
│   │   │   └── ...              # Other document types
│   │   └── models/
│   ├── extraction/
│   │   ├── __init__.py
│   │   ├── text_extractor.py
│   │   ├── image_extractor.py
│   │   └── qr_extractor.py
│   ├── forensic/
│   │   ├── __init__.py
│   │   ├── exif_analyzer.py
│   │   ├── pattern_analyzer.py
│   │   ├── pdf_analyzer.py
│   │   ├── tampering_detector.py
│   │   └── signature_verifier.py
│   ├── scoring/
│   │   ├── __init__.py
│   │   ├── score_calculator.py
│   │   └── report_generator.py
│   ├── training/
│   │   ├── __init__.py
│   │   ├── data_preparation/
│   │   │   ├── __init__.py
│   │   │   ├── dataset_builder.py
│   │   │   ├── augmentation.py
│   │   │   └── annotation_tool.py
│   │   ├── model_training/
│   │   │   ├── __init__.py
│   │   │   ├── classifier_trainer.py
│   │   │   ├── fine_tuner.py
│   │   │   └── trainer_base.py
│   │   ├── evaluation/
│   │   │   ├── __init__.py
│   │   │   ├── evaluator.py
│   │   │   └── metrics.py
│   │   └── training_pipeline.py
│   ├── mlops/
│   │   ├── __init__.py
│   │   ├── model_registry.py    # MLflow integration
│   │   ├── experiment_tracker.py
│   │   ├── model_serving.py
│   │   └── monitoring.py
│   ├── pipeline/
│   │   ├── __init__.py
│   │   └── verification_pipeline.py
│   └── api/
│       ├── __init__.py
│       ├── main.py
│       ├── training_api.py      # Training endpoints
│       └── monitoring_api.py    # Monitoring endpoints
├── data/
│   ├── raw/                     # Raw document images
│   ├── processed/                # Processed datasets
│   ├── training/                 # Training datasets
│   │   ├── aadhaar/             # Aadhaar training data
│   │   │   ├── images/
│   │   │   ├── annotations/
│   │   │   └── metadata.json
│   │   └── ...                  # Other document types
│   ├── validation/               # Validation datasets
│   └── test/                     # Test datasets
├── models/
│   ├── document_classifier/      # Fine-tuned models
│   │   ├── aadhaar/             # Aadhaar-specific models
│   │   └── ...                  # Other document types
│   ├── checkpoints/             # Training checkpoints
│   └── registry/                # MLflow model registry
├── mlruns/                       # MLflow experiment tracking
├── .dvc/                         # DVC version control
├── scripts/
│   ├── train.py                 # Training script
│   ├── evaluate.py              # Evaluation script
│   ├── deploy.py                # Deployment script
│   └── data_prep.py             # Data preparation script
├── docker/
│   ├── Dockerfile.dev
│   ├── Dockerfile.staging
│   ├── Dockerfile.prod
│   └── docker-compose.yml
├── k8s/                          # Kubernetes manifests
│   ├── dev/
│   ├── staging/
│   └── prod/
├── .github/
│   └── workflows/                # CI/CD pipelines
│       ├── ci.yml
│       ├── train.yml
│       └── deploy.yml
├── monitoring/
│   ├── prometheus/
│   └── grafana/
├── tests/
│   ├── unit/
│   ├── integration/
│   └── e2e/
├── requirements.txt
├── requirements-dev.txt          # Development dependencies
├── requirements-train.txt        # Training dependencies
├── README.md
├── PROJECT_PLAN.md
├── MLOPS.md                      # MLOps documentation
└── DOCUMENT_TEMPLATE_GUIDE.md    # Guide for adding new documents
```

## Configuration System

### config.yaml Structure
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
    min_contrast: 0.3
  
  forensic:
    enable_exif_check: true
    enable_pattern_analysis: true
    enable_pdf_analysis: true
    enable_tampering_detection: true
  
  scoring:
    weights:
      quality: 0.3
      authenticity: 0.4
      completeness: 0.2
      verification: 0.1
```

## Implementation Phases

### Phase 1: Foundation & Aadhaar Implementation (Weeks 1-3)
- Project setup and structure
- Preprocessing module
- Basic quality assessment
- Configuration system (Dev/Staging/Prod)
- **Aadhaar document handler** (initial focus)
- Aadhaar template configuration
- Basic Aadhaar field extraction

### Phase 2: Training Infrastructure (Weeks 4-5)
- Data preparation module
- Annotation tool development
- Training pipeline setup
- MLflow integration
- DVC setup for data versioning
- Initial Aadhaar model training (50-100 samples)

### Phase 3: Core Features & MLOps (Weeks 6-7)
- Document classification (Aadhaar)
- Text extraction
- Image extraction
- QR/Barcode detection
- **MLOps setup**: CI/CD pipelines
- Model registry implementation
- Basic monitoring setup

### Phase 4: Forensic Analysis (Weeks 8-9)
- EXIF analysis
- Pattern analysis
- PDF analysis
- Basic tampering detection
- Cut-paste detection
- QR replacement detection

### Phase 5: Advanced Forensics & Production (Weeks 10-11)
- Fake scan detection
- Digital signature verification
- Advanced tampering detection
- **Production deployment setup**
- Environment configuration (Dev/Staging/Prod)
- Monitoring and alerting

### Phase 6: Integration, Testing & Extension (Weeks 12-13)
- Pipeline integration
- Scoring system
- API development
- Comprehensive testing
- **Document extension mechanism** (template for adding PAN, etc.)
- Documentation completion
- Performance optimization

### Phase 7: Continuous Improvement (Ongoing)
- Collect more training data
- Retrain models periodically
- Add new document types
- Monitor and optimize performance
- Update thresholds based on production data

## Training Infrastructure

### Training Pipeline Architecture

The system includes a comprehensive training infrastructure that allows continuous improvement through:
- **Data Collection**: Automated collection of processed documents for training
- **Annotation Tools**: Built-in tools for labeling documents
- **Model Training**: Automated training pipelines for classification and extraction models
- **Model Versioning**: MLflow-based model registry and versioning
- **A/B Testing**: Support for testing new models against production models

### Training Workflow

```
New Documents → Data Collection → Annotation → Dataset Creation → 
Model Training → Evaluation → Model Registry → Deployment (Staging) → 
Production Deployment
```

### Document Classification Model Training

**Initial Focus - Aadhaar**:
- **Dataset**: Start with 100+ Aadhaar samples
- **Approach**: Fine-tune LayoutLM or train custom CNN
- **Augmentation**: Rotation, brightness, contrast, noise variations
- **Incremental Learning**: Add more samples over time

**Extending to Other Documents**:
- **Modular Approach**: Each document type has separate training pipeline
- **Template System**: Use document templates for quick setup
- **Transfer Learning**: Leverage Aadhaar model for similar documents

### Training Components

1. **Data Preparation Module**:
   - Dataset builder for creating training datasets
   - Data augmentation pipeline
   - Annotation tool for labeling documents
   - Data validation and quality checks

2. **Model Training Module**:
   - Base trainer class for all models
   - Document-specific trainers (Aadhaar trainer, etc.)
   - Fine-tuning utilities for pre-trained models
   - Hyperparameter tuning support

3. **Evaluation Module**:
   - Model evaluation metrics
   - Cross-validation support
   - Performance benchmarking
   - Comparison with baseline models

4. **Model Registry**:
   - MLflow integration for model versioning
   - Model metadata tracking
   - Model performance history
   - Model promotion workflow (Dev → Staging → Prod)

### Quality Assessment Training

- **Thresholds**: Based on empirical analysis of good/bad samples
- **Calibration**: Use labeled dataset for threshold tuning
- **Continuous Learning**: Update thresholds based on new data

## Performance Considerations

- **Caching**: Cache model predictions for similar documents
- **Batch Processing**: Process multiple documents in parallel
- **Model Optimization**: Use ONNX for faster inference
- **GPU Support**: Optional GPU acceleration for deep learning models

## Security & Privacy

- **Local Processing**: All processing happens locally
- **No External APIs**: No data sent to external services
- **Data Retention**: Configurable data retention policies
- **Encryption**: Optional encryption for stored documents

## MLOps Architecture

### Environment Strategy

**Development (Dev)**:
- Local development environment
- Fast iteration and experimentation
- Debugging and testing
- Model development and training

**Staging**:
- Pre-production environment
- Model validation and testing
- Performance testing
- Integration testing

**Production (Prod)**:
- Live production environment
- Stable, tested models
- Monitoring and alerting
- High availability

### MLOps Components

1. **Model Versioning**:
   - MLflow for model tracking and versioning
   - DVC for dataset versioning
   - Git for code versioning

2. **CI/CD Pipeline**:
   - Automated testing on code changes
   - Automated training on new data
   - Automated deployment to staging
   - Manual approval for production

3. **Model Registry**:
   - Centralized model storage
   - Model metadata and lineage
   - Model promotion workflow
   - Rollback capabilities

4. **Monitoring**:
   - Model performance metrics
   - System health monitoring
   - Data drift detection
   - Alerting system

5. **Orchestration**:
   - Training job orchestration
   - Inference pipeline orchestration
   - Scheduled retraining
   - Resource management

### Deployment Strategy

- **Containerization**: Docker for consistent environments
- **Orchestration**: Kubernetes for production (optional, can use Docker Compose)
- **Service Mesh**: For microservices communication (optional)
- **Load Balancing**: For high availability
- **Auto-scaling**: Based on workload

## Modular Document Architecture

### Document Handler System

Each document type implements a base interface:

```python
class BaseDocumentHandler:
    def identify(self, image): pass
    def extract_fields(self, image): pass
    def validate(self, extracted_data): pass
    def get_template(self): pass
    def get_required_fields(self): pass
```

### Adding New Document Types

1. **Create Document Handler**:
   - Extend `BaseDocumentHandler`
   - Implement document-specific logic
   - Add to `src/classification/documents/`

2. **Create Document Template**:
   - Define document structure in `config/document_templates.yaml`
   - Specify required fields, layout, colors, etc.

3. **Prepare Training Data**:
   - Collect sample documents
   - Annotate using annotation tool
   - Add to `data/training/<document_type>/`

4. **Train Model**:
   - Use training pipeline
   - Fine-tune or train from scratch
   - Register model in MLflow

5. **Deploy**:
   - Test in development
   - Validate in staging
   - Deploy to production

### Initial Focus: Aadhaar

- **Phase 1**: Implement Aadhaar handler
- **Phase 2**: Train Aadhaar classification model
- **Phase 3**: Validate and optimize
- **Phase 4**: Use as template for other documents

## Future Enhancements

- Multi-language support expansion
- Real-time processing API
- Web dashboard for visualization
- Batch processing capabilities
- Active learning for model improvement
- Integration with government databases (if APIs available)
- Multi-document verification workflows

## Notes

- All models and libraries must be open-source
- Self-hosted deployment only
- No cloud dependencies
- Focus on Indian government documents initially
- Extensible architecture for adding new document types
