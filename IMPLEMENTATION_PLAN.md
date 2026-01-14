# Implementation Plan - Module by Module (Updated Status)

## Module List & Implementation Order

### Phase 1: Foundation Modules

#### 1. **Preprocessing Module** ✅
**Location**: `src/preprocessing/`
**Files**:
- `pdf_handler.py` - PDF to image conversion
- `image_handler.py` - Image normalization and preprocessing
- `__init__.py` - Module exports

**Dependencies**: PyMuPDF, pdf2image, Pillow, OpenCV
**Status**: Implemented (`src/preprocessing/pdf_handler.py`, `src/preprocessing/image_handler.py`)

---

#### 2. **Quality Assessment Module** ✅
**Location**: `src/quality/`
**Files**:
- `quality_analyzer.py` - Main quality analyzer
- `metrics.py` - Individual metric calculations (blur, brightness, contrast, etc.)
- `__init__.py` - Module exports

**Dependencies**: OpenCV, NumPy, SciPy, scikit-image
**Status**: Implemented (`src/quality/metrics.py`, `src/quality/quality_analyzer.py`)

---

#### 3. **Base Document Handler** ✅
**Location**: `src/classification/documents/`
**Files**:
- `base_document.py` - Abstract base class for all document handlers
- `__init__.py` - Module exports

**Dependencies**: None (base class)
**Status**: Implemented (`src/classification/documents/base_document.py`)

---

### Phase 2: Document-Specific Modules

#### 4. **Aadhaar Document Handler** ✅
**Location**: `src/classification/documents/`
**Files**:
- `aadhaar.py` - Aadhaar-specific handler
- Update `__init__.py` - Register handler

**Dependencies**: Base document handler, extraction modules
**Status**: Implemented (`src/classification/documents/aadhaar.py`)

---

#### 5. **Document Classification Module** ✅
**Location**: `src/classification/`
**Files**:
- `document_classifier.py` - Main classifier
- `base_classifier.py` - Base classifier class
- `models/` - Model loading utilities
- Update `__init__.py`

**Dependencies**: Transformers, PyTorch
**Status**: Implemented (handler-based), plus optional MLflow Model Registry classifier (`src/classification/models/mlflow_image_classifier.py`)

---

### Phase 3: Extraction Modules

#### 6. **Text Extraction Module** ✅
**Location**: `src/extraction/`
**Files**:
- `text_extractor.py` - OCR and text extraction
- `__init__.py` - Module exports

**Dependencies**: Tesseract OCR, EasyOCR
**Status**: Implemented (`src/extraction/text_extractor.py`)

---

#### 7. **Image Extraction Module** ✅
**Location**: `src/extraction/`
**Files**:
- `image_extractor.py` - Face, signature, stamp extraction
- `__init__.py` - Module exports

**Dependencies**: OpenCV, face detection
**Status**: Implemented (`src/extraction/image_extractor.py`)

---

#### 8. **QR/Barcode Extraction Module** ✅
**Location**: `src/extraction/`
**Files**:
- `qr_extractor.py` - QR code and barcode detection
- `__init__.py` - Module exports

**Dependencies**: pyzbar, OpenCV
**Status**: Implemented (`src/extraction/qr_extractor.py`)

---

### Phase 4: Forensic Analysis Modules

#### 9. **EXIF Analysis Module** ✅
**Location**: `src/forensic/`
**Files**:
- `exif_analyzer.py` - EXIF metadata analysis
- `__init__.py` - Module exports

**Dependencies**: exifread, PIL
**Status**: Implemented (`src/forensic/exif_analyzer.py`)

---

#### 10. **Pattern Analysis Module** ✅
**Location**: `src/forensic/`
**Files**:
- `pattern_analyzer.py` - Micro pattern and frequency analysis
- `__init__.py` - Module exports

**Dependencies**: NumPy, SciPy, OpenCV
**Status**: Implemented (`src/forensic/pattern_analyzer.py`)

---

#### 11. **PDF Analysis Module** ✅
**Location**: `src/forensic/`
**Files**:
- `pdf_analyzer.py` - PDF layer and structure analysis
- `__init__.py` - Module exports

**Dependencies**: PyMuPDF
**Status**: Implemented (`src/forensic/pdf_analyzer.py`)

---

#### 12. **Tampering Detection Module** ✅
**Location**: `src/forensic/`
**Files**:
- `tampering_detector.py` - ELA, cut-paste, overwriting detection
- `__init__.py` - Module exports

**Dependencies**: OpenCV, NumPy, imagehash
**Status**: Implemented (`src/forensic/tampering_detector.py`)

---

#### 13. **Digital Signature Verification Module** ✅
**Location**: `src/forensic/`
**Files**:
- `signature_verifier.py` - PDF signature validation
- `__init__.py` - Module exports

**Dependencies**: PyPDF2, cryptography
**Status**: Implemented as signature presence checks (`src/forensic/signature_verifier.py`). Full cryptographic validation is planned.

---

### Phase 5: Scoring & Reporting

#### 14. **Scoring Module** ✅
**Location**: `src/scoring/`
**Files**:
- `score_calculator.py` - Score calculation logic
- `__init__.py` - Module exports

**Dependencies**: None (uses other modules)
**Status**: Implemented (`src/scoring/score_calculator.py`)

---

#### 15. **Report Generator Module** ✅
**Location**: `src/scoring/`
**Files**:
- `report_generator.py` - JSON report generation
- `__init__.py` - Module exports

**Dependencies**: None (JSON)
**Status**: Implemented (`src/scoring/report_generator.py`)

---

### Phase 6: Pipeline & API

#### 16. **Verification Pipeline** ✅
**Location**: `src/pipeline/`
**Files**:
- `verification_pipeline.py` - Main pipeline orchestration
- `__init__.py` - Module exports

**Dependencies**: All previous modules
**Status**: Implemented (`src/pipeline/verification_pipeline.py`)

---

#### 17. **REST API** ✅
**Location**: `src/api/`
**Files**:
- `main.py` - FastAPI application
- (Future) `training_api.py` - Training endpoints
- (Future) `monitoring_api.py` - Monitoring endpoints
- `__init__.py` - Module exports

**Dependencies**: FastAPI, pipeline
**Status**: Implemented core API (`src/api/main.py`): `GET /health`, `POST /verify`

---

### Phase 7: Training Infrastructure

#### 18. **Data Preparation Module** ✅
**Location**: `src/training/data_preparation/`
**Files**:
- `dataset_builder.py` - Dataset creation
- `augmentation.py` - Data augmentation
- (Future) `annotation_tool.py` - Annotation interface
- `__init__.py` - Module exports

**Dependencies**: OpenCV, Pillow
**Status**: Implemented baseline dataset builder + augmentations (`src/training/data_preparation/dataset_builder.py`, `augmentation.py`)

---

#### 19. **Model Training Module** ✅
**Location**: `src/training/model_training/`
**Files**:
- `classifier_trainer.py` - Document classifier training
- (Future) `fine_tuner.py` - Model fine-tuning
- `trainer_base.py` - Base trainer class
- `__init__.py` - Module exports

**Dependencies**: PyTorch, Transformers, MLflow
**Status**: Implemented baseline ResNet18 trainer + MLflow logging/registry (`src/training/model_training/classifier_trainer.py`)

---

#### 20. **Model Evaluation Module** ✅
**Location**: `src/training/evaluation/`
**Files**:
- `evaluator.py` - Model evaluation
- `metrics.py` - Evaluation metrics
- `__init__.py` - Module exports

**Dependencies**: scikit-learn
**Status**: Implemented (`src/training/evaluation/evaluator.py`, `metrics.py`)

---

### Phase 8: MLOps

#### 21. **MLOps Components** ✅
**Location**: `src/mlops/`
**Files**:
- `model_registry.py` - MLflow integration
- `experiment_tracker.py` - Experiment tracking
- `model_serving.py` - Model serving
- `monitoring.py` - Model monitoring
- `__init__.py` - Module exports

**Dependencies**: MLflow, Prometheus
**Status**: Implemented (`src/mlops/*`) + helper script `scripts/promote_model.py`

---

## Implementation Status Legend

- ⏳ **Ready to implement** - Not started
- 🚧 **In progress** - Currently being implemented
- ✅ **Completed** - Fully implemented and tested
- ⚠️ **Blocked** - Waiting on dependencies

---

## Current Focus

All planned core modules are implemented. Next recommended focus areas:
- Add API endpoints for training/monitoring (optional)
- Add model checkpoint saving/loading for offline evaluation (optional)
- Improve Aadhaar handler extraction accuracy using OCR region cropping + better regex patterns
- Expand document types (PAN next)
