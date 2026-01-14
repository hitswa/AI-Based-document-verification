# Technical Specifications - Forensic Detection Methods

## 1. Document Quality Metrics - Detailed Algorithms

### 1.1 Blur Detection
**Method**: Laplacian Variance
```python
# Algorithm:
1. Convert to grayscale
2. Apply Laplacian operator
3. Calculate variance
4. Threshold: < 100 = blurred, > 100 = sharp
```

**Alternative**: Gradient Magnitude
- Calculate Sobel gradients
- Compute magnitude
- Average magnitude indicates sharpness

### 1.2 Brightness Analysis
**Method**: Histogram-based
```python
# Algorithm:
1. Convert to grayscale
2. Calculate histogram
3. Normalize to [0, 1]
4. Mean value = brightness
5. Target: 0.4 - 0.6 (optimal for OCR)
```

### 1.3 Contrast Analysis
**Method**: RMS Contrast
```python
# Formula: sqrt(sum((I(x,y) - mean)^2) / N)
# Where I is image intensity, N is pixel count
```

**Alternative**: Standard Deviation
- Higher std dev = higher contrast

### 1.4 Compression Artifact Detection
**Method**: Block-based DCT Analysis
```python
# Algorithm:
1. Divide image into 8x8 blocks
2. Apply DCT (Discrete Cosine Transform)
3. Analyze high-frequency coefficients
4. JPEG artifacts show as block boundaries
```

### 1.5 Skew Detection
**Method**: Projection Profile
```python
# Algorithm:
1. Convert to binary (threshold)
2. Project pixels horizontally
3. Find angle with maximum projection variance
4. Hough Transform for line detection
```

### 1.6 Noise Analysis
**Method**: Signal-to-Noise Ratio (SNR)
```python
# Algorithm:
1. Apply Gaussian blur (low-pass filter)
2. Subtract from original
3. Calculate noise variance
4. SNR = signal_power / noise_power
```

### 1.7 DPI Detection & Autofix
**Method**: Metadata + Physical Size Estimation
```python
# Algorithm:
1. Extract DPI from EXIF/metadata
2. If missing, estimate from:
   - Text size (OCR character height)
   - Known document dimensions
   - Standard sizes (A4, letter, etc.)
3. Autofix: Resample to target DPI (300)
```

## 2. Document Type Identification

### 2.1 Modular Document Architecture

**Base Document Handler**:
```python
class BaseDocumentHandler:
    def identify(self, image) -> Dict
    def extract_fields(self, image) -> Dict
    def validate(self, extracted_data) -> Dict
    def get_template(self) -> Dict
    def get_required_fields(self) -> List[str]
```

**Document-Specific Handlers**:
- Each document type (Aadhaar, PAN, etc.) extends BaseDocumentHandler
- Implements document-specific logic
- Uses shared components (text extraction, QR extraction, etc.)

**Initial Focus**: Aadhaar document
- Complete implementation for Aadhaar
- Template for adding other document types
- Easy extension mechanism

### 2.2 Layout-Based Classification
**Approach**: Fine-tuned LayoutLM
- Pre-trained on document understanding
- Fine-tune on Indian government documents (starting with Aadhaar)
- Input: Document image + OCR tokens
- Output: Document type + confidence
- **Training**: Continuous training on new data

### 2.3 Template Matching
**Method**: Feature-based matching
```python
# For each document type:
1. Extract key features:
   - Color scheme (RGB values)
   - Layout structure (regions)
   - Text patterns (regex)
   - Logo positions
2. Compare with input document
3. Score based on feature matches
```

### 2.4 Hybrid Approach
- Use LayoutLM for primary classification
- Template matching for validation
- Combine scores for final decision
- Document-specific handlers for field extraction

## 3. Text Extraction

### 3.1 Multi-Engine OCR
**Primary**: Tesseract OCR
- Language: English + Hindi (hin+eng)
- Page segmentation mode: Auto
- OCR engine mode: LSTM

**Secondary**: EasyOCR
- Better for handwritten text
- Multi-language support
- Higher accuracy for degraded images

### 3.2 Structured Extraction
**Field Mapping** (Document-specific):
```python
# Example for Aadhaar:
fields = {
    "name": r"Name[:\s]+([A-Z\s]+)",
    "dob": r"DOB[:\s]+(\d{2}/\d{2}/\d{4})",
    "gender": r"Gender[:\s]+(MALE|FEMALE|M|F)",
    "aadhaar_number": r"(\d{4}\s\d{4}\s\d{4})",
    "address": r"Address[:\s]+(.+)"
}
```

### 3.3 Confidence Scoring
- Per-character confidence from OCR
- Field-level confidence (average)
- Validation using regex patterns

## 4. QR/Barcode Verification

### 4.1 QR Code Detection
**Method**: OpenCV `QRCodeDetector` (primary) + optional `pyzbar` (secondary)
```python
# Algorithm:
1. Detect and decode QR codes using OpenCV QRCodeDetector
2. (Optional) Decode additional barcodes using pyzbar if available
3. Extract data
4. Verify format (Aadhaar: XML structure)
5. Cross-check with extracted text
```

### 4.2 QR Code Tampering Detection
**Visual Analysis**:
```python
# Algorithm:
1. Extract QR code region
2. Analyze:
   - Sharpness (should be high)
   - Alignment patterns consistency
   - Error correction level
   - Background consistency
3. Compare with expected position
```

### 4.3 Barcode Detection
- Use pyzbar for barcode types (Code128, Code39, etc.)
- Verify checksum if applicable

## 5. Forensic Analysis - Detailed Methods

### 5.1 EXIF Edit Detection

**Analysis Points**:
```python
# Check for:
1. Software tags:
   - "Adobe Photoshop", "GIMP", etc.
   - Indicates editing
2. Timestamp consistency:
   - Creation vs modification
   - Camera vs file timestamps
3. Missing EXIF:
   - Scanned documents should have scanner info
   - Photos should have camera info
4. GPS data anomalies:
   - Location mismatch with document type
```

**Implementation**:
- Use `exifread` or `PIL.ExifTags`
- Flag suspicious software tags
- Check timestamp logic

### 5.2 Micro Pattern Analysis

**Frequency Domain Analysis**:
```python
# Algorithm:
1. Convert to grayscale
2. Apply FFT (Fast Fourier Transform)
3. Analyze frequency spectrum:
   - Printer patterns (halftone dots)
   - Scan line patterns
   - Compression artifacts
4. Compare with expected patterns
```

**Printer Artifact Detection**:
- Halftone patterns (CMYK dots)
- Printer-specific patterns
- Paper texture analysis

**Scan Artifact Detection**:
- Horizontal scan lines
- Consistent noise patterns
- Scanner-specific artifacts

### 5.3 PDF Layer Analysis

**Using PyMuPDF**:
```python
# Algorithm:
1. Load PDF with PyMuPDF
2. Analyze layers:
   - Count text layers
   - Count image layers
   - Check transparency
3. Detect anomalies:
   - Multiple text layers (overwriting)
   - Image layers over text (stamp/seal)
   - Unexpected layer count
```

**Text Overwriting Detection**:
```python
# Algorithm:
1. Extract all text objects
2. Check for:
   - Font inconsistencies
   - Color mismatches
   - Position overlaps
   - Size variations
3. Flag suspicious overlaps
```

### 5.4 Cut-Paste Detection (ELA - Error Level Analysis)

**ELA Algorithm**:
```python
# Algorithm:
1. Save image at quality 95 (JPEG)
2. Reload and compare with original
3. Calculate difference (error level)
4. Analyze:
   - Uniform areas = original
   - High error = edited/compressed differently
   - Sharp boundaries = cut-paste regions
```

**Edge Detection Analysis**:
```python
# Algorithm:
1. Apply Canny edge detection
2. Look for:
   - Abrupt edge changes
   - Inconsistent edge patterns
   - Unnatural boundaries
```

**Lighting Consistency**:
```python
# Algorithm:
1. Convert to LAB color space
2. Analyze L channel (lightness)
3. Check for:
   - Sudden brightness changes
   - Shadow inconsistencies
   - Reflection anomalies
```

### 5.5 QR Replacement Detection

**Visual Quality Mismatch**:
```python
# Algorithm:
1. Extract QR code region
2. Analyze surrounding area
3. Compare:
   - Resolution (should match)
   - Compression artifacts
   - Color profile
   - Sharpness
4. Flag if mismatch detected
```

**Position Alignment**:
```python
# Algorithm:
1. Detect expected QR position (template)
2. Compare with actual position
3. Check alignment with document grid
4. Flag misalignment
```

### 5.6 Fake Scan Detection

**Scan Line Artifacts**:
```python
# Algorithm:
1. Convert to grayscale
2. Apply horizontal gradient filter
3. Detect horizontal lines (scan lines)
4. Analyze:
   - Consistency of lines
   - Spacing regularity
   - Missing lines = fake scan
```

**Compression Pattern Analysis**:
```python
# Algorithm:
1. Analyze JPEG compression:
   - Quality factor estimation
   - Block artifacts
   - Compression history
2. Real scans have consistent compression
3. Screenshots/edits show different patterns
```

### 5.7 Stamp Copy-Paste Detection

**Layer Analysis**:
```python
# Algorithm:
1. Extract stamp region
2. Analyze:
   - Resolution (should match document)
   - Color profile consistency
   - Edge sharpness
   - Background blending
3. Check for:
   - Perfect rectangular boundaries
   - Color mismatch
   - Resolution mismatch
```

**Color Profile Analysis**:
```python
# Algorithm:
1. Extract stamp colors
2. Compare with document colors
3. Check for:
   - Color space mismatch (RGB vs CMYK)
   - Unnatural color transitions
   - Perfect color boundaries
```

### 5.8 Layer Flattening Detection

**PDF Layer Count**:
```python
# Algorithm:
1. Count PDF layers
2. Check for:
   - Unexpected layer count
   - Flattened layers (single layer)
   - Transparency information loss
```

**Transparency Analysis**:
```python
# Algorithm:
1. Check for alpha channel
2. Analyze transparency information
3. Flattened documents lose transparency data
```

### 5.9 Screenshot Forgery Detection

**UI Element Detection**:
```python
# Algorithm:
1. Detect UI elements:
   - Scroll bars
   - Window borders
   - Buttons
   - Icons
2. Use object detection (YOLO)
3. Flag if UI elements found
```

**Compression Artifacts**:
```python
# Algorithm:
1. Screenshots have specific compression:
   - PNG compression (lossless)
   - JPEG compression (if converted)
2. Analyze compression pattern
3. Compare with expected document compression
```

**Color Profile Analysis**:
```python
# Algorithm:
1. Screenshots use sRGB color space
2. Documents may use CMYK
3. Check color space metadata
4. Flag sRGB for printed documents
```

### 5.10 Digital Signature Verification

**PDF Signature Validation**:
```python
# Using PyPDF2/cryptography:
# Algorithm:
1. Extract signature from PDF
2. Verify:
   - Certificate chain
   - Signature algorithm
   - Timestamp validity
   - Certificate expiration
3. Check for:
   - Self-signed certificates (suspicious)
   - Expired certificates
   - Invalid signatures
```

**Signature Presence Check**:
```python
# Algorithm:
1. Check PDF for signature fields
2. Verify signature object exists
3. Validate signature dictionary
4. Check modification detection
```

## Implementation Notes (Current Code)

- QR extraction implementation: `src/extraction/qr_extractor.py`
  - QR decoding works without system `zbar` (OpenCV path)
  - Barcode decoding via pyzbar may require `zbar` on some OSes
- Forensics implementation: `src/forensic/`
  - `ExifAnalyzer`, `PatternAnalyzer`, `TamperingDetector` (ELA + copy-move heuristic), `PDFAnalyzer`, `SignatureVerifier`
- Signature verification is currently implemented as **signature presence signals** (AcroForm `/Sig` and `/ByteRange` markers). Full cryptographic validation is planned.

## 6. Scoring System - Detailed Algorithm

### 6.1 Quality Score (0-100)
```python
quality_score = (
    dpi_score * 0.25 +
    blur_score * 0.20 +
    brightness_score * 0.15 +
    contrast_score * 0.15 +
    compression_score * 0.10 +
    skew_score * 0.10 +
    noise_score * 0.05
)
```

**Individual Scores**:
- DPI: min(100, (actual_dpi / target_dpi) * 100)
- Blur: 100 if sharp, else (variance / threshold) * 100
- Brightness: Penalty if outside [0.4, 0.6]
- Contrast: Normalized to [0, 100]
- Compression: Penalty for high compression
- Skew: Penalty for angle > 2 degrees
- Noise: Penalty for high noise

### 6.2 Authenticity Score (0-100)
```python
authenticity_score = 100 - (
    exif_penalty * 0.15 +
    pattern_penalty * 0.20 +
    tampering_penalty * 0.30 +
    pdf_penalty * 0.15 +
    signature_penalty * 0.20
)
```

**Penalties**:
- EXIF: 0-30 points (based on edit evidence)
- Pattern: 0-30 points (inconsistencies)
- Tampering: 0-50 points (cut-paste, overwriting)
- PDF: 0-30 points (layer issues)
- Signature: 0-40 points (invalid/missing)

### 6.3 Completeness Score (0-100)
```python
completeness_score = (
    fields_extracted / fields_required * 100
)
```

**Field Requirements** (document-specific):
- Aadhaar: Name, DOB, Gender, Number, Address, Photo, QR
- PAN: Name, DOB, Father's Name, Number, Photo, Signature
- etc.

### 6.4 Verification Score (0-100)
```python
verification_score = (
    qr_verification * 0.40 +
    text_consistency * 0.30 +
    checksum_validation * 0.30
)
```

## 7. Performance Optimization

### 7.1 Model Optimization
- Convert models to ONNX format
- Use TensorRT (NVIDIA) or OpenVINO (Intel)
- Quantization (INT8) for faster inference

### 7.2 Caching Strategy
- Cache document type classification
- Cache OCR results (hash-based)
- Cache quality metrics

### 7.3 Parallel Processing
- Use multiprocessing for independent modules
- Celery for async task processing
- Batch processing for multiple documents

## 8. Configuration Examples

### 8.1 Quality Thresholds
```yaml
quality:
  dpi:
    min: 300
    target: 300
    max: 600
  blur:
    threshold: 100  # Laplacian variance
  brightness:
    min: 0.4
    max: 0.6
  contrast:
    min: 0.3
  skew:
    max_angle: 2  # degrees
```

### 8.2 Forensic Weights
```yaml
forensic:
  weights:
    exif: 0.15
    pattern: 0.20
    tampering: 0.30
    pdf: 0.15
    signature: 0.20
```

### 8.3 Document Templates
```yaml
documents:
  aadhaar:
    name: "Aadhaar Card"
    dimensions: [85.6, 53.98]  # mm
    aspect_ratio: 1.585
    required_fields:
      - name
      - dob
      - gender
      - aadhaar_number
      - address
      - photo
      - qr_code
    qr_format: xml
    colors:
      primary: [0, 51, 102]  # RGB
    field_patterns:
      name:
        regex: r"Name[:\s]+([A-Z\s]+)"
        validation: "alphabetic"
      aadhaar_number:
        regex: r"(\d{4}\s\d{4}\s\d{4})"
        validation: "checksum"
        length: 12
```

**Modular Template System**:
- Each document type has its own template
- Templates define structure, fields, validation rules
- Easy to add new document types via configuration

## 9. Testing Strategy

### 9.1 Unit Tests
- Individual metric calculations
- Module-specific tests
- Edge cases

### 9.2 Integration Tests
- End-to-end pipeline
- Document type variations
- Error handling

### 9.3 Validation Dataset
- Collect 100+ samples per document type (starting with Aadhaar)
- Include:
  - Original documents
  - Edited/tampered documents
  - Low quality documents
  - Various formats
- **Incremental Collection**: Start with minimum viable dataset, expand over time
- **Data Versioning**: Use DVC for dataset versioning
- **Continuous Improvement**: Add new samples to training set regularly

## 10. Deployment Considerations

### 10.1 Dependencies
- Tesseract OCR (system installation)
- Poppler (for PDF processing)
- System libraries (OpenCV dependencies)

### 10.2 Resource Requirements
- CPU: 4+ cores recommended
- RAM: 8GB+ (16GB for models)
- Storage: 10GB+ for models and cache
- Optional: GPU for faster inference

### 10.3 Docker Deployment
- Create Dockerfile with all dependencies
- Multi-stage build for optimization
- Volume mounts for models and data
- Separate Dockerfiles for Dev/Staging/Prod environments

### 10.4 MLOps Infrastructure
- **MLflow**: Model versioning and registry
- **DVC**: Dataset versioning
- **CI/CD**: Automated training and deployment
- **Monitoring**: Prometheus + Grafana
- **Environments**: Dev, Staging, Production separation

### 10.5 Training Infrastructure
- **Training Pipeline**: Automated model training
- **Data Collection**: Continuous data collection from production
- **Annotation Tools**: Built-in annotation interface
- **Model Registry**: Centralized model storage and versioning
- **A/B Testing**: Support for testing new models
