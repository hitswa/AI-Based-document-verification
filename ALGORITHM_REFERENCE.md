# Algorithm Quick Reference Guide

This document provides quick reference for implementing the various algorithms used in the document verification system.

## Image Quality Metrics

### 1. Blur Detection
```python
import cv2
import numpy as np

def detect_blur(image, threshold=100):
    """Detect blur using Laplacian variance"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    is_blurred = laplacian_var < threshold
    return is_blurred, laplacian_var
```

### 2. Brightness Analysis
```python
def calculate_brightness(image):
    """Calculate normalized brightness (0-1)"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    brightness = np.mean(gray) / 255.0
    return brightness
```

### 3. Contrast Analysis
```python
def calculate_contrast(image):
    """Calculate RMS contrast"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mean = np.mean(gray)
    contrast = np.sqrt(np.mean((gray - mean) ** 2)) / 255.0
    return contrast
```

### 4. Skew Detection
```python
def detect_skew(image):
    """Detect document skew angle"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLines(edges, 1, np.pi/180, 200)
    
    if lines is not None:
        angles = []
        for rho, theta in lines[:5]:
            angle = (theta * 180 / np.pi) - 90
            angles.append(angle)
        skew_angle = np.median(angles)
    else:
        skew_angle = 0
    
    return skew_angle
```

### 5. DPI Detection
```python
from PIL import Image

def get_dpi(image_path):
    """Extract DPI from image metadata"""
    img = Image.open(image_path)
    dpi = img.info.get('dpi', (72, 72))  # Default if not found
    return dpi[0]  # Return horizontal DPI
```

## Forensic Detection Methods

### 1. Error Level Analysis (ELA)
```python
import cv2
import numpy as np
from PIL import Image
import io

def error_level_analysis(image):
    """Detect tampering using Error Level Analysis"""
    # Save at quality 95
    buffer = io.BytesIO()
    image_pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    image_pil.save(buffer, format='JPEG', quality=95)
    buffer.seek(0)
    
    # Reload
    recompressed = Image.open(buffer)
    recompressed = np.array(recompressed)
    
    # Calculate difference
    original = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    ela = np.abs(original.astype(np.float32) - recompressed.astype(np.float32))
    ela = (ela / ela.max() * 255).astype(np.uint8)
    
    return ela
```

### 2. EXIF Analysis
```python
from PIL import Image
from PIL.ExifTags import TAGS
import exifread

def analyze_exif(image_path):
    """Analyze EXIF metadata for editing signs"""
    anomalies = []
    
    # Method 1: Using PIL
    img = Image.open(image_path)
    exifdata = img.getexif()
    
    if exifdata:
        for tag_id, value in exifdata.items():
            tag = TAGS.get(tag_id, tag_id)
            if tag == 'Software':
                if any(editor in str(value).lower() for editor in ['photoshop', 'gimp', 'paint']):
                    anomalies.append(f"Editing software detected: {value}")
    
    # Method 2: Using exifread
    with open(image_path, 'rb') as f:
        tags = exifread.process_file(f)
        if 'EXIF Software' in tags:
            software = str(tags['EXIF Software'])
            if any(editor in software.lower() for editor in ['photoshop', 'gimp']):
                anomalies.append(f"EXIF Software: {software}")
    
    return anomalies
```

### 3. PDF Layer Analysis
```python
import fitz  # PyMuPDF

def analyze_pdf_layers(pdf_path):
    """Analyze PDF layers for tampering"""
    doc = fitz.open(pdf_path)
    analysis = {
        'page_count': len(doc),
        'layers': [],
        'anomalies': []
    }
    
    for page_num in range(len(doc)):
        page = doc[page_num]
        
        # Get text blocks
        text_blocks = page.get_text("dict")
        
        # Get images
        image_list = page.get_images()
        
        # Check for overlapping text (potential overwriting)
        text_objects = []
        for block in text_blocks.get("blocks", []):
            if "lines" in block:
                for line in block["lines"]:
                    for span in line.get("spans", []):
                        text_objects.append({
                            'text': span.get('text', ''),
                            'bbox': span.get('bbox', [])
                        })
        
        # Detect overlaps
        for i, obj1 in enumerate(text_objects):
            for obj2 in text_objects[i+1:]:
                if bboxes_overlap(obj1['bbox'], obj2['bbox']):
                    analysis['anomalies'].append(
                        f"Overlapping text detected on page {page_num+1}"
                    )
    
    return analysis

def bboxes_overlap(bbox1, bbox2):
    """Check if two bounding boxes overlap"""
    x1_min, y1_min, x1_max, y1_max = bbox1
    x2_min, y2_min, x2_max, y2_max = bbox2
    return not (x1_max < x2_min or x2_max < x1_min or 
                y1_max < y2_min or y2_max < y1_min)
```

### 4. QR Code Detection & Verification
```python
import cv2
from pyzbar import pyzbar
import qrcode

def detect_qr_codes(image):
    """Detect and decode QR codes"""
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Detect QR codes
    qr_codes = pyzbar.decode(gray)
    
    results = []
    for qr in qr_codes:
        data = qr.data.decode('utf-8')
        rect = qr.rect
        results.append({
            'data': data,
            'position': (rect.left, rect.top, rect.width, rect.height),
            'quality': qr.quality
        })
    
    return results

def verify_qr_position(qr_result, expected_position, tolerance=10):
    """Verify QR code is in expected position"""
    x, y, w, h = qr_result['position']
    exp_x, exp_y, exp_w, exp_h = expected_position
    
    return (abs(x - exp_x) < tolerance and 
            abs(y - exp_y) < tolerance and
            abs(w - exp_w) < tolerance and
            abs(h - exp_h) < tolerance)
```

### 5. Micro Pattern Analysis (FFT)
```python
import numpy as np
from scipy import fft

def analyze_micro_patterns(image):
    """Analyze frequency domain for patterns"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Apply FFT
    f_transform = fft.fft2(gray)
    f_shift = np.fft.fftshift(f_transform)
    magnitude_spectrum = np.abs(f_shift)
    
    # Analyze patterns
    # Printer halftone patterns show as periodic peaks
    # Scan lines show as horizontal frequency components
    
    # Detect halftone patterns (printer dots)
    # Look for periodic patterns in frequency domain
    halftone_detected = detect_halftone_pattern(magnitude_spectrum)
    
    # Detect scan lines
    scan_lines_detected = detect_scan_lines(magnitude_spectrum)
    
    return {
        'halftone_detected': halftone_detected,
        'scan_lines_detected': scan_lines_detected,
        'magnitude_spectrum': magnitude_spectrum
    }

def detect_halftone_pattern(spectrum):
    """Detect halftone printing patterns"""
    # Halftone patterns create periodic peaks
    # Implementation: Look for regular peaks in frequency domain
    # This is a simplified version
    threshold = np.percentile(spectrum, 95)
    peaks = np.where(spectrum > threshold)
    # Analyze peak distribution for periodicity
    return len(peaks[0]) > 100  # Threshold-based detection
```

### 6. Cut-Paste Detection (Lighting Analysis)
```python
import cv2

def detect_lighting_inconsistency(image):
    """Detect lighting inconsistencies (cut-paste indicator)"""
    # Convert to LAB color space
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel = lab[:, :, 0]  # Lightness channel
    
    # Calculate local brightness variations
    kernel = np.ones((50, 50), np.float32) / 2500
    local_mean = cv2.filter2D(l_channel.astype(np.float32), -1, kernel)
    
    # Calculate standard deviation of local means
    std_dev = np.std(local_mean)
    
    # High variation indicates lighting inconsistency
    threshold = 15  # Adjust based on testing
    is_inconsistent = std_dev > threshold
    
    return {
        'is_inconsistent': is_inconsistent,
        'variation_score': std_dev,
        'local_brightness_map': local_mean
    }
```

### 7. Screenshot Detection
```python
def detect_screenshot(image_path):
    """Detect if image is a screenshot"""
    indicators = []
    
    # Check 1: Color space
    img = Image.open(image_path)
    if img.mode == 'RGB':
        # Screenshots are typically RGB
        # But this alone is not conclusive
        pass
    
    # Check 2: UI elements (requires object detection)
    # Use YOLO or similar to detect UI elements
    
    # Check 3: Compression artifacts
    # Screenshots have specific compression patterns
    
    # Check 4: Resolution
    # Screenshots often have standard screen resolutions
    width, height = img.size
    common_resolutions = [
        (1920, 1080), (1366, 768), (1440, 900),
        (1280, 720), (2560, 1440)
    ]
    if (width, height) in common_resolutions:
        indicators.append("Common screen resolution detected")
    
    return {
        'is_screenshot': len(indicators) > 0,
        'indicators': indicators
    }
```

### 8. Digital Signature Verification
```python
from PyPDF2 import PdfReader
import cryptography

def verify_pdf_signature(pdf_path):
    """Verify digital signature in PDF"""
    reader = PdfReader(pdf_path)
    
    results = {
        'signed': False,
        'valid': False,
        'signatures': []
    }
    
    if reader.is_encrypted:
        # Handle encrypted PDFs
        pass
    
    # Check for signatures
    if '/AcroForm' in reader.trailer['/Root']:
        # PDF has form fields (may include signature fields)
        pass
    
    # Extract signature information
    # This requires detailed PDF structure analysis
    # PyPDF2 has limited signature support
    
    # For full signature verification, consider:
    # - pdf-lib or similar
    # - Direct PDF structure parsing
    # - Certificate validation
    
    return results
```

## Text Extraction

### OCR with Tesseract
```python
import pytesseract
from PIL import Image

def extract_text(image, lang='eng+hin'):
    """Extract text using Tesseract OCR"""
    # Preprocess image for better OCR
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Apply thresholding
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # OCR
    text = pytesseract.image_to_string(thresh, lang=lang)
    data = pytesseract.image_to_data(thresh, lang=lang, output_type=pytesseract.Output.DICT)
    
    return {
        'text': text,
        'confidence': calculate_confidence(data),
        'words': extract_words_with_confidence(data)
    }

def calculate_confidence(data):
    """Calculate average confidence from OCR data"""
    confidences = [int(conf) for conf in data['conf'] if int(conf) > 0]
    return np.mean(confidences) if confidences else 0
```

### Structured Field Extraction
```python
import re

def extract_aadhaar_fields(text):
    """Extract structured fields from Aadhaar document"""
    fields = {}
    
    # Name pattern
    name_match = re.search(r'Name[:\s]+([A-Z\s]+)', text, re.IGNORECASE)
    if name_match:
        fields['name'] = name_match.group(1).strip()
    
    # DOB pattern
    dob_match = re.search(r'DOB[:\s]+(\d{2}/\d{2}/\d{4})', text)
    if dob_match:
        fields['dob'] = dob_match.group(1)
    
    # Aadhaar number pattern
    aadhaar_match = re.search(r'(\d{4}\s\d{4}\s\d{4})', text)
    if aadhaar_match:
        fields['aadhaar_number'] = aadhaar_match.group(1)
    
    return fields
```

## Scoring Functions

### Quality Score Calculation
```python
def calculate_quality_score(metrics, weights):
    """Calculate quality score from metrics"""
    scores = {
        'dpi': min(100, (metrics['dpi'] / 300) * 100) if metrics['dpi'] > 0 else 0,
        'blur': 100 if metrics['blur'] > 100 else (metrics['blur'] / 100) * 100,
        'brightness': calculate_brightness_score(metrics['brightness']),
        'contrast': min(100, (metrics['contrast'] / 0.5) * 100),
        'skew': max(0, 100 - abs(metrics['skew']) * 10),
        'noise': max(0, 100 - metrics['noise'] * 10)
    }
    
    weighted_score = sum(
        scores[key] * weights.get(key, 0) 
        for key in scores
    )
    
    return weighted_score, scores

def calculate_brightness_score(brightness):
    """Score brightness (optimal: 0.4-0.6)"""
    if 0.4 <= brightness <= 0.6:
        return 100
    elif brightness < 0.4:
        return (brightness / 0.4) * 100
    else:
        return ((1 - brightness) / 0.4) * 100
```

## Utility Functions

### Image Preprocessing
```python
def preprocess_image(image, target_dpi=300):
    """Preprocess image for analysis"""
    # Resize if needed
    current_dpi = get_dpi_from_image(image)
    if current_dpi != target_dpi:
        scale = target_dpi / current_dpi
        new_width = int(image.shape[1] * scale)
        new_height = int(image.shape[0] * scale)
        image = cv2.resize(image, (new_width, new_height), 
                          interpolation=cv2.INTER_CUBIC)
    
    # Correct skew
    skew_angle = detect_skew(image)
    if abs(skew_angle) > 0.5:
        image = correct_skew(image, skew_angle)
    
    # Enhance contrast
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    image = cv2.merge([l, a, b])
    image = cv2.cvtColor(image, cv2.COLOR_LAB2BGR)
    
    return image

def correct_skew(image, angle):
    """Correct image skew"""
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, M, (w, h), 
                             flags=cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_REPLICATE)
    return rotated
```

## Notes

- All algorithms should be tested with real document samples
- Thresholds may need adjustment based on your dataset
- Some methods (like signature verification) may require additional libraries
- Performance can be optimized using GPU acceleration where applicable
- Consider caching results for repeated operations
