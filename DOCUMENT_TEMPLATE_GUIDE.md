# Document Template Guide - Adding New Document Types

This guide explains how to add new document types to the system using the modular architecture. The system starts with Aadhaar support and can be extended to support additional document types.

## Overview

The document verification system uses a modular architecture where each document type has:
1. **Document Handler**: Python class implementing document-specific logic
2. **Document Template**: YAML configuration defining document structure
3. **Training Data**: Labeled samples for model training
4. **Trained Model**: Document-specific classification/extraction models

## Architecture

### Base Classes

All document handlers extend from base classes:

```python
# src/classification/documents/base_document.py
from abc import ABC, abstractmethod

class BaseDocumentHandler(ABC):
    """Base class for all document handlers"""
    
    @abstractmethod
    def identify(self, image):
        """Identify if image matches this document type"""
        pass
    
    @abstractmethod
    def extract_fields(self, image):
        """Extract structured fields from document"""
        pass
    
    @abstractmethod
    def validate(self, extracted_data):
        """Validate extracted data"""
        pass
    
    @abstractmethod
    def get_template(self):
        """Get document template configuration"""
        pass
    
    @abstractmethod
    def get_required_fields(self):
        """Get list of required fields"""
        pass
```

## Step-by-Step Guide

### Step 1: Create Document Template

Create a YAML configuration file defining the document structure:

```yaml
# config/document_templates.yaml
documents:
  aadhaar:
    name: "Aadhaar Card"
    dimensions:
      width_mm: 85.6
      height_mm: 53.98
    aspect_ratio: 1.585
    colors:
      primary: [0, 51, 102]  # RGB
      secondary: [255, 255, 255]
    layout:
      regions:
        - name: "header"
          bbox: [0, 0, 1.0, 0.15]  # Normalized coordinates
        - name: "photo"
          bbox: [0.05, 0.2, 0.3, 0.6]
        - name: "qr_code"
          bbox: [0.7, 0.7, 0.95, 0.95]
        - name: "text_area"
          bbox: [0.35, 0.2, 0.95, 0.7]
    required_fields:
      - name
      - dob
      - gender
      - aadhaar_number
      - address
      - photo
      - qr_code
    field_patterns:
      name:
        regex: r"Name[:\s]+([A-Z\s]+)"
        validation: "alphabetic"
      dob:
        regex: r"DOB[:\s]+(\d{2}/\d{2}/\d{4})"
        validation: "date"
      gender:
        regex: r"Gender[:\s]+(MALE|FEMALE|M|F)"
        validation: "enum"
        values: ["MALE", "FEMALE", "M", "F"]
      aadhaar_number:
        regex: r"(\d{4}\s\d{4}\s\d{4})"
        validation: "checksum"
        length: 12
      address:
        regex: r"Address[:\s]+(.+)"
        validation: "text"
    qr_code:
      format: "xml"
      position: "bottom_right"
      verify_with_fields: ["aadhaar_number", "name"]
    quality_requirements:
      min_dpi: 300
      max_blur: 100
      brightness_range: [0.4, 0.6]
```

### Step 2: Create Document Handler

Create a Python class implementing the document handler:

```python
# src/classification/documents/aadhaar.py
from typing import Dict, List, Optional
import cv2
import re
from .base_document import BaseDocumentHandler
from src.extraction.text_extractor import TextExtractor
from src.extraction.qr_extractor import QRExtractor

class AadhaarHandler(BaseDocumentHandler):
    """Handler for Aadhaar documents"""
    
    def __init__(self, config_path: str = "config/document_templates.yaml"):
        self.config = self._load_config(config_path)
        self.template = self.config['documents']['aadhaar']
        self.text_extractor = TextExtractor()
        self.qr_extractor = QRExtractor()
    
    def identify(self, image) -> Dict:
        """Identify if image is an Aadhaar card"""
        # Check dimensions
        height, width = image.shape[:2]
        aspect_ratio = width / height
        
        # Check aspect ratio (tolerance: ±0.05)
        expected_ratio = self.template['aspect_ratio']
        if abs(aspect_ratio - expected_ratio) > 0.05:
            return {'is_match': False, 'confidence': 0.0}
        
        # Check colors (primary color should be present)
        primary_color = self.template['colors']['primary']
        color_match = self._check_color_presence(image, primary_color)
        
        # Check layout (QR code should be present)
        qr_codes = self.qr_extractor.detect(image)
        qr_present = len(qr_codes) > 0
        
        confidence = 0.0
        if color_match:
            confidence += 0.3
        if qr_present:
            confidence += 0.4
        if abs(aspect_ratio - expected_ratio) < 0.05:
            confidence += 0.3
        
        return {
            'is_match': confidence > 0.6,
            'confidence': confidence
        }
    
    def extract_fields(self, image) -> Dict:
        """Extract structured fields from Aadhaar card"""
        # Extract text
        text = self.text_extractor.extract(image)
        
        # Extract fields using regex patterns
        fields = {}
        for field_name, pattern_config in self.template['field_patterns'].items():
            regex = pattern_config['regex']
            match = re.search(regex, text, re.IGNORECASE)
            if match:
                fields[field_name] = match.group(1).strip()
        
        # Extract photo
        photo_region = self.template['layout']['regions'][1]  # Photo region
        photo = self._extract_region(image, photo_region['bbox'])
        fields['photo'] = photo
        
        # Extract QR code
        qr_codes = self.qr_extractor.detect(image)
        if qr_codes:
            fields['qr_code'] = qr_codes[0]['data']
        
        return fields
    
    def validate(self, extracted_data: Dict) -> Dict:
        """Validate extracted data"""
        errors = []
        warnings = []
        
        # Check required fields
        required_fields = self.template['required_fields']
        for field in required_fields:
            if field not in extracted_data:
                errors.append(f"Missing required field: {field}")
        
        # Validate field formats
        for field_name, value in extracted_data.items():
            if field_name in self.template['field_patterns']:
                pattern_config = self.template['field_patterns'][field_name]
                validation_type = pattern_config.get('validation')
                
                if validation_type == 'date':
                    if not self._validate_date(value):
                        errors.append(f"Invalid date format: {field_name}")
                elif validation_type == 'checksum':
                    if not self._validate_checksum(value, field_name):
                        warnings.append(f"Checksum validation failed: {field_name}")
        
        # Validate QR code
        if 'qr_code' in extracted_data and 'aadhaar_number' in extracted_data:
            qr_valid = self._validate_qr_code(
                extracted_data['qr_code'],
                extracted_data['aadhaar_number']
            )
            if not qr_valid:
                warnings.append("QR code data doesn't match extracted fields")
        
        return {
            'is_valid': len(errors) == 0,
            'errors': errors,
            'warnings': warnings
        }
    
    def get_template(self) -> Dict:
        """Get document template configuration"""
        return self.template
    
    def get_required_fields(self) -> List[str]:
        """Get list of required fields"""
        return self.template['required_fields']
    
    # Helper methods
    def _check_color_presence(self, image, color: List[int]) -> bool:
        """Check if primary color is present in image"""
        # Implementation: Check color histogram
        return True  # Simplified
    
    def _extract_region(self, image, bbox: List[float]):
        """Extract region from image using normalized bbox"""
        height, width = image.shape[:2]
        x1 = int(bbox[0] * width)
        y1 = int(bbox[1] * height)
        x2 = int(bbox[2] * width)
        y2 = int(bbox[3] * height)
        return image[y1:y2, x1:x2]
    
    def _validate_date(self, date_str: str) -> bool:
        """Validate date format"""
        # Implementation: Check DD/MM/YYYY format
        return bool(re.match(r'\d{2}/\d{2}/\d{4}', date_str))
    
    def _validate_checksum(self, value: str, field_name: str) -> bool:
        """Validate checksum for Aadhaar number"""
        # Implementation: Verhoeff algorithm for Aadhaar
        if field_name == 'aadhaar_number':
            # Remove spaces
            number = value.replace(' ', '')
            if len(number) != 12:
                return False
            # Implement Verhoeff checksum
            return True
        return True
    
    def _validate_qr_code(self, qr_data: str, aadhaar_number: str) -> bool:
        """Validate QR code contains correct Aadhaar number"""
        # Parse XML from QR code
        # Check if Aadhaar number matches
        return True  # Simplified
```

### Step 3: Register Document Handler

Register the new handler in the classification module:

```python
# src/classification/documents/__init__.py
from .aadhaar import AadhaarHandler

DOCUMENT_HANDLERS = {
    'aadhaar': AadhaarHandler,
    # Add more handlers here
}

def get_handler(document_type: str):
    """Get document handler for given type"""
    if document_type not in DOCUMENT_HANDLERS:
        raise ValueError(f"Unknown document type: {document_type}")
    return DOCUMENT_HANDLERS[document_type]()
```

### Step 4: Prepare Training Data

1. **Collect Samples**:
   ```bash
   # Create directory structure
   mkdir -p data/training/aadhaar/images
   mkdir -p data/training/aadhaar/annotations
   ```

2. **Annotate Documents**:
   ```bash
   # Use annotation tool
   python scripts/annotate.py --document-type aadhaar --input data/raw/aadhaar/
   ```

3. **Create Dataset**:
   ```python
   # scripts/data_prep.py
   from src.training.data_preparation.dataset_builder import DatasetBuilder
   
   builder = DatasetBuilder(document_type='aadhaar')
   dataset = builder.build(
       images_dir='data/training/aadhaar/images',
       annotations_dir='data/training/aadhaar/annotations'
   )
   dataset.save('data/training/aadhaar/dataset.json')
   ```

### Step 5: Train Model

Train document-specific models:

```bash
# Train classification model
python scripts/train.py \
    --document-type aadhaar \
    --model-type layoutlm \
    --data-path data/training/aadhaar/ \
    --output-dir models/document_classifier/aadhaar/
```

### Step 6: Test and Validate

```bash
# Run tests
pytest tests/unit/test_aadhaar_handler.py

# Validate on test set
python scripts/evaluate.py \
    --document-type aadhaar \
    --model-path models/document_classifier/aadhaar/ \
    --test-data data/test/aadhaar/
```

## Example: Adding PAN Card

### 1. Template Configuration

```yaml
# Add to config/document_templates.yaml
documents:
  pan:
    name: "PAN Card"
    dimensions:
      width_mm: 85.6
      height_mm: 53.98
    aspect_ratio: 1.585
    colors:
      primary: [0, 0, 139]  # Dark blue
    required_fields:
      - name
      - father_name
      - dob
      - pan_number
      - photo
      - signature
    field_patterns:
      pan_number:
        regex: r"([A-Z]{5}\d{4}[A-Z]{1})"
        validation: "format"
        format: "ABCDE1234F"
```

### 2. Create Handler

```python
# src/classification/documents/pan.py
from .base_document import BaseDocumentHandler

class PANHandler(BaseDocumentHandler):
    """Handler for PAN cards"""
    # Similar structure to AadhaarHandler
    # Implement PAN-specific logic
```

### 3. Register

```python
# src/classification/documents/__init__.py
from .pan import PANHandler

DOCUMENT_HANDLERS = {
    'aadhaar': AadhaarHandler,
    'pan': PANHandler,  # Add PAN handler
}
```

## Best Practices

1. **Start Simple**: Begin with basic field extraction, add complexity later
2. **Reuse Components**: Use existing text extraction, QR extraction modules
3. **Test Thoroughly**: Create comprehensive test cases
4. **Document**: Document any document-specific quirks or requirements
5. **Version Control**: Version templates and handlers with Git
6. **Incremental Training**: Start with small dataset, add more data over time

## Testing New Document Type

```python
# tests/unit/test_new_document.py
import pytest
from src.classification.documents import get_handler

def test_document_identification():
    handler = get_handler('new_document_type')
    # Load test image
    image = cv2.imread('tests/data/new_document_type/sample.jpg')
    
    result = handler.identify(image)
    assert result['is_match'] == True
    assert result['confidence'] > 0.7

def test_field_extraction():
    handler = get_handler('new_document_type')
    image = cv2.imread('tests/data/new_document_type/sample.jpg')
    
    fields = handler.extract_fields(image)
    required_fields = handler.get_required_fields()
    
    for field in required_fields:
        assert field in fields

def test_validation():
    handler = get_handler('new_document_type')
    extracted_data = {
        'name': 'John Doe',
        # ... other fields
    }
    
    validation = handler.validate(extracted_data)
    assert validation['is_valid'] == True
    assert len(validation['errors']) == 0
```

## Checklist for New Document Type

- [ ] Create document template in `config/document_templates.yaml`
- [ ] Create document handler class
- [ ] Register handler in `__init__.py`
- [ ] Collect training samples (minimum 50-100)
- [ ] Annotate training data
- [ ] Train classification model
- [ ] Train field extraction model (if needed)
- [ ] Write unit tests
- [ ] Write integration tests
- [ ] Validate on test dataset
- [ ] Document document-specific features
- [ ] Update README with new document type

## Summary

The modular architecture allows easy addition of new document types:
1. Define template (YAML)
2. Implement handler (Python)
3. Register handler
4. Train models
5. Test and deploy

This approach ensures consistency while allowing document-specific customization.
