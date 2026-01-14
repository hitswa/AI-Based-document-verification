"""
Aadhaar Document Handler
Concrete implementation for Aadhaar card verification
"""

import cv2
import numpy as np
import re
from typing import Dict, List, Any, Optional
import logging

from .base_document import BaseDocumentHandler

logger = logging.getLogger(__name__)


class AadhaarHandler(BaseDocumentHandler):
    """Handler for Aadhaar card documents"""
    
    def __init__(self, config_path: str = "config/document_templates.yaml"):
        """
        Initialize Aadhaar handler
        
        Args:
            config_path: Path to document templates configuration
        """
        super().__init__(config_path)
        self.document_type = "aadhaar"
    
    def identify(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Identify if image is an Aadhaar card
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            Dictionary with identification results
        """
        features = {}
        confidence = 0.0
        
        # Check 1: Aspect ratio
        height, width = image.shape[:2]
        aspect_ratio = width / height if height > 0 else 0.0
        expected_ratio = self.template.get('aspect_ratio', 1.585)
        
        dim_validation = self.validate_dimensions(image, tolerance=0.05)
        if dim_validation['is_valid']:
            confidence += 0.3
            features['aspect_ratio_match'] = True
        else:
            features['aspect_ratio_match'] = False
            features['aspect_ratio_deviation'] = dim_validation['deviation']
        
        # Check 2: Color scheme (primary color presence)
        primary_color = self.template.get('colors', {}).get('primary', [0, 51, 102])
        color_match = self._check_color_presence(image, primary_color)
        if color_match:
            confidence += 0.2
            features['color_match'] = True
        else:
            features['color_match'] = False
        
        # Check 3: QR code presence (if QR extraction available)
        qr_detected = self._check_qr_presence(image)
        if qr_detected:
            confidence += 0.4
            features['qr_code_detected'] = True
        else:
            features['qr_code_detected'] = False
        
        # Check 4: Text patterns (Aadhaar number pattern)
        # This is a basic check - full text extraction will be done later
        text_check = self._check_aadhaar_text_patterns(image)
        if text_check:
            confidence += 0.1
            features['text_patterns_match'] = True
        else:
            features['text_patterns_match'] = False
        
        is_match = confidence >= 0.6  # Threshold for identification
        
        return {
            'is_match': is_match,
            'confidence': round(confidence, 2),
            'features': features,
            'document_type': self.document_type
        }
    
    def extract_fields(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Extract structured fields from Aadhaar card
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            Dictionary with extracted fields
        """
        fields = {}
        
        # Extract text (will use text extraction module when available)
        # For now, using basic OCR placeholder
        text = self._extract_text_basic(image)
        fields['raw_text'] = text
        
        # Extract fields using regex patterns
        field_patterns = self.get_field_patterns()
        
        for field_name, pattern_config in field_patterns.items():
            regex = pattern_config.get('regex', '')
            if regex:
                match = re.search(regex, text, re.IGNORECASE | re.MULTILINE)
                if match:
                    fields[field_name] = match.group(1).strip() if match.groups() else match.group(0).strip()
        
        # Extract photo region
        photo_region = self._extract_photo(image)
        if photo_region is not None:
            fields['photo'] = photo_region
        
        # Extract QR code
        qr_data = self._extract_qr_code(image)
        if qr_data:
            fields['qr_code'] = qr_data
            fields['qr_data'] = qr_data.get('data', '')
        
        # Extract address (multi-line, may need special handling)
        address = self._extract_address(text)
        if address:
            fields['address'] = address
        
        return fields
    
    def validate(self, extracted_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validate extracted Aadhaar data
        
        Args:
            extracted_data: Dictionary of extracted fields
            
        Returns:
            Validation result dictionary
        """
        errors = []
        warnings = []
        validated_fields = {}
        
        # Check required fields
        required_fields = self.get_required_fields()
        for field in required_fields:
            if field not in extracted_data:
                errors.append(f"Missing required field: {field}")
            else:
                validated_fields[field] = extracted_data[field]
        
        # Validate field formats
        for field_name, value in extracted_data.items():
            if field_name in ['photo', 'qr_code', 'raw_text']:
                # Skip non-text fields for format validation
                continue
            
            if isinstance(value, str):
                validation = self.validate_field_format(field_name, value)
                if not validation['is_valid']:
                    errors.extend(validation.get('errors', []))
        
        # Special validations for Aadhaar
        
        # Validate Aadhaar number format and checksum
        if 'aadhaar_number' in extracted_data:
            aadhaar_num = extracted_data['aadhaar_number']
            aadhaar_clean = re.sub(r'\s+', '', aadhaar_num)  # Remove spaces
            
            # Check length
            if len(aadhaar_clean) != 12:
                errors.append(f"Invalid Aadhaar number length: {len(aadhaar_clean)} (expected 12)")
            
            # Check if all digits
            if not aadhaar_clean.isdigit():
                errors.append("Aadhaar number must contain only digits")
            
            # Validate checksum (Verhoeff algorithm)
            if len(aadhaar_clean) == 12 and aadhaar_clean.isdigit():
                checksum_valid = self._validate_aadhaar_checksum(aadhaar_clean)
                if not checksum_valid:
                    warnings.append("Aadhaar number checksum validation failed")
        
        # Validate date format
        if 'dob' in extracted_data:
            dob = extracted_data['dob']
            if not re.match(r'\d{2}/\d{2}/\d{4}', dob):
                errors.append(f"Invalid date format for DOB: {dob} (expected DD/MM/YYYY)")
            else:
                # Validate date values
                day, month, year = map(int, dob.split('/'))
                if month < 1 or month > 12:
                    errors.append(f"Invalid month in DOB: {month}")
                if day < 1 or day > 31:
                    errors.append(f"Invalid day in DOB: {day}")
                if year < 1900 or year > 2100:
                    warnings.append(f"Unusual year in DOB: {year}")
        
        # Validate gender
        if 'gender' in extracted_data:
            gender = extracted_data['gender'].upper()
            valid_genders = ['MALE', 'FEMALE', 'M', 'F']
            if gender not in valid_genders:
                errors.append(f"Invalid gender value: {gender}")
        
        # Validate QR code data matches extracted fields
        if 'qr_code' in extracted_data and 'aadhaar_number' in extracted_data:
            qr_valid = self._validate_qr_consistency(
                extracted_data.get('qr_code', {}),
                extracted_data.get('aadhaar_number', '')
            )
            if not qr_valid:
                warnings.append("QR code data doesn't match extracted Aadhaar number")
        
        is_valid = len(errors) == 0
        
        return {
            'is_valid': is_valid,
            'errors': errors,
            'warnings': warnings,
            'validated_fields': validated_fields
        }
    
    # Helper methods
    
    def _check_color_presence(self, image: np.ndarray, color: List[int]) -> bool:
        """
        Check if primary color is present in image
        
        Args:
            image: Input image
            color: RGB color to check for
            
        Returns:
            True if color is found
        """
        # Convert BGR to RGB
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Define color tolerance
        tolerance = 30
        
        # Create mask for color range
        lower = np.array([max(0, c - tolerance) for c in color])
        upper = np.array([min(255, c + tolerance) for c in color])
        
        mask = cv2.inRange(rgb_image, lower, upper)
        
        # Check if significant portion of image has this color
        color_ratio = np.sum(mask > 0) / (image.shape[0] * image.shape[1])
        
        return color_ratio > 0.05  # At least 5% of image should have this color
    
    def _check_qr_presence(self, image: np.ndarray) -> bool:
        """
        Check if QR code is present in image
        
        Args:
            image: Input image
            
        Returns:
            True if QR code detected
        """
        try:
            # Try to detect QR code using OpenCV
            # QR code detector
            qr_detector = cv2.QRCodeDetector()
            
            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Detect QR code
            retval, decoded_info, points, straight_qrcode = qr_detector.detectAndDecodeMulti(gray)
            
            return retval and len(decoded_info) > 0
        except Exception as e:
            logger.debug(f"QR detection error: {e}")
            return False
    
    def _check_aadhaar_text_patterns(self, image: np.ndarray) -> bool:
        """
        Check for Aadhaar-specific text patterns
        
        Args:
            image: Input image
            
        Returns:
            True if patterns found
        """
        # This is a basic check - full text extraction will be done in extract_fields
        # For now, just check if we can find "Aadhaar" or "UIDAI" text
        try:
            text = self._extract_text_basic(image)
            keywords = ['aadhaar', 'uidai', 'government', 'india']
            text_lower = text.lower()
            return any(keyword in text_lower for keyword in keywords)
        except Exception:
            return False
    
    def _extract_text_basic(self, image: np.ndarray) -> str:
        """
        Basic text extraction (placeholder until text extraction module is ready)
        
        Args:
            image: Input image
            
        Returns:
            Extracted text
        """
        try:
            import pytesseract
            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Apply threshold
            _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            # OCR with English and Hindi
            text = pytesseract.image_to_string(thresh, lang='eng+hin')
            return text
        except Exception as e:
            logger.warning(f"Text extraction error: {e}")
            return ""
    
    def _extract_photo(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract photo region from Aadhaar card
        
        Args:
            image: Input image
            
        Returns:
            Photo region as numpy array, or None
        """
        try:
            # Get photo region from template
            regions = self.get_layout_regions()
            photo_region = next((r for r in regions if r['name'] == 'photo'), None)
            
            if photo_region:
                bbox = photo_region.get('bbox', [])
                if bbox:
                    return self.extract_region(image, bbox)
            
            return None
        except Exception as e:
            logger.warning(f"Photo extraction error: {e}")
            return None
    
    def _extract_qr_code(self, image: np.ndarray) -> Optional[Dict[str, Any]]:
        """
        Extract QR code data from Aadhaar card
        
        Args:
            image: Input image
            
        Returns:
            Dictionary with QR code data, or None
        """
        try:
            # Use OpenCV QR code detector
            qr_detector = cv2.QRCodeDetector()
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            retval, decoded_info, points, straight_qrcode = qr_detector.detectAndDecodeMulti(gray)
            
            if retval and decoded_info:
                # Get first QR code
                qr_data = decoded_info[0] if decoded_info else ""
                qr_points = points[0] if points is not None and len(points) > 0 else None
                
                return {
                    'data': qr_data,
                    'points': qr_points.tolist() if qr_points is not None else None,
                    'format': 'xml'  # Aadhaar QR codes are XML
                }
            
            return None
        except Exception as e:
            logger.warning(f"QR code extraction error: {e}")
            return None
    
    def _extract_address(self, text: str) -> Optional[str]:
        """
        Extract address from text (multi-line)
        
        Args:
            text: Full extracted text
            
        Returns:
            Address string, or None
        """
        # Look for address pattern
        address_patterns = [
            r'Address[:\s]+(.+?)(?=\n\s*(?:DOB|Gender|Aadhaar|$))',
            r'Address[:\s]+(.+)',
        ]
        
        for pattern in address_patterns:
            match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if match:
                address = match.group(1).strip()
                # Clean up address
                address = re.sub(r'\s+', ' ', address)
                return address
        
        return None
    
    def _validate_aadhaar_checksum(self, aadhaar_number: str) -> bool:
        """
        Validate Aadhaar number using Verhoeff algorithm
        
        Args:
            aadhaar_number: 12-digit Aadhaar number
            
        Returns:
            True if checksum is valid
        """
        if len(aadhaar_number) != 12 or not aadhaar_number.isdigit():
            return False
        
        # Verhoeff algorithm implementation
        # This is a simplified version - full implementation would use Verhoeff tables
        # For now, we'll do a basic validation
        
        # Aadhaar numbers use Verhoeff checksum
        # The last digit is the check digit
        digits = [int(d) for d in aadhaar_number]
        check_digit = digits[-1]
        data_digits = digits[:-1]
        
        # Basic validation: sum of digits should be reasonable
        # Full Verhoeff implementation would be more complex
        # For now, return True if format is correct
        # TODO: Implement full Verhoeff algorithm
        
        return True  # Placeholder - implement full Verhoeff later
    
    def _validate_qr_consistency(
        self, 
        qr_data: Dict[str, Any], 
        aadhaar_number: str
    ) -> bool:
        """
        Validate QR code data matches extracted Aadhaar number
        
        Args:
            qr_data: QR code data dictionary
            aadhaar_number: Extracted Aadhaar number
            
        Returns:
            True if consistent
        """
        if not qr_data or 'data' not in qr_data:
            return False
        
        qr_text = qr_data.get('data', '')
        
        # Aadhaar QR codes contain XML with the number
        # Check if Aadhaar number appears in QR data
        aadhaar_clean = re.sub(r'\s+', '', aadhaar_number)
        
        return aadhaar_clean in qr_text or aadhaar_number in qr_text
