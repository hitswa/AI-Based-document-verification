"""
Base Document Handler
Abstract base class for all document-specific handlers
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any
import numpy as np
import logging
from pathlib import Path
import yaml

logger = logging.getLogger(__name__)


class BaseDocumentHandler(ABC):
    """
    Abstract base class for document-specific handlers.
    
    All document handlers (Aadhaar, PAN, etc.) must inherit from this class
    and implement all abstract methods.
    """
    
    def __init__(self, config_path: str = "config/document_templates.yaml"):
        """
        Initialize base document handler
        
        Args:
            config_path: Path to document templates configuration file
        """
        self.config_path = config_path
        self.config = self._load_config()
        self.document_type = self._get_document_type()
        self.template = self._get_template()
    
    def _load_config(self) -> Dict:
        """Load configuration from YAML file"""
        try:
            config_file = Path(self.config_path)
            if not config_file.exists():
                logger.warning(f"Config file not found: {self.config_path}, using empty config")
                return {}
            
            with open(config_file, 'r') as f:
                config = yaml.safe_load(f)
            return config or {}
        except Exception as e:
            logger.error(f"Error loading config from {config_path}: {e}")
            return {}
    
    def _get_document_type(self) -> str:
        """Get document type name from class name"""
        # Convert class name like "AadhaarHandler" to "aadhaar"
        class_name = self.__class__.__name__
        if class_name.endswith("Handler"):
            return class_name[:-7].lower()
        return class_name.lower()
    
    def _get_template(self) -> Dict:
        """Get document template from configuration"""
        if not self.config:
            return {}
        
        documents = self.config.get('documents', {})
        return documents.get(self.document_type, {})
    
    @abstractmethod
    def identify(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Identify if the image matches this document type
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            Dictionary with:
                - is_match: bool - Whether image matches this document type
                - confidence: float - Confidence score (0-1)
                - features: dict - Detected features that led to identification
        """
        pass
    
    @abstractmethod
    def extract_fields(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Extract structured fields from document image
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            Dictionary with extracted fields:
                {
                    'name': '...',
                    'dob': '...',
                    ...
                }
        """
        pass
    
    @abstractmethod
    def validate(self, extracted_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validate extracted data against document requirements
        
        Args:
            extracted_data: Dictionary of extracted fields
            
        Returns:
            Dictionary with:
                - is_valid: bool - Whether data is valid
                - errors: list - List of error messages
                - warnings: list - List of warning messages
                - validated_fields: dict - Validated and cleaned fields
        """
        pass
    
    def get_template(self) -> Dict:
        """
        Get document template configuration
        
        Returns:
            Document template dictionary
        """
        return self.template
    
    def get_required_fields(self) -> List[str]:
        """
        Get list of required fields for this document type
        
        Returns:
            List of required field names
        """
        return self.template.get('required_fields', [])
    
    def get_field_patterns(self) -> Dict[str, Dict]:
        """
        Get regex patterns for field extraction
        
        Returns:
            Dictionary mapping field names to pattern configurations
        """
        return self.template.get('field_patterns', {})
    
    def get_dimensions(self) -> Optional[Dict[str, float]]:
        """
        Get expected document dimensions
        
        Returns:
            Dictionary with width_mm, height_mm, aspect_ratio
        """
        dimensions = self.template.get('dimensions', {})
        if not dimensions:
            return None
        
        width = dimensions.get('width_mm', 0)
        height = dimensions.get('height_mm', 0)
        aspect_ratio = width / height if height > 0 else None
        
        return {
            'width_mm': width,
            'height_mm': height,
            'aspect_ratio': aspect_ratio
        }
    
    def get_colors(self) -> Dict[str, List[int]]:
        """
        Get expected document colors
        
        Returns:
            Dictionary with primary, secondary colors (RGB)
        """
        return self.template.get('colors', {})
    
    def get_layout_regions(self) -> List[Dict]:
        """
        Get expected layout regions
        
        Returns:
            List of region definitions with name and bbox
        """
        layout = self.template.get('layout', {})
        return layout.get('regions', [])
    
    def validate_dimensions(
        self, 
        image: np.ndarray, 
        tolerance: float = 0.05
    ) -> Dict[str, Any]:
        """
        Validate image dimensions against expected document dimensions
        
        Args:
            image: Input image
            tolerance: Allowed deviation from expected aspect ratio
            
        Returns:
            Validation result dictionary
        """
        height, width = image.shape[:2]
        actual_ratio = width / height if height > 0 else 0.0
        
        expected_dims = self.get_dimensions()
        if not expected_dims:
            return {
                'is_valid': True,
                'actual_ratio': actual_ratio,
                'expected_ratio': None,
                'deviation': 0.0
            }
        
        expected_ratio = expected_dims.get('aspect_ratio')
        if expected_ratio is None:
            return {
                'is_valid': True,
                'actual_ratio': actual_ratio,
                'expected_ratio': None,
                'deviation': 0.0
            }
        
        deviation = abs(actual_ratio - expected_ratio)
        is_valid = deviation <= tolerance
        
        return {
            'is_valid': is_valid,
            'actual_ratio': actual_ratio,
            'expected_ratio': expected_ratio,
            'deviation': deviation,
            'tolerance': tolerance
        }
    
    def extract_region(
        self, 
        image: np.ndarray, 
        bbox: List[float]
    ) -> np.ndarray:
        """
        Extract region from image using normalized bounding box
        
        Args:
            image: Input image
            bbox: Normalized bounding box [x1, y1, x2, y2] (0-1 range)
            
        Returns:
            Extracted region as numpy array
        """
        height, width = image.shape[:2]
        
        x1 = int(bbox[0] * width)
        y1 = int(bbox[1] * height)
        x2 = int(bbox[2] * width)
        y2 = int(bbox[3] * height)
        
        # Ensure coordinates are within image bounds
        x1 = max(0, min(x1, width))
        y1 = max(0, min(y1, height))
        x2 = max(0, min(x2, width))
        y2 = max(0, min(y2, height))
        
        return image[y1:y2, x1:x2]
    
    def validate_field_format(
        self, 
        field_name: str, 
        value: str
    ) -> Dict[str, Any]:
        """
        Validate field value against pattern
        
        Args:
            field_name: Name of the field
            value: Field value to validate
            
        Returns:
            Validation result
        """
        patterns = self.get_field_patterns()
        if field_name not in patterns:
            return {
                'is_valid': True,
                'error': None
            }
        
        pattern_config = patterns[field_name]
        validation_type = pattern_config.get('validation', 'text')
        
        errors = []
        
        if validation_type == 'date':
            # Validate date format (DD/MM/YYYY)
            import re
            if not re.match(r'\d{2}/\d{2}/\d{4}', value):
                errors.append(f"Invalid date format for {field_name}")
        
        elif validation_type == 'checksum':
            # Validate checksum (document-specific)
            # This should be overridden by specific handlers
            pass
        
        elif validation_type == 'format':
            # Validate against specific format
            expected_format = pattern_config.get('format', '')
            if expected_format and len(value) != len(expected_format):
                errors.append(f"Format mismatch for {field_name}")
        
        elif validation_type == 'enum':
            # Validate against enum values
            allowed_values = pattern_config.get('values', [])
            if allowed_values and value not in allowed_values:
                errors.append(f"Invalid value for {field_name}. Allowed: {allowed_values}")
        
        return {
            'is_valid': len(errors) == 0,
            'errors': errors
        }
    
    def get_document_info(self) -> Dict[str, Any]:
        """
        Get document type information
        
        Returns:
            Dictionary with document information
        """
        return {
            'document_type': self.document_type,
            'name': self.template.get('name', self.document_type),
            'required_fields': self.get_required_fields(),
            'dimensions': self.get_dimensions(),
            'colors': self.get_colors()
        }
