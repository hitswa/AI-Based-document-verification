"""
Base Classifier
Base class for document classification
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional
import numpy as np
import logging

logger = logging.getLogger(__name__)


class BaseClassifier(ABC):
    """Abstract base class for document classifiers"""
    
    @abstractmethod
    def classify(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Classify document type
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            Dictionary with:
                - document_type: str - Identified document type
                - confidence: float - Confidence score (0-1)
                - method: str - Classification method used
                - details: dict - Additional classification details
        """
        pass
    
    @abstractmethod
    def get_supported_types(self) -> List[str]:
        """
        Get list of supported document types
        
        Returns:
            List of document type names
        """
        pass
