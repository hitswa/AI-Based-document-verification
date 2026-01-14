"""
Document Classifier
Main document type classification module using handler-based approach
"""

import numpy as np
from typing import Dict, List, Any, Optional
import logging

from .base_classifier import BaseClassifier
from .documents import AadhaarHandler
from .documents.base_document import BaseDocumentHandler
from .models import MlflowImageClassifier, MlflowClassifierConfig

logger = logging.getLogger(__name__)


class DocumentClassifier(BaseClassifier):
    """
    Document classifier that uses document handlers for identification
    
    This classifier uses the identify() method of each document handler
    to determine the document type.
    """
    
    def __init__(self, config_path: str = "config/document_templates.yaml"):
        """
        Initialize document classifier
        
        Args:
            config_path: Path to document templates configuration
        """
        self.config_path = config_path
        self.handlers: Dict[str, BaseDocumentHandler] = {}
        self._initialize_handlers()

        # Optional MLflow model-backed classifier (for trained multi-class)
        self._mlflow_classifier: Optional[MlflowImageClassifier] = None
    
    def _initialize_handlers(self):
        """Initialize all available document handlers"""
        # Register Aadhaar handler
        try:
            self.handlers['aadhaar'] = AadhaarHandler(self.config_path)
            logger.info("Registered Aadhaar handler")
        except Exception as e:
            logger.warning(f"Failed to register Aadhaar handler: {e}")
        
        # Add more handlers here as they are implemented
        # self.handlers['pan'] = PANHandler(self.config_path)
        # self.handlers['voter_id'] = VoterIDHandler(self.config_path)
        # etc.
    
    def enable_mlflow_classifier(
        self,
        *,
        tracking_uri: str,
        model_name: str = "DocumentClassifier",
        stage: str = "Production",
        image_size: int = 384,
        device: Optional[str] = None,
    ) -> None:
        """
        Enable MLflow registry-backed classification. If model load fails,
        classification automatically falls back to handler-based.
        """
        cfg = MlflowClassifierConfig(
            tracking_uri=tracking_uri,
            model_name=model_name,
            stage=stage,
            image_size=image_size,
            device=device,
        )
        clf = MlflowImageClassifier(cfg)
        # best effort load
        clf.load()
        self._mlflow_classifier = clf

    def classify(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Classify document type by trying all handlers
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            Dictionary with classification results
        """
        # 0) Prefer MLflow-trained model when enabled and available
        if self._mlflow_classifier is not None:
            pred = self._mlflow_classifier.predict(image)
            if pred and not pred.get("error"):
                # If MLflow is confident enough, return it; else fall back.
                if float(pred.get("confidence", 0.0)) >= 0.60:
                    return pred

        if not self.handlers:
            return {
                'document_type': 'unknown',
                'confidence': 0.0,
                'method': 'handler_based',
                'error': 'No document handlers available'
            }
        
        results = []
        
        # Try each handler
        for doc_type, handler in self.handlers.items():
            try:
                identification = handler.identify(image)
                
                if identification.get('is_match', False):
                    results.append({
                        'document_type': doc_type,
                        'confidence': identification.get('confidence', 0.0),
                        'features': identification.get('features', {}),
                        'handler': handler
                    })
            except Exception as e:
                logger.warning(f"Error identifying with {doc_type} handler: {e}")
                continue
        
        # If no matches found
        if not results:
            return {
                'document_type': 'unknown',
                'confidence': 0.0,
                'method': 'handler_based',
                'details': {
                    'tried_handlers': list(self.handlers.keys()),
                    'no_matches': True
                }
            }
        
        # Sort by confidence (highest first)
        results.sort(key=lambda x: x['confidence'], reverse=True)
        
        # Get best match
        best_match = results[0]
        
        # Check if confidence is high enough
        min_confidence = 0.6
        if best_match['confidence'] < min_confidence:
            return {
                'document_type': 'unknown',
                'confidence': best_match['confidence'],
                'method': 'handler_based',
                'details': {
                    'best_candidate': best_match['document_type'],
                    'confidence_below_threshold': True,
                    'threshold': min_confidence,
                    'all_results': results
                }
            }
        
        return {
            'document_type': best_match['document_type'],
            'confidence': best_match['confidence'],
            'method': 'handler_based',
            'details': {
                'features': best_match['features'],
                'all_results': results,
                'handler_class': best_match['handler'].__class__.__name__
            }
        }
    
    def classify_with_handler(
        self, 
        image: np.ndarray, 
        document_type: str
    ) -> Dict[str, Any]:
        """
        Classify using a specific handler
        
        Args:
            image: Input image
            document_type: Document type to use
            
        Returns:
            Classification result
        """
        if document_type not in self.handlers:
            return {
                'document_type': document_type,
                'confidence': 0.0,
                'error': f'Handler not found for {document_type}'
            }
        
        handler = self.handlers[document_type]
        identification = handler.identify(image)
        
        return {
            'document_type': document_type,
            'confidence': identification.get('confidence', 0.0),
            'is_match': identification.get('is_match', False),
            'features': identification.get('features', {})
        }
    
    def get_handler(self, document_type: str) -> Optional[BaseDocumentHandler]:
        """
        Get handler for specific document type
        
        Args:
            document_type: Document type name
            
        Returns:
            Document handler instance, or None if not found
        """
        return self.handlers.get(document_type)
    
    def get_supported_types(self) -> List[str]:
        """
        Get list of supported document types
        
        Returns:
            List of document type names
        """
        return list(self.handlers.keys())
    
    def register_handler(
        self, 
        document_type: str, 
        handler: BaseDocumentHandler
    ):
        """
        Register a new document handler
        
        Args:
            document_type: Document type name
            handler: Document handler instance
        """
        self.handlers[document_type] = handler
        logger.info(f"Registered handler for {document_type}")
    
    def get_classification_summary(self) -> Dict[str, Any]:
        """
        Get summary of classification capabilities
        
        Returns:
            Dictionary with classification information
        """
        return {
            'supported_types': self.get_supported_types(),
            'handler_count': len(self.handlers),
            'handlers': {
                doc_type: handler.__class__.__name__
                for doc_type, handler in self.handlers.items()
            }
        }
