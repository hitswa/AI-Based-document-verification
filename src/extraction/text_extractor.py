"""
Text Extraction Module
OCR and text extraction from document images
"""

import cv2
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import logging
import re

logger = logging.getLogger(__name__)


class TextExtractor:
    """Text extraction using OCR engines"""
    
    def __init__(
        self,
        primary_engine: str = 'tesseract',
        languages: List[str] = ['eng', 'hin'],
        use_easyocr: bool = False
    ):
        """
        Initialize text extractor
        
        Args:
            primary_engine: Primary OCR engine ('tesseract' or 'easyocr')
            languages: List of language codes (e.g., ['eng', 'hin'])
            use_easyocr: Whether to use EasyOCR as fallback
        """
        self.primary_engine = primary_engine
        self.languages = languages
        self.use_easyocr = use_easyocr
        self._initialize_engines()
    
    def _initialize_engines(self):
        """Initialize OCR engines"""
        self.tesseract_available = False
        self.easyocr_available = False
        
        # Check Tesseract
        try:
            import pytesseract
            pytesseract.get_tesseract_version()
            self.tesseract_available = True
            logger.info("Tesseract OCR available")
        except Exception as e:
            logger.warning(f"Tesseract OCR not available: {e}")
        
        # Check EasyOCR
        if self.use_easyocr:
            try:
                import easyocr
                # Initialize reader (will download models on first use)
                # We'll lazy-load this to avoid slow startup
                self.easyocr_available = True
                self._easyocr_reader = None
                logger.info("EasyOCR available (lazy loading)")
            except Exception as e:
                logger.warning(f"EasyOCR not available: {e}")
                self.easyocr_available = False
    
    def extract(
        self, 
        image: np.ndarray,
        engine: Optional[str] = None,
        preprocess: bool = True
    ) -> Dict[str, Any]:
        """
        Extract text from image
        
        Args:
            image: Input image (BGR format)
            engine: OCR engine to use (None for primary engine)
            preprocess: Whether to preprocess image before OCR
            
        Returns:
            Dictionary with extracted text and metadata
        """
        engine = engine or self.primary_engine
        
        # Preprocess image if requested
        if preprocess:
            processed_image = self._preprocess_image(image)
        else:
            processed_image = image
        
        result = {
            'text': '',
            'confidence': 0.0,
            'engine': engine,
            'words': [],
            'raw_data': {}
        }
        
        # Try primary engine
        if engine == 'tesseract' and self.tesseract_available:
            result = self._extract_tesseract(processed_image)
        elif engine == 'easyocr' and self.easyocr_available:
            result = self._extract_easyocr(processed_image)
        else:
            # Fallback to available engine
            if self.tesseract_available:
                result = self._extract_tesseract(processed_image)
                result['engine'] = 'tesseract'
            elif self.easyocr_available:
                result = self._extract_easyocr(processed_image)
                result['engine'] = 'easyocr'
            else:
                logger.error("No OCR engines available")
                result['error'] = "No OCR engines available"
                return result
        
        # If confidence is low and EasyOCR is available, try as fallback
        if result['confidence'] < 0.5 and self.use_easyocr and self.easyocr_available:
            if engine != 'easyocr':
                logger.info("Low confidence, trying EasyOCR as fallback")
                easyocr_result = self._extract_easyocr(processed_image)
                if easyocr_result['confidence'] > result['confidence']:
                    result = easyocr_result
                    result['engine'] = 'easyocr_fallback'
        
        return result
    
    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for better OCR results
        
        Args:
            image: Input image
            
        Returns:
            Preprocessed image
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Apply denoising
        denoised = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
        
        # Apply adaptive thresholding
        binary = cv2.adaptiveThreshold(
            denoised, 
            255, 
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 
            11, 
            2
        )
        
        # Alternative: Otsu's thresholding
        # _, binary = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        return binary
    
    def _extract_tesseract(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Extract text using Tesseract OCR
        
        Args:
            image: Preprocessed image
            
        Returns:
            Extraction result dictionary
        """
        try:
            import pytesseract
            
            # Prepare language string
            lang_string = '+'.join(self.languages)
            
            # Extract text
            text = pytesseract.image_to_string(image, lang=lang_string)
            
            # Get detailed data with confidence
            data = pytesseract.image_to_data(
                image, 
                lang=lang_string, 
                output_type=pytesseract.Output.DICT
            )
            
            # Extract words with confidence
            words = []
            confidences = []
            
            n_boxes = len(data['text'])
            for i in range(n_boxes):
                word_text = data['text'][i].strip()
                conf = int(data['conf'][i])
                
                if word_text and conf > 0:
                    words.append({
                        'text': word_text,
                        'confidence': conf / 100.0,  # Normalize to 0-1
                        'bbox': (
                            data['left'][i],
                            data['top'][i],
                            data['left'][i] + data['width'][i],
                            data['top'][i] + data['height'][i]
                        )
                    })
                    confidences.append(conf)
            
            # Calculate average confidence
            avg_confidence = np.mean(confidences) / 100.0 if confidences else 0.0
            
            return {
                'text': text.strip(),
                'confidence': float(avg_confidence),
                'engine': 'tesseract',
                'words': words,
                'raw_data': data,
                'word_count': len(words)
            }
        except Exception as e:
            logger.error(f"Tesseract extraction error: {e}")
            return {
                'text': '',
                'confidence': 0.0,
                'engine': 'tesseract',
                'error': str(e)
            }
    
    def _extract_easyocr(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Extract text using EasyOCR
        
        Args:
            image: Preprocessed image
            
        Returns:
            Extraction result dictionary
        """
        try:
            import easyocr
            
            # Lazy load EasyOCR reader
            if self._easyocr_reader is None:
                lang_codes = []
                if 'eng' in self.languages:
                    lang_codes.append('en')
                if 'hin' in self.languages:
                    lang_codes.append('hi')
                if not lang_codes:
                    lang_codes = ['en']  # Default to English
                
                self._easyocr_reader = easyocr.Reader(lang_codes, gpu=False)
                logger.info(f"Initialized EasyOCR with languages: {lang_codes}")
            
            # Convert BGR to RGB for EasyOCR
            if len(image.shape) == 2:
                rgb_image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            else:
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Extract text
            results = self._easyocr_reader.readtext(rgb_image)
            
            # Process results
            words = []
            confidences = []
            text_parts = []
            
            for (bbox, text, confidence) in results:
                words.append({
                    'text': text,
                    'confidence': float(confidence),
                    'bbox': bbox
                })
                confidences.append(confidence)
                text_parts.append(text)
            
            # Combine text
            full_text = ' '.join(text_parts)
            
            # Calculate average confidence
            avg_confidence = np.mean(confidences) if confidences else 0.0
            
            return {
                'text': full_text,
                'confidence': float(avg_confidence),
                'engine': 'easyocr',
                'words': words,
                'word_count': len(words)
            }
        except Exception as e:
            logger.error(f"EasyOCR extraction error: {e}")
            return {
                'text': '',
                'confidence': 0.0,
                'engine': 'easyocr',
                'error': str(e)
            }
    
    def extract_fields(
        self, 
        image: np.ndarray,
        field_patterns: Dict[str, Dict],
        engine: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Extract structured fields using regex patterns
        
        Args:
            image: Input image
            field_patterns: Dictionary mapping field names to pattern configs
            engine: OCR engine to use
            
        Returns:
            Dictionary with extracted fields
        """
        # Extract text first
        extraction_result = self.extract(image, engine=engine)
        text = extraction_result.get('text', '')
        
        if not text:
            return {
                'fields': {},
                'extraction_result': extraction_result,
                'errors': ['No text extracted']
            }
        
        # Extract fields using patterns
        fields = {}
        errors = []
        
        for field_name, pattern_config in field_patterns.items():
            regex = pattern_config.get('regex', '')
            if not regex:
                continue
            
            try:
                match = re.search(regex, text, re.IGNORECASE | re.MULTILINE)
                if match:
                    # Get captured group or full match
                    if match.groups():
                        fields[field_name] = match.group(1).strip()
                    else:
                        fields[field_name] = match.group(0).strip()
                else:
                    errors.append(f"Pattern not found for field: {field_name}")
            except Exception as e:
                errors.append(f"Error extracting field {field_name}: {e}")
        
        return {
            'fields': fields,
            'extraction_result': extraction_result,
            'errors': errors,
            'raw_text': text
        }
    
    def extract_with_confidence(
        self,
        image: np.ndarray,
        min_confidence: float = 0.5
    ) -> Dict[str, Any]:
        """
        Extract text with confidence filtering
        
        Args:
            image: Input image
            min_confidence: Minimum confidence threshold
            
        Returns:
            Extraction result with filtered words
        """
        result = self.extract(image)
        
        # Filter words by confidence
        if 'words' in result:
            filtered_words = [
                w for w in result['words']
                if w.get('confidence', 0.0) >= min_confidence
            ]
            
            # Reconstruct text from filtered words
            filtered_text = ' '.join([w['text'] for w in filtered_words])
            
            result['filtered_text'] = filtered_text
            result['filtered_words'] = filtered_words
            result['filtered_word_count'] = len(filtered_words)
        
        return result
    
    def get_text_regions(
        self,
        image: np.ndarray
    ) -> List[Dict[str, Any]]:
        """
        Detect text regions in image
        
        Args:
            image: Input image
            
        Returns:
            List of text regions with bounding boxes
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Use Tesseract to get word boxes
        try:
            import pytesseract
            
            lang_string = '+'.join(self.languages)
            data = pytesseract.image_to_data(
                gray,
                lang=lang_string,
                output_type=pytesseract.Output.DICT
            )
            
            regions = []
            n_boxes = len(data['text'])
            
            for i in range(n_boxes):
                text = data['text'][i].strip()
                if text:
                    regions.append({
                        'text': text,
                        'bbox': (
                            data['left'][i],
                            data['top'][i],
                            data['left'][i] + data['width'][i],
                            data['top'][i] + data['height'][i]
                        ),
                        'confidence': int(data['conf'][i]) / 100.0
                    })
            
            return regions
        except Exception as e:
            logger.error(f"Error detecting text regions: {e}")
            return []
