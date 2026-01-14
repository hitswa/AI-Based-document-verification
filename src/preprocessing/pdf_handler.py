"""
PDF Handler Module
Handles PDF to image conversion and PDF-specific operations
"""

import fitz  # PyMuPDF
from pdf2image import convert_from_path
from PIL import Image
from typing import List, Optional, Tuple
import io
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class PDFHandler:
    """Handles PDF document processing and conversion to images"""
    
    def __init__(self, dpi: int = 300):
        """
        Initialize PDF handler
        
        Args:
            dpi: Target DPI for PDF to image conversion (default: 300)
        """
        self.dpi = dpi
    
    def pdf_to_images(
        self, 
        pdf_path: str, 
        dpi: Optional[int] = None
    ) -> List[Image.Image]:
        """
        Convert PDF to list of PIL Images
        
        Args:
            pdf_path: Path to PDF file
            dpi: DPI for conversion (uses instance default if None)
            
        Returns:
            List of PIL Image objects, one per page
        """
        target_dpi = dpi or self.dpi
        
        try:
            # Use pdf2image for conversion
            images = convert_from_path(
                pdf_path,
                dpi=target_dpi,
                fmt='RGB'
            )
            logger.info(f"Converted PDF {pdf_path} to {len(images)} images at {target_dpi} DPI")
            return images
        except Exception as e:
            logger.error(f"Error converting PDF to images: {e}")
            raise
    
    def get_pdf_info(self, pdf_path: str) -> dict:
        """
        Extract metadata and information from PDF
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            Dictionary with PDF information
        """
        try:
            doc = fitz.open(pdf_path)
            info = {
                'page_count': len(doc),
                'metadata': doc.metadata,
                'is_encrypted': doc.is_encrypted,
                'is_pdf': doc.is_pdf,
            }
            
            # Check for digital signatures
            info['has_signatures'] = self._check_signatures(doc)
            
            doc.close()
            return info
        except Exception as e:
            logger.error(f"Error reading PDF info: {e}")
            raise
    
    def extract_page_as_image(
        self, 
        pdf_path: str, 
        page_num: int = 0,
        dpi: Optional[int] = None
    ) -> Image.Image:
        """
        Extract a specific page from PDF as image
        
        Args:
            pdf_path: Path to PDF file
            page_num: Page number (0-indexed)
            dpi: DPI for conversion
            
        Returns:
            PIL Image of the page
        """
        target_dpi = dpi or self.dpi
        
        try:
            doc = fitz.open(pdf_path)
            if page_num >= len(doc):
                raise ValueError(f"Page {page_num} not found. PDF has {len(doc)} pages")
            
            page = doc[page_num]
            
            # Convert page to image
            mat = fitz.Matrix(target_dpi / 72, target_dpi / 72)  # 72 is default DPI
            pix = page.get_pixmap(matrix=mat)
            
            # Convert to PIL Image
            img_data = pix.tobytes("png")
            image = Image.open(io.BytesIO(img_data))
            
            doc.close()
            return image
        except Exception as e:
            logger.error(f"Error extracting page {page_num} from PDF: {e}")
            raise
    
    def _check_signatures(self, doc: fitz.Document) -> bool:
        """
        Check if PDF has digital signatures
        
        Args:
            doc: PyMuPDF document object
            
        Returns:
            True if signatures found, False otherwise
        """
        try:
            # Check for signature fields
            for page_num in range(len(doc)):
                page = doc[page_num]
                if page.get_sigfield_count() > 0:
                    return True
            return False
        except Exception:
            return False
    
    def get_pdf_text(self, pdf_path: str, page_num: Optional[int] = None) -> str:
        """
        Extract text from PDF
        
        Args:
            pdf_path: Path to PDF file
            page_num: Specific page number (None for all pages)
            
        Returns:
            Extracted text
        """
        try:
            doc = fitz.open(pdf_path)
            
            if page_num is not None:
                text = doc[page_num].get_text()
            else:
                text = "\n".join([page.get_text() for page in doc])
            
            doc.close()
            return text
        except Exception as e:
            logger.error(f"Error extracting text from PDF: {e}")
            raise
    
    def is_valid_pdf(self, pdf_path: str) -> bool:
        """
        Check if file is a valid PDF
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            True if valid PDF, False otherwise
        """
        try:
            doc = fitz.open(pdf_path)
            is_valid = doc.is_pdf
            doc.close()
            return is_valid
        except Exception:
            return False
