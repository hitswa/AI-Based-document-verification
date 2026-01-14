"""
Image Handler Module
Handles image preprocessing, normalization, and format conversion
"""

import cv2
import numpy as np
from PIL import Image
from typing import Optional, Tuple, Union
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class ImageHandler:
    """Handles image preprocessing and normalization"""
    
    def __init__(self, target_dpi: int = 300):
        """
        Initialize image handler
        
        Args:
            target_dpi: Target DPI for image processing (default: 300)
        """
        self.target_dpi = target_dpi
    
    def load_image(
        self, 
        image_path: Union[str, Path]
    ) -> np.ndarray:
        """
        Load image from file path
        
        Args:
            image_path: Path to image file
            
        Returns:
            NumPy array (BGR format for OpenCV)
        """
        try:
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f"Could not load image from {image_path}")
            logger.debug(f"Loaded image: {image.shape}")
            return image
        except Exception as e:
            logger.error(f"Error loading image: {e}")
            raise
    
    def pil_to_cv2(self, pil_image: Image.Image) -> np.ndarray:
        """
        Convert PIL Image to OpenCV format (BGR)
        
        Args:
            pil_image: PIL Image object
            
        Returns:
            NumPy array in BGR format
        """
        # Convert PIL to RGB numpy array
        rgb_array = np.array(pil_image.convert('RGB'))
        # Convert RGB to BGR for OpenCV
        bgr_array = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
        return bgr_array
    
    def cv2_to_pil(self, cv2_image: np.ndarray) -> Image.Image:
        """
        Convert OpenCV image (BGR) to PIL Image (RGB)
        
        Args:
            cv2_image: NumPy array in BGR format
            
        Returns:
            PIL Image object
        """
        # Convert BGR to RGB
        rgb_image = cv2.cvtColor(cv2_image, cv2.COLOR_BGR2RGB)
        # Convert to PIL Image
        pil_image = Image.fromarray(rgb_image)
        return pil_image
    
    def get_dpi(self, image_path: Union[str, Path]) -> Tuple[int, int]:
        """
        Extract DPI from image metadata
        
        Args:
            image_path: Path to image file
            
        Returns:
            Tuple of (x_dpi, y_dpi)
        """
        try:
            with Image.open(image_path) as img:
                dpi = img.info.get('dpi', (72, 72))
                return tuple(dpi) if isinstance(dpi, tuple) else (dpi, dpi)
        except Exception as e:
            logger.warning(f"Could not extract DPI from {image_path}: {e}")
            return (72, 72)  # Default DPI
    
    def normalize_dpi(
        self, 
        image: np.ndarray, 
        current_dpi: Optional[int] = None,
        target_dpi: Optional[int] = None
    ) -> np.ndarray:
        """
        Normalize image to target DPI by resampling
        
        Args:
            image: Input image as NumPy array
            current_dpi: Current DPI (if known)
            target_dpi: Target DPI (uses instance default if None)
            
        Returns:
            Resampled image
        """
        target = target_dpi or self.target_dpi
        
        if current_dpi is None or current_dpi == target:
            return image
        
        # Calculate scale factor
        scale = target / current_dpi
        
        # Get new dimensions
        height, width = image.shape[:2]
        new_width = int(width * scale)
        new_height = int(height * scale)
        
        # Resize image
        resized = cv2.resize(
            image, 
            (new_width, new_height), 
            interpolation=cv2.INTER_CUBIC
        )
        
        logger.debug(f"Resized image from {current_dpi} DPI to {target} DPI")
        return resized
    
    def correct_skew(
        self, 
        image: np.ndarray, 
        max_angle: float = 5.0
    ) -> Tuple[np.ndarray, float]:
        """
        Detect and correct image skew
        
        Args:
            image: Input image
            max_angle: Maximum angle to correct (degrees)
            
        Returns:
            Tuple of (corrected_image, detected_angle)
        """
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply threshold
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Detect lines using Hough Transform
        lines = cv2.HoughLines(binary, 1, np.pi / 180, 200)
        
        if lines is None or len(lines) == 0:
            return image, 0.0
        
        # Calculate angles
        # OpenCV returns shape (N, 1, 2). Normalize to iterable of (rho, theta).
        angles = []
        for line in lines[:5]:
            rho, theta = line[0]
            angle = (theta * 180 / np.pi) - 90
            angles.append(angle)
        
        # Get median angle
        median_angle = np.median(angles)
        
        # Limit angle correction
        if abs(median_angle) > max_angle:
            median_angle = max_angle if median_angle > 0 else -max_angle
        
        # Rotate image if angle is significant
        if abs(median_angle) > 0.5:
            (h, w) = image.shape[:2]
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, median_angle, 1.0)
            corrected = cv2.warpAffine(
                image, 
                M, 
                (w, h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE
            )
            logger.debug(f"Corrected skew: {median_angle:.2f} degrees")
            return corrected, median_angle
        
        return image, 0.0
    
    def enhance_contrast(
        self, 
        image: np.ndarray,
        clip_limit: float = 2.0,
        tile_grid_size: Tuple[int, int] = (8, 8)
    ) -> np.ndarray:
        """
        Enhance image contrast using CLAHE (Contrast Limited Adaptive Histogram Equalization)
        
        Args:
            image: Input image
            clip_limit: CLAHE clip limit
            tile_grid_size: Grid size for CLAHE
            
        Returns:
            Enhanced image
        """
        # Convert to LAB color space
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        l = clahe.apply(l)
        
        # Merge channels and convert back
        enhanced = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        
        return enhanced
    
    def normalize_image(
        self, 
        image: np.ndarray,
        correct_skew: bool = True,
        enhance_contrast: bool = True
    ) -> np.ndarray:
        """
        Normalize image: correct skew, enhance contrast, etc.
        
        Args:
            image: Input image
            correct_skew: Whether to correct skew
            enhance_contrast: Whether to enhance contrast
            
        Returns:
            Normalized image
        """
        result = image.copy()
        
        if correct_skew:
            result, angle = self.correct_skew(result)
        
        if enhance_contrast:
            result = self.enhance_contrast(result)
        
        return result
    
    def convert_format(
        self, 
        image: np.ndarray,
        target_format: str = 'RGB'
    ) -> np.ndarray:
        """
        Convert image color format
        
        Args:
            image: Input image
            target_format: Target format ('RGB', 'GRAY', 'BGR')
            
        Returns:
            Converted image
        """
        if target_format == 'GRAY':
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif target_format == 'RGB':
            return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif target_format == 'BGR':
            return image
        else:
            raise ValueError(f"Unsupported format: {target_format}")
    
    def save_image(
        self, 
        image: np.ndarray, 
        output_path: Union[str, Path],
        dpi: Optional[int] = None
    ) -> None:
        """
        Save image to file with specified DPI
        
        Args:
            image: Image to save
            output_path: Output file path
            dpi: DPI for saved image
        """
        target_dpi = dpi or self.target_dpi
        
        # Convert to PIL for saving with DPI
        pil_image = self.cv2_to_pil(image)
        pil_image.save(str(output_path), dpi=(target_dpi, target_dpi))
