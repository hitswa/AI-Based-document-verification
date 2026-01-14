"""
Quality Metrics Module
Individual metric calculations for document quality assessment
"""

import cv2
import numpy as np
from typing import Dict, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class QualityMetrics:
    """Calculate individual quality metrics for document images"""
    
    @staticmethod
    def calculate_blur(image: np.ndarray) -> Dict[str, float]:
        """
        Calculate blur metric using Laplacian variance
        
        Args:
            image: Input image (BGR or grayscale)
            
        Returns:
            Dictionary with blur score and variance
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Calculate Laplacian variance
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        # Alternative: Gradient magnitude
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(sobelx**2 + sobely**2)
        avg_gradient = np.mean(gradient_magnitude)
        
        return {
            'laplacian_variance': float(laplacian_var),
            'gradient_magnitude': float(avg_gradient),
            'is_blurred': laplacian_var < 100  # Threshold
        }
    
    @staticmethod
    def calculate_brightness(image: np.ndarray) -> Dict[str, float]:
        """
        Calculate brightness metric
        
        Args:
            image: Input image
            
        Returns:
            Dictionary with brightness metrics
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Calculate normalized brightness (0-1)
        brightness = np.mean(gray) / 255.0
        
        # Calculate histogram
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        
        # Find peak brightness
        peak_brightness = np.argmax(hist) / 255.0
        
        # Optimal range for OCR: 0.4 - 0.6
        is_optimal = 0.4 <= brightness <= 0.6
        
        return {
            'brightness': float(brightness),
            'peak_brightness': float(peak_brightness),
            'is_optimal': bool(is_optimal),
            'normalized': float(brightness)
        }
    
    @staticmethod
    def calculate_contrast(image: np.ndarray) -> Dict[str, float]:
        """
        Calculate contrast metrics
        
        Args:
            image: Input image
            
        Returns:
            Dictionary with contrast metrics
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # RMS Contrast
        mean = np.mean(gray)
        rms_contrast = np.sqrt(np.mean((gray - mean) ** 2)) / 255.0
        
        # Standard deviation (also indicates contrast)
        std_dev = np.std(gray) / 255.0
        
        # Michelson contrast (for periodic patterns)
        min_val = int(np.min(gray))
        max_val = int(np.max(gray))
        denom = float(max_val + min_val)
        if denom > 0:
            michelson_contrast = float(max_val - min_val) / denom
        else:
            michelson_contrast = 0.0
        
        return {
            'rms_contrast': float(rms_contrast),
            'std_dev': float(std_dev),
            'michelson_contrast': float(michelson_contrast),
            'min': int(min_val),
            'max': int(max_val)
        }
    
    @staticmethod
    def detect_compression_artifacts(image: np.ndarray) -> Dict[str, any]:
        """
        Detect JPEG compression artifacts
        
        Args:
            image: Input image
            
        Returns:
            Dictionary with compression analysis
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Divide into 8x8 blocks (JPEG block size)
        h, w = gray.shape
        block_size = 8
        
        # Calculate DCT for each block
        artifacts_detected = 0
        total_blocks = 0
        
        for y in range(0, h - block_size, block_size):
            for x in range(0, w - block_size, block_size):
                block = gray[y:y+block_size, x:x+block_size].astype(np.float32)
                
                # Apply DCT
                dct_block = cv2.dct(block)
                
                # Check for high-frequency artifacts (block boundaries)
                # High values in high-frequency components indicate compression
                high_freq_energy = np.sum(np.abs(dct_block[4:, 4:]))
                
                if high_freq_energy > 100:  # Threshold
                    artifacts_detected += 1
                total_blocks += 1
        
        artifact_ratio = artifacts_detected / total_blocks if total_blocks > 0 else 0.0
        
        # Detect block boundaries (horizontal and vertical lines)
        # Apply edge detection
        edges = cv2.Canny(gray, 50, 150)
        
        # Check for regular patterns (block boundaries)
        # This is a simplified check
        has_block_boundaries = artifact_ratio > 0.1
        
        return {
            'artifact_ratio': float(artifact_ratio),
            'artifacts_detected': artifacts_detected,
            'total_blocks': total_blocks,
            'has_compression_artifacts': bool(has_block_boundaries),
            'estimated_quality': 'low' if artifact_ratio > 0.2 else 'medium' if artifact_ratio > 0.1 else 'high'
        }
    
    @staticmethod
    def calculate_skew_angle(image: np.ndarray) -> Dict[str, float]:
        """
        Calculate document skew angle
        
        Args:
            image: Input image
            
        Returns:
            Dictionary with skew angle
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Apply threshold
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Detect lines using Hough Transform
        lines = cv2.HoughLines(binary, 1, np.pi / 180, 200)
        
        if lines is None or len(lines) == 0:
            return {
                'angle': 0.0,
                'is_skewed': False,
                'confidence': 0.0
            }
        
        # Calculate angles
        angles = []
        # OpenCV returns shape (N, 1, 2). Normalize to iterable of (rho, theta).
        for line in lines[:10]:
            rho, theta = line[0]
            angle = (theta * 180 / np.pi) - 90
            angles.append(angle)
        
        # Get median angle
        median_angle = float(np.median(angles))
        
        # Check if significantly skewed (> 0.5 degrees)
        is_skewed = abs(median_angle) > 0.5
        
        # Confidence based on number of lines detected
        confidence = min(len(lines) / 10.0, 1.0)
        
        return {
            'angle': median_angle,
            'is_skewed': bool(is_skewed),
            'confidence': float(confidence),
            'lines_detected': len(lines)
        }
    
    @staticmethod
    def calculate_noise(image: np.ndarray) -> Dict[str, float]:
        """
        Calculate noise level using Signal-to-Noise Ratio (SNR)
        
        Args:
            image: Input image
            
        Returns:
            Dictionary with noise metrics
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Apply Gaussian blur (low-pass filter) to estimate signal
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Noise is the difference between original and blurred
        noise = gray.astype(np.float32) - blurred.astype(np.float32)
        
        # Calculate signal and noise power
        signal_power = np.var(blurred.astype(np.float32))
        noise_power = np.var(noise)
        
        # SNR in dB
        if noise_power > 0:
            snr_db = 10 * np.log10(signal_power / noise_power)
        else:
            snr_db = float('inf')
        
        # Noise level (0-1, higher = more noise)
        noise_level = min(noise_power / 100.0, 1.0) if signal_power > 0 else 0.0
        
        return {
            'snr_db': float(snr_db) if snr_db != float('inf') else 100.0,
            'noise_level': float(noise_level),
            'signal_power': float(signal_power),
            'noise_power': float(noise_power),
            'is_noisy': noise_level > 0.1  # Threshold
        }
    
    @staticmethod
    def calculate_size_metrics(image: np.ndarray, dpi: Optional[int] = None) -> Dict[str, any]:
        """
        Calculate size and dimension metrics
        
        Args:
            image: Input image
            dpi: DPI of the image (if known)
            
        Returns:
            Dictionary with size metrics
        """
        height, width = image.shape[:2]
        
        # Pixel dimensions
        pixel_area = height * width
        pixel_count = pixel_area
        
        # Physical dimensions (if DPI known)
        physical_metrics = {}
        if dpi:
            width_inches = width / dpi
            height_inches = height / dpi
            width_mm = width_inches * 25.4
            height_mm = height_inches * 25.4
            area_mm2 = width_mm * height_mm
            
            physical_metrics = {
                'width_mm': float(width_mm),
                'height_mm': float(height_mm),
                'area_mm2': float(area_mm2),
                'width_inches': float(width_inches),
                'height_inches': float(height_inches)
            }
        
        # Aspect ratio
        aspect_ratio = width / height if height > 0 else 0.0
        
        return {
            'width_pixels': int(width),
            'height_pixels': int(height),
            'pixel_area': int(pixel_area),
            'aspect_ratio': float(aspect_ratio),
            'dpi': dpi,
            **physical_metrics
        }
    
    @staticmethod
    def calculate_color_depth(image: np.ndarray) -> Dict[str, any]:
        """
        Calculate color depth and color space metrics
        
        Args:
            image: Input image
            
        Returns:
            Dictionary with color metrics
        """
        # Check if grayscale or color
        is_grayscale = len(image.shape) == 2
        
        if is_grayscale:
            # Grayscale image
            unique_values = len(np.unique(image))
            bit_depth = int(np.ceil(np.log2(unique_values))) if unique_values > 1 else 8
            
            return {
                'is_grayscale': True,
                'channels': 1,
                'bit_depth': bit_depth,
                'unique_colors': int(unique_values),
                'color_space': 'GRAY'
            }
        else:
            # Color image
            channels = image.shape[2]
            
            # Estimate bit depth (usually 8-bit per channel)
            bit_depth = 8  # Assuming 8-bit per channel
            
            # Count unique colors (sample-based for performance)
            # Sample every 10th pixel
            sampled = image[::10, ::10].reshape(-1, channels)
            unique_colors = len(np.unique(sampled.view(np.dtype((np.void, sampled.dtype.itemsize * channels)))))
            
            return {
                'is_grayscale': False,
                'channels': int(channels),
                'bit_depth': bit_depth,
                'unique_colors': int(unique_colors),
                'color_space': 'BGR' if channels == 3 else 'BGRA' if channels == 4 else 'UNKNOWN'
            }
    
    @staticmethod
    def validate_aspect_ratio(
        image: np.ndarray, 
        expected_ratio: Optional[float] = None,
        tolerance: float = 0.05
    ) -> Dict[str, any]:
        """
        Validate aspect ratio against expected value
        
        Args:
            image: Input image
            expected_ratio: Expected aspect ratio (width/height)
            tolerance: Allowed deviation from expected ratio
            
        Returns:
            Dictionary with validation results
        """
        height, width = image.shape[:2]
        actual_ratio = width / height if height > 0 else 0.0
        
        if expected_ratio is None:
            return {
                'actual_ratio': float(actual_ratio),
                'expected_ratio': None,
                'is_valid': True,
                'deviation': 0.0
            }
        
        deviation = abs(actual_ratio - expected_ratio)
        is_valid = deviation <= tolerance
        
        return {
            'actual_ratio': float(actual_ratio),
            'expected_ratio': float(expected_ratio),
            'is_valid': bool(is_valid),
            'deviation': float(deviation),
            'tolerance': float(tolerance)
        }
