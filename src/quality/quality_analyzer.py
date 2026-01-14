"""
Quality Analyzer Module
Main quality assessment orchestrator
"""

import cv2
import numpy as np
from typing import Dict, Optional
import logging

from .metrics import QualityMetrics

logger = logging.getLogger(__name__)


class QualityAnalyzer:
    """Main quality analyzer that orchestrates all quality metrics"""
    
    def __init__(
        self,
        min_dpi: int = 300,
        max_blur_threshold: float = 100.0,
        brightness_range: tuple = (0.4, 0.6),
        min_contrast: float = 0.3,
        max_skew_angle: float = 2.0,
        expected_aspect_ratio: Optional[float] = None
    ):
        """
        Initialize quality analyzer with thresholds
        
        Args:
            min_dpi: Minimum acceptable DPI
            max_blur_threshold: Maximum blur threshold (Laplacian variance)
            brightness_range: Optimal brightness range (min, max)
            min_contrast: Minimum acceptable contrast
            max_skew_angle: Maximum acceptable skew angle (degrees)
            expected_aspect_ratio: Expected document aspect ratio
        """
        self.min_dpi = min_dpi
        self.max_blur_threshold = max_blur_threshold
        self.brightness_range = brightness_range
        self.min_contrast = min_contrast
        self.max_skew_angle = max_skew_angle
        self.expected_aspect_ratio = expected_aspect_ratio
        
        self.metrics = QualityMetrics()
    
    def analyze(self, image: np.ndarray, dpi: Optional[int] = None) -> Dict:
        """
        Perform comprehensive quality analysis
        
        Args:
            image: Input image (BGR format)
            dpi: DPI of the image (if known)
            
        Returns:
            Dictionary with all quality metrics and scores
        """
        results = {
            'dpi': dpi,
            'metrics': {},
            'scores': {},
            'warnings': [],
            'recommendations': []
        }
        
        # Calculate all metrics
        try:
            # Blur detection
            blur_metrics = self.metrics.calculate_blur(image)
            results['metrics']['blur'] = blur_metrics
            
            # Brightness
            brightness_metrics = self.metrics.calculate_brightness(image)
            results['metrics']['brightness'] = brightness_metrics
            
            # Contrast
            contrast_metrics = self.metrics.calculate_contrast(image)
            results['metrics']['contrast'] = contrast_metrics
            
            # Compression artifacts
            compression_metrics = self.metrics.detect_compression_artifacts(image)
            results['metrics']['compression'] = compression_metrics
            
            # Skew
            skew_metrics = self.metrics.calculate_skew_angle(image)
            results['metrics']['skew'] = skew_metrics
            
            # Noise
            noise_metrics = self.metrics.calculate_noise(image)
            results['metrics']['noise'] = noise_metrics
            
            # Size metrics
            size_metrics = self.metrics.calculate_size_metrics(image, dpi)
            results['metrics']['size'] = size_metrics
            
            # Color depth
            color_metrics = self.metrics.calculate_color_depth(image)
            results['metrics']['color'] = color_metrics
            
            # Aspect ratio validation
            aspect_metrics = self.metrics.validate_aspect_ratio(
                image, 
                self.expected_aspect_ratio
            )
            results['metrics']['aspect_ratio'] = aspect_metrics
            
        except Exception as e:
            logger.error(f"Error calculating quality metrics: {e}")
            results['error'] = str(e)
            return results
        
        # Calculate scores (0-100)
        results['scores'] = self._calculate_scores(results['metrics'], dpi)
        
        # Generate warnings and recommendations
        results['warnings'] = self._generate_warnings(results['metrics'], dpi)
        results['recommendations'] = self._generate_recommendations(results['metrics'], dpi)
        
        # Overall quality score
        results['overall_score'] = self._calculate_overall_score(results['scores'])
        
        return results
    
    def _calculate_scores(self, metrics: Dict, dpi: Optional[int]) -> Dict[str, float]:
        """Calculate individual metric scores (0-100)"""
        scores = {}
        
        # DPI score
        if dpi:
            scores['dpi'] = min(100.0, (dpi / self.min_dpi) * 100.0)
        else:
            scores['dpi'] = 0.0
        
        # Blur score
        laplacian_var = metrics['blur']['laplacian_variance']
        if laplacian_var >= self.max_blur_threshold:
            scores['blur'] = 100.0
        else:
            scores['blur'] = (laplacian_var / self.max_blur_threshold) * 100.0
        
        # Brightness score
        brightness = metrics['brightness']['brightness']
        min_bright, max_bright = self.brightness_range
        if min_bright <= brightness <= max_bright:
            scores['brightness'] = 100.0
        elif brightness < min_bright:
            scores['brightness'] = (brightness / min_bright) * 100.0
        else:
            scores['brightness'] = ((1.0 - brightness) / (1.0 - max_bright)) * 100.0
        scores['brightness'] = max(0.0, min(100.0, scores['brightness']))
        
        # Contrast score
        contrast = metrics['contrast']['rms_contrast']
        if contrast >= self.min_contrast:
            scores['contrast'] = min(100.0, (contrast / 0.5) * 100.0)
        else:
            scores['contrast'] = (contrast / self.min_contrast) * 100.0
        scores['contrast'] = max(0.0, min(100.0, scores['contrast']))
        
        # Compression score (penalty for artifacts)
        artifact_ratio = metrics['compression']['artifact_ratio']
        scores['compression'] = max(0.0, (1.0 - artifact_ratio * 2) * 100.0)
        
        # Skew score
        skew_angle = abs(metrics['skew']['angle'])
        if skew_angle <= self.max_skew_angle:
            scores['skew'] = 100.0
        else:
            scores['skew'] = max(0.0, 100.0 - (skew_angle - self.max_skew_angle) * 10.0)
        
        # Noise score
        noise_level = metrics['noise']['noise_level']
        scores['noise'] = max(0.0, (1.0 - noise_level * 5) * 100.0)
        
        # Aspect ratio score
        if metrics['aspect_ratio']['is_valid']:
            scores['aspect_ratio'] = 100.0
        else:
            deviation = metrics['aspect_ratio']['deviation']
            scores['aspect_ratio'] = max(0.0, 100.0 - deviation * 100.0)
        
        return scores
    
    def _calculate_overall_score(self, scores: Dict[str, float]) -> float:
        """Calculate weighted overall quality score"""
        weights = {
            'dpi': 0.25,
            'blur': 0.20,
            'brightness': 0.15,
            'contrast': 0.15,
            'compression': 0.10,
            'skew': 0.10,
            'noise': 0.05
        }
        
        overall = sum(scores.get(key, 0.0) * weight for key, weight in weights.items())
        return round(overall, 2)
    
    def _generate_warnings(self, metrics: Dict, dpi: Optional[int]) -> list:
        """Generate warnings based on quality issues"""
        warnings = []
        
        # DPI warning
        if dpi and dpi < self.min_dpi:
            warnings.append(f"DPI ({dpi}) is below minimum ({self.min_dpi})")
        
        # Blur warning
        if metrics['blur']['is_blurred']:
            warnings.append(f"Image appears blurred (Laplacian variance: {metrics['blur']['laplacian_variance']:.2f})")
        
        # Brightness warning
        brightness = metrics['brightness']['brightness']
        if not metrics['brightness']['is_optimal']:
            if brightness < self.brightness_range[0]:
                warnings.append(f"Image is too dark (brightness: {brightness:.2f})")
            elif brightness > self.brightness_range[1]:
                warnings.append(f"Image is too bright (brightness: {brightness:.2f})")
        
        # Contrast warning
        if metrics['contrast']['rms_contrast'] < self.min_contrast:
            warnings.append(f"Low contrast detected ({metrics['contrast']['rms_contrast']:.2f})")
        
        # Compression warning
        if metrics['compression']['has_compression_artifacts']:
            warnings.append("Compression artifacts detected")
        
        # Skew warning
        if metrics['skew']['is_skewed']:
            warnings.append(f"Document is skewed ({metrics['skew']['angle']:.2f} degrees)")
        
        # Noise warning
        if metrics['noise']['is_noisy']:
            warnings.append(f"High noise level detected ({metrics['noise']['noise_level']:.2f})")
        
        # Aspect ratio warning
        if not metrics['aspect_ratio']['is_valid']:
            warnings.append(f"Aspect ratio mismatch (expected: {metrics['aspect_ratio']['expected_ratio']}, actual: {metrics['aspect_ratio']['actual_ratio']:.2f})")
        
        return warnings
    
    def _generate_recommendations(self, metrics: Dict, dpi: Optional[int]) -> list:
        """Generate recommendations for improving quality"""
        recommendations = []
        
        # DPI recommendation
        if dpi and dpi < self.min_dpi:
            recommendations.append(f"Rescan document at {self.min_dpi} DPI or higher")
        
        # Blur recommendation
        if metrics['blur']['is_blurred']:
            recommendations.append("Use a stable camera/scanner or increase focus")
        
        # Brightness recommendation
        brightness = metrics['brightness']['brightness']
        if brightness < self.brightness_range[0]:
            recommendations.append("Increase lighting or adjust brightness")
        elif brightness > self.brightness_range[1]:
            recommendations.append("Reduce lighting or adjust brightness")
        
        # Contrast recommendation
        if metrics['contrast']['rms_contrast'] < self.min_contrast:
            recommendations.append("Improve lighting conditions or adjust contrast")
        
        # Skew recommendation
        if metrics['skew']['is_skewed']:
            recommendations.append("Align document properly before scanning")
        
        # Compression recommendation
        if metrics['compression']['has_compression_artifacts']:
            recommendations.append("Use lossless format or higher quality compression")
        
        # Noise recommendation
        if metrics['noise']['is_noisy']:
            recommendations.append("Use better lighting or reduce camera ISO")
        
        return recommendations
