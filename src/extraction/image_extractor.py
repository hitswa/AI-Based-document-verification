"""
Image Extraction Module
Extract faces, signatures, stamps, and logos from documents
"""

import cv2
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import logging

logger = logging.getLogger(__name__)


class ImageExtractor:
    """Extract images (faces, signatures, stamps) from documents"""
    
    def __init__(self):
        """Initialize image extractor"""
        self._face_cascade = None
        self._initialize_face_detector()
    
    def _initialize_face_detector(self):
        """Initialize face detection cascade"""
        try:
            # Try to load Haar cascade for face detection
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            self._face_cascade = cv2.CascadeClassifier(cascade_path)
            
            if self._face_cascade.empty():
                logger.warning("Face cascade not loaded, face detection disabled")
                self._face_cascade = None
            else:
                logger.info("Face detection cascade loaded")
        except Exception as e:
            logger.warning(f"Could not initialize face detector: {e}")
            self._face_cascade = None
    
    def extract_face(
        self, 
        image: np.ndarray,
        region: Optional[Tuple[int, int, int, int]] = None
    ) -> Dict[str, Any]:
        """
        Extract face from image
        
        Args:
            image: Input image (BGR format)
            region: Optional region to search in (x, y, width, height)
            
        Returns:
            Dictionary with face extraction results
        """
        if self._face_cascade is None:
            return {
                'face_found': False,
                'error': 'Face detector not available'
            }
        
        # Extract region if specified
        if region:
            x, y, w, h = region
            search_area = image[y:y+h, x:x+w]
            offset_x, offset_y = x, y
        else:
            search_area = image
            offset_x, offset_y = 0, 0
        
        # Convert to grayscale
        gray = cv2.cvtColor(search_area, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = self._face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        
        if len(faces) == 0:
            return {
                'face_found': False,
                'faces_detected': 0
            }
        
        # Get largest face (assuming it's the main photo)
        largest_face = max(faces, key=lambda f: f[2] * f[3])
        x, y, w, h = largest_face
        
        # Adjust coordinates for original image
        x += offset_x
        y += offset_y
        
        # Extract face region
        face_image = image[y:y+h, x:x+w]
        
        return {
            'face_found': True,
            'faces_detected': len(faces),
            'bbox': (x, y, x + w, y + h),
            'face_image': face_image,
            'confidence': 1.0 - (1.0 / len(faces))  # More faces = higher confidence
        }
    
    def extract_photo_region(
        self,
        image: np.ndarray,
        bbox: List[float]
    ) -> Dict[str, Any]:
        """
        Extract photo region using normalized bounding box
        
        Args:
            image: Input image
            bbox: Normalized bounding box [x1, y1, x2, y2] (0-1 range)
            
        Returns:
            Dictionary with extracted photo
        """
        try:
            height, width = image.shape[:2]
            
            x1 = int(bbox[0] * width)
            y1 = int(bbox[1] * height)
            x2 = int(bbox[2] * width)
            y2 = int(bbox[3] * height)
            
            # Ensure coordinates are within bounds
            x1 = max(0, min(x1, width))
            y1 = max(0, min(y1, height))
            x2 = max(0, min(x2, width))
            y2 = max(0, min(y2, height))
            
            photo = image[y1:y2, x1:x2]
            
            return {
                'photo_found': True,
                'photo_image': photo,
                'bbox': (x1, y1, x2, y2),
                'size': (x2 - x1, y2 - y1)
            }
        except Exception as e:
            logger.error(f"Error extracting photo region: {e}")
            return {
                'photo_found': False,
                'error': str(e)
            }
    
    def extract_signature(
        self,
        image: np.ndarray,
        region: Optional[Tuple[int, int, int, int]] = None
    ) -> Dict[str, Any]:
        """
        Extract signature region from document
        
        Args:
            image: Input image
            region: Optional region to search in
            
        Returns:
            Dictionary with signature extraction results
        """
        # Extract region if specified
        if region:
            x, y, w, h = region
            search_area = image[y:y+h, x:x+w]
            offset_x, offset_y = x, y
        else:
            search_area = image
            offset_x, offset_y = 0, 0
        
        # Convert to grayscale
        gray = cv2.cvtColor(search_area, cv2.COLOR_BGR2GRAY)
        
        # Apply threshold to find dark regions (signature is usually dark)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return {
                'signature_found': False,
                'error': 'No signature detected'
            }
        
        # Find largest contour (likely signature)
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Get bounding box
        x, y, w, h = cv2.boundingRect(largest_contour)
        
        # Adjust coordinates
        x += offset_x
        y += offset_y
        
        # Extract signature region with padding
        padding = 10
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(image.shape[1], x + w + padding)
        y2 = min(image.shape[0], y + h + padding)
        
        signature_image = image[y1:y2, x1:x2]
        
        # Calculate signature characteristics
        signature_area = cv2.contourArea(largest_contour)
        total_area = search_area.shape[0] * search_area.shape[1]
        area_ratio = signature_area / total_area if total_area > 0 else 0
        
        return {
            'signature_found': True,
            'signature_image': signature_image,
            'bbox': (x1, y1, x2, y2),
            'area_ratio': float(area_ratio),
            'contours_found': len(contours)
        }
    
    def extract_stamp(
        self,
        image: np.ndarray,
        region: Optional[Tuple[int, int, int, int]] = None
    ) -> Dict[str, Any]:
        """
        Extract stamp/seal region from document
        
        Args:
            image: Input image
            region: Optional region to search in
            
        Returns:
            Dictionary with stamp extraction results
        """
        # Extract region if specified
        if region:
            x, y, w, h = region
            search_area = image[y:y+h, x:x+w]
            offset_x, offset_y = x, y
        else:
            search_area = image
            offset_x, offset_y = 0, 0
        
        # Convert to HSV for color-based detection
        hsv = cv2.cvtColor(search_area, cv2.COLOR_BGR2HSV)
        
        # Stamps are often red or blue
        # Define color ranges for red and blue stamps
        red_lower1 = np.array([0, 50, 50])
        red_upper1 = np.array([10, 255, 255])
        red_lower2 = np.array([170, 50, 50])
        red_upper2 = np.array([180, 255, 255])
        
        blue_lower = np.array([100, 50, 50])
        blue_upper = np.array([130, 255, 255])
        
        # Create masks
        red_mask1 = cv2.inRange(hsv, red_lower1, red_upper1)
        red_mask2 = cv2.inRange(hsv, red_lower2, red_upper2)
        red_mask = cv2.bitwise_or(red_mask1, red_mask2)
        blue_mask = cv2.inRange(hsv, blue_lower, blue_upper)
        
        # Combine masks
        color_mask = cv2.bitwise_or(red_mask, blue_mask)
        
        # Find contours
        contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return {
                'stamp_found': False,
                'error': 'No stamp detected'
            }
        
        # Find largest contour (likely stamp)
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Get bounding box
        x, y, w, h = cv2.boundingRect(largest_contour)
        
        # Adjust coordinates
        x += offset_x
        y += offset_y
        
        # Extract stamp region with padding
        padding = 15
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(image.shape[1], x + w + padding)
        y2 = min(image.shape[0], y + h + padding)
        
        stamp_image = image[y1:y2, x1:x2]
        
        # Check if it's circular (stamps are often circular)
        area = cv2.contourArea(largest_contour)
        perimeter = cv2.arcLength(largest_contour, True)
        circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
        
        return {
            'stamp_found': True,
            'stamp_image': stamp_image,
            'bbox': (x1, y1, x2, y2),
            'circularity': float(circularity),
            'is_circular': circularity > 0.7,
            'contours_found': len(contours)
        }
    
    def extract_logo(
        self,
        image: np.ndarray,
        region: Optional[Tuple[int, int, int, int]] = None
    ) -> Dict[str, Any]:
        """
        Extract logo region from document
        
        Args:
            image: Input image
            region: Optional region to search in
            
        Returns:
            Dictionary with logo extraction results
        """
        # Extract region if specified
        if region:
            x, y, w, h = region
            search_area = image[y:y+h, x:x+w]
            offset_x, offset_y = x, y
        else:
            search_area = image
            offset_x, offset_y = 0, 0
        
        # Convert to grayscale
        gray = cv2.cvtColor(search_area, cv2.COLOR_BGR2GRAY)
        
        # Use template matching or feature detection
        # For now, use corner detection to find distinctive regions
        corners = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=100,
            qualityLevel=0.01,
            minDistance=10
        )
        
        if corners is None or len(corners) == 0:
            return {
                'logo_found': False,
                'error': 'No distinctive features found'
            }
        
        # Find bounding box of corners
        corners = corners.reshape(-1, 2).astype(int)
        x_min = np.min(corners[:, 0])
        y_min = np.min(corners[:, 1])
        x_max = np.max(corners[:, 0])
        y_max = np.max(corners[:, 1])
        
        # Adjust coordinates
        x_min += offset_x
        y_min += offset_y
        x_max += offset_x
        y_max += offset_y
        
        # Extract logo region with padding
        padding = 20
        x1 = max(0, x_min - padding)
        y1 = max(0, y_min - padding)
        x2 = min(image.shape[1], x_max + padding)
        y2 = min(image.shape[0], y_max + padding)
        
        logo_image = image[y1:y2, x1:x2]
        
        return {
            'logo_found': True,
            'logo_image': logo_image,
            'bbox': (x1, y1, x2, y2),
            'features_detected': len(corners)
        }
    
    def extract_all(
        self,
        image: np.ndarray,
        regions: Optional[Dict[str, List[float]]] = None
    ) -> Dict[str, Any]:
        """
        Extract all image elements (face, signature, stamp, logo)
        
        Args:
            image: Input image
            regions: Optional dictionary mapping element names to bboxes
            
        Returns:
            Dictionary with all extracted elements
        """
        results = {}
        
        # Extract face
        face_region = regions.get('photo', None) if regions else None
        if face_region:
            face_bbox = (
                int(face_region[0] * image.shape[1]),
                int(face_region[1] * image.shape[0]),
                int(face_region[2] * image.shape[1]),
                int(face_region[3] * image.shape[0])
            )
            results['face'] = self.extract_face(image, face_bbox[:2] + (face_bbox[2] - face_bbox[0], face_bbox[3] - face_bbox[1]))
        else:
            results['face'] = self.extract_face(image)
        
        # Extract photo region if bbox provided
        if regions and 'photo' in regions:
            results['photo'] = self.extract_photo_region(image, regions['photo'])
        
        # Extract signature
        signature_region = regions.get('signature', None) if regions else None
        if signature_region:
            sig_bbox = (
                int(signature_region[0] * image.shape[1]),
                int(signature_region[1] * image.shape[0]),
                int(signature_region[2] * image.shape[1]),
                int(signature_region[3] * image.shape[0])
            )
            results['signature'] = self.extract_signature(image, sig_bbox[:2] + (sig_bbox[2] - sig_bbox[0], sig_bbox[3] - sig_bbox[1]))
        else:
            results['signature'] = self.extract_signature(image)
        
        # Extract stamp
        stamp_region = regions.get('stamp', None) if regions else None
        if stamp_region:
            stamp_bbox = (
                int(stamp_region[0] * image.shape[1]),
                int(stamp_region[1] * image.shape[0]),
                int(stamp_region[2] * image.shape[1]),
                int(stamp_region[3] * image.shape[0])
            )
            results['stamp'] = self.extract_stamp(image, stamp_bbox[:2] + (stamp_bbox[2] - stamp_bbox[0], stamp_bbox[3] - stamp_bbox[1]))
        else:
            results['stamp'] = self.extract_stamp(image)
        
        # Extract logo
        logo_region = regions.get('logo', None) if regions else None
        if logo_region:
            logo_bbox = (
                int(logo_region[0] * image.shape[1]),
                int(logo_region[1] * image.shape[0]),
                int(logo_region[2] * image.shape[1]),
                int(logo_region[3] * image.shape[0])
            )
            results['logo'] = self.extract_logo(image, logo_bbox[:2] + (logo_bbox[2] - logo_bbox[0], logo_bbox[3] - logo_bbox[1]))
        else:
            results['logo'] = self.extract_logo(image)
        
        return results
