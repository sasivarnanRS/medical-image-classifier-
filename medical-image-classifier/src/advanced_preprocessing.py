"""
Advanced Image Preprocessing Module for Medical Images

This module provides advanced image preprocessing techniques specifically
designed for medical imaging applications using OpenCV.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import exposure, filters, segmentation
from skimage.morphology import disk, opening, closing
from skimage.measure import label, regionprops
import os
from typing import Tuple, List, Optional, Dict


class AdvancedMedicalPreprocessor:
    """
    Advanced medical image preprocessor with specialized techniques.
    """
    
    def __init__(self, target_size=(128, 128), enhance_contrast=True, denoise=True):
        """
        Initialize the advanced preprocessor.
        
        Args:
            target_size: Target image size (height, width)
            enhance_contrast: Whether to apply contrast enhancement
            denoise: Whether to apply denoising
        """
        self.target_size = target_size
        self.enhance_contrast = enhance_contrast
        self.denoise = denoise
    
    def preprocess_image(self, image: np.ndarray, method: str = 'comprehensive') -> np.ndarray:
        """
        Preprocess medical image with advanced techniques.
        
        Args:
            image: Input image
            method: Preprocessing method ('basic', 'enhanced', 'comprehensive')
            
        Returns:
            Preprocessed image
        """
        if method == 'basic':
            return self._basic_preprocessing(image)
        elif method == 'enhanced':
            return self._enhanced_preprocessing(image)
        elif method == 'comprehensive':
            return self._comprehensive_preprocessing(image)
        else:
            raise ValueError(f"Unknown preprocessing method: {method}")
    
    def _basic_preprocessing(self, image: np.ndarray) -> np.ndarray:
        """Basic preprocessing pipeline."""
        # Convert to RGB if needed
        if len(image.shape) == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize
        image = cv2.resize(image, self.target_size)
        
        # Normalize
        image = image.astype(np.float32) / 255.0
        
        return image
    
    def _enhanced_preprocessing(self, image: np.ndarray) -> np.ndarray:
        """Enhanced preprocessing with contrast enhancement and denoising."""
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        if self.enhance_contrast:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray = clahe.apply(gray)
        
        # Denoise
        if self.denoise:
            gray = cv2.bilateralFilter(gray, 9, 75, 75)
        
        # Resize
        gray = cv2.resize(gray, self.target_size)
        
        # Normalize
        gray = gray.astype(np.float32) / 255.0
        
        # Convert back to 3-channel
        image = np.stack([gray] * 3, axis=-1)
        
        return image
    
    def _comprehensive_preprocessing(self, image: np.ndarray) -> np.ndarray:
        """Comprehensive preprocessing pipeline."""
        # Convert to RGB if needed
        if len(image.shape) == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Convert to grayscale for processing
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        # 1. Noise reduction
        gray = self._denoise_image(gray)
        
        # 2. Contrast enhancement
        gray = self._enhance_contrast_image(gray)
        
        # 3. Edge enhancement
        gray = self._enhance_edges(gray)
        
        # 4. Morphological operations
        gray = self._apply_morphology(gray)
        
        # 5. Resize
        gray = cv2.resize(gray, self.target_size)
        
        # 6. Final normalization
        gray = gray.astype(np.float32) / 255.0
        
        # Convert back to 3-channel
        processed_image = np.stack([gray] * 3, axis=-1)
        
        return processed_image
    
    def _denoise_image(self, image: np.ndarray) -> np.ndarray:
        """Apply advanced denoising techniques."""
        # Non-local means denoising
        denoised = cv2.fastNlMeansDenoising(image, None, h=10, templateWindowSize=7, searchWindowSize=21)
        
        # Bilateral filter for edge-preserving smoothing
        denoised = cv2.bilateralFilter(denoised, 9, 75, 75)
        
        return denoised
    
    def _enhance_contrast_image(self, image: np.ndarray) -> np.ndarray:
        """Enhance image contrast using multiple techniques."""
        # CLAHE
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(image)
        
        # Gamma correction
        gamma = 1.2
        enhanced = np.power(enhanced / 255.0, gamma) * 255.0
        enhanced = np.uint8(enhanced)
        
        return enhanced
    
    def _enhance_edges(self, image: np.ndarray) -> np.ndarray:
        """Enhance image edges."""
        # Unsharp masking
        gaussian = cv2.GaussianBlur(image, (0, 0), 2.0)
        unsharp_mask = cv2.addWeighted(image, 1.5, gaussian, -0.5, 0)
        
        # Laplacian edge enhancement
        laplacian = cv2.Laplacian(image, cv2.CV_64F)
        laplacian = np.uint8(np.absolute(laplacian))
        
        # Combine
        enhanced = cv2.addWeighted(unsharp_mask, 0.7, laplacian, 0.3, 0)
        
        return enhanced
    
    def _apply_morphology(self, image: np.ndarray) -> np.ndarray:
        """Apply morphological operations."""
        # Create structuring element
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        
        # Opening (erosion followed by dilation)
        opened = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
        
        # Closing (dilation followed by erosion)
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
        
        return closed
    
    def extract_roi(self, image: np.ndarray, method: str = 'otsu') -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract Region of Interest (ROI) from medical image.
        
        Args:
            image: Input image
            method: ROI extraction method ('otsu', 'adaptive', 'watershed')
            
        Returns:
            Tuple of (roi_image, roi_mask)
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        if method == 'otsu':
            return self._extract_roi_otsu(gray)
        elif method == 'adaptive':
            return self._extract_roi_adaptive(gray)
        elif method == 'watershed':
            return self._extract_roi_watershed(gray)
        else:
            raise ValueError(f"Unknown ROI extraction method: {method}")
    
    def _extract_roi_otsu(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Extract ROI using Otsu's thresholding."""
        # Apply Otsu's thresholding
        _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Get largest contour
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            
            # Create mask
            mask = np.zeros_like(image)
            cv2.fillPoly(mask, [largest_contour], 255)
            
            # Apply mask
            roi = cv2.bitwise_and(image, mask)
            
            return roi, mask
        
        return image, np.ones_like(image) * 255
    
    def _extract_roi_adaptive(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Extract ROI using adaptive thresholding."""
        # Adaptive thresholding
        binary = cv2.adaptiveThreshold(
            image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        
        # Morphological operations to clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        
        # Apply mask
        roi = cv2.bitwise_and(image, binary)
        
        return roi, binary
    
    def _extract_roi_watershed(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Extract ROI using watershed segmentation."""
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(image, (5, 5), 0)
        
        # Apply watershed
        markers = cv2.watershed(image, self._get_watershed_markers(blurred))
        
        # Create mask from watershed result
        mask = (markers > 1).astype(np.uint8) * 255
        
        # Apply mask
        roi = cv2.bitwise_and(image, mask)
        
        return roi, mask
    
    def _get_watershed_markers(self, image: np.ndarray) -> np.ndarray:
        """Get markers for watershed segmentation."""
        # Distance transform
        dist_transform = cv2.distanceTransform(image, cv2.DIST_L2, 5)
        
        # Find peaks
        _, sure_fg = cv2.threshold(dist_transform, 0.7 * dist_transform.max(), 255, 0)
        
        # Find unknown region
        sure_fg = np.uint8(sure_fg)
        unknown = cv2.subtract(cv2.dilate(sure_fg, None), sure_fg)
        
        # Label markers
        _, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0
        
        return markers
    
    def detect_outliers(self, image: np.ndarray) -> Dict[str, bool]:
        """
        Detect potential outliers in medical images.
        
        Args:
            image: Input image
            
        Returns:
            Dictionary of outlier detection results
        """
        results = {}
        
        # Check image dimensions
        results['valid_dimensions'] = len(image.shape) in [2, 3] and image.shape[0] > 0 and image.shape[1] > 0
        
        # Check for corrupted data
        results['no_nan_values'] = not np.isnan(image).any()
        results['no_inf_values'] = not np.isinf(image).any()
        
        # Check image statistics
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        mean_intensity = np.mean(gray)
        std_intensity = np.std(gray)
        
        # Check for unusual intensity values
        results['reasonable_intensity'] = 0 < mean_intensity < 255
        results['sufficient_contrast'] = std_intensity > 10
        
        # Check for all-black or all-white images
        results['not_all_black'] = mean_intensity > 5
        results['not_all_white'] = mean_intensity < 250
        
        # Overall validity
        results['is_valid'] = all(results.values())
        
        return results
    
    def create_augmentation_pipeline(self, augmentation_params: Dict) -> List:
        """
        Create advanced data augmentation pipeline.
        
        Args:
            augmentation_params: Dictionary of augmentation parameters
            
        Returns:
            List of augmentation functions
        """
        augmentations = []
        
        # Rotation
        if augmentation_params.get('rotation', False):
            angle_range = augmentation_params.get('rotation_range', 15)
            augmentations.append(lambda img: self._random_rotation(img, angle_range))
        
        # Translation
        if augmentation_params.get('translation', False):
            tx_range = augmentation_params.get('tx_range', 0.1)
            ty_range = augmentation_params.get('ty_range', 0.1)
            augmentations.append(lambda img: self._random_translation(img, tx_range, ty_range))
        
        # Scaling
        if augmentation_params.get('scaling', False):
            scale_range = augmentation_params.get('scale_range', 0.1)
            augmentations.append(lambda img: self._random_scaling(img, scale_range))
        
        # Brightness adjustment
        if augmentation_params.get('brightness', False):
            brightness_range = augmentation_params.get('brightness_range', 0.2)
            augmentations.append(lambda img: self._random_brightness(img, brightness_range))
        
        # Contrast adjustment
        if augmentation_params.get('contrast', False):
            contrast_range = augmentation_params.get('contrast_range', 0.2)
            augmentations.append(lambda img: self._random_contrast(img, contrast_range))
        
        # Noise addition
        if augmentation_params.get('noise', False):
            noise_level = augmentation_params.get('noise_level', 0.01)
            augmentations.append(lambda img: self._add_noise(img, noise_level))
        
        return augmentations
    
    def _random_rotation(self, image: np.ndarray, angle_range: float) -> np.ndarray:
        """Apply random rotation."""
        angle = np.random.uniform(-angle_range, angle_range)
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(image, matrix, (w, h))
    
    def _random_translation(self, image: np.ndarray, tx_range: float, ty_range: float) -> np.ndarray:
        """Apply random translation."""
        h, w = image.shape[:2]
        tx = np.random.uniform(-tx_range, tx_range) * w
        ty = np.random.uniform(-ty_range, ty_range) * h
        matrix = np.float32([[1, 0, tx], [0, 1, ty]])
        return cv2.warpAffine(image, matrix, (w, h))
    
    def _random_scaling(self, image: np.ndarray, scale_range: float) -> np.ndarray:
        """Apply random scaling."""
        scale = np.random.uniform(1 - scale_range, 1 + scale_range)
        h, w = image.shape[:2]
        new_h, new_w = int(h * scale), int(w * scale)
        scaled = cv2.resize(image, (new_w, new_h))
        
        # Crop or pad to original size
        if scale > 1:
            # Crop from center
            start_h = (new_h - h) // 2
            start_w = (new_w - w) // 2
            return scaled[start_h:start_h + h, start_w:start_w + w]
        else:
            # Pad to original size
            pad_h = (h - new_h) // 2
            pad_w = (w - new_w) // 2
            return cv2.copyMakeBorder(scaled, pad_h, pad_h, pad_w, pad_w, cv2.BORDER_CONSTANT)
    
    def _random_brightness(self, image: np.ndarray, brightness_range: float) -> np.ndarray:
        """Apply random brightness adjustment."""
        brightness = np.random.uniform(-brightness_range, brightness_range)
        return np.clip(image + brightness, 0, 1)
    
    def _random_contrast(self, image: np.ndarray, contrast_range: float) -> np.ndarray:
        """Apply random contrast adjustment."""
        contrast = np.random.uniform(1 - contrast_range, 1 + contrast_range)
        return np.clip(image * contrast, 0, 1)
    
    def _add_noise(self, image: np.ndarray, noise_level: float) -> np.ndarray:
        """Add random noise."""
        noise = np.random.normal(0, noise_level, image.shape)
        return np.clip(image + noise, 0, 1)
    
    def visualize_preprocessing_steps(self, image: np.ndarray, save_path: str = None) -> None:
        """
        Visualize preprocessing steps.
        
        Args:
            image: Input image
            save_path: Path to save visualization
        """
        # Original image
        original = image.copy()
        
        # Apply preprocessing steps
        denoised = self._denoise_image(original)
        enhanced = self._enhance_contrast_image(denoised)
        edges = self._enhance_edges(enhanced)
        morphed = self._apply_morphology(edges)
        final = self._comprehensive_preprocessing(original)
        
        # Create visualization
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        axes[0, 0].imshow(original, cmap='gray')
        axes[0, 0].set_title('Original')
        axes[0, 0].axis('off')
        
        axes[0, 1].imshow(denoised, cmap='gray')
        axes[0, 1].set_title('Denoised')
        axes[0, 1].axis('off')
        
        axes[0, 2].imshow(enhanced, cmap='gray')
        axes[0, 2].set_title('Contrast Enhanced')
        axes[0, 2].axis('off')
        
        axes[1, 0].imshow(edges, cmap='gray')
        axes[1, 0].set_title('Edge Enhanced')
        axes[1, 0].axis('off')
        
        axes[1, 1].imshow(morphed, cmap='gray')
        axes[1, 1].set_title('Morphological Operations')
        axes[1, 1].axis('off')
        
        axes[1, 2].imshow(final, cmap='gray')
        axes[1, 2].set_title('Final Processed')
        axes[1, 2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()
        
        plt.close()
