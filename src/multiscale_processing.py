"""
Multi-scale Processing Module.
Provides advanced image processing at multiple scales using:
- Laplacian Pyramid decomposition
- Wavelet transforms
- Multi-resolution analysis
Particularly useful for detecting features of varying sizes in medical images.
"""

import cv2
import numpy as np
import torch
from PIL import Image
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))
from config.config import *

try:
    import pywt
    PYWT_AVAILABLE = True
except ImportError:
    PYWT_AVAILABLE = False
    print("Warning: PyWavelets not installed. Wavelet features will be disabled.")


class MultiScaleProcessor:
    """
    Multi-scale image processing for medical images.
    Processes images at multiple resolutions to capture features at different scales.
    """
    
    def __init__(self, num_levels=4):
        """
        Initialize multi-scale processor.
        
        Args:
            num_levels (int): Number of pyramid levels
        """
        self.num_levels = num_levels
        print(f"Multi-scale processor initialized with {num_levels} levels")
    
    def build_gaussian_pyramid(self, image):
        """
        Build Gaussian pyramid for multi-scale analysis.
        
        Args:
            image (numpy.ndarray): Input image
            
        Returns:
            list: List of images at different scales (largest to smallest)
        """
        pyramid = [image]
        
        for i in range(self.num_levels - 1):
            image = cv2.pyrDown(image)
            pyramid.append(image)
        
        return pyramid
    
    def build_laplacian_pyramid(self, image):
        """
        Build Laplacian pyramid for edge and detail extraction at multiple scales.
        
        Args:
            image (numpy.ndarray): Input image
            
        Returns:
            dict: Contains:
                - pyramid: List of Laplacian pyramid levels
                - gaussian_pyramid: Corresponding Gaussian pyramid
                - residual: Smallest scale residual
        """
        # Build Gaussian pyramid
        gaussian_pyramid = self.build_gaussian_pyramid(image)
        
        # Build Laplacian pyramid
        laplacian_pyramid = []
        
        for i in range(len(gaussian_pyramid) - 1):
            # Upsample smaller level
            upsampled = cv2.pyrUp(gaussian_pyramid[i + 1])
            
            # Ensure dimensions match (handle odd-sized images)
            if upsampled.shape != gaussian_pyramid[i].shape:
                upsampled = cv2.resize(
                    upsampled,
                    (gaussian_pyramid[i].shape[1], gaussian_pyramid[i].shape[0])
                )
            
            # Compute Laplacian
            laplacian = cv2.subtract(gaussian_pyramid[i], upsampled)
            laplacian_pyramid.append(laplacian)
        
        # Add smallest scale as residual
        residual = gaussian_pyramid[-1]
        
        return {
            'pyramid': laplacian_pyramid,
            'gaussian_pyramid': gaussian_pyramid,
            'residual': residual,
            'num_levels': len(laplacian_pyramid)
        }
    
    def reconstruct_from_laplacian(self, laplacian_results):
        """
        Reconstruct image from Laplacian pyramid.
        
        Args:
            laplacian_results (dict): Results from build_laplacian_pyramid()
            
        Returns:
            numpy.ndarray: Reconstructed image
        """
        pyramid = laplacian_results['pyramid']
        residual = laplacian_results['residual']
        
        # Start with residual (smallest scale)
        reconstructed = residual
        
        # Iterate through pyramid levels (from smallest to largest)
        for i in range(len(pyramid) - 1, -1, -1):
            # Upsample
            reconstructed = cv2.pyrUp(reconstructed)
            
            # Ensure dimensions match
            if reconstructed.shape != pyramid[i].shape:
                reconstructed = cv2.resize(
                    reconstructed,
                    (pyramid[i].shape[1], pyramid[i].shape[0])
                )
            
            # Add Laplacian level
            reconstructed = cv2.add(reconstructed, pyramid[i])
        
        return reconstructed
    
    def enhance_at_scale(self, image, scale_weights=None):
        """
        Enhance image by weighting different scales differently.
        Useful for emphasizing or suppressing features at certain scales.
        
        Args:
            image (numpy.ndarray): Input image
            scale_weights (list): Weights for each scale. If None, uses equal weights.
            
        Returns:
            numpy.ndarray: Enhanced image
        """
        laplacian_results = self.build_laplacian_pyramid(image)
        pyramid = laplacian_results['pyramid']
        
        if scale_weights is None:
            scale_weights = [1.0] * len(pyramid)
        
        # Apply weights to each level
        weighted_pyramid = []
        for lap, weight in zip(pyramid, scale_weights):
            weighted = (lap.astype(np.float32) * weight).astype(lap.dtype)
            weighted_pyramid.append(weighted)
        
        # Reconstruct
        laplacian_results['pyramid'] = weighted_pyramid
        enhanced = self.reconstruct_from_laplacian(laplacian_results)
        
        return enhanced
    
    def detect_multiscale_features(self, image, method='laplacian'):
        """
        Detect features at multiple scales and combine results.
        
        Args:
            image (numpy.ndarray): Input image (grayscale or RGB)
            method (str): Detection method - 'laplacian', 'edges', or 'corners'
            
        Returns:
            dict: Multi-scale feature detection results
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Build Gaussian pyramid
        gaussian_pyramid = self.build_gaussian_pyramid(gray)
        
        # Detect features at each scale
        features_per_scale = []
        
        for i, img in enumerate(gaussian_pyramid):
            if method == 'laplacian':
                # Laplacian edge detection
                features = cv2.Laplacian(img, cv2.CV_64F)
                features = np.abs(features)
            elif method == 'edges':
                # Canny edges
                features = cv2.Canny(img, 50, 150)
            elif method == 'corners':
                # Harris corners
                features = cv2.cornerHarris(img, 2, 3, 0.04)
            
            # Resize to original dimensions
            features_resized = cv2.resize(
                features,
                (gray.shape[1], gray.shape[0]),
                interpolation=cv2.INTER_LINEAR
            )
            
            features_per_scale.append(features_resized)
        
        # Combine features from all scales
        combined = np.zeros_like(features_per_scale[0], dtype=np.float32)
        for features in features_per_scale:
            combined += features.astype(np.float32)
        
        # Normalize
        combined = (combined - combined.min()) / (combined.max() - combined.min() + 1e-10)
        combined = (combined * 255).astype(np.uint8)
        
        return {
            'combined_features': combined,
            'features_per_scale': features_per_scale,
            'num_scales': len(features_per_scale)
        }


class WaveletProcessor:
    """
    Wavelet-based multi-scale processing.
    Uses discrete wavelet transform for multi-resolution analysis.
    """
    
    def __init__(self, wavelet='db4', level=3):
        """
        Initialize wavelet processor.
        
        Args:
            wavelet (str): Wavelet family ('db4', 'haar', 'coif1', 'sym2', etc.)
            level (int): Decomposition level
        """
        if not PYWT_AVAILABLE:
            raise ImportError("PyWavelets not installed. Run: pip install PyWavelets")
        
        self.wavelet = wavelet
        self.level = level
        print(f"Wavelet processor: {wavelet}, level {level}")
    
    def decompose(self, image):
        """
        Perform 2D wavelet decomposition.
        
        Args:
            image (numpy.ndarray): Input image (grayscale)
            
        Returns:
            dict: Wavelet coefficients at multiple scales
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Perform wavelet decomposition
        coeffs = pywt.wavedec2(image, self.wavelet, level=self.level)
        
        # Extract approximation and details
        approximation = coeffs[0]
        details = coeffs[1:]
        
        return {
            'approximation': approximation,
            'details': details,
            'coefficients': coeffs,
            'level': self.level
        }
    
    def reconstruct(self, wavelet_results):
        """
        Reconstruct image from wavelet coefficients.
        
        Args:
            wavelet_results (dict): Results from decompose()
            
        Returns:
            numpy.ndarray: Reconstructed image
        """
        coeffs = wavelet_results['coefficients']
        reconstructed = pywt.waverec2(coeffs, self.wavelet)
        return reconstructed.astype(np.uint8)
    
    def denoise_wavelet(self, image, threshold_method='soft', threshold_scale=1.0):
        """
        Denoise image using wavelet thresholding.
        
        Args:
            image (numpy.ndarray): Noisy image
            threshold_method (str): 'soft' or 'hard' thresholding
            threshold_scale (float): Threshold scaling factor
            
        Returns:
            numpy.ndarray: Denoised image
        """
        # Decompose
        wavelet_results = self.decompose(image)
        coeffs = wavelet_results['coefficients']
        
        # Calculate noise standard deviation (using median absolute deviation)
        detail_coeffs = coeffs[1][0]  # cH at first level
        sigma = np.median(np.abs(detail_coeffs)) / 0.6745
        
        # Calculate threshold
        threshold = threshold_scale * sigma * np.sqrt(2 * np.log(image.size))
        
        # Apply thresholding to detail coefficients
        denoised_coeffs = [coeffs[0]]  # Keep approximation
        
        for level_coeffs in coeffs[1:]:
            denoised_level = []
            for detail in level_coeffs:
                if threshold_method == 'soft':
                    denoised = pywt.threshold(detail, threshold, mode='soft')
                else:
                    denoised = pywt.threshold(detail, threshold, mode='hard')
                denoised_level.append(denoised)
            denoised_coeffs.append(tuple(denoised_level))
        
        # Reconstruct
        denoised = pywt.waverec2(denoised_coeffs, self.wavelet)
        denoised = np.clip(denoised, 0, 255).astype(np.uint8)
        
        return denoised
    
    def enhance_details(self, image, detail_boost=2.0):
        """
        Enhance image details using wavelet transform.
        
        Args:
            image (numpy.ndarray): Input image
            detail_boost (float): Factor to amplify detail coefficients
            
        Returns:
            numpy.ndarray: Enhanced image
        """
        wavelet_results = self.decompose(image)
        coeffs = wavelet_results['coefficients']
        
        # Boost detail coefficients
        enhanced_coeffs = [coeffs[0]]  # Keep approximation unchanged
        
        for level_coeffs in coeffs[1:]:
            enhanced_level = []
            for detail in level_coeffs:
                enhanced = detail * detail_boost
                enhanced_level.append(enhanced)
            enhanced_coeffs.append(tuple(enhanced_level))
        
        # Reconstruct
        enhanced = pywt.waverec2(enhanced_coeffs, self.wavelet)
        enhanced = np.clip(enhanced, 0, 255).astype(np.uint8)
        
        return enhanced
    
    def extract_texture_features(self, image):
        """
        Extract texture features from wavelet decomposition.
        Useful for tissue characterization in medical images.
        
        Args:
            image (numpy.ndarray): Input image
            
        Returns:
            dict: Texture features from wavelet analysis
        """
        wavelet_results = self.decompose(image)
        details = wavelet_results['details']
        
        features = {}
        
        for level, (cH, cV, cD) in enumerate(details):
            level_features = {
                'energy_h': float(np.sum(cH ** 2)),
                'energy_v': float(np.sum(cV ** 2)),
                'energy_d': float(np.sum(cD ** 2)),
                'mean_h': float(np.mean(np.abs(cH))),
                'mean_v': float(np.mean(np.abs(cV))),
                'mean_d': float(np.mean(np.abs(cD))),
                'std_h': float(np.std(cH)),
                'std_v': float(np.std(cV)),
                'std_d': float(np.std(cD))
            }
            features[f'level_{level + 1}'] = level_features
        
        return features
    
    def visualize_decomposition(self, wavelet_results):
        """
        Create visualization of wavelet decomposition.
        
        Args:
            wavelet_results (dict): Results from decompose()
            
        Returns:
            numpy.ndarray: Visualization image
        """
        coeffs = wavelet_results['coefficients']
        approximation = coeffs[0]
        
        # Normalize approximation for display
        approx_vis = cv2.normalize(approximation, None, 0, 255, cv2.NORM_MINMAX)
        approx_vis = approx_vis.astype(np.uint8)
        
        # Create composite visualization
        # This is a simplified version - full implementation would arrange all coefficients
        return approx_vis


class MultiscalePreprocessor:
    """
    Enhanced preprocessor that combines multi-scale techniques.
    Integrates with existing preprocessing pipeline.
    """
    
    def __init__(self):
        """Initialize multi-scale preprocessor."""
        self.multiscale = MultiScaleProcessor(num_levels=4)
        if PYWT_AVAILABLE:
            self.wavelet = WaveletProcessor(wavelet='db4', level=3)
        else:
            self.wavelet = None
    
    def preprocess_multiscale(self, image, enhance_small_features=True, 
                            denoise=True, boost_details=False):
        """
        Apply multi-scale preprocessing to enhance medical image features.
        
        Args:
            image (numpy.ndarray): Input image in RGB
            enhance_small_features (bool): Enhance small-scale features
            denoise (bool): Apply wavelet denoising
            boost_details (bool): Boost detail coefficients
            
        Returns:
            dict: Multi-scale processed results
        """
        results = {}
        
        # Convert to grayscale for some operations
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Laplacian pyramid for multi-scale analysis
        laplacian_results = self.multiscale.build_laplacian_pyramid(image)
        results['laplacian'] = laplacian_results
        
        # Multi-scale feature detection
        if enhance_small_features:
            features = self.multiscale.detect_multiscale_features(image, method='laplacian')
            results['multiscale_features'] = features
        
        # Wavelet processing
        if self.wavelet is not None:
            # Denoise
            if denoise:
                denoised = self.wavelet.denoise_wavelet(gray)
                results['denoised'] = denoised
            
            # Enhance details
            if boost_details:
                enhanced = self.wavelet.enhance_details(gray)
                results['detail_enhanced'] = enhanced
            
            # Extract texture features
            texture_features = self.wavelet.extract_texture_features(gray)
            results['texture_features'] = texture_features
        
        # Scale enhancement (emphasize mid-scale features common in pathology)
        scale_weights = [1.0, 1.5, 1.2, 0.8]  # Boost middle scales
        enhanced = self.multiscale.enhance_at_scale(image, scale_weights)
        results['scale_enhanced'] = enhanced
        
        return results
    
    def create_multiscale_tensor(self, image, target_size=IMAGE_SIZE):
        """
        Create multi-scale representation as a tensor for deep learning.
        
        Args:
            image (numpy.ndarray): Input image
            target_size (tuple): Target size for output
            
        Returns:
            torch.Tensor: Multi-scale tensor representation
        """
        # Build Gaussian pyramid
        pyramid = self.multiscale.build_gaussian_pyramid(image)
        
        # Resize all levels to target size
        resized_levels = []
        for level in pyramid:
            if len(level.shape) == 2:
                level = cv2.cvtColor(level, cv2.COLOR_GRAY2RGB)
            resized = cv2.resize(level, target_size)
            resized_levels.append(resized)
        
        # Convert to tensors and stack
        tensors = []
        for level in resized_levels[:3]:  # Use first 3 scales
            tensor = torch.from_numpy(level).permute(2, 0, 1).float() / 255.0
            tensors.append(tensor)
        
        # Stack along channel dimension
        multiscale_tensor = torch.cat(tensors, dim=0)
        
        return multiscale_tensor

