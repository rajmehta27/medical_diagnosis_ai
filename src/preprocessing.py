"""
Preprocessing module for medical images and videos.
Handles image loading, resizing, normalization, noise reduction, and augmentation.
"""

import cv2
import numpy as np
from PIL import Image
import torch
from torchvision import transforms
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))
from config.config import *


class MedicalImagePreprocessor:
    """
    Preprocesses medical images for deep learning models.
    Includes resizing, normalization, contrast enhancement, and noise reduction.
    """
    
    def __init__(self, target_size=IMAGE_SIZE, normalize=True):
        """
        Initialize the preprocessor.
        
        Args:
            target_size (tuple): Target image size (height, width)
            normalize (bool): Whether to apply normalization
        """
        self.target_size = target_size
        self.normalize = normalize
        
        # Define transforms
        transform_list = [
            transforms.Resize(target_size),
            transforms.ToTensor()
        ]
        
        if normalize:
            transform_list.append(
                transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD)
            )
        
        self.transform = transforms.Compose(transform_list)
    
    def load_image(self, image_path):
        """
        Load an image from file.
        
        Args:
            image_path (str): Path to the image file
            
        Returns:
            numpy.ndarray: Loaded image in RGB format
        """
        # Load image using OpenCV (BGR format)
        image = cv2.imread(str(image_path))
        
        if image is None:
            raise FileNotFoundError(f"Could not load image from {image_path}")
        
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        return image
    
    def apply_clahe(self, image):
        """
        Apply Contrast Limited Adaptive Histogram Equalization (CLAHE).
        Enhances contrast in medical images, especially useful for X-rays and CT scans.
        
        Args:
            image (numpy.ndarray): Input image in RGB format
            
        Returns:
            numpy.ndarray: CLAHE-enhanced image
        """
        # Convert to LAB color space
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        
        # Split into L, A, B channels
        l_channel, a_channel, b_channel = cv2.split(lab)
        
        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(
            clipLimit=CLAHE_CLIP_LIMIT,
            tileGridSize=CLAHE_TILE_GRID_SIZE
        )
        l_channel_clahe = clahe.apply(l_channel)
        
        # Merge channels back
        lab_clahe = cv2.merge([l_channel_clahe, a_channel, b_channel])
        
        # Convert back to RGB
        image_clahe = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2RGB)
        
        return image_clahe
    
    def denoise(self, image, strength=10):
        """
        Apply denoising filter to reduce noise in medical images.
        Uses Non-Local Means Denoising algorithm.
        
        Args:
            image (numpy.ndarray): Input image
            strength (int): Filter strength (higher = more denoising)
            
        Returns:
            numpy.ndarray: Denoised image
        """
        # Apply Non-Local Means Denoising
        denoised = cv2.fastNlMeansDenoisingColored(
            image,
            None,
            h=strength,
            hColor=strength,
            templateWindowSize=7,
            searchWindowSize=21
        )
        
        return denoised
    
    def preprocess(self, image_path, apply_clahe=True, apply_denoising=False):
        """
        Complete preprocessing pipeline for a single image.
        
        Args:
            image_path (str): Path to input image
            apply_clahe (bool): Whether to apply CLAHE
            apply_denoising (bool): Whether to apply denoising
            
        Returns:
            tuple: (preprocessed_tensor, original_image)
                - preprocessed_tensor: PyTorch tensor ready for model input
                - original_image: Original numpy array for visualization
        """
        # Load image
        image = self.load_image(image_path)
        original_image = image.copy()
        
        # Apply CLAHE if requested
        if apply_clahe:
            image = self.apply_clahe(image)
        
        # Apply denoising if requested
        if apply_denoising:
            image = self.denoise(image)
        
        # Convert to PIL Image for transforms
        pil_image = Image.fromarray(image)
        
        # Apply transforms (resize, normalize)
        tensor = self.transform(pil_image)
        
        return tensor, original_image
    
    def preprocess_batch(self, image_paths, apply_clahe=True, apply_denoising=False):
        """
        Preprocess a batch of images.
        
        Args:
            image_paths (list): List of image file paths
            apply_clahe (bool): Whether to apply CLAHE
            apply_denoising (bool): Whether to apply denoising
            
        Returns:
            tuple: (batch_tensor, original_images)
                - batch_tensor: Batched PyTorch tensor
                - original_images: List of original numpy arrays
        """
        tensors = []
        originals = []
        
        for image_path in image_paths:
            tensor, original = self.preprocess(image_path, apply_clahe, apply_denoising)
            tensors.append(tensor)
            originals.append(original)
        
        # Stack tensors into batch
        batch_tensor = torch.stack(tensors)
        
        return batch_tensor, originals
    
    def save_preprocessed(self, tensor, output_path):
        """
        Save a preprocessed tensor as an image file.
        
        Args:
            tensor (torch.Tensor): Preprocessed image tensor
            output_path (str): Path to save the image
        """
        # Denormalize if normalization was applied
        if self.normalize:
            mean = torch.tensor(NORMALIZE_MEAN).view(3, 1, 1)
            std = torch.tensor(NORMALIZE_STD).view(3, 1, 1)
            tensor = tensor * std + mean
        
        # Convert to numpy and transpose
        image = tensor.cpu().numpy().transpose(1, 2, 0)
        
        # Clip values to [0, 1] and convert to [0, 255]
        image = np.clip(image, 0, 1) * 255
        image = image.astype(np.uint8)
        
        # Convert RGB to BGR for OpenCV
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        # Save image
        cv2.imwrite(str(output_path), image_bgr)


class VideoPreprocessor:
    """
    Preprocesses medical videos for analysis.
    Extracts frames and applies preprocessing to each frame.
    """
    
    def __init__(self, frame_skip=1):
        """
        Initialize video preprocessor.
        
        Args:
            frame_skip (int): Process every Nth frame (1 = all frames)
        """
        self.frame_skip = frame_skip
        self.image_preprocessor = MedicalImagePreprocessor()
    
    def extract_frames(self, video_path, max_frames=None):
        """
        Extract frames from a video file.
        
        Args:
            video_path (str): Path to video file
            max_frames (int): Maximum number of frames to extract (None = all)
            
        Returns:
            list: List of extracted frames as numpy arrays
        """
        cap = cv2.VideoCapture(str(video_path))
        frames = []
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                break
            
            # Skip frames based on frame_skip parameter
            if frame_count % self.frame_skip == 0:
                # Convert BGR to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame_rgb)
                
                if max_frames and len(frames) >= max_frames:
                    break
            
            frame_count += 1
        
        cap.release()
        
        return frames
    
    def preprocess_video(self, video_path, apply_clahe=True, apply_denoising=False, max_frames=None):
        """
        Preprocess all frames from a video.
        
        Args:
            video_path (str): Path to video file
            apply_clahe (bool): Whether to apply CLAHE
            apply_denoising (bool): Whether to apply denoising
            max_frames (int): Maximum frames to process
            
        Returns:
            tuple: (tensors, original_frames)
                - tensors: List of preprocessed tensors
                - original_frames: List of original frames
        """
        frames = self.extract_frames(video_path, max_frames)
        
        tensors = []
        for frame in frames:
            # Convert frame to PIL image
            pil_image = Image.fromarray(frame)
            
            # Apply preprocessing
            if apply_clahe:
                frame = self.image_preprocessor.apply_clahe(frame)
            
            if apply_denoising:
                frame = self.image_preprocessor.denoise(frame)
            
            # Convert to tensor
            pil_image = Image.fromarray(frame)
            tensor = self.image_preprocessor.transform(pil_image)
            tensors.append(tensor)
        
        return tensors, frames


if __name__ == "__main__":
    """
    Example usage and testing of preprocessing module.
    """
    print("Medical Image Preprocessing Module")
    print("=" * 50)
    
    # Create preprocessor instance
    preprocessor = MedicalImagePreprocessor()
    
    print("Preprocessor initialized successfully!")
    print(f"Target size: {IMAGE_SIZE}")
    print(f"Normalization: Enabled")
    print(f"Mean: {NORMALIZE_MEAN}")
    print(f"Std: {NORMALIZE_STD}")

