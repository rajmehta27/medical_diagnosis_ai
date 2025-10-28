"""
Explainability module for generating visual explanations of model predictions.
Uses Grad-CAM and LIME to highlight important regions in medical images.
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus, ScoreCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))
from config.config import *


class ExplainabilityGenerator:
    """
    Generates visual explanations for model predictions using Grad-CAM.
    Helps identify which regions of the image influenced the model's decision.
    """
    
    def __init__(self, model, target_layers=None, method='gradcam'):
        """
        Initialize the explainability generator.
        
        Args:
            model (torch.nn.Module): The trained model to explain
            target_layers (list): List of target layers for CAM generation.
                                If None, uses default based on model architecture.
            method (str): CAM method to use ('gradcam', 'gradcam++', 'scorecam')
        """
        self.model = model
        self.device = next(model.parameters()).device
        
        # Automatically detect target layers if not provided
        if target_layers is None:
            target_layers = self._detect_target_layers()
        
        self.target_layers = target_layers
        
        # Initialize CAM method
        cam_methods = {
            'gradcam': GradCAM,
            'gradcam++': GradCAMPlusPlus,
            'scorecam': ScoreCAM
        }
        
        if method.lower() not in cam_methods:
            print(f"Unknown method '{method}', defaulting to 'gradcam'")
            method = 'gradcam'
        
        self.cam = cam_methods[method.lower()](
            model=model,
            target_layers=target_layers,
            use_cuda=torch.cuda.is_available()
        )
        
        print(f"Initialized {method} explainability generator")
        print(f"Target layers: {[layer.__class__.__name__ for layer in target_layers]}")
    
    def _detect_target_layers(self):
        """
        Automatically detect suitable target layers for CAM.
        
        Returns:
            list: List of target layers
        """
        # Try to find the last convolutional layer
        target_layers = []
        
        # Common patterns for finding last conv layer
        if hasattr(self.model, 'layer4'):  # ResNet-style
            target_layers = [self.model.layer4[-1]]
        elif hasattr(self.model, 'features'):  # VGG/EfficientNet style
            # Find last conv layer in features
            for module in reversed(list(self.model.features.modules())):
                if isinstance(module, torch.nn.Conv2d):
                    target_layers = [module]
                    break
        elif hasattr(self.model, 'blocks'):  # EfficientNet from timm
            target_layers = [self.model.blocks[-1]]
        
        if not target_layers:
            # Fallback: find any conv2d layer
            for module in reversed(list(self.model.modules())):
                if isinstance(module, torch.nn.Conv2d):
                    target_layers = [module]
                    break
        
        if not target_layers:
            raise ValueError("Could not automatically detect target layers. Please specify manually.")
        
        return target_layers
    
    def generate_gradcam(self, image_tensor, target_class=None, original_image=None):
        """
        Generate Grad-CAM heatmap for an image.
        
        Args:
            image_tensor (torch.Tensor): Preprocessed image tensor [C, H, W] or [B, C, H, W]
            target_class (int): Target class index for CAM generation.
                              If None, uses predicted class.
            original_image (numpy.ndarray): Original image for overlay (RGB, 0-255).
                                          If None, uses normalized tensor.
            
        Returns:
            dict: Results containing:
                - heatmap: Raw CAM heatmap (0-1)
                - visualization: CAM overlaid on original image
                - target_class: Class used for CAM generation
        """
        # Ensure batch dimension
        if image_tensor.dim() == 3:
            image_tensor = image_tensor.unsqueeze(0)
        
        image_tensor = image_tensor.to(self.device)
        
        # Set up targets for CAM
        targets = None
        if target_class is not None:
            targets = [ClassifierOutputTarget(target_class)]
        
        # Generate CAM
        grayscale_cam = self.cam(input_tensor=image_tensor, targets=targets)
        grayscale_cam = grayscale_cam[0, :]  # Get first image in batch
        
        # Prepare image for visualization
        if original_image is not None:
            # Use provided original image
            vis_image = original_image.copy()
            if vis_image.max() > 1.0:  # Convert to 0-1 range
                vis_image = vis_image / 255.0
        else:
            # Denormalize tensor
            img = image_tensor[0].cpu().numpy().transpose(1, 2, 0)
            mean = np.array(NORMALIZE_MEAN)
            std = np.array(NORMALIZE_STD)
            vis_image = img * std + mean
            vis_image = np.clip(vis_image, 0, 1)
        
        # Resize heatmap to match image size if needed
        if grayscale_cam.shape != vis_image.shape[:2]:
            grayscale_cam = cv2.resize(
                grayscale_cam,
                (vis_image.shape[1], vis_image.shape[0])
            )
        
        # Create visualization with CAM overlay
        visualization = show_cam_on_image(
            vis_image,
            grayscale_cam,
            use_rgb=True,
            image_weight=1 - GRADCAM_ALPHA
        )
        
        results = {
            'heatmap': grayscale_cam,
            'visualization': visualization,
            'target_class': target_class
        }
        
        return results
    
    def generate_batch_gradcam(self, image_tensors, target_classes=None, original_images=None):
        """
        Generate Grad-CAM for multiple images.
        
        Args:
            image_tensors (torch.Tensor): Batch of image tensors [B, C, H, W]
            target_classes (list): List of target class indices
            original_images (list): List of original images
            
        Returns:
            list: List of CAM results for each image
        """
        all_results = []
        
        for i in range(image_tensors.shape[0]):
            target_class = target_classes[i] if target_classes else None
            original_img = original_images[i] if original_images else None
            
            results = self.generate_gradcam(
                image_tensors[i],
                target_class=target_class,
                original_image=original_img
            )
            all_results.append(results)
        
        return all_results
    
    def get_important_regions(self, heatmap, threshold=0.5):
        """
        Extract bounding boxes of important regions from heatmap.
        
        Args:
            heatmap (numpy.ndarray): Grad-CAM heatmap (0-1)
            threshold (float): Threshold for importance (0-1)
            
        Returns:
            list: List of bounding boxes [(x, y, w, h), ...]
        """
        # Threshold heatmap
        binary_mask = (heatmap > threshold).astype(np.uint8)
        
        # Find contours
        contours, _ = cv2.findContours(
            binary_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        # Get bounding boxes
        bounding_boxes = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            bounding_boxes.append((x, y, w, h))
        
        return bounding_boxes
    
    def visualize_with_boxes(self, image, heatmap, threshold=0.5):
        """
        Visualize image with bounding boxes around important regions.
        
        Args:
            image (numpy.ndarray): Original image (RGB)
            heatmap (numpy.ndarray): Grad-CAM heatmap
            threshold (float): Threshold for importance
            
        Returns:
            numpy.ndarray: Image with bounding boxes drawn
        """
        vis_image = image.copy()
        if vis_image.max() <= 1.0:
            vis_image = (vis_image * 255).astype(np.uint8)
        
        # Get bounding boxes
        boxes = self.get_important_regions(heatmap, threshold)
        
        # Draw boxes
        for (x, y, w, h) in boxes:
            cv2.rectangle(vis_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        return vis_image
    
    def create_heatmap_colormap(self, heatmap):
        """
        Create colored heatmap visualization.
        
        Args:
            heatmap (numpy.ndarray): Grad-CAM heatmap (0-1)
            
        Returns:
            numpy.ndarray: Colored heatmap (RGB)
        """
        # Convert to 0-255
        heatmap_uint8 = (heatmap * 255).astype(np.uint8)
        
        # Apply colormap
        colored_heatmap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        
        # Convert BGR to RGB
        colored_heatmap_rgb = cv2.cvtColor(colored_heatmap, cv2.COLOR_BGR2RGB)
        
        return colored_heatmap_rgb
    
    def generate_multi_scale_cam(self, image_tensor, target_class=None, scales=[0.5, 1.0, 1.5]):
        """
        Generate Grad-CAM at multiple scales for more robust explanations.
        
        Args:
            image_tensor (torch.Tensor): Input image tensor
            target_class (int): Target class for CAM
            scales (list): List of scale factors
            
        Returns:
            dict: Multi-scale CAM results
        """
        cams = []
        
        for scale in scales:
            # Resize image
            if scale != 1.0:
                _, _, h, w = image_tensor.shape if image_tensor.dim() == 4 else (1, *image_tensor.shape)
                new_h, new_w = int(h * scale), int(w * scale)
                scaled_tensor = F.interpolate(
                    image_tensor.unsqueeze(0) if image_tensor.dim() == 3 else image_tensor,
                    size=(new_h, new_w),
                    mode='bilinear',
                    align_corners=False
                )
            else:
                scaled_tensor = image_tensor
            
            # Generate CAM
            results = self.generate_gradcam(scaled_tensor, target_class=target_class)
            cams.append(results['heatmap'])
        
        # Average CAMs
        # Resize all to original size first
        original_size = cams[scales.index(1.0)].shape
        resized_cams = [
            cv2.resize(cam, (original_size[1], original_size[0]))
            for cam in cams
        ]
        
        averaged_cam = np.mean(resized_cams, axis=0)
        
        return {
            'individual_cams': cams,
            'averaged_cam': averaged_cam,
            'scales': scales
        }
    
    def get_explanation_summary(self, gradcam_results, classification_results):
        """
        Generate textual explanation based on Grad-CAM results.
        
        Args:
            gradcam_results (dict): Results from generate_gradcam()
            classification_results (dict): Classification results
            
        Returns:
            str: Human-readable explanation
        """
        predicted_class = classification_results['predicted_class_name']
        confidence = classification_results['confidence']
        
        heatmap = gradcam_results['heatmap']
        
        # Calculate statistics
        max_activation = np.max(heatmap)
        mean_activation = np.mean(heatmap)
        high_activation_percentage = np.sum(heatmap > 0.5) / heatmap.size * 100
        
        summary = f"Explanation for '{predicted_class}' prediction (confidence: {confidence:.4f}):\n\n"
        summary += f"Visual Attention Analysis:\n"
        summary += f"  - Maximum activation: {max_activation:.4f}\n"
        summary += f"  - Average activation: {mean_activation:.4f}\n"
        summary += f"  - High-importance region coverage: {high_activation_percentage:.2f}%\n\n"
        
        # Interpret activation patterns
        if high_activation_percentage > 20:
            summary += "  The model focused on multiple regions distributed across the image.\n"
        elif high_activation_percentage > 10:
            summary += "  The model focused on specific localized regions.\n"
        else:
            summary += "  The model showed diffuse attention with no strong focal points.\n"
        
        return summary
    
    def save_visualization(self, visualization, output_path):
        """
        Save visualization to file.
        
        Args:
            visualization (numpy.ndarray): Visualization image
            output_path (str): Path to save
        """
        # Convert RGB to BGR for OpenCV
        if visualization.max() <= 1.0:
            visualization = (visualization * 255).astype(np.uint8)
        
        vis_bgr = cv2.cvtColor(visualization, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(output_path), vis_bgr)
        print(f"Saved explainability visualization to {output_path}")


if __name__ == "__main__":
    """
    Example usage and testing of explainability module.
    """
    print("Medical AI Explainability Module (Grad-CAM)")
    print("=" * 50)
    print("This module requires a trained model to generate explanations.")
    print("Use it in conjunction with the classification module.")

