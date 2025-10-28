"""
Segmentation module using U-Net architecture.
Segments affected regions (lesions, tumors, etc.) in medical images.
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))
from config.config import *


class MedicalSegmentationModel:
    """
    Performs semantic segmentation on medical images using U-Net.
    Identifies and segments regions of interest (anomalies, lesions, etc.).
    """
    
    def __init__(self, model_path=None):
        """
        Initialize the segmentation model.
        
        Args:
            model_path (str): Path to trained model weights.
                            If None, initializes with ImageNet pretrained encoder.
        """
        # Initialize U-Net model with pretrained encoder
        self.model = smp.Unet(
            encoder_name=SEGMENTATION_MODEL_ENCODER,
            encoder_weights=SEGMENTATION_MODEL_ENCODER_WEIGHTS,
            in_channels=SEGMENTATION_INPUT_CHANNELS,
            classes=SEGMENTATION_OUTPUT_CLASSES,
            activation=None  # We'll apply sigmoid/softmax manually
        )
        
        # Set device
        self.device = DEVICE if torch.cuda.is_available() else 'cpu'
        self.model.to(self.device)
        
        # Load custom weights if provided
        if model_path and Path(model_path).exists():
            checkpoint = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint)
            print(f"Loaded trained segmentation model from {model_path}")
        else:
            print(f"Initialized U-Net with {SEGMENTATION_MODEL_ENCODER} encoder (ImageNet weights)")
        
        self.model.eval()
        print(f"Segmentation model running on: {self.device}")
    
    def segment(self, image_tensor, threshold=SEGMENTATION_THRESHOLD):
        """
        Segment an image to identify affected regions.
        
        Args:
            image_tensor (torch.Tensor): Preprocessed image tensor [C, H, W] or [B, C, H, W]
            threshold (float): Threshold for binary segmentation (0-1)
            
        Returns:
            dict: Segmentation results containing:
                - mask: Binary segmentation mask (numpy array)
                - probability_map: Raw probability map before thresholding
                - segmented_area: Total area of segmented region in pixels
                - area_percentage: Percentage of image covered by segmentation
                - contours: List of contours for each segmented region
        """
        # Ensure batch dimension exists
        if image_tensor.dim() == 3:
            image_tensor = image_tensor.unsqueeze(0)
        
        # Move to device
        image_tensor = image_tensor.to(self.device)
        
        # Run inference
        with torch.no_grad():
            logits = self.model(image_tensor)
            
            # Apply sigmoid for binary segmentation or softmax for multi-class
            if SEGMENTATION_OUTPUT_CLASSES == 1:
                probs = torch.sigmoid(logits)
            else:
                probs = torch.softmax(logits, dim=1)
                # For binary case with 2 classes, take the positive class
                if SEGMENTATION_OUTPUT_CLASSES == 2:
                    probs = probs[:, 1:2, :, :]
        
        # Move to CPU and convert to numpy
        prob_map = probs[0, 0].cpu().numpy()
        
        # Apply threshold to create binary mask
        binary_mask = (prob_map > threshold).astype(np.uint8)
        
        # Calculate segmentation statistics
        segmented_area = np.sum(binary_mask)
        total_area = binary_mask.shape[0] * binary_mask.shape[1]
        area_percentage = (segmented_area / total_area) * 100
        
        # Find contours of segmented regions
        contours, _ = cv2.findContours(
            binary_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        # Package results
        results = {
            'mask': binary_mask,
            'probability_map': prob_map,
            'segmented_area': int(segmented_area),
            'area_percentage': float(area_percentage),
            'contours': contours,
            'num_regions': len(contours)
        }
        
        return results
    
    def segment_batch(self, image_tensors, threshold=SEGMENTATION_THRESHOLD):
        """
        Segment multiple images.
        
        Args:
            image_tensors (torch.Tensor): Batch of image tensors [B, C, H, W]
            threshold (float): Threshold for binary segmentation
            
        Returns:
            list: List of segmentation results for each image
        """
        all_results = []
        
        for i in range(image_tensors.shape[0]):
            results = self.segment(image_tensors[i], threshold=threshold)
            all_results.append(results)
        
        return all_results
    
    def visualize_segmentation(self, original_image, segmentation_results, overlay_alpha=0.5):
        """
        Create visualization of segmentation overlaid on original image.
        
        Args:
            original_image (numpy.ndarray): Original image in RGB format
            segmentation_results (dict): Results from segment()
            overlay_alpha (float): Transparency of overlay (0-1)
            
        Returns:
            numpy.ndarray: Visualized image with segmentation overlay
        """
        mask = segmentation_results['mask']
        
        # Resize mask to match original image size if needed
        if mask.shape != original_image.shape[:2]:
            mask = cv2.resize(
                mask,
                (original_image.shape[1], original_image.shape[0]),
                interpolation=cv2.INTER_NEAREST
            )
        
        # Create colored overlay (red for segmented regions)
        overlay = original_image.copy()
        overlay[mask == 1] = [255, 0, 0]  # Red in RGB
        
        # Blend original and overlay
        blended = cv2.addWeighted(original_image, 1 - overlay_alpha, overlay, overlay_alpha, 0)
        
        # Draw contours
        contours = segmentation_results['contours']
        if contours:
            # Resize contours if needed
            if mask.shape != original_image.shape[:2]:
                scale_x = original_image.shape[1] / segmentation_results['mask'].shape[1]
                scale_y = original_image.shape[0] / segmentation_results['mask'].shape[0]
                contours = [cnt * [scale_x, scale_y] for cnt in contours]
                contours = [cnt.astype(np.int32) for cnt in contours]
            
            cv2.drawContours(blended, contours, -1, (0, 255, 0), 2)  # Green contours
        
        return blended
    
    def visualize_probability_map(self, segmentation_results):
        """
        Create heatmap visualization of probability map.
        
        Args:
            segmentation_results (dict): Results from segment()
            
        Returns:
            numpy.ndarray: Colored heatmap of probabilities
        """
        prob_map = segmentation_results['probability_map']
        
        # Normalize to 0-255
        prob_map_normalized = (prob_map * 255).astype(np.uint8)
        
        # Apply colormap
        heatmap = cv2.applyColorMap(prob_map_normalized, cv2.COLORMAP_JET)
        
        # Convert BGR to RGB
        heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        return heatmap_rgb
    
    def get_region_properties(self, segmentation_results):
        """
        Calculate properties of each segmented region.
        
        Args:
            segmentation_results (dict): Results from segment()
            
        Returns:
            list: List of dictionaries containing properties for each region:
                - area: Area in pixels
                - perimeter: Perimeter length
                - centroid: Center point (x, y)
                - bounding_box: (x, y, w, h)
        """
        contours = segmentation_results['contours']
        
        regions = []
        for contour in contours:
            # Calculate area
            area = cv2.contourArea(contour)
            
            # Calculate perimeter
            perimeter = cv2.arcLength(contour, True)
            
            # Calculate moments for centroid
            M = cv2.moments(contour)
            if M['m00'] != 0:
                cx = int(M['m10'] / M['m00'])
                cy = int(M['m01'] / M['m00'])
            else:
                cx, cy = 0, 0
            
            # Get bounding box
            x, y, w, h = cv2.boundingRect(contour)
            
            region_props = {
                'area': float(area),
                'perimeter': float(perimeter),
                'centroid': (cx, cy),
                'bounding_box': (x, y, w, h)
            }
            
            regions.append(region_props)
        
        return regions
    
    def get_segmentation_summary(self, segmentation_results):
        """
        Get human-readable summary of segmentation results.
        
        Args:
            segmentation_results (dict): Results from segment()
            
        Returns:
            str: Summary text
        """
        area_pct = segmentation_results['area_percentage']
        num_regions = segmentation_results['num_regions']
        
        if num_regions == 0:
            return "No affected regions detected in segmentation."
        
        summary = f"Segmentation Analysis:\n"
        summary += f"  - Affected area: {area_pct:.2f}% of image\n"
        summary += f"  - Number of distinct regions: {num_regions}\n"
        summary += f"  - Total pixels affected: {segmentation_results['segmented_area']}\n"
        
        # Add individual region information
        region_props = self.get_region_properties(segmentation_results)
        if region_props:
            summary += f"\nIndividual region details:\n"
            for i, props in enumerate(region_props, 1):
                summary += f"  Region {i}: {props['area']:.0f} pixels, "
                summary += f"centroid at {props['centroid']}\n"
        
        return summary
    
    def save_mask(self, mask, output_path):
        """
        Save segmentation mask to file.
        
        Args:
            mask (numpy.ndarray): Binary mask
            output_path (str): Path to save the mask
        """
        # Convert to 0-255 range
        mask_image = (mask * 255).astype(np.uint8)
        cv2.imwrite(str(output_path), mask_image)
        print(f"Saved segmentation mask to {output_path}")


if __name__ == "__main__":
    """
    Example usage and testing of segmentation module.
    """
    print("Medical Image Segmentation Module (U-Net)")
    print("=" * 50)
    
    # Create segmentation model instance
    print("Initializing segmentation model...")
    segmenter = MedicalSegmentationModel()
    
    print(f"Encoder: {SEGMENTATION_MODEL_ENCODER}")
    print(f"Output classes: {SEGMENTATION_OUTPUT_CLASSES}")
    print(f"Segmentation threshold: {SEGMENTATION_THRESHOLD}")
    print("\nSegmentation model ready for inference!")

