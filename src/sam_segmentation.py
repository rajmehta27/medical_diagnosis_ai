"""
SAM (Segment Anything Model) Segmentation Module.
Provides state-of-the-art segmentation using Meta's Segment Anything Model.
Adapted for medical imaging with prompt-based and automatic segmentation.
"""

import cv2
import numpy as np
import torch
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))
from config.config import *

try:
    from segment_anything import sam_model_registry, SamAutomaticMaskGenerator, SamPredictor
    SAM_AVAILABLE = True
except ImportError:
    SAM_AVAILABLE = False
    print("Warning: segment-anything not installed. SAM features will be disabled.")


class SAMSegmentation:
    """
    Advanced segmentation using Segment Anything Model (SAM).
    Supports both automatic mask generation and prompt-based segmentation.
    """
    
    def __init__(self, model_type="vit_b", checkpoint_path=None):
        """
        Initialize SAM model.
        
        Args:
            model_type (str): SAM model type - "vit_b", "vit_l", or "vit_h"
            checkpoint_path (str): Path to SAM checkpoint. If None, will look in models/pretrained/
        """
        if not SAM_AVAILABLE:
            raise ImportError("segment-anything package not installed. Run: pip install git+https://github.com/facebookresearch/segment-anything.git")
        
        # Set device
        self.device = DEVICE if torch.cuda.is_available() else 'cpu'
        
        # Default checkpoint paths
        if checkpoint_path is None:
            checkpoint_name = f"sam_{model_type}.pth"
            checkpoint_path = PRETRAINED_MODELS_DIR / checkpoint_name
        
        # Check if checkpoint exists
        if not Path(checkpoint_path).exists():
            print(f"⚠ SAM checkpoint not found at {checkpoint_path}")
            print(f"Please download from: https://github.com/facebookresearch/segment-anything#model-checkpoints")
            print(f"Place the checkpoint in: {PRETRAINED_MODELS_DIR}/")
            raise FileNotFoundError(f"SAM checkpoint not found: {checkpoint_path}")
        
        # Load SAM model
        print(f"Loading SAM model ({model_type})...")
        self.sam = sam_model_registry[model_type](checkpoint=str(checkpoint_path))
        self.sam.to(self.device)
        
        # Initialize automatic mask generator
        self.mask_generator = SamAutomaticMaskGenerator(
            model=self.sam,
            points_per_side=32,
            pred_iou_thresh=0.86,
            stability_score_thresh=0.92,
            crop_n_layers=1,
            crop_n_points_downscale_factor=2,
            min_mask_region_area=100,  # Requires at least 100 pixels
        )
        
        # Initialize predictor for prompt-based segmentation
        self.predictor = SamPredictor(self.sam)
        
        print(f"✓ SAM model loaded on {self.device}")
    
    def segment_automatic(self, image):
        """
        Automatic segmentation - generates all masks in the image.
        
        Args:
            image (numpy.ndarray): Input image in RGB format [H, W, 3]
            
        Returns:
            dict: Contains:
                - masks: List of mask dictionaries
                - combined_mask: Single mask combining all segments
                - num_segments: Number of detected segments
                - sorted_masks: Masks sorted by area (largest first)
        """
        # Generate masks
        masks = self.mask_generator.generate(image)
        
        # Sort masks by area (largest first)
        sorted_masks = sorted(masks, key=lambda x: x['area'], reverse=True)
        
        # Create combined mask
        if len(masks) > 0:
            combined_mask = np.zeros(image.shape[:2], dtype=np.uint8)
            for i, mask in enumerate(sorted_masks):
                combined_mask[mask['segmentation']] = i + 1
        else:
            combined_mask = np.zeros(image.shape[:2], dtype=np.uint8)
        
        results = {
            'masks': masks,
            'combined_mask': combined_mask,
            'num_segments': len(masks),
            'sorted_masks': sorted_masks
        }
        
        return results
    
    def segment_with_points(self, image, points, labels=None):
        """
        Prompt-based segmentation using point prompts.
        
        Args:
            image (numpy.ndarray): Input image in RGB format
            points (numpy.ndarray): Point coordinates [[x1, y1], [x2, y2], ...]
            labels (numpy.ndarray): Point labels (1=foreground, 0=background). If None, all treated as foreground.
            
        Returns:
            dict: Segmentation results with masks and scores
        """
        self.predictor.set_image(image)
        
        if labels is None:
            labels = np.ones(len(points), dtype=np.int32)
        
        masks, scores, logits = self.predictor.predict(
            point_coords=points,
            point_labels=labels,
            multimask_output=True
        )
        
        # Select best mask (highest score)
        best_idx = np.argmax(scores)
        
        results = {
            'mask': masks[best_idx],
            'all_masks': masks,
            'scores': scores,
            'best_score': scores[best_idx],
            'logits': logits
        }
        
        return results
    
    def segment_with_box(self, image, box):
        """
        Prompt-based segmentation using bounding box.
        
        Args:
            image (numpy.ndarray): Input image in RGB format
            box (numpy.ndarray): Bounding box [x1, y1, x2, y2]
            
        Returns:
            dict: Segmentation results with mask and score
        """
        self.predictor.set_image(image)
        
        masks, scores, logits = self.predictor.predict(
            box=box,
            multimask_output=True
        )
        
        best_idx = np.argmax(scores)
        
        results = {
            'mask': masks[best_idx],
            'all_masks': masks,
            'scores': scores,
            'best_score': scores[best_idx]
        }
        
        return results
    
    def get_largest_segments(self, segmentation_results, top_k=3):
        """
        Get the K largest segments from automatic segmentation.
        Useful for focusing on main anatomical structures.
        
        Args:
            segmentation_results (dict): Results from segment_automatic()
            top_k (int): Number of largest segments to return
            
        Returns:
            list: Top K largest masks
        """
        sorted_masks = segmentation_results['sorted_masks']
        return sorted_masks[:top_k]
    
    def filter_masks_by_area(self, segmentation_results, min_area_ratio=0.01, max_area_ratio=0.5):
        """
        Filter masks by area ratio (relative to image size).
        Useful for removing noise and overly large masks.
        
        Args:
            segmentation_results (dict): Results from segment_automatic()
            min_area_ratio (float): Minimum area as fraction of image (0-1)
            max_area_ratio (float): Maximum area as fraction of image (0-1)
            
        Returns:
            list: Filtered masks
        """
        masks = segmentation_results['masks']
        
        if len(masks) == 0:
            return []
        
        # Calculate image area
        first_mask = masks[0]['segmentation']
        total_area = first_mask.shape[0] * first_mask.shape[1]
        
        # Filter by area
        filtered = []
        for mask in masks:
            area_ratio = mask['area'] / total_area
            if min_area_ratio <= area_ratio <= max_area_ratio:
                filtered.append(mask)
        
        return filtered
    
    def visualize_masks(self, image, segmentation_results, show_boundaries=True):
        """
        Visualize segmentation masks with different colors.
        
        Args:
            image (numpy.ndarray): Original image in RGB
            segmentation_results (dict): Results from segment_automatic()
            show_boundaries (bool): Whether to draw mask boundaries
            
        Returns:
            numpy.ndarray: Visualization image
        """
        sorted_masks = segmentation_results['sorted_masks']
        
        if len(sorted_masks) == 0:
            return image.copy()
        
        # Create visualization
        vis = image.copy()
        overlay = np.zeros_like(image)
        
        # Generate distinct colors for each mask
        np.random.seed(42)
        colors = np.random.randint(0, 255, size=(len(sorted_masks), 3), dtype=np.uint8)
        
        for idx, mask_data in enumerate(sorted_masks):
            mask = mask_data['segmentation']
            color = colors[idx]
            
            # Apply colored overlay
            overlay[mask] = color
            
            # Draw boundaries
            if show_boundaries:
                contours, _ = cv2.findContours(
                    mask.astype(np.uint8),
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE
                )
                cv2.drawContours(vis, contours, -1, (255, 255, 255), 2)
        
        # Blend overlay with original image
        alpha = 0.5
        vis = cv2.addWeighted(vis, 1 - alpha, overlay, alpha, 0)
        
        return vis
    
    def create_medical_mask(self, image, focus_center=True, min_area_ratio=0.05):
        """
        Create a medical-focused segmentation mask.
        Automatically identifies main anatomical structures.
        
        Args:
            image (numpy.ndarray): Input medical image
            focus_center (bool): Prioritize central regions (where pathology often appears)
            min_area_ratio (float): Minimum segment size relative to image
            
        Returns:
            dict: Medical segmentation results
        """
        # Run automatic segmentation
        results = self.segment_automatic(image)
        
        # Filter by area
        filtered_masks = self.filter_masks_by_area(
            results,
            min_area_ratio=min_area_ratio,
            max_area_ratio=0.7
        )
        
        if focus_center:
            # Score masks by centrality
            h, w = image.shape[:2]
            center_y, center_x = h // 2, w // 2
            
            scored_masks = []
            for mask_data in filtered_masks:
                mask = mask_data['segmentation']
                # Find mask centroid
                moments = cv2.moments(mask.astype(np.uint8))
                if moments['m00'] > 0:
                    cx = int(moments['m10'] / moments['m00'])
                    cy = int(moments['m01'] / moments['m00'])
                    
                    # Calculate distance from image center
                    dist = np.sqrt((cx - center_x)**2 + (cy - center_y)**2)
                    max_dist = np.sqrt(center_x**2 + center_y**2)
                    centrality_score = 1 - (dist / max_dist)
                    
                    mask_data['centrality_score'] = centrality_score
                    scored_masks.append(mask_data)
            
            # Sort by combination of area and centrality
            filtered_masks = sorted(
                scored_masks,
                key=lambda x: x['area'] * (1 + x.get('centrality_score', 0)),
                reverse=True
            )
        
        # Create combined mask from top segments
        combined = np.zeros(image.shape[:2], dtype=np.uint8)
        for i, mask_data in enumerate(filtered_masks[:5]):  # Top 5 segments
            combined[mask_data['segmentation']] = i + 1
        
        return {
            'filtered_masks': filtered_masks,
            'combined_mask': combined,
            'num_segments': len(filtered_masks),
            'top_segments': filtered_masks[:3]
        }


def download_sam_checkpoint(model_type="vit_b"):
    """
    Helper function to download SAM checkpoints.
    
    Args:
        model_type (str): Model type - "vit_b", "vit_l", or "vit_h"
    """
    urls = {
        "vit_b": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
        "vit_l": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth",
        "vit_h": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"
    }
    
    if model_type not in urls:
        print(f"Unknown model type: {model_type}")
        return
    
    url = urls[model_type]
    checkpoint_name = f"sam_{model_type}.pth"
    output_path = PRETRAINED_MODELS_DIR / checkpoint_name
    
    print(f"To download SAM checkpoint, run:")
    print(f"wget {url} -O {output_path}")
    print(f"\nOr use curl:")
    print(f"curl -L {url} -o {output_path}")

