"""
Anomaly detection module using YOLOv8.
Detects abnormal regions or objects in medical images.
"""

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))
from config.config import *


class AnomalyDetector:
    """
    Detects anomalies in medical images using YOLOv8 object detection.
    Can be used for detecting tumors, lesions, fractures, etc.
    """
    
    def __init__(self, model_path=None, confidence_threshold=DETECTION_CONFIDENCE_THRESHOLD):
        """
        Initialize the anomaly detector.
        
        Args:
            model_path (str): Path to custom trained YOLOv8 model. 
                            If None, uses pretrained model.
            confidence_threshold (float): Minimum confidence for detections (0-1)
        """
        self.confidence_threshold = confidence_threshold
        
        # Load YOLOv8 model
        if model_path and Path(model_path).exists():
            # Load custom trained model
            self.model = YOLO(model_path)
            print(f"Loaded custom model from {model_path}")
        else:
            # Load pretrained model (will download if not available)
            model_name = DETECTION_MODEL_NAME
            self.model = YOLO(model_name)
            print(f"Loaded pretrained model: {model_name}")
        
        # Set device (GPU if available)
        self.device = DEVICE if torch.cuda.is_available() else 'cpu'
        self.model.to(self.device)
        
        print(f"Detection model running on: {self.device}")
    
    def detect(self, image, visualize=False):
        """
        Detect anomalies in a single image.
        
        Args:
            image (numpy.ndarray or str): Input image array (RGB) or path to image
            visualize (bool): Whether to draw bounding boxes on image
            
        Returns:
            dict: Detection results containing:
                - boxes: List of bounding boxes [x1, y1, x2, y2]
                - confidences: Confidence scores for each detection
                - class_ids: Class IDs for each detection
                - class_names: Class names for each detection
                - annotated_image: Image with drawn bounding boxes (if visualize=True)
        """
        # If image is a path, load it
        if isinstance(image, (str, Path)):
            image = cv2.imread(str(image))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Run inference
        results = self.model.predict(
            image,
            conf=self.confidence_threshold,
            iou=DETECTION_IOU_THRESHOLD,
            max_det=DETECTION_MAX_DETECTIONS,
            verbose=False
        )
        
        # Extract detection information
        result = results[0]  # Get first result (single image)
        
        boxes = []
        confidences = []
        class_ids = []
        class_names = []
        
        if result.boxes is not None and len(result.boxes) > 0:
            for box in result.boxes:
                # Extract box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                boxes.append([int(x1), int(y1), int(x2), int(y2)])
                
                # Extract confidence
                conf = float(box.conf[0].cpu().numpy())
                confidences.append(conf)
                
                # Extract class information
                cls_id = int(box.cls[0].cpu().numpy())
                class_ids.append(cls_id)
                class_names.append(self.model.names[cls_id])
        
        # Prepare results dictionary
        detection_results = {
            'boxes': boxes,
            'confidences': confidences,
            'class_ids': class_ids,
            'class_names': class_names,
            'num_detections': len(boxes)
        }
        
        # Visualize if requested
        if visualize:
            annotated_image = self._draw_detections(image.copy(), detection_results)
            detection_results['annotated_image'] = annotated_image
        
        return detection_results
    
    def detect_batch(self, images, visualize=False):
        """
        Detect anomalies in multiple images.
        
        Args:
            images (list): List of image arrays or paths
            visualize (bool): Whether to draw bounding boxes
            
        Returns:
            list: List of detection results for each image
        """
        all_results = []
        
        for image in images:
            results = self.detect(image, visualize=visualize)
            all_results.append(results)
        
        return all_results
    
    def _draw_detections(self, image, detection_results):
        """
        Draw bounding boxes and labels on image.
        
        Args:
            image (numpy.ndarray): Input image
            detection_results (dict): Detection results from detect()
            
        Returns:
            numpy.ndarray: Annotated image
        """
        boxes = detection_results['boxes']
        confidences = detection_results['confidences']
        class_names = detection_results['class_names']
        
        for box, conf, class_name in zip(boxes, confidences, class_names):
            x1, y1, x2, y2 = box
            
            # Draw bounding box
            color = (255, 0, 0)  # Red in RGB
            thickness = 2
            cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
            
            # Create label with class name and confidence
            label = f"{class_name}: {conf:.2f}"
            
            # Calculate label size for background
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            font_thickness = 2
            (label_width, label_height), baseline = cv2.getTextSize(
                label, font, font_scale, font_thickness
            )
            
            # Draw label background
            cv2.rectangle(
                image,
                (x1, y1 - label_height - baseline - 5),
                (x1 + label_width, y1),
                color,
                -1
            )
            
            # Draw label text
            cv2.putText(
                image,
                label,
                (x1, y1 - baseline - 5),
                font,
                font_scale,
                (255, 255, 255),  # White text
                font_thickness
            )
        
        return image
    
    def get_detection_summary(self, detection_results):
        """
        Get a human-readable summary of detection results.
        
        Args:
            detection_results (dict): Detection results from detect()
            
        Returns:
            str: Summary text
        """
        num_detections = detection_results['num_detections']
        
        if num_detections == 0:
            return "No anomalies detected."
        
        summary = f"Detected {num_detections} anomal{'y' if num_detections == 1 else 'ies'}:\n"
        
        for i, (class_name, conf) in enumerate(
            zip(detection_results['class_names'], detection_results['confidences']), 1
        ):
            summary += f"  {i}. {class_name} (confidence: {conf:.4f})\n"
        
        return summary
    
    def calculate_anomaly_coverage(self, detection_results, image_shape):
        """
        Calculate what percentage of the image is covered by detected anomalies.
        
        Args:
            detection_results (dict): Detection results from detect()
            image_shape (tuple): Shape of the image (height, width, channels)
            
        Returns:
            float: Percentage of image covered by anomalies (0-100)
        """
        if detection_results['num_detections'] == 0:
            return 0.0
        
        height, width = image_shape[:2]
        total_area = height * width
        
        # Calculate total area of all bounding boxes
        anomaly_area = 0
        for box in detection_results['boxes']:
            x1, y1, x2, y2 = box
            box_area = (x2 - x1) * (y2 - y1)
            anomaly_area += box_area
        
        # Calculate percentage
        coverage_percent = (anomaly_area / total_area) * 100
        
        return coverage_percent
    
    def save_annotated_image(self, annotated_image, output_path):
        """
        Save annotated image to file.
        
        Args:
            annotated_image (numpy.ndarray): Annotated image
            output_path (str): Path to save the image
        """
        # Convert RGB to BGR for OpenCV
        image_bgr = cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(output_path), image_bgr)
        print(f"Saved annotated image to {output_path}")


if __name__ == "__main__":
    """
    Example usage and testing of detection module.
    """
    print("Medical Anomaly Detection Module (YOLOv8)")
    print("=" * 50)
    
    # Create detector instance
    print("Initializing detector...")
    detector = AnomalyDetector()
    
    print(f"Confidence threshold: {DETECTION_CONFIDENCE_THRESHOLD}")
    print(f"IOU threshold: {DETECTION_IOU_THRESHOLD}")
    print("\nDetector ready for inference!")

