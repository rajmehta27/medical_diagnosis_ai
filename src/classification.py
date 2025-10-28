"""
Disease classification module using EfficientNet/Vision Transformer.
Classifies medical conditions from preprocessed images.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import numpy as np
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))
from config.config import *


class DiseaseClassifier:
    """
    Classifies diseases from medical images using pretrained deep learning models.
    Supports EfficientNet, Vision Transformer, and other architectures from timm library.
    """
    
    def __init__(self, model_path=None, num_classes=NUM_DISEASE_CLASSES):
        """
        Initialize the disease classification model.
        
        Args:
            model_path (str): Path to trained model weights.
                            If None, uses pretrained ImageNet weights.
            num_classes (int): Number of disease classes to predict
        """
        self.num_classes = num_classes
        
        # Load pretrained model from timm
        self.model = timm.create_model(
            CLASSIFICATION_MODEL_NAME,
            pretrained=True if model_path is None else False,
            num_classes=num_classes
        )
        
        # Set device
        self.device = DEVICE if torch.cuda.is_available() else 'cpu'
        self.model.to(self.device)
        
        # Load custom weights if provided
        if model_path and Path(model_path).exists():
            checkpoint = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint)
            print(f"Loaded trained classification model from {model_path}")
        else:
            print(f"Initialized {CLASSIFICATION_MODEL_NAME} with ImageNet pretrained weights")
        
        self.model.eval()
        print(f"Classification model running on: {self.device}")
    
    def classify(self, image_tensor):
        """
        Classify a single image.
        
        Args:
            image_tensor (torch.Tensor): Preprocessed image tensor [C, H, W] or [B, C, H, W]
            
        Returns:
            dict: Classification results containing:
                - predicted_class_id: Index of predicted class
                - predicted_class_name: Name of predicted class
                - confidence: Confidence score for predicted class
                - all_probabilities: Probabilities for all classes
                - top_k_predictions: Top K predictions with probabilities
        """
        # Ensure batch dimension exists
        if image_tensor.dim() == 3:
            image_tensor = image_tensor.unsqueeze(0)
        
        # Move to device
        image_tensor = image_tensor.to(self.device)
        
        # Run inference
        with torch.no_grad():
            logits = self.model(image_tensor)
            probabilities = F.softmax(logits, dim=1)
        
        # Get predictions
        probs = probabilities[0].cpu().numpy()
        predicted_class_id = int(np.argmax(probs))
        confidence = float(probs[predicted_class_id])
        
        # Get predicted class name
        predicted_class_name = self._get_class_name(predicted_class_id)
        
        # Get top K predictions (default K=5 or num_classes if less)
        k = min(5, self.num_classes)
        top_k_indices = np.argsort(probs)[-k:][::-1]
        top_k_predictions = [
            {
                'class_id': int(idx),
                'class_name': self._get_class_name(int(idx)),
                'probability': float(probs[idx])
            }
            for idx in top_k_indices
        ]
        
        # Package results
        results = {
            'predicted_class_id': predicted_class_id,
            'predicted_class_name': predicted_class_name,
            'confidence': confidence,
            'all_probabilities': probs.tolist(),
            'top_k_predictions': top_k_predictions
        }
        
        return results
    
    def classify_batch(self, image_tensors):
        """
        Classify multiple images.
        
        Args:
            image_tensors (torch.Tensor): Batch of image tensors [B, C, H, W]
            
        Returns:
            list: List of classification results for each image
        """
        all_results = []
        
        for i in range(image_tensors.shape[0]):
            results = self.classify(image_tensors[i])
            all_results.append(results)
        
        return all_results
    
    def _get_class_name(self, class_id):
        """
        Get class name from class ID.
        
        Args:
            class_id (int): Class index
            
        Returns:
            str: Class name
        """
        if class_id < len(DISEASE_CLASSES):
            return DISEASE_CLASSES[class_id]
        else:
            return f"Class_{class_id}"
    
    def get_classification_summary(self, classification_results):
        """
        Get human-readable summary of classification results.
        
        Args:
            classification_results (dict): Results from classify()
            
        Returns:
            str: Summary text
        """
        pred_class = classification_results['predicted_class_name']
        confidence = classification_results['confidence']
        
        summary = f"Classification Results:\n"
        summary += f"  Primary Diagnosis: {pred_class}\n"
        summary += f"  Confidence: {confidence:.4f} ({confidence*100:.2f}%)\n"
        
        # Add interpretation based on confidence threshold
        if confidence >= CLASSIFICATION_THRESHOLD:
            summary += f"  Status: HIGH CONFIDENCE - Diagnosis reliable\n"
        elif confidence >= 0.5:
            summary += f"  Status: MODERATE CONFIDENCE - Further examination recommended\n"
        else:
            summary += f"  Status: LOW CONFIDENCE - Additional tests strongly recommended\n"
        
        # Add top predictions
        summary += f"\nTop Differential Diagnoses:\n"
        for i, pred in enumerate(classification_results['top_k_predictions'], 1):
            summary += f"  {i}. {pred['class_name']}: {pred['probability']:.4f}\n"
        
        return summary
    
    def is_high_confidence(self, classification_results):
        """
        Check if the classification has high confidence.
        
        Args:
            classification_results (dict): Results from classify()
            
        Returns:
            bool: True if confidence exceeds threshold
        """
        return classification_results['confidence'] >= CLASSIFICATION_THRESHOLD
    
    def get_prediction_distribution(self, classification_results):
        """
        Get visualization data for prediction distribution.
        
        Args:
            classification_results (dict): Results from classify()
            
        Returns:
            tuple: (class_names, probabilities) for plotting
        """
        all_probs = classification_results['all_probabilities']
        class_names = [self._get_class_name(i) for i in range(len(all_probs))]
        
        return class_names, all_probs
    
    def compare_predictions(self, results_list):
        """
        Compare predictions across multiple images (e.g., for temporal analysis).
        
        Args:
            results_list (list): List of classification results from multiple images
            
        Returns:
            dict: Comparison summary containing:
                - consistency: Whether all predictions are the same
                - most_common_prediction: Most frequently predicted class
                - confidence_trend: List of confidence scores over time
        """
        predicted_classes = [r['predicted_class_name'] for r in results_list]
        confidences = [r['confidence'] for r in results_list]
        
        # Check consistency
        unique_predictions = set(predicted_classes)
        is_consistent = len(unique_predictions) == 1
        
        # Find most common prediction
        from collections import Counter
        class_counts = Counter(predicted_classes)
        most_common_prediction = class_counts.most_common(1)[0][0]
        
        comparison = {
            'is_consistent': is_consistent,
            'most_common_prediction': most_common_prediction,
            'confidence_trend': confidences,
            'all_predictions': predicted_classes,
            'unique_predictions': list(unique_predictions)
        }
        
        return comparison
    
    def get_risk_assessment(self, classification_results):
        """
        Provide risk assessment based on classification results.
        
        Args:
            classification_results (dict): Results from classify()
            
        Returns:
            dict: Risk assessment containing:
                - risk_level: LOW, MODERATE, HIGH, or CRITICAL
                - recommendation: Suggested action
        """
        predicted_class = classification_results['predicted_class_name']
        confidence = classification_results['confidence']
        
        # Define high-risk conditions (customize based on your use case)
        high_risk_conditions = ['COVID-19', 'Lung Cancer', 'Tuberculosis']
        moderate_risk_conditions = ['Pneumonia']
        
        # Determine risk level
        if predicted_class in high_risk_conditions and confidence >= CLASSIFICATION_THRESHOLD:
            risk_level = "HIGH"
            recommendation = "Immediate medical attention required. Consult specialist."
        elif predicted_class in high_risk_conditions and confidence >= 0.5:
            risk_level = "MODERATE-HIGH"
            recommendation = "Further diagnostic tests recommended. Schedule appointment soon."
        elif predicted_class in moderate_risk_conditions and confidence >= CLASSIFICATION_THRESHOLD:
            risk_level = "MODERATE"
            recommendation = "Medical consultation advised. Monitor symptoms."
        elif predicted_class == "Normal" and confidence >= CLASSIFICATION_THRESHOLD:
            risk_level = "LOW"
            recommendation = "No immediate concerns detected. Continue routine checkups."
        else:
            risk_level = "UNCERTAIN"
            recommendation = "Inconclusive results. Additional imaging or tests needed."
        
        assessment = {
            'risk_level': risk_level,
            'recommendation': recommendation,
            'predicted_condition': predicted_class,
            'confidence': confidence
        }
        
        return assessment


if __name__ == "__main__":
    """
    Example usage and testing of classification module.
    """
    print("Medical Disease Classification Module")
    print("=" * 50)
    
    # Create classifier instance
    print("Initializing classifier...")
    classifier = DiseaseClassifier()
    
    print(f"Model architecture: {CLASSIFICATION_MODEL_NAME}")
    print(f"Number of disease classes: {NUM_DISEASE_CLASSES}")
    print(f"Disease classes: {DISEASE_CLASSES}")
    print(f"Classification threshold: {CLASSIFICATION_THRESHOLD}")
    print("\nClassifier ready for inference!")

