"""
Uncertainty Quantification Module.
Provides confidence estimation using Monte Carlo Dropout and ensemble methods.
Critical for medical applications where prediction confidence matters.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))
from config.config import *


class UncertaintyQuantifier:
    """
    Quantifies prediction uncertainty using various methods.
    Helps identify when the model is uncertain and needs expert review.
    """
    
    def __init__(self, model, method='mc_dropout', n_iterations=30):
        """
        Initialize uncertainty quantifier.
        
        Args:
            model (nn.Module): PyTorch model to analyze
            method (str): Uncertainty method - 'mc_dropout', 'ensemble', or 'both'
            n_iterations (int): Number of forward passes for MC Dropout
        """
        self.model = model
        self.method = method
        self.n_iterations = n_iterations
        self.device = DEVICE if torch.cuda.is_available() else 'cpu'
        
        print(f"Uncertainty quantification: {method} ({n_iterations} iterations)")
    
    def enable_dropout(self):
        """Enable dropout layers during inference for MC Dropout."""
        for module in self.model.modules():
            if isinstance(module, nn.Dropout):
                module.train()
    
    def mc_dropout_predict(self, image_tensor):
        """
        Monte Carlo Dropout prediction.
        Runs multiple forward passes with dropout enabled to estimate uncertainty.
        
        Args:
            image_tensor (torch.Tensor): Input image tensor [C, H, W] or [B, C, H, W]
            
        Returns:
            dict: Contains:
                - mean_prediction: Average prediction across iterations
                - std_prediction: Standard deviation (uncertainty measure)
                - all_predictions: All individual predictions
                - entropy: Predictive entropy
                - confidence_interval: 95% confidence interval
        """
        # Ensure batch dimension
        if image_tensor.dim() == 3:
            image_tensor = image_tensor.unsqueeze(0)
        
        image_tensor = image_tensor.to(self.device)
        
        # Enable dropout
        self.enable_dropout()
        
        # Run multiple forward passes
        predictions = []
        with torch.no_grad():
            for _ in range(self.n_iterations):
                output = self.model(image_tensor)
                
                # Apply softmax to get probabilities
                if output.dim() > 1 and output.shape[1] > 1:
                    probs = F.softmax(output, dim=1)
                else:
                    probs = torch.sigmoid(output)
                
                predictions.append(probs.cpu().numpy())
        
        # Return model to eval mode
        self.model.eval()
        
        # Stack predictions
        predictions = np.array(predictions)  # Shape: [n_iterations, batch_size, n_classes]
        
        # Calculate statistics
        mean_pred = np.mean(predictions, axis=0)
        std_pred = np.std(predictions, axis=0)
        
        # Calculate predictive entropy
        epsilon = 1e-10
        entropy = -np.sum(mean_pred * np.log(mean_pred + epsilon), axis=-1)
        
        # Calculate 95% confidence intervals
        ci_lower = np.percentile(predictions, 2.5, axis=0)
        ci_upper = np.percentile(predictions, 97.5, axis=0)
        
        results = {
            'mean_prediction': mean_pred[0],
            'std_prediction': std_pred[0],
            'all_predictions': predictions[:, 0, :],
            'entropy': entropy[0],
            'confidence_interval': {
                'lower': ci_lower[0],
                'upper': ci_upper[0]
            }
        }
        
        return results
    
    def get_prediction_confidence(self, uncertainty_results):
        """
        Get overall confidence score and quality assessment.
        
        Args:
            uncertainty_results (dict): Results from mc_dropout_predict()
            
        Returns:
            dict: Confidence metrics and interpretation
        """
        mean_pred = uncertainty_results['mean_prediction']
        std_pred = uncertainty_results['std_prediction']
        entropy = uncertainty_results['entropy']
        
        # Get predicted class
        predicted_class = np.argmax(mean_pred)
        predicted_prob = mean_pred[predicted_class]
        predicted_std = std_pred[predicted_class]
        
        # Calculate coefficient of variation (relative uncertainty)
        cv = predicted_std / (predicted_prob + 1e-10)
        
        # Determine confidence level
        if cv < 0.1 and predicted_prob > 0.8:
            confidence_level = "HIGH"
            recommendation = "Model is confident. Safe for automated decision."
        elif cv < 0.2 and predicted_prob > 0.6:
            confidence_level = "MEDIUM"
            recommendation = "Moderate confidence. Consider expert review."
        else:
            confidence_level = "LOW"
            recommendation = "Low confidence. Expert review strongly recommended."
        
        # Calculate epistemic uncertainty (model uncertainty) vs aleatoric (data uncertainty)
        # Approximate: high std with low entropy suggests epistemic uncertainty
        if predicted_std > 0.15 and entropy < 1.0:
            uncertainty_type = "EPISTEMIC (Model Uncertainty)"
            advice = "Model needs more training data for this type of case."
        elif entropy > 1.5:
            uncertainty_type = "ALEATORIC (Data Uncertainty)"
            advice = "Image may be ambiguous or low quality."
        else:
            uncertainty_type = "MIXED"
            advice = "Multiple sources of uncertainty present."
        
        return {
            'predicted_class': int(predicted_class),
            'predicted_probability': float(predicted_prob),
            'uncertainty_std': float(predicted_std),
            'coefficient_of_variation': float(cv),
            'entropy': float(entropy),
            'confidence_level': confidence_level,
            'uncertainty_type': uncertainty_type,
            'recommendation': recommendation,
            'advice': advice
        }
    
    def visualize_uncertainty_distribution(self, uncertainty_results, class_names=None):
        """
        Create visualization data for uncertainty distribution.
        
        Args:
            uncertainty_results (dict): Results from mc_dropout_predict()
            class_names (list): List of class names
            
        Returns:
            dict: Visualization data
        """
        all_preds = uncertainty_results['all_predictions']
        mean_pred = uncertainty_results['mean_prediction']
        ci = uncertainty_results['confidence_interval']
        
        if class_names is None:
            class_names = [f"Class {i}" for i in range(len(mean_pred))]
        
        # Prepare data for each class
        class_distributions = {}
        for i, class_name in enumerate(class_names):
            class_distributions[class_name] = {
                'mean': float(mean_pred[i]),
                'std': float(np.std(all_preds[:, i])),
                'min': float(np.min(all_preds[:, i])),
                'max': float(np.max(all_preds[:, i])),
                'ci_lower': float(ci['lower'][i]),
                'ci_upper': float(ci['upper'][i]),
                'samples': all_preds[:, i].tolist()
            }
        
        return class_distributions
    
    def segment_uncertainty_map(self, image_tensor, segmentation_model):
        """
        Generate pixel-wise uncertainty map for segmentation tasks.
        
        Args:
            image_tensor (torch.Tensor): Input image
            segmentation_model (nn.Module): Segmentation model
            
        Returns:
            dict: Uncertainty maps and statistics
        """
        if image_tensor.dim() == 3:
            image_tensor = image_tensor.unsqueeze(0)
        
        image_tensor = image_tensor.to(self.device)
        
        # Enable dropout in segmentation model
        for module in segmentation_model.modules():
            if isinstance(module, nn.Dropout):
                module.train()
        
        # Run multiple forward passes
        predictions = []
        with torch.no_grad():
            for _ in range(self.n_iterations):
                output = segmentation_model(image_tensor)
                
                if output.shape[1] == 1:
                    probs = torch.sigmoid(output)
                else:
                    probs = F.softmax(output, dim=1)
                    if output.shape[1] == 2:
                        probs = probs[:, 1:2, :, :]
                
                predictions.append(probs.cpu().numpy())
        
        segmentation_model.eval()
        
        # Stack predictions
        predictions = np.array(predictions)  # [n_iterations, B, C, H, W]
        
        # Calculate uncertainty metrics
        mean_map = np.mean(predictions, axis=0)[0, 0]
        std_map = np.std(predictions, axis=0)[0, 0]
        
        # Calculate entropy map
        epsilon = 1e-10
        p = mean_map
        entropy_map = -(p * np.log(p + epsilon) + (1 - p) * np.log(1 - p + epsilon))
        
        # Identify high uncertainty regions
        uncertainty_threshold = np.percentile(std_map, 75)
        high_uncertainty_mask = (std_map > uncertainty_threshold).astype(np.uint8)
        
        return {
            'mean_map': mean_map,
            'std_map': std_map,
            'entropy_map': entropy_map,
            'high_uncertainty_mask': high_uncertainty_mask,
            'mean_uncertainty': float(np.mean(std_map)),
            'max_uncertainty': float(np.max(std_map))
        }
    
    def detection_uncertainty(self, detection_results):
        """
        Analyze uncertainty in object detection results.
        
        Args:
            detection_results (dict): Detection results with confidences
            
        Returns:
            dict: Uncertainty analysis for detections
        """
        if 'confidences' not in detection_results:
            return None
        
        confidences = detection_results['confidences']
        
        if len(confidences) == 0:
            return {
                'num_detections': 0,
                'confidence_level': 'N/A',
                'recommendation': 'No detections found'
            }
        
        # Calculate statistics
        mean_conf = np.mean(confidences)
        min_conf = np.min(confidences)
        max_conf = np.max(confidences)
        std_conf = np.std(confidences)
        
        # Determine confidence level
        if min_conf > 0.7 and std_conf < 0.15:
            conf_level = "HIGH"
            recommendation = "All detections are confident"
        elif min_conf > 0.5 and mean_conf > 0.6:
            conf_level = "MEDIUM"
            recommendation = "Most detections are reliable"
        else:
            conf_level = "LOW"
            recommendation = "Some detections may be false positives"
        
        return {
            'num_detections': len(confidences),
            'mean_confidence': float(mean_conf),
            'min_confidence': float(min_conf),
            'max_confidence': float(max_conf),
            'std_confidence': float(std_conf),
            'confidence_level': conf_level,
            'recommendation': recommendation
        }


class EnsembleUncertainty:
    """
    Uncertainty quantification using model ensembles.
    Combines predictions from multiple models for robust uncertainty estimates.
    """
    
    def __init__(self, models):
        """
        Initialize ensemble.
        
        Args:
            models (list): List of PyTorch models
        """
        self.models = models
        self.device = DEVICE if torch.cuda.is_available() else 'cpu'
        
        # Move all models to device and set to eval
        for model in self.models:
            model.to(self.device)
            model.eval()
        
        print(f"Ensemble uncertainty with {len(models)} models")
    
    def predict_ensemble(self, image_tensor):
        """
        Get predictions from all models in ensemble.
        
        Args:
            image_tensor (torch.Tensor): Input image
            
        Returns:
            dict: Ensemble predictions and uncertainty
        """
        if image_tensor.dim() == 3:
            image_tensor = image_tensor.unsqueeze(0)
        
        image_tensor = image_tensor.to(self.device)
        
        # Get predictions from all models
        predictions = []
        with torch.no_grad():
            for model in self.models:
                output = model(image_tensor)
                
                if output.dim() > 1 and output.shape[1] > 1:
                    probs = F.softmax(output, dim=1)
                else:
                    probs = torch.sigmoid(output)
                
                predictions.append(probs.cpu().numpy())
        
        predictions = np.array(predictions)
        
        # Calculate statistics
        mean_pred = np.mean(predictions, axis=0)[0]
        std_pred = np.std(predictions, axis=0)[0]
        
        # Model disagreement (variance in predicted class)
        predicted_classes = np.argmax(predictions[:, 0, :], axis=1)
        unique_classes, counts = np.unique(predicted_classes, return_counts=True)
        agreement_ratio = np.max(counts) / len(self.models)
        
        return {
            'mean_prediction': mean_pred,
            'std_prediction': std_pred,
            'all_predictions': predictions[:, 0, :],
            'predicted_classes': predicted_classes,
            'agreement_ratio': float(agreement_ratio),
            'disagreement': 1 - agreement_ratio
        }


def calculate_calibration_error(predictions, true_labels, n_bins=10):
    """
    Calculate Expected Calibration Error (ECE).
    Measures how well predicted probabilities match actual accuracy.
    
    Args:
        predictions (np.ndarray): Predicted probabilities [N, C]
        true_labels (np.ndarray): True class labels [N]
        n_bins (int): Number of calibration bins
        
    Returns:
        float: Expected Calibration Error
    """
    confidences = np.max(predictions, axis=1)
    predicted_labels = np.argmax(predictions, axis=1)
    accuracies = (predicted_labels == true_labels).astype(float)
    
    bins = np.linspace(0, 1, n_bins + 1)
    bin_indices = np.digitize(confidences, bins) - 1
    
    ece = 0
    for i in range(n_bins):
        mask = bin_indices == i
        if np.sum(mask) > 0:
            bin_confidence = np.mean(confidences[mask])
            bin_accuracy = np.mean(accuracies[mask])
            bin_size = np.sum(mask)
            ece += (bin_size / len(predictions)) * abs(bin_confidence - bin_accuracy)
    
    return ece

