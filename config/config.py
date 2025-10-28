"""
Configuration file for Medical Diagnosis AI system.
Contains all hyperparameters, paths, and model configurations.
"""

import os
from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent

# Directory paths
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PREPROCESSED_DATA_DIR = DATA_DIR / "preprocessed"

MODELS_DIR = PROJECT_ROOT / "models"
PRETRAINED_MODELS_DIR = MODELS_DIR / "pretrained"
TRAINED_MODELS_DIR = MODELS_DIR / "trained"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
REPORTS_DIR = OUTPUTS_DIR / "reports"
VISUALIZATIONS_DIR = OUTPUTS_DIR / "visualizations"

# Preprocessing parameters
IMAGE_SIZE = (512, 512)  # Target size for all images
NORMALIZE_MEAN = [0.485, 0.456, 0.406]  # ImageNet statistics
NORMALIZE_STD = [0.229, 0.224, 0.225]
CLAHE_CLIP_LIMIT = 2.0  # Contrast Limited Adaptive Histogram Equalization
CLAHE_TILE_GRID_SIZE = (8, 8)

# Detection parameters (YOLOv8)
DETECTION_MODEL_NAME = "yolov8m.pt"  # Options: yolov8n, yolov8s, yolov8m, yolov8l, yolov8x
DETECTION_CONFIDENCE_THRESHOLD = 0.5
DETECTION_IOU_THRESHOLD = 0.45
DETECTION_MAX_DETECTIONS = 300

# Segmentation parameters (U-Net)
SEGMENTATION_MODEL_ENCODER = "resnet34"  # Options: resnet34, resnet50, efficientnet-b0
SEGMENTATION_MODEL_ENCODER_WEIGHTS = "imagenet"
SEGMENTATION_INPUT_CHANNELS = 3
SEGMENTATION_OUTPUT_CLASSES = 2  # Binary: background vs. anomaly
SEGMENTATION_THRESHOLD = 0.5

# Classification parameters (EfficientNet)
CLASSIFICATION_MODEL_NAME = "efficientnet_b0"  # Options: efficientnet_b0 to b7, vit_base_patch16_224
NUM_DISEASE_CLASSES = 5  # Update based on your disease categories
CLASSIFICATION_THRESHOLD = 0.7

# Disease class names (update based on your specific use case)
DISEASE_CLASSES = [
    "Normal",
    "Pneumonia",
    "COVID-19",
    "Lung Cancer",
    "Tuberculosis"
]

# Explainability parameters (Grad-CAM)
GRADCAM_TARGET_LAYER = "layer4"  # For ResNet-based models
GRADCAM_ALPHA = 0.4  # Transparency for heatmap overlay

# Real-time analysis parameters
REALTIME_VIDEO_SOURCE = 0  # 0 for webcam, or path to video file
REALTIME_FRAME_SKIP = 5  # Process every Nth frame
REALTIME_DISPLAY_WIDTH = 1280
REALTIME_DISPLAY_HEIGHT = 720

# Report generation parameters
REPORT_TITLE = "Medical Diagnosis Report"
REPORT_AUTHOR = "Medical Diagnosis AI System"
REPORT_CONFIDENCE_DECIMAL_PLACES = 4

# Model training parameters (if you plan to train custom models)
BATCH_SIZE = 16
LEARNING_RATE = 0.001
NUM_EPOCHS = 50
EARLY_STOPPING_PATIENCE = 10

# Device configuration
DEVICE = "cuda"  # Options: "cuda", "cpu", "mps"

# Logging
LOG_LEVEL = "INFO"  # Options: DEBUG, INFO, WARNING, ERROR, CRITICAL

# Comparison parameters (for comparing scans over time)
SSIM_THRESHOLD = 0.8  # Structural Similarity Index threshold

