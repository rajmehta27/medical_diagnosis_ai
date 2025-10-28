# Medical Diagnosis AI System

A comprehensive end-to-end Python project for automated medical diagnosis using advanced image and video processing techniques. The system performs anomaly detection, segmentation, disease classification, and generates detailed medical reports with explainable AI visualizations.

## 🌟 Features

- **Preprocessing**: Advanced image preprocessing with CLAHE, denoising, and normalization
- **Anomaly Detection**: YOLOv8-based detection of abnormal regions in medical images
- **Segmentation**: U-Net architecture for precise segmentation of affected areas
- **Disease Classification**: EfficientNet for accurate disease diagnosis
- **Explainability**: Grad-CAM visualizations to understand model decisions
- **Real-time Analysis**: Live video feed processing with OpenCV
- **Automated Reporting**: Professional PDF reports with all analysis results
- **Modular Design**: Easy to extend and customize for specific medical applications

## 📁 Project Structure

```
medical_diagnosis_ai/
│
├── main.py                          # Main entry point for end-to-end pipeline
├── requirements.txt                 # Python dependencies
├── README.md                        # Project documentation
├── .gitignore                       # Git ignore file
│
├── config/
│   └── config.py                    # Centralized configuration
│
├── src/
│   ├── preprocessing.py             # Image/video preprocessing
│   ├── detection.py                 # Anomaly detection (YOLOv8)
│   ├── segmentation.py              # Segmentation (U-Net)
│   ├── classification.py            # Disease classification (EfficientNet)
│   ├── explainability.py            # Grad-CAM visualizations
│   ├── realtime_analysis.py         # Real-time video analysis
│   └── report_generator.py          # PDF report generation
│
├── data/
│   ├── raw/                         # Original medical images/videos
│   └── preprocessed/                # Preprocessed data
│
├── models/
│   ├── pretrained/                  # Pretrained model weights
│   └── trained/                     # Fine-tuned custom models
│
└── outputs/
    ├── reports/                     # Generated PDF reports
    └── visualizations/              # Output visualizations
```

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- CUDA-compatible GPU (recommended for faster processing)
- At least 8GB RAM

### Setup

1. **Clone the repository** (or navigate to the project directory):
   ```bash
   cd medical_diagnosis_ai
   ```

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   
   # On Windows:
   venv\Scripts\activate
   
   # On Linux/Mac:
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify installation**:
   ```bash
   python main.py --help
   ```

## 📖 Usage

### Basic Usage

Process a single medical image:

```bash
python main.py data/raw/chest_xray.jpg --patient-id P12345
```

This will:
1. Preprocess the image
2. Detect anomalies
3. Segment affected regions
4. Classify the disease
5. Generate Grad-CAM explanations
6. Create a comprehensive PDF report

### Advanced Options

```bash
# Disable specific modules
python main.py image.jpg --no-detection --no-segmentation

# Skip report generation
python main.py image.jpg --no-report

# Disable visualizations
python main.py image.jpg --no-viz

# Custom patient ID
python main.py image.jpg --patient-id PATIENT_042
```

### Python API Usage

```python
from main import MedicalDiagnosisAI

# Initialize the system
system = MedicalDiagnosisAI(
    enable_detection=True,
    enable_segmentation=True,
    enable_classification=True,
    enable_explainability=True
)

# Process an image
results = system.process_single_image(
    image_path="data/raw/medical_image.jpg",
    patient_id="P001",
    generate_report=True
)

# Access results
print(results['analysis_results']['classification'])
print(results['report_path'])
```

### Real-time Video Analysis

```python
from src.realtime_analysis import RealtimeAnalyzer

# Initialize analyzer
analyzer = RealtimeAnalyzer(
    video_source=0,  # 0 for webcam, or path to video file
    frame_skip=5,
    use_detection=True,
    use_classification=True
)

# Start real-time analysis
results = analyzer.run(display=True)
```

## 🔧 Configuration

Edit `config/config.py` to customize:

- **Image size**: `IMAGE_SIZE = (512, 512)`
- **Detection threshold**: `DETECTION_CONFIDENCE_THRESHOLD = 0.5`
- **Classification threshold**: `CLASSIFICATION_THRESHOLD = 0.7`
- **Disease classes**: Update `DISEASE_CLASSES` list
- **Model architectures**: Change `CLASSIFICATION_MODEL_NAME`, `SEGMENTATION_MODEL_ENCODER`, etc.

## 🧪 Module Descriptions

### 1. Preprocessing (`preprocessing.py`)

- **CLAHE**: Contrast Limited Adaptive Histogram Equalization
- **Denoising**: Non-local means denoising
- **Normalization**: ImageNet statistics normalization
- **Resizing**: Consistent image dimensions

```python
from src.preprocessing import MedicalImagePreprocessor

preprocessor = MedicalImagePreprocessor()
tensor, original = preprocessor.preprocess(image_path)
```

### 2. Anomaly Detection (`detection.py`)

- **Model**: YOLOv8 (ultralytics)
- **Output**: Bounding boxes, confidence scores, class labels
- **Visualization**: Annotated images with detections

```python
from src.detection import AnomalyDetector

detector = AnomalyDetector()
results = detector.detect(image, visualize=True)
```

### 3. Segmentation (`segmentation.py`)

- **Architecture**: U-Net with pretrained encoders
- **Encoders**: ResNet, EfficientNet
- **Output**: Binary masks, probability maps, contours
- **Metrics**: Affected area percentage, region properties

```python
from src.segmentation import MedicalSegmentationModel

segmenter = MedicalSegmentationModel()
results = segmenter.segment(image_tensor)
```

### 4. Classification (`classification.py`)

- **Models**: EfficientNet, Vision Transformer
- **Output**: Disease predictions, confidence scores
- **Features**: Top-k predictions, risk assessment

```python
from src.classification import DiseaseClassifier

classifier = DiseaseClassifier()
results = classifier.classify(image_tensor)
```

### 5. Explainability (`explainability.py`)

- **Method**: Grad-CAM (Gradient-weighted Class Activation Mapping)
- **Variants**: Grad-CAM, Grad-CAM++, Score-CAM
- **Output**: Heatmaps showing important regions

```python
from src.explainability import ExplainabilityGenerator

explainer = ExplainabilityGenerator(model)
gradcam = explainer.generate_gradcam(image_tensor, target_class=0)
```

### 6. Real-time Analysis (`realtime_analysis.py`)

- **Input**: Webcam or video file
- **Processing**: Frame-by-frame analysis
- **Display**: Live overlay with results
- **Performance**: FPS tracking and optimization

### 7. Report Generation (`report_generator.py`)

- **Format**: PDF (ReportLab)
- **Sections**: Executive summary, detailed analysis, visualizations
- **Content**: All metrics, images, and clinical interpretations

## 📊 Output Files

### Reports (PDF)

Location: `outputs/reports/`

Contains:
- Patient information
- Primary diagnosis with confidence
- Differential diagnoses
- Detection results
- Segmentation analysis
- Visual explanations
- Clinical recommendations

### Visualizations

Location: `outputs/visualizations/`

Includes:
- Detection bounding boxes
- Segmentation overlays
- Probability heatmaps
- Grad-CAM visualizations

## 🔬 Disease Classes

Default classes (customizable in `config/config.py`):

1. Normal
2. Pneumonia
3. COVID-19
4. Lung Cancer
5. Tuberculosis

To add custom classes:
1. Update `DISEASE_CLASSES` in `config/config.py`
2. Update `NUM_DISEASE_CLASSES`
3. Retrain or fine-tune models with your dataset

## 🎯 Training Custom Models

### Segmentation Model

```python
import segmentation_models_pytorch as smp

model = smp.Unet(
    encoder_name='resnet34',
    encoder_weights='imagenet',
    in_channels=3,
    classes=2
)

# Train your model...
torch.save(model.state_dict(), 'models/trained/segmentation_model.pth')

# Use custom model
segmenter = MedicalSegmentationModel(model_path='models/trained/segmentation_model.pth')
```

### Classification Model

```python
import timm

model = timm.create_model('efficientnet_b0', pretrained=True, num_classes=5)

# Train your model...
torch.save(model.state_dict(), 'models/trained/classification_model.pth')

# Use custom model
classifier = DiseaseClassifier(model_path='models/trained/classification_model.pth')
```

## 🛠️ Troubleshooting

### GPU Memory Issues

Reduce batch size or image size in `config/config.py`:
```python
IMAGE_SIZE = (256, 256)  # Smaller size
```

### Model Download Fails

Models are downloaded automatically on first run. If issues occur:
1. Check internet connection
2. Manually download models to `models/pretrained/`
3. Set appropriate paths in config

### Import Errors

Ensure all dependencies are installed:
```bash
pip install -r requirements.txt --upgrade
```

## 📝 Best Practices

1. **Data Quality**: Use high-resolution medical images for best results
2. **Preprocessing**: Enable CLAHE for X-rays and CT scans
3. **Validation**: Always review AI predictions with medical professionals
4. **Custom Models**: Fine-tune models on domain-specific datasets
5. **GPU Usage**: Use CUDA for faster processing

## ⚠️ Important Disclaimers

**MEDICAL DISCLAIMER**: This system is intended for educational and research purposes only. It should NOT be used as the sole basis for medical diagnosis or treatment decisions. All findings must be reviewed and validated by qualified healthcare professionals.

**AI LIMITATIONS**: The system's predictions are based on patterns learned from training data and may not account for individual patient circumstances. Always consult with appropriate medical specialists before making any clinical decisions.

## 🤝 Contributing

To extend this project:

1. Add new preprocessing techniques in `src/preprocessing.py`
2. Integrate additional models in respective modules
3. Create custom report templates in `src/report_generator.py`
4. Add new visualization methods

## 📚 References

- **YOLOv8**: [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- **U-Net**: [Segmentation Models PyTorch](https://github.com/qubvel/segmentation_models.pytorch)
- **EfficientNet**: [PyTorch Image Models](https://github.com/rwightman/pytorch-image-models)
- **Grad-CAM**: [PyTorch Grad-CAM](https://github.com/jacobgil/pytorch-grad-cam)

## 📄 License

This project is for educational purposes. Ensure compliance with medical data regulations (HIPAA, GDPR, etc.) when handling patient information.

## 🔗 Contact & Support

For questions, issues, or contributions, please refer to the project documentation and code comments. Each module contains detailed docstrings explaining functionality and usage.

---

**Built with ❤️ for advancing medical AI technology**

