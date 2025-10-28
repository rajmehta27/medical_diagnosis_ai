"""
Medical Diagnosis AI - Main Pipeline
Complete end-to-end automated medical diagnosis system.
Orchestrates preprocessing, detection, segmentation, classification, and reporting.
"""

import argparse
import cv2
import torch
from pathlib import Path
from datetime import datetime
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent))

from config.config import *
from src.preprocessing import MedicalImagePreprocessor
from src.detection import AnomalyDetector
from src.segmentation import MedicalSegmentationModel
from src.classification import DiseaseClassifier
from src.explainability import ExplainabilityGenerator
from src.report_generator import MedicalReportGenerator


class MedicalDiagnosisAI:
    """
    Complete medical diagnosis AI system.
    Integrates all modules into an end-to-end pipeline.
    """
    
    def __init__(self, enable_detection=True, enable_segmentation=True, 
                 enable_classification=True, enable_explainability=True):
        """
        Initialize the medical diagnosis AI system.
        
        Args:
            enable_detection (bool): Enable anomaly detection
            enable_segmentation (bool): Enable segmentation
            enable_classification (bool): Enable disease classification
            enable_explainability (bool): Enable explainability (Grad-CAM)
        """
        print("=" * 70)
        print("MEDICAL DIAGNOSIS AI SYSTEM")
        print("=" * 70)
        print("\nInitializing system modules...\n")
        
        # Initialize preprocessor (always needed)
        print("[1/6] Loading preprocessor...")
        self.preprocessor = MedicalImagePreprocessor()
        print("✓ Preprocessor ready")
        
        # Initialize detection
        self.detector = None
        if enable_detection:
            try:
                print("[2/6] Loading anomaly detection model (YOLOv8)...")
                self.detector = AnomalyDetector()
                print("✓ Anomaly detector ready")
            except Exception as e:
                print(f"✗ Detection initialization failed: {e}")
                enable_detection = False
        else:
            print("[2/6] Anomaly detection disabled")
        
        # Initialize segmentation
        self.segmenter = None
        if enable_segmentation:
            try:
                print("[3/6] Loading segmentation model (U-Net)...")
                self.segmenter = MedicalSegmentationModel()
                print("✓ Segmentation model ready")
            except Exception as e:
                print(f"✗ Segmentation initialization failed: {e}")
                enable_segmentation = False
        else:
            print("[3/6] Segmentation disabled")
        
        # Initialize classifier
        self.classifier = None
        if enable_classification:
            try:
                print("[4/6] Loading classification model (EfficientNet)...")
                self.classifier = DiseaseClassifier()
                print("✓ Classifier ready")
            except Exception as e:
                print(f"✗ Classification initialization failed: {e}")
                enable_classification = False
        else:
            print("[4/6] Classification disabled")
        
        # Initialize explainability
        self.explainer = None
        if enable_explainability and self.classifier:
            try:
                print("[5/6] Loading explainability module (Grad-CAM)...")
                self.explainer = ExplainabilityGenerator(self.classifier.model)
                print("✓ Explainability generator ready")
            except Exception as e:
                print(f"✗ Explainability initialization failed: {e}")
                enable_explainability = False
        else:
            print("[5/6] Explainability disabled")
        
        # Initialize report generator
        print("[6/6] Loading report generator...")
        self.report_generator = MedicalReportGenerator()
        print("✓ Report generator ready")
        
        # Save module status
        self.modules_enabled = {
            'detection': enable_detection and self.detector is not None,
            'segmentation': enable_segmentation and self.segmenter is not None,
            'classification': enable_classification and self.classifier is not None,
            'explainability': enable_explainability and self.explainer is not None
        }
        
        print("\n" + "=" * 70)
        print("System initialization complete!")
        print(f"Active modules: {sum(self.modules_enabled.values())}/4")
        print("=" * 70 + "\n")
    
    def analyze_image(self, image_path, patient_id="PATIENT_001", save_visualizations=True):
        """
        Run complete analysis pipeline on a medical image.
        
        Args:
            image_path (str): Path to medical image
            patient_id (str): Patient identifier for report
            save_visualizations (bool): Whether to save visualization images
            
        Returns:
            dict: Complete analysis results
        """
        image_path = Path(image_path)
        
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        print(f"\nAnalyzing: {image_path.name}")
        print("-" * 70)
        
        # Store all results
        results = {
            'image_path': str(image_path),
            'patient_id': patient_id,
            'timestamp': datetime.now().isoformat(),
            'preprocessing': None,
            'detection': None,
            'segmentation': None,
            'classification': None,
            'explainability': None,
            'visualization_paths': {}
        }
        
        # Step 1: Preprocessing
        print("\n[Step 1/5] Preprocessing image...")
        image_tensor, original_image = self.preprocessor.preprocess(
            str(image_path),
            apply_clahe=True,
            apply_denoising=False
        )
        results['preprocessing'] = {'status': 'success', 'image_size': IMAGE_SIZE}
        print(f"✓ Image preprocessed to size {IMAGE_SIZE}")
        
        # Step 2: Detection
        if self.modules_enabled['detection']:
            print("\n[Step 2/5] Running anomaly detection...")
            detection_results = self.detector.detect(original_image, visualize=True)
            results['detection'] = detection_results
            print(f"✓ Detection complete: {detection_results['num_detections']} anomalies found")
            
            if save_visualizations and 'annotated_image' in detection_results:
                det_path = VISUALIZATIONS_DIR / f"{patient_id}_detection.png"
                self.detector.save_annotated_image(detection_results['annotated_image'], det_path)
                results['visualization_paths']['Detection Results'] = str(det_path)
        else:
            print("\n[Step 2/5] Detection skipped (module disabled)")
        
        # Step 3: Segmentation
        if self.modules_enabled['segmentation']:
            print("\n[Step 3/5] Running segmentation...")
            segmentation_results = self.segmenter.segment(image_tensor)
            results['segmentation'] = segmentation_results
            print(f"✓ Segmentation complete: {segmentation_results['area_percentage']:.2f}% affected")
            
            if save_visualizations:
                # Save segmentation overlay
                seg_vis = self.segmenter.visualize_segmentation(original_image, segmentation_results)
                seg_path = VISUALIZATIONS_DIR / f"{patient_id}_segmentation.png"
                seg_bgr = cv2.cvtColor(seg_vis, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(seg_path), seg_bgr)
                results['visualization_paths']['Segmentation Overlay'] = str(seg_path)
                
                # Save probability map
                prob_map = self.segmenter.visualize_probability_map(segmentation_results)
                prob_path = VISUALIZATIONS_DIR / f"{patient_id}_probability_map.png"
                prob_bgr = cv2.cvtColor(prob_map, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(prob_path), prob_bgr)
                results['visualization_paths']['Probability Heatmap'] = str(prob_path)
        else:
            print("\n[Step 3/5] Segmentation skipped (module disabled)")
        
        # Step 4: Classification
        if self.modules_enabled['classification']:
            print("\n[Step 4/5] Running disease classification...")
            classification_results = self.classifier.classify(image_tensor)
            results['classification'] = classification_results
            pred = classification_results['predicted_class_name']
            conf = classification_results['confidence']
            print(f"✓ Classification complete: {pred} (confidence: {conf:.4f})")
        else:
            print("\n[Step 4/5] Classification skipped (module disabled)")
        
        # Step 5: Explainability
        if self.modules_enabled['explainability'] and results['classification']:
            print("\n[Step 5/5] Generating explainability visualizations...")
            gradcam_results = self.explainer.generate_gradcam(
                image_tensor,
                target_class=classification_results['predicted_class_id'],
                original_image=original_image
            )
            results['explainability'] = gradcam_results
            print("✓ Grad-CAM heatmap generated")
            
            if save_visualizations:
                # Save Grad-CAM visualization
                gradcam_path = VISUALIZATIONS_DIR / f"{patient_id}_gradcam.png"
                self.explainer.save_visualization(gradcam_results['visualization'], gradcam_path)
                results['visualization_paths']['Explainability (Grad-CAM)'] = str(gradcam_path)
        else:
            print("\n[Step 5/5] Explainability skipped (module disabled)")
        
        print("\n" + "-" * 70)
        print("Analysis pipeline complete!")
        
        return results
    
    def generate_report(self, analysis_results):
        """
        Generate PDF report from analysis results.
        
        Args:
            analysis_results (dict): Results from analyze_image()
            
        Returns:
            str: Path to generated report
        """
        print("\nGenerating medical report...")
        
        report_path = self.report_generator.generate_report(
            patient_id=analysis_results['patient_id'],
            image_path=analysis_results['image_path'],
            detection_results=analysis_results.get('detection'),
            segmentation_results=analysis_results.get('segmentation'),
            classification_results=analysis_results.get('classification'),
            explainability_results=analysis_results.get('explainability'),
            visualization_paths=analysis_results.get('visualization_paths'),
            additional_notes=None
        )
        
        print(f"✓ Report generated: {report_path}")
        return report_path
    
    def process_single_image(self, image_path, patient_id="PATIENT_001", generate_report=True):
        """
        Complete workflow for processing a single medical image.
        
        Args:
            image_path (str): Path to medical image
            patient_id (str): Patient identifier
            generate_report (bool): Whether to generate PDF report
            
        Returns:
            dict: Analysis results and report path
        """
        # Run analysis
        results = self.analyze_image(image_path, patient_id)
        
        # Generate report
        report_path = None
        if generate_report:
            report_path = self.generate_report(results)
        
        # Print summary
        self.print_summary(results)
        
        return {
            'analysis_results': results,
            'report_path': report_path
        }
    
    def print_summary(self, results):
        """Print analysis summary to console."""
        print("\n" + "=" * 70)
        print("ANALYSIS SUMMARY")
        print("=" * 70)
        
        if results.get('classification'):
            cls = results['classification']
            print(f"\n🔬 Primary Diagnosis: {cls['predicted_class_name']}")
            print(f"   Confidence: {cls['confidence']:.4f} ({cls['confidence']*100:.2f}%)")
        
        if results.get('detection'):
            det = results['detection']
            print(f"\n🔍 Anomalies Detected: {det['num_detections']}")
            if det['num_detections'] > 0:
                for i, (name, conf) in enumerate(zip(det['class_names'][:3], det['confidences'][:3]), 1):
                    print(f"   {i}. {name} (confidence: {conf:.4f})")
        
        if results.get('segmentation'):
            seg = results['segmentation']
            print(f"\n📊 Segmentation Analysis:")
            print(f"   Affected area: {seg['area_percentage']:.2f}%")
            print(f"   Number of regions: {seg['num_regions']}")
        
        print("\n" + "=" * 70)


def main():
    """Main entry point with command-line interface."""
    parser = argparse.ArgumentParser(
        description='Medical Diagnosis AI - Automated Medical Image Analysis',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument('image', type=str, help='Path to medical image file')
    parser.add_argument('--patient-id', type=str, default='PATIENT_001',
                       help='Patient identifier (default: PATIENT_001)')
    parser.add_argument('--no-detection', action='store_true',
                       help='Disable anomaly detection')
    parser.add_argument('--no-segmentation', action='store_true',
                       help='Disable segmentation')
    parser.add_argument('--no-classification', action='store_true',
                       help='Disable classification')
    parser.add_argument('--no-explainability', action='store_true',
                       help='Disable explainability')
    parser.add_argument('--no-report', action='store_true',
                       help='Skip PDF report generation')
    parser.add_argument('--no-viz', action='store_true',
                       help='Skip saving visualizations')
    
    args = parser.parse_args()
    
    # Initialize system
    system = MedicalDiagnosisAI(
        enable_detection=not args.no_detection,
        enable_segmentation=not args.no_segmentation,
        enable_classification=not args.no_classification,
        enable_explainability=not args.no_explainability
    )
    
    # Process image
    results = system.process_single_image(
        image_path=args.image,
        patient_id=args.patient_id,
        generate_report=not args.no_report
    )
    
    print("\n✨ Processing complete! ✨\n")


if __name__ == "__main__":
    # If run without arguments, show usage information
    if len(sys.argv) == 1:
        print("=" * 70)
        print("MEDICAL DIAGNOSIS AI SYSTEM")
        print("=" * 70)
        print("\nUsage:")
        print("  python main.py <image_path> [options]")
        print("\nExample:")
        print("  python main.py data/raw/chest_xray.jpg --patient-id P12345")
        print("\nFor detailed help:")
        print("  python main.py --help")
        print("\nNote: Make sure to place medical images in data/raw/ directory")
        print("=" * 70)
    else:
        main()

