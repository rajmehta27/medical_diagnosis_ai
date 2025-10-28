"""
Real-time video analysis module for medical diagnosis.
Processes live video feeds from cameras or video files with AI models.
"""

import cv2
import numpy as np
import torch
from pathlib import Path
import time
import sys
sys.path.append(str(Path(__file__).parent.parent))
from config.config import *
from src.preprocessing import MedicalImagePreprocessor
from src.detection import AnomalyDetector
from src.classification import DiseaseClassifier


class RealtimeAnalyzer:
    """
    Performs real-time analysis on video streams.
    Integrates preprocessing, detection, and classification in a live pipeline.
    """
    
    def __init__(self, 
                 video_source=REALTIME_VIDEO_SOURCE,
                 frame_skip=REALTIME_FRAME_SKIP,
                 use_detection=True,
                 use_classification=True):
        """
        Initialize real-time analyzer.
        
        Args:
            video_source (int or str): Video source (0 for webcam, path for video file)
            frame_skip (int): Process every Nth frame for performance
            use_detection (bool): Whether to use anomaly detection
            use_classification (bool): Whether to use disease classification
        """
        self.video_source = video_source
        self.frame_skip = frame_skip
        self.use_detection = use_detection
        self.use_classification = use_classification
        
        # Initialize preprocessor
        self.preprocessor = MedicalImagePreprocessor()
        print("Preprocessor initialized")
        
        # Initialize detection if enabled
        self.detector = None
        if use_detection:
            try:
                self.detector = AnomalyDetector()
                print("Detector initialized")
            except Exception as e:
                print(f"Warning: Could not initialize detector: {e}")
                self.use_detection = False
        
        # Initialize classifier if enabled
        self.classifier = None
        if use_classification:
            try:
                self.classifier = DiseaseClassifier()
                print("Classifier initialized")
            except Exception as e:
                print(f"Warning: Could not initialize classifier: {e}")
                self.use_classification = False
        
        # Performance tracking
        self.fps_history = []
        self.frame_count = 0
    
    def start_video_capture(self):
        """
        Start video capture from source.
        
        Returns:
            cv2.VideoCapture: Video capture object
        """
        cap = cv2.VideoCapture(self.video_source)
        
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video source: {self.video_source}")
        
        # Set resolution if using webcam
        if isinstance(self.video_source, int):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, REALTIME_DISPLAY_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, REALTIME_DISPLAY_HEIGHT)
        
        return cap
    
    def process_frame(self, frame):
        """
        Process a single frame through the AI pipeline.
        
        Args:
            frame (numpy.ndarray): Input frame in BGR format
            
        Returns:
            dict: Processing results containing:
                - annotated_frame: Frame with visualizations
                - detection_results: Detection results (if enabled)
                - classification_results: Classification results (if enabled)
                - processing_time: Time taken to process frame
        """
        start_time = time.time()
        
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        results = {
            'annotated_frame': frame.copy(),
            'detection_results': None,
            'classification_results': None
        }
        
        try:
            # Run detection
            if self.use_detection and self.detector:
                detection_results = self.detector.detect(frame_rgb, visualize=True)
                results['detection_results'] = detection_results
                
                # Use annotated image from detection
                if 'annotated_image' in detection_results:
                    results['annotated_frame'] = cv2.cvtColor(
                        detection_results['annotated_image'],
                        cv2.COLOR_RGB2BGR
                    )
            
            # Run classification
            if self.use_classification and self.classifier:
                # Preprocess frame for classification
                from PIL import Image
                pil_image = Image.fromarray(frame_rgb)
                tensor = self.preprocessor.transform(pil_image)
                
                # Classify
                classification_results = self.classifier.classify(tensor)
                results['classification_results'] = classification_results
        
        except Exception as e:
            print(f"Error processing frame: {e}")
        
        # Calculate processing time
        processing_time = time.time() - start_time
        results['processing_time'] = processing_time
        
        return results
    
    def draw_info_overlay(self, frame, results):
        """
        Draw information overlay on frame.
        
        Args:
            frame (numpy.ndarray): Frame to draw on
            results (dict): Processing results
            
        Returns:
            numpy.ndarray: Frame with overlay
        """
        overlay_frame = frame.copy()
        
        # Calculate FPS
        if results['processing_time'] > 0:
            fps = 1.0 / results['processing_time']
            self.fps_history.append(fps)
            if len(self.fps_history) > 30:
                self.fps_history.pop(0)
            avg_fps = np.mean(self.fps_history)
        else:
            avg_fps = 0
        
        # Draw semi-transparent panel
        panel_height = 150
        panel = overlay_frame[0:panel_height, 0:overlay_frame.shape[1]].copy()
        overlay_frame[0:panel_height, 0:overlay_frame.shape[1]] = cv2.addWeighted(
            panel, 0.3, np.zeros_like(panel), 0.7, 0
        )
        
        # Draw text information
        y_offset = 30
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        font_thickness = 2
        color = (255, 255, 255)
        
        # FPS
        cv2.putText(overlay_frame, f"FPS: {avg_fps:.1f}", 
                   (10, y_offset), font, font_scale, color, font_thickness)
        y_offset += 30
        
        # Detection info
        if results['detection_results']:
            num_detections = results['detection_results']['num_detections']
            cv2.putText(overlay_frame, f"Detections: {num_detections}", 
                       (10, y_offset), font, font_scale, color, font_thickness)
            y_offset += 25
            
            # Show detected classes
            if num_detections > 0:
                classes = results['detection_results']['class_names'][:3]  # Show max 3
                for cls in classes:
                    cv2.putText(overlay_frame, f"  - {cls}", 
                               (10, y_offset), font, font_scale * 0.8, color, 1)
                    y_offset += 20
        
        # Classification info
        if results['classification_results']:
            pred_class = results['classification_results']['predicted_class_name']
            confidence = results['classification_results']['confidence']
            
            # Choose color based on confidence
            if confidence >= CLASSIFICATION_THRESHOLD:
                conf_color = (0, 255, 0)  # Green
            elif confidence >= 0.5:
                conf_color = (0, 255, 255)  # Yellow
            else:
                conf_color = (0, 0, 255)  # Red
            
            cv2.putText(overlay_frame, f"Diagnosis: {pred_class}", 
                       (10, y_offset), font, font_scale, color, font_thickness)
            y_offset += 30
            cv2.putText(overlay_frame, f"Confidence: {confidence:.2%}", 
                       (10, y_offset), font, font_scale, conf_color, font_thickness)
        
        return overlay_frame
    
    def run(self, display=True, save_output=None, max_frames=None):
        """
        Run real-time analysis loop.
        
        Args:
            display (bool): Whether to display video window
            save_output (str): Path to save output video (optional)
            max_frames (int): Maximum frames to process (None = unlimited)
            
        Returns:
            list: List of results for each processed frame
        """
        print("Starting real-time analysis...")
        print(f"Video source: {self.video_source}")
        print(f"Frame skip: {self.frame_skip}")
        print(f"Detection: {'Enabled' if self.use_detection else 'Disabled'}")
        print(f"Classification: {'Enabled' if self.use_classification else 'Disabled'}")
        print("\nPress 'q' to quit, 's' to save screenshot")
        
        # Start video capture
        cap = self.start_video_capture()
        
        # Setup video writer if saving
        video_writer = None
        if save_output:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            video_writer = cv2.VideoWriter(save_output, fourcc, fps, (width, height))
        
        all_results = []
        
        try:
            while True:
                ret, frame = cap.read()
                
                if not ret:
                    print("End of video stream")
                    break
                
                # Skip frames for performance
                if self.frame_count % self.frame_skip != 0:
                    self.frame_count += 1
                    continue
                
                # Process frame
                results = self.process_frame(frame)
                all_results.append(results)
                
                # Draw overlay
                display_frame = self.draw_info_overlay(
                    results['annotated_frame'],
                    results
                )
                
                # Display
                if display:
                    cv2.imshow('Medical Diagnosis AI - Real-time Analysis', display_frame)
                
                # Save to video
                if video_writer:
                    video_writer.write(display_frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("Quit requested")
                    break
                elif key == ord('s'):
                    # Save screenshot
                    screenshot_path = VISUALIZATIONS_DIR / f"screenshot_{int(time.time())}.png"
                    cv2.imwrite(str(screenshot_path), display_frame)
                    print(f"Screenshot saved to {screenshot_path}")
                
                self.frame_count += 1
                
                # Check max frames limit
                if max_frames and self.frame_count >= max_frames:
                    print(f"Reached maximum frame limit: {max_frames}")
                    break
        
        finally:
            # Cleanup
            cap.release()
            if video_writer:
                video_writer.release()
            if display:
                cv2.destroyAllWindows()
        
        print(f"\nProcessed {len(all_results)} frames")
        if self.fps_history:
            print(f"Average FPS: {np.mean(self.fps_history):.2f}")
        
        return all_results
    
    def process_video_file(self, video_path, output_path=None):
        """
        Process a video file and optionally save results.
        
        Args:
            video_path (str): Path to input video file
            output_path (str): Path to save output video (optional)
            
        Returns:
            list: Processing results for all frames
        """
        self.video_source = str(video_path)
        return self.run(display=False, save_output=output_path)
    
    def get_summary_statistics(self, results_list):
        """
        Get summary statistics from a list of results.
        
        Args:
            results_list (list): List of processing results
            
        Returns:
            dict: Summary statistics
        """
        stats = {
            'total_frames': len(results_list),
            'avg_processing_time': 0,
            'detections': {
                'total_detections': 0,
                'frames_with_detections': 0
            },
            'classifications': {
                'class_distribution': {},
                'avg_confidence': 0
            }
        }
        
        processing_times = []
        confidences = []
        
        for result in results_list:
            # Processing time
            if 'processing_time' in result:
                processing_times.append(result['processing_time'])
            
            # Detection stats
            if result['detection_results']:
                num_det = result['detection_results']['num_detections']
                stats['detections']['total_detections'] += num_det
                if num_det > 0:
                    stats['detections']['frames_with_detections'] += 1
            
            # Classification stats
            if result['classification_results']:
                cls = result['classification_results']['predicted_class_name']
                conf = result['classification_results']['confidence']
                
                if cls not in stats['classifications']['class_distribution']:
                    stats['classifications']['class_distribution'][cls] = 0
                stats['classifications']['class_distribution'][cls] += 1
                confidences.append(conf)
        
        if processing_times:
            stats['avg_processing_time'] = np.mean(processing_times)
        
        if confidences:
            stats['classifications']['avg_confidence'] = np.mean(confidences)
        
        return stats


if __name__ == "__main__":
    """
    Example usage and testing of real-time analysis module.
    """
    print("Medical Real-time Video Analysis Module")
    print("=" * 50)
    
    # Create analyzer
    print("Initializing real-time analyzer...")
    analyzer = RealtimeAnalyzer(
        video_source=0,  # Use webcam
        frame_skip=REALTIME_FRAME_SKIP,
        use_detection=True,
        use_classification=True
    )
    
    print("\nReal-time analyzer ready!")
    print("Run analyzer.run() to start processing video feed")

