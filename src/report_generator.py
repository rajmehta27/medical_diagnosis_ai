"""
Medical diagnosis report generation module.
Creates comprehensive PDF reports with AI analysis results and visualizations.
"""

from reportlab.lib.pagesizes import letter, A4
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.pdfgen import canvas
from datetime import datetime
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))
from config.config import *


class MedicalReportGenerator:
    """
    Generates comprehensive medical diagnosis reports in PDF format.
    Includes analysis results, visualizations, and clinical recommendations.
    """
    
    def __init__(self, output_dir=REPORTS_DIR):
        """
        Initialize the report generator.
        
        Args:
            output_dir (str or Path): Directory to save generated reports
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup styles
        self.styles = getSampleStyleSheet()
        self._create_custom_styles()
    
    def _create_custom_styles(self):
        """Create custom paragraph styles for the report."""
        # Title style
        self.styles.add(ParagraphStyle(
            name='CustomTitle',
            parent=self.styles['Heading1'],
            fontSize=24,
            textColor=colors.HexColor('#1f77b4'),
            spaceAfter=30,
            alignment=TA_CENTER
        ))
        
        # Section header style
        self.styles.add(ParagraphStyle(
            name='SectionHeader',
            parent=self.styles['Heading2'],
            fontSize=16,
            textColor=colors.HexColor('#2c3e50'),
            spaceAfter=12,
            spaceBefore=12
        ))
        
        # Subsection style
        self.styles.add(ParagraphStyle(
            name='SubSection',
            parent=self.styles['Heading3'],
            fontSize=12,
            textColor=colors.HexColor('#34495e'),
            spaceAfter=6,
            spaceBefore=6
        ))
    
    def generate_report(self, 
                       patient_id,
                       image_path,
                       detection_results=None,
                       segmentation_results=None,
                       classification_results=None,
                       explainability_results=None,
                       visualization_paths=None,
                       additional_notes=None):
        """
        Generate a complete medical diagnosis report.
        
        Args:
            patient_id (str): Patient identifier
            image_path (str): Path to original medical image
            detection_results (dict): Results from anomaly detection
            segmentation_results (dict): Results from segmentation
            classification_results (dict): Results from classification
            explainability_results (dict): Results from explainability analysis
            visualization_paths (dict): Paths to visualization images
            additional_notes (str): Any additional notes or observations
            
        Returns:
            str: Path to generated PDF report
        """
        # Generate filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_filename = f"medical_report_{patient_id}_{timestamp}.pdf"
        report_path = self.output_dir / report_filename
        
        # Create PDF document
        doc = SimpleDocTemplate(
            str(report_path),
            pagesize=letter,
            rightMargin=0.75*inch,
            leftMargin=0.75*inch,
            topMargin=0.75*inch,
            bottomMargin=0.75*inch
        )
        
        # Build report content
        story = []
        
        # Header
        story.extend(self._create_header(patient_id))
        
        # Patient and Scan Information
        story.extend(self._create_scan_info(image_path))
        
        # Executive Summary
        story.extend(self._create_executive_summary(
            classification_results,
            detection_results,
            segmentation_results
        ))
        
        # Detailed Analysis Sections
        if classification_results:
            story.extend(self._create_classification_section(classification_results))
        
        if detection_results:
            story.extend(self._create_detection_section(detection_results))
        
        if segmentation_results:
            story.extend(self._create_segmentation_section(segmentation_results))
        
        # Visualizations
        if visualization_paths:
            story.extend(self._create_visualizations_section(visualization_paths))
        
        # Clinical Interpretation
        story.extend(self._create_clinical_interpretation(
            classification_results,
            detection_results,
            segmentation_results
        ))
        
        # Additional Notes
        if additional_notes:
            story.extend(self._create_additional_notes(additional_notes))
        
        # Footer/Disclaimer
        story.extend(self._create_disclaimer())
        
        # Build PDF
        doc.build(story)
        
        print(f"Medical report generated: {report_path}")
        return str(report_path)
    
    def _create_header(self, patient_id):
        """Create report header."""
        elements = []
        
        # Title
        title = Paragraph(
            f"<b>{REPORT_TITLE}</b>",
            self.styles['CustomTitle']
        )
        elements.append(title)
        elements.append(Spacer(1, 0.2*inch))
        
        # Report info table
        report_data = [
            ['Patient ID:', patient_id],
            ['Report Date:', datetime.now().strftime("%B %d, %Y %H:%M:%S")],
            ['Generated By:', REPORT_AUTHOR],
            ['System Version:', '1.0.0']
        ]
        
        report_table = Table(report_data, colWidths=[2*inch, 4*inch])
        report_table.setStyle(TableStyle([
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTNAME', (1, 0), (1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('TEXTCOLOR', (0, 0), (0, -1), colors.HexColor('#2c3e50')),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ]))
        
        elements.append(report_table)
        elements.append(Spacer(1, 0.3*inch))
        
        return elements
    
    def _create_scan_info(self, image_path):
        """Create scan information section."""
        elements = []
        
        elements.append(Paragraph("Scan Information", self.styles['SectionHeader']))
        
        info_data = [
            ['Image Source:', str(image_path)],
            ['Analysis Type:', 'Automated AI-Assisted Diagnosis'],
            ['Processing Date:', datetime.now().strftime("%B %d, %Y %H:%M:%S")]
        ]
        
        info_table = Table(info_data, colWidths=[2*inch, 4.5*inch])
        info_table.setStyle(TableStyle([
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ]))
        
        elements.append(info_table)
        elements.append(Spacer(1, 0.2*inch))
        
        return elements
    
    def _create_executive_summary(self, classification_results, detection_results, segmentation_results):
        """Create executive summary."""
        elements = []
        
        elements.append(Paragraph("Executive Summary", self.styles['SectionHeader']))
        
        summary_text = ""
        
        if classification_results:
            diagnosis = classification_results['predicted_class_name']
            confidence = classification_results['confidence'] * 100
            summary_text += f"<b>Primary Diagnosis:</b> {diagnosis} (Confidence: {confidence:.2f}%)<br/>"
        
        if detection_results and detection_results['num_detections'] > 0:
            num_det = detection_results['num_detections']
            summary_text += f"<b>Anomalies Detected:</b> {num_det} region(s) of concern identified<br/>"
        else:
            summary_text += f"<b>Anomalies Detected:</b> No significant anomalies detected<br/>"
        
        if segmentation_results:
            area_pct = segmentation_results['area_percentage']
            summary_text += f"<b>Affected Area:</b> {area_pct:.2f}% of scanned region<br/>"
        
        summary_para = Paragraph(summary_text, self.styles['BodyText'])
        elements.append(summary_para)
        elements.append(Spacer(1, 0.2*inch))
        
        return elements
    
    def _create_classification_section(self, classification_results):
        """Create classification results section."""
        elements = []
        
        elements.append(Paragraph("Classification Analysis", self.styles['SectionHeader']))
        
        # Primary diagnosis
        diagnosis = classification_results['predicted_class_name']
        confidence = classification_results['confidence']
        
        primary_text = f"<b>Diagnosis:</b> {diagnosis}<br/>"
        primary_text += f"<b>Confidence Score:</b> {confidence:.4f} ({confidence*100:.2f}%)<br/>"
        
        # Confidence interpretation
        if confidence >= CLASSIFICATION_THRESHOLD:
            primary_text += f"<b>Reliability:</b> <font color='green'>HIGH - Results are reliable</font><br/>"
        elif confidence >= 0.5:
            primary_text += f"<b>Reliability:</b> <font color='orange'>MODERATE - Further examination recommended</font><br/>"
        else:
            primary_text += f"<b>Reliability:</b> <font color='red'>LOW - Additional tests strongly recommended</font><br/>"
        
        elements.append(Paragraph(primary_text, self.styles['BodyText']))
        elements.append(Spacer(1, 0.15*inch))
        
        # Differential diagnosis table
        elements.append(Paragraph("Differential Diagnoses:", self.styles['SubSection']))
        
        diff_data = [['Rank', 'Diagnosis', 'Probability']]
        for i, pred in enumerate(classification_results['top_k_predictions'][:5], 1):
            diff_data.append([
                str(i),
                pred['class_name'],
                f"{pred['probability']:.4f}"
            ])
        
        diff_table = Table(diff_data, colWidths=[0.7*inch, 3*inch, 1.5*inch])
        diff_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#3498db')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 11),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ]))
        
        elements.append(diff_table)
        elements.append(Spacer(1, 0.2*inch))
        
        return elements
    
    def _create_detection_section(self, detection_results):
        """Create detection results section."""
        elements = []
        
        elements.append(Paragraph("Anomaly Detection Analysis", self.styles['SectionHeader']))
        
        num_det = detection_results['num_detections']
        
        if num_det == 0:
            detection_text = "No anomalies were detected in the scanned image."
        else:
            detection_text = f"<b>Number of Anomalies Detected:</b> {num_det}<br/><br/>"
            detection_text += "<b>Detected Anomalies:</b><br/>"
            
            for i, (cls_name, conf) in enumerate(
                zip(detection_results['class_names'], detection_results['confidences']), 1
            ):
                detection_text += f"{i}. {cls_name} - Confidence: {conf:.4f}<br/>"
        
        elements.append(Paragraph(detection_text, self.styles['BodyText']))
        elements.append(Spacer(1, 0.2*inch))
        
        return elements
    
    def _create_segmentation_section(self, segmentation_results):
        """Create segmentation results section."""
        elements = []
        
        elements.append(Paragraph("Segmentation Analysis", self.styles['SectionHeader']))
        
        area_pct = segmentation_results['area_percentage']
        num_regions = segmentation_results['num_regions']
        total_pixels = segmentation_results['segmented_area']
        
        seg_text = f"<b>Affected Area:</b> {area_pct:.2f}% of image<br/>"
        seg_text += f"<b>Number of Distinct Regions:</b> {num_regions}<br/>"
        seg_text += f"<b>Total Affected Pixels:</b> {total_pixels:,}<br/>"
        
        elements.append(Paragraph(seg_text, self.styles['BodyText']))
        elements.append(Spacer(1, 0.2*inch))
        
        return elements
    
    def _create_visualizations_section(self, visualization_paths):
        """Create visualizations section with images."""
        elements = []
        
        elements.append(PageBreak())
        elements.append(Paragraph("Visual Analysis", self.styles['SectionHeader']))
        
        for label, path in visualization_paths.items():
            if path and Path(path).exists():
                elements.append(Paragraph(f"<b>{label}</b>", self.styles['SubSection']))
                
                try:
                    img = Image(str(path), width=5*inch, height=5*inch, kind='proportional')
                    elements.append(img)
                    elements.append(Spacer(1, 0.2*inch))
                except Exception as e:
                    elements.append(Paragraph(f"Error loading image: {e}", self.styles['BodyText']))
        
        return elements
    
    def _create_clinical_interpretation(self, classification_results, detection_results, segmentation_results):
        """Create clinical interpretation section."""
        elements = []
        
        elements.append(PageBreak())
        elements.append(Paragraph("Clinical Interpretation", self.styles['SectionHeader']))
        
        interpretation = ""
        
        if classification_results:
            diagnosis = classification_results['predicted_class_name']
            confidence = classification_results['confidence']
            
            interpretation += f"The AI system has analyzed the medical image and identified the condition as <b>{diagnosis}</b> "
            interpretation += f"with a confidence level of {confidence*100:.2f}%. "
            
            if confidence >= CLASSIFICATION_THRESHOLD:
                interpretation += "This confidence level suggests a reliable diagnosis. "
            else:
                interpretation += "However, the confidence level indicates that additional diagnostic tests should be performed. "
        
        if detection_results and detection_results['num_detections'] > 0:
            num_det = detection_results['num_detections']
            interpretation += f"The detection module identified {num_det} region(s) of concern that require clinical attention. "
        
        if segmentation_results and segmentation_results['area_percentage'] > 5:
            area_pct = segmentation_results['area_percentage']
            interpretation += f"Segmentation analysis reveals that approximately {area_pct:.2f}% of the scanned area shows abnormalities. "
        
        interpretation += "<br/><br/><b>Recommended Actions:</b><br/>"
        interpretation += "1. Review findings with a qualified radiologist or medical specialist<br/>"
        interpretation += "2. Consider additional imaging or diagnostic tests if confidence is moderate or low<br/>"
        interpretation += "3. Correlate findings with patient history and clinical symptoms<br/>"
        interpretation += "4. Follow established clinical protocols for the identified condition<br/>"
        
        elements.append(Paragraph(interpretation, self.styles['BodyText']))
        elements.append(Spacer(1, 0.2*inch))
        
        return elements
    
    def _create_additional_notes(self, notes):
        """Create additional notes section."""
        elements = []
        
        elements.append(Paragraph("Additional Notes", self.styles['SectionHeader']))
        elements.append(Paragraph(notes, self.styles['BodyText']))
        elements.append(Spacer(1, 0.2*inch))
        
        return elements
    
    def _create_disclaimer(self):
        """Create disclaimer section."""
        elements = []
        
        elements.append(Spacer(1, 0.3*inch))
        
        disclaimer_style = ParagraphStyle(
            'Disclaimer',
            parent=self.styles['BodyText'],
            fontSize=8,
            textColor=colors.HexColor('#7f8c8d'),
            alignment=TA_JUSTIFY
        )
        
        disclaimer_text = (
            "<b>IMPORTANT DISCLAIMER:</b> This report is generated by an artificial intelligence system "
            "and is intended for informational and educational purposes only. It should NOT be used as the "
            "sole basis for medical diagnosis or treatment decisions. All findings must be reviewed and "
            "validated by qualified healthcare professionals. The AI system's predictions are based on "
            "patterns learned from training data and may not account for individual patient circumstances. "
            "Always consult with appropriate medical specialists before making any clinical decisions. "
            "This technology is a diagnostic aid tool and does not replace professional medical judgment."
        )
        
        elements.append(Paragraph(disclaimer_text, disclaimer_style))
        
        return elements


if __name__ == "__main__":
    """
    Example usage and testing of report generator module.
    """
    print("Medical Report Generator Module")
    print("=" * 50)
    
    # Create generator instance
    generator = MedicalReportGenerator()
    
    print("Report generator initialized successfully!")
    print(f"Reports will be saved to: {REPORTS_DIR}")

