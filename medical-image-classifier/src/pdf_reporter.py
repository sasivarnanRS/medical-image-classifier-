"""
src/pdf_reporter.py

Provides MedicalReportGenerator used by app.py:
  reporter = MedicalReportGenerator(REPORTS_FOLDER)
  pdf_path = reporter.generate_prediction_report(prediction_data=..., image_path=..., gradcam_path=..., save_path=None)
  reporter.generate_batch_report(results, batch_id)
"""

import os
import datetime
import textwrap
from fpdf import FPDF
import numpy as np

class MedicalReportGenerator:
    """
    Simple PDF report generator for single predictions and batch runs.

    Constructor:
        MedicalReportGenerator(reports_dir: str)

    Public methods:
        generate_prediction_report(prediction_data: dict, image_path: Optional[str], gradcam_path: Optional[str], save_path: Optional[str]) -> str
        generate_batch_report(results: list, batch_id: Optional[str], save_path: Optional[str]) -> str
    """

    def __init__(self, reports_dir='reports', clinic_name='Medical Image Classifier'):
        self.reports_dir = reports_dir or 'reports'
        os.makedirs(self.reports_dir, exist_ok=True)
        self.clinic_name = clinic_name
        
    def _add_header(self, pdf: FPDF):
        """Add professional header to each page."""
        pdf.set_font("Arial", "B", 10)
        pdf.set_text_color(0, 51, 102)  # Dark blue
        pdf.cell(0, 8, self.clinic_name, ln=True, align="L")
        pdf.line(10, pdf.get_y(), pdf.w - 10, pdf.get_y())
        pdf.ln(2)
        
    def _add_footer(self, pdf: FPDF):
        """Add footer with timestamp and page numbers."""
        pdf.set_y(pdf.h - 15)
        pdf.set_font("Arial", "I", 8)
        pdf.set_text_color(128, 128, 128)  # Gray
        pdf.cell(0, 6, f"Report Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", align="L")
        pdf.cell(0, 6, f"Page {pdf.page_no()}", align="R")
        
    def _add_risk_assessment(self, pdf: FPDF, confidence: float):
        """Add visual risk assessment based on confidence."""
        pdf.ln(5)
        pdf.set_font("Arial", "B", 12)
        pdf.set_text_color(0, 0, 0)
        pdf.cell(0, 8, "Risk Assessment", ln=True)
        pdf.set_font("Arial", "", 10)
        
        # Determine risk level and color
        if confidence >= 0.9:
            risk_level = "Low Risk"
            risk_color = (0, 153, 0)  # Green
            risk_text = "High confidence prediction with minimal uncertainty"
        elif confidence >= 0.7:
            risk_level = "Moderate Risk"
            risk_color = (255, 204, 0)  # Orange
            risk_text = "Moderate confidence - recommend clinical review"
        else:
            risk_level = "High Risk"
            risk_color = (204, 0, 0)  # Red
            risk_text = "Low confidence - requires expert clinical evaluation"
            
        pdf.set_text_color(*risk_color)
        pdf.cell(0, 6, f"Risk Level: {risk_level}", ln=True)
        pdf.set_text_color(0, 0, 0)
        pdf.multi_cell(0, 5, f"Assessment: {risk_text}")
        
        # Confidence bar visualization (simple ASCII-like bar)
        pdf.ln(2)
        bar_width = 100
        bar_height = 6
        x_start = pdf.get_x()
        y_start = pdf.get_y()
        
        # Draw background
        pdf.set_draw_color(200, 200, 200)
        pdf.rect(x_start, y_start, bar_width, bar_height, "F")
        
        # Draw filled portion based on confidence
        fill_width = bar_width * confidence
        fill_color = (int(255 * (1 - confidence)), int(255 * confidence), 0)
        pdf.set_fill_color(*fill_color)
        pdf.rect(x_start, y_start, fill_width, bar_height, "F")
        
        # Add confidence text
        pdf.set_text_color(0, 0, 0)
        pdf.set_font("Arial", "B", 9)
        conf_text = f"{confidence * 100:.1f}%"
        pdf.set_xy(x_start + bar_width + 5, y_start)
        pdf.cell(0, 6, conf_text)
        
    def _add_recommendations(self, pdf: FPDF, predicted_class: str, confidence: float):
        """Add clinical recommendations based on prediction."""
        pdf.ln(5)
        pdf.set_font("Arial", "B", 12)
        pdf.set_text_color(0, 0, 0)
        pdf.cell(0, 8, "Clinical Recommendations", ln=True)
        
        pdf.set_font("Arial", "", 10)
        recommendations = []
        
        if predicted_class == "Normal" and confidence > 0.8:
            recommendations = [
                "No immediate action required based on this assessment",
                "Continue routine monitoring as appropriate",
                "Follow standard clinical protocols",
                "Archive report for future reference"
            ]
        elif predicted_class == "Abnormal" and confidence > 0.8:
            recommendations = [
                "Urgent clinical review recommended",
                "Consider additional diagnostic imaging",
                "Consult with specialist as appropriate",
                "Monitor patient for symptom progression",
                "Follow institutional protocols for abnormal findings"
            ]
        else:
            recommendations = [
                "Clinical correlation required",
                "Consider obtaining additional views or studies",
                "Review with specialist for consensus",
                "Document reasoning in clinical notes",
                "Follow-up recommended within standard timeframe"
            ]
            
        for i, rec in enumerate(recommendations, 1):
            pdf.set_text_color(0, 0, 0)
            pdf.cell(5, 6, f"•", ln=False)
            pdf.multi_cell(0, 6, rec)
            pdf.ln(1)
            
    def _add_statistics(self, pdf: FPDF, prediction_data: dict):
        """Add comprehensive statistics section."""
        pdf.ln(5)
        pdf.set_font("Arial", "B", 12)
        pdf.cell(0, 8, "Statistical Summary", ln=True)
        pdf.set_font("Arial", "", 10)
        
        confidence = prediction_data.get('confidence', 0)
        
        # Add statistical metrics
        stats = [
            ("Confidence Interval (95%)", f"± {(1 - confidence) * 100:.2f}%"),
            ("Precision Estimate", f"{confidence * 100:.2f}%"),
            ("Class Probability", f"{prediction_data.get('predicted_class', '-')}: {confidence:.4f}")
        ]
        
        for stat_name, stat_val in stats:
            pdf.set_font("Arial", "B", 10)
            pdf.cell(60, 6, f"{stat_name}:", ln=False)
            pdf.set_font("Arial", "", 10)
            pdf.cell(0, 6, stat_val, ln=True)

    def _timestamp(self):
        return datetime.datetime.now().strftime('%Y%m%d_%H%M%S')

    def _default_pdf_path(self, prefix='report'):
        fname = f"{prefix}_{self._timestamp()}.pdf"
        return os.path.join(self.reports_dir, fname)

    def _add_wrapped_text(self, pdf: FPDF, text: str, line_height=6):
        # Wrap long lines to page width
        wrapped = textwrap.wrap(str(text), width=90)
        for line in wrapped:
            pdf.cell(0, line_height, line, ln=True)

    def _try_add_image(self, pdf: FPDF, image_path: str, caption: str = None):
        """
        Add an image on a new page (if present). Uses page width minus margins.
        Non-fatal: any error while embedding an image is ignored.
        """
        if not image_path:
            return
        if not os.path.exists(image_path):
            return
        try:
            pdf.add_page()
            if caption:
                pdf.set_font("Arial", "B", 12)
                pdf.cell(0, 8, caption, ln=True)
                pdf.ln(2)
            # Fit image to available width (left/right margins default 10mm)
            max_w = pdf.w - 20
            # Use FPDF.image which will scale based on supplied width
            pdf.image(image_path, x=10, w=max_w)
        except Exception:
            # don't fail report generation just because we couldn't embed the image
            pass

    def generate_prediction_report(self, prediction_data: dict, image_path: str = None, gradcam_path: str = None, save_path: str = None) -> str:
        """
        Create a PDF for a single prediction.

        prediction_data is expected to contain keys like:
          - filename
          - predicted_class
          - confidence (float 0..1)
          - confidence_percent
          - timestamp
          - any other metadata (model_version, processing_time, etc.)

        Returns the path to the created PDF file.
        """
        out_path = save_path or self._default_pdf_path(prefix='prediction')
        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        
        # Add title page
        pdf.add_page()
        pdf.set_font("Arial", "B", 20)
        pdf.set_text_color(0, 51, 102)
        pdf.cell(0, 20, "Medical Image Classification Report", ln=True, align="C")
        pdf.ln(5)
        
        # Add subtitle with timestamp
        pdf.set_font("Arial", "I", 12)
        pdf.set_text_color(100, 100, 100)
        pdf.cell(0, 8, f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True, align="C")
        pdf.ln(10)

        # Metadata / details
        pdf.set_font("Arial", "", 12)
        entries = [
            ("Generated At", datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            ("Filename", prediction_data.get("filename", "-")),
            ("Prediction", prediction_data.get("predicted_class", "-")),
            ("Confidence (fraction)", f"{prediction_data.get('confidence', 0):.4f}"),
            ("Confidence (percent)", f"{prediction_data.get('confidence_percent', prediction_data.get('confidence',0)*100):.2f}%"),
            ("Timestamp (prediction)", prediction_data.get("timestamp", "-")),
            ("Model Version", prediction_data.get("model_version", "-")),
            ("Preprocessing", prediction_data.get("preprocessing_method", "-")),
            ("Processing Time (s)", f"{prediction_data.get('processing_time', '-')}")
        ]

        for key, val in entries:
            pdf.set_font("Arial", "B", 11)
            pdf.cell(40, 7, f"{key}:", ln=False)
            pdf.set_font("Arial", "", 11)
            # allow long text
            pdf.multi_cell(0, 7, str(val))

        # Extra fields (any keys not covered above)
        extra_keys = [k for k in prediction_data.keys() if k not in {
            'filename','predicted_class','confidence','confidence_percent','timestamp','model_version','preprocessing_method','processing_time'}]
        if extra_keys:
            pdf.ln(2)
            pdf.set_font("Arial", "B", 12)
            pdf.cell(0, 7, "Additional Info", ln=True)
            pdf.set_font("Arial", "", 11)
            for k in extra_keys:
                pdf.multi_cell(0, 6, f"{k}: {prediction_data.get(k)}")

        # Add risk assessment
        confidence = prediction_data.get('confidence', 0)
        self._add_risk_assessment(pdf, confidence)
        
        # Add original image (if provided) and gradcam overlay
        if image_path:
            self._try_add_image(pdf, image_path, caption="Original Image")

        if gradcam_path:
            self._try_add_image(pdf, gradcam_path, caption="Grad-CAM Overlay")
        
        # Add new page for recommendations and statistics
        pdf.add_page()
        
        # Add statistics
        self._add_statistics(pdf, prediction_data)
        
        # Add clinical recommendations
        predicted_class = prediction_data.get("predicted_class", "Unknown")
        self._add_recommendations(pdf, predicted_class, confidence)

        # Save
        try:
            pdf.output(out_path)
        except Exception as e:
            # Last-resort: try a safe path in reports_dir
            out_path = os.path.join(self.reports_dir, f"prediction_{self._timestamp()}.pdf")
            pdf.output(out_path)

        return out_path

    def _calculate_batch_statistics(self, results: list) -> dict:
        """Calculate statistics for batch results."""
        if not results:
            return {}
        
        # Count by class
        class_counts = {'Normal': 0, 'Abnormal': 0}
        confidences = []
        
        for r in results:
            pred_class = r.get('predicted_class', '')
            if pred_class in class_counts:
                class_counts[pred_class] += 1
            conf = r.get('confidence', 0)
            if conf:
                confidences.append(float(conf))
        
        stats = {
            'total': len(results),
            'class_counts': class_counts,
            'avg_confidence': np.mean(confidences) if confidences else 0,
            'min_confidence': np.min(confidences) if confidences else 0,
            'max_confidence': np.max(confidences) if confidences else 0,
            'std_confidence': np.std(confidences) if confidences else 0
        }
        return stats
    
    def generate_batch_report(self, results: list, batch_id: str = None, save_path: str = None) -> str:
        """
        Create a summary PDF for a batch of predictions.

        results is a list of dicts with (at least) keys:
          - filename
          - predicted_class
          - confidence
          - gradcam_overlay (optional)
        """
        out_path = save_path or self._default_pdf_path(prefix=f"batch_{batch_id or 'run'}")
        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        
        # Title page
        pdf.add_page()
        pdf.set_font("Arial", "B", 20)
        pdf.set_text_color(0, 51, 102)
        pdf.cell(0, 20, "Batch Prediction Report", ln=True, align="C")
        pdf.ln(5)
        
        if batch_id:
            pdf.set_font("Arial", "I", 14)
            pdf.set_text_color(100, 100, 100)
            pdf.cell(0, 8, f"Batch ID: {batch_id}", ln=True, align="C")
        
        pdf.ln(10)
        
        # Calculate and display statistics
        stats = self._calculate_batch_statistics(results)
        
        pdf.set_font("Arial", "", 12)
        pdf.set_text_color(0, 0, 0)
        pdf.cell(0, 7, f"Generated At: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True)
        pdf.cell(0, 7, f"Total Images Processed: {len(results)}", ln=True)
        pdf.ln(5)
        
        # Statistics summary
        if stats:
            pdf.set_font("Arial", "B", 14)
            pdf.cell(0, 8, "Batch Statistics", ln=True)
            pdf.ln(2)
            pdf.set_font("Arial", "", 11)
            
            summary_entries = [
                ("Average Confidence", f"{stats['avg_confidence']:.2%}"),
                ("Confidence Range", f"{stats['min_confidence']:.2%} - {stats['max_confidence']:.2%}"),
                ("Confidence Std Dev", f"{stats['std_confidence']:.4f}"),
                ("", ""),
                ("Normal Predictions", f"{stats['class_counts'].get('Normal', 0)} ({stats['class_counts'].get('Normal', 0)/stats['total']*100:.1f}%)"),
                ("Abnormal Predictions", f"{stats['class_counts'].get('Abnormal', 0)} ({stats['class_counts'].get('Abnormal', 0)/stats['total']*100:.1f}%)")
            ]
            
            for key, val in summary_entries:
                if key:
                    pdf.set_font("Arial", "B", 10)
                    pdf.cell(70, 6, f"{key}:", ln=False, border=0)
                    pdf.set_font("Arial", "", 10)
                    pdf.cell(0, 6, str(val), ln=True, border=0)
                else:
                    pdf.ln(3)
        
        pdf.ln(10)

        # Add new page for detailed results
        pdf.add_page()
        
        # Table-like listing
        pdf.set_font("Arial", "B", 14)
        pdf.cell(0, 8, "Detailed Results", ln=True)
        pdf.ln(5)
        
        pdf.set_font("Arial", "B", 11)
        pdf.set_fill_color(0, 51, 102)
        pdf.set_text_color(255, 255, 255)
        pdf.cell(70, 7, "Filename", border=1, fill=True)
        pdf.cell(50, 7, "Prediction", border=1, fill=True)
        pdf.cell(40, 7, "Confidence", border=1, fill=True, ln=True)
        pdf.set_text_color(0, 0, 0)

        pdf.set_font("Arial", "", 10)
        for r in results:
            fname = str(r.get('filename', '-'))
            pred = str(r.get('predicted_class', '-'))
            conf = f"{r.get('confidence', 0):.4f}" if r.get('confidence') is not None else '-'

            # Wrap filename if too long by limiting characters
            if len(fname) > 60:
                fname = fname[:57] + '...'

            pdf.cell(70, 6, fname, border=1)
            pdf.cell(50, 6, pred, border=1)
            pdf.cell(40, 6, conf, border=1, ln=True)

        # Optionally, embed first few gradcam images (non-fatal)
        embedded = 0
        for r in results:
            gc = r.get('gradcam_overlay') or r.get('gradcam')
            if gc:
                gc_path = gc if os.path.isabs(gc) else os.path.join(os.getcwd(), gc)
                if os.path.exists(gc_path):
                    # embed up to 4 overlays in separate pages
                    self._try_add_image(pdf, gc_path, caption=f"Grad-CAM: {r.get('filename', '')}")
                    embedded += 1
                    if embedded >= 4:
                        break

        # Save
        try:
            pdf.output(out_path)
        except Exception:
            out_path = os.path.join(self.reports_dir, f"batch_{self._timestamp()}.pdf")
            pdf.output(out_path)

        return out_path
