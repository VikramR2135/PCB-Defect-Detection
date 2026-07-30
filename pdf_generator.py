"""
reports/pdf_generator.py
--------------------------
Module 7: PDF Report generation.

Builds a professional, print-ready PDF inspection report containing the
company header, PCB metadata, the annotated image, the full defect
table, and the final Pass/Fail verdict. Saved automatically under
outputs/reports/.
"""

import os
from datetime import datetime
from typing import Optional, List

import cv2
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image as RLImage,
    HRFlowable,
)

import config
from analysis.defect_knowledge import InspectionVerdict
from utils.logger import get_logger

logger = get_logger(__name__)

VERDICT_COLOR = {"PASS": colors.HexColor("#1a7f37"), "FAIL": colors.HexColor("#cf222e")}
SEVERITY_COLOR = {
    "Critical": colors.HexColor("#cf222e"),
    "Moderate": colors.HexColor("#bf8700"),
    "Minor": colors.HexColor("#1a7f37"),
}


class PDFReportGenerator:
    """Generates a company-branded PCB inspection PDF report."""

    def __init__(self, company_name: str = config.COMPANY_NAME, logo_path: Optional[str] = config.REPORT_LOGO_PATH):
        self.company_name = company_name
        self.logo_path = logo_path
        self.styles = getSampleStyleSheet()
        self._register_custom_styles()

    def _register_custom_styles(self):
        self.styles.add(
            ParagraphStyle(
                name="ReportTitle", fontSize=18, leading=22, spaceAfter=4,
                textColor=colors.HexColor("#0b3d91"), fontName="Helvetica-Bold",
            )
        )
        self.styles.add(
            ParagraphStyle(
                name="SubHeader", fontSize=11, leading=14,
                textColor=colors.HexColor("#333333"), fontName="Helvetica",
            )
        )
        self.styles.add(
            ParagraphStyle(
                name="SectionHeader", fontSize=13, leading=16, spaceBefore=12, spaceAfter=6,
                textColor=colors.HexColor("#0b3d91"), fontName="Helvetica-Bold",
            )
        )

    def generate(
        self,
        pcb_id: str,
        annotated_image_path: str,
        verdict: InspectionVerdict,
        processing_time_seconds: float,
        inspector_name: str = config.INSPECTOR_DEFAULT_NAME,
        output_dir: str = str(config.REPORTS_DIR),
        calibration_summary: Optional[str] = None,
    ) -> str:
        """
        Build and save the PDF. Returns the absolute path to the saved file.
        """
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_pcb_id = "".join(c for c in pcb_id if c.isalnum() or c in "-_") or "UNKNOWN"
        filename = f"Inspection_Report_{safe_pcb_id}_{timestamp}.pdf"
        output_path = os.path.join(output_dir, filename)

        doc = SimpleDocTemplate(
            output_path, pagesize=A4,
            leftMargin=18 * mm, rightMargin=18 * mm, topMargin=15 * mm, bottomMargin=15 * mm,
        )
        elements = []

        # ---- Header ----
        elements.append(Paragraph(self.company_name, self.styles["ReportTitle"]))
        elements.append(Paragraph("PCB Automated Inspection Report", self.styles["SubHeader"]))
        elements.append(HRFlowable(width="100%", color=colors.HexColor("#0b3d91"), thickness=1.2, spaceAfter=8, spaceBefore=6))

        # ---- Metadata table ----
        inspection_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        meta_data = [
            ["PCB ID:", pcb_id, "Inspection Date:", inspection_date],
            ["Inspector:", inspector_name, "Processing Time:", f"{processing_time_seconds:.3f} s"],
            ["Total Defects:", str(verdict.total_defects), "Final Result:", verdict.result],
        ]
        meta_table = Table(meta_data, colWidths=[32 * mm, 62 * mm, 32 * mm, 50 * mm])
        meta_table.setStyle(
            TableStyle([
                ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9.5),
                ("TEXTCOLOR", (3, 2), (3, 2), VERDICT_COLOR.get(verdict.result, colors.black)),
                ("FONTNAME", (3, 2), (3, 2), "Helvetica-Bold"),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#dddddd")),
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f6f8fa")),
            ])
        )
        elements.append(meta_table)

        if calibration_summary:
            elements.append(Spacer(1, 4))
            elements.append(
                Paragraph(f"<i>Adaptive self-calibration: {calibration_summary}</i>",
                          ParagraphStyle(name="CalNote", fontSize=8, textColor=colors.HexColor("#666666")))
            )

        elements.append(Spacer(1, 12))

        # ---- Annotated image ----
        elements.append(Paragraph("Annotated PCB Image", self.styles["SectionHeader"]))
        if annotated_image_path and os.path.exists(annotated_image_path):
            img = cv2.imread(annotated_image_path)
            if img is not None:
                h, w = img.shape[:2]
                max_width = 170 * mm
                display_width = max_width
                display_height = display_width * (h / w)
                max_height = 110 * mm
                if display_height > max_height:
                    display_height = max_height
                    display_width = display_height * (w / h)
                elements.append(RLImage(annotated_image_path, width=display_width, height=display_height))
        else:
            elements.append(Paragraph("Annotated image not available.", self.styles["Normal"]))
        elements.append(Spacer(1, 10))

        # ---- Defect summary table ----
        elements.append(Paragraph("Detected Defects", self.styles["SectionHeader"]))
        if verdict.analyses:
            table_data = [["Defect", "Confidence", "Severity", "Cause", "Recommendation"]]
            for a in verdict.analyses:
                table_data.append([
                    a.defect_name.replace("_", " ").title(),
                    f"{a.confidence * 100:.1f}%",
                    a.severity,
                    Paragraph(a.cause, self.styles["Normal"]),
                    Paragraph(a.recommendation, self.styles["Normal"]),
                ])
            defect_table = Table(
                table_data, colWidths=[28 * mm, 20 * mm, 20 * mm, 55 * mm, 55 * mm], repeatRows=1
            )
            style_cmds = [
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0b3d91")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#dddddd")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f6f8fa")]),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
            for i, a in enumerate(verdict.analyses, start=1):
                style_cmds.append(
                    ("TEXTCOLOR", (2, i), (2, i), SEVERITY_COLOR.get(a.severity, colors.black))
                )
                style_cmds.append(("FONTNAME", (2, i), (2, i), "Helvetica-Bold"))
            defect_table.setStyle(TableStyle(style_cmds))
            elements.append(defect_table)
        else:
            elements.append(Paragraph("No defects detected. Board appears clean.", self.styles["Normal"]))

        elements.append(Spacer(1, 14))

        # ---- AI Confidence Verification + Defect Severity Index ----
        has_fusion_data = any(a.fused_confidence is not None for a in verdict.analyses)
        if has_fusion_data:
            elements.append(Paragraph("AI Confidence Verification &amp; Severity Index", self.styles["SectionHeader"]))
            fusion_table_data = [["Defect", "YOLO Conf.", "Fused Conf.", "Agreement", "Severity Index", "Est. Repair"]]
            for a in verdict.analyses:
                fusion_table_data.append([
                    a.defect_name.replace("_", " ").title(),
                    f"{a.confidence * 100:.1f}%",
                    f"{a.fused_confidence * 100:.1f}%" if a.fused_confidence is not None else "-",
                    (a.agreement_level or "-").title(),
                    f"{a.severity_score:.1f}/10" if a.severity_score is not None else "-",
                    f"₹{a.repair_cost_inr:.0f}, {a.repair_time_minutes:.0f} min"
                    if a.repair_cost_inr is not None else "-",
                ])
            fusion_table = Table(
                fusion_table_data, colWidths=[30 * mm, 22 * mm, 22 * mm, 24 * mm, 24 * mm, 36 * mm], repeatRows=1
            )
            fusion_table.setStyle(TableStyle([
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0b3d91")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#dddddd")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f6f8fa")]),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]))
            elements.append(fusion_table)
            elements.append(Spacer(1, 14))

        # ---- Repair Recommendations ----
        has_repair_data = any(a.replacement_part for a in verdict.analyses)
        if has_repair_data:
            elements.append(Paragraph("Repair Recommendations", self.styles["SectionHeader"]))
            for a in verdict.analyses:
                if not a.replacement_part:
                    continue
                elements.append(
                    Paragraph(f"<b>{a.defect_name.replace('_', ' ').title()}</b> — {a.replacement_part}",
                              self.styles["Normal"])
                )
                for step in a.inspection_steps:
                    elements.append(Paragraph(f"&nbsp;&nbsp;• {step}", self.styles["Normal"]))
                elements.append(Spacer(1, 6))
            elements.append(Spacer(1, 8))

        # ---- Final verdict banner ----
        verdict_style = ParagraphStyle(
            name="Verdict", fontSize=16, fontName="Helvetica-Bold",
            textColor=colors.white, alignment=1,
            backColor=VERDICT_COLOR.get(verdict.result, colors.grey),
            borderPadding=8,
        )
        elements.append(Paragraph(f"FINAL RESULT: {verdict.result}", verdict_style))

        elements.append(Spacer(1, 10))
        elements.append(
            Paragraph(
                f"Critical: {verdict.critical_count} | Moderate: {verdict.moderate_count} | "
                f"Minor: {verdict.minor_count}",
                self.styles["Normal"],
            )
        )

        doc.build(elements)
        logger.info(f"PDF report saved to {output_path}")
        return output_path
