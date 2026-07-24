"""
pipeline.py
------------
The InspectionPipeline class orchestrates every module end-to-end:

    Acquisition -> Preprocessing -> YOLOv8 Detection -> Hybrid OpenCV
    Verification -> AI Analysis / Pass-Fail -> Annotation -> PDF Report
    -> Database Save

This is the single object the Streamlit UI (or a future webcam / batch
script) calls into, so the UI layer stays "dumb" and every module stays
independently testable.
"""

import os
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

import config
from analysis.defect_knowledge import DefectAnalysisEngine, InspectionVerdict
from analysis.hybrid_analyzer import HybridAnalyzer
from database.db_client import InspectionDatabase
from detection.annotator import DefectAnnotator
from detection.yolo_detector import YOLODefectDetector
from preprocessing.image_processor import ImagePreprocessor, PreprocessResult
from reports.pdf_generator import PDFReportGenerator
from utils.logger import get_logger
from utils.timer import Timer

logger = get_logger(__name__)


@dataclass
class InspectionOutput:
    pcb_id: str
    preprocess_result: PreprocessResult
    annotated_image: np.ndarray
    annotated_image_path: str
    verdict: InspectionVerdict
    total_processing_time_seconds: float
    pdf_path: str
    db_record_id: str
    model_used: str


class InspectionPipeline:
    """
    A thin façade wiring together preprocessing, detection, hybrid
    analysis, reporting, and storage. One instance can be reused across
    many inspections (models are loaded once).
    """

    def __init__(self):
        logger.info("Initializing InspectionPipeline components...")
        self.preprocessor = ImagePreprocessor()
        self.detector = YOLODefectDetector()
        self.hybrid_analyzer = HybridAnalyzer()
        self.analysis_engine = DefectAnalysisEngine()
        self.annotator = DefectAnnotator()
        self.report_generator = PDFReportGenerator()
        self.database = InspectionDatabase()
        logger.info(
            f"Pipeline ready. Detector ready={self.detector.is_ready}, "
            f"DB backend={self.database.backend_name}"
        )

    def run(
        self,
        image: np.ndarray,
        pcb_id: str,
        inspector_name: str = config.INSPECTOR_DEFAULT_NAME,
        save_to_db: bool = True,
    ) -> InspectionOutput:
        """
        Run the full inspection pipeline on a single raw BGR image and
        return every artifact the UI needs to render + persist.
        """
        with Timer() as total_timer:
            # 1+2: Preprocessing
            preprocess_result = self.preprocessor.process(image)

            # 3: YOLOv8 detection
            detection_result = self.detector.detect(preprocess_result.final)

            # 4: Hybrid OpenCV verification
            verified = self.hybrid_analyzer.verify(preprocess_result.final, detection_result.detections)

            # 5+6: AI analysis panel + Pass/Fail verdict
            verdict = self.analysis_engine.analyze(verified)

            # Annotate image (draw boxes on the enhanced/final preprocessed image)
            annotated_image = self.annotator.annotate(
                preprocess_result.final, detection_result.detections
            )
            annotated_path = self._save_annotated_image(annotated_image, pcb_id)

        # 7: PDF report (generated after the timer closes so the report can
        # include the true end-to-end processing time)
        pdf_path = self.report_generator.generate(
            pcb_id=pcb_id,
            annotated_image_path=annotated_path,
            verdict=verdict,
            processing_time_seconds=total_timer.elapsed_seconds,
            inspector_name=inspector_name,
        )

        # 8: Save to cloud/local database
        db_record_id = ""
        if save_to_db:
            defect_types = [a.defect_name for a in verdict.analyses]
            db_record_id = self.database.save_inspection(
                pcb_id=pcb_id,
                total_defects=verdict.total_defects,
                defect_types=defect_types,
                result=verdict.result,
                pdf_path=pdf_path,
                annotated_image_path=annotated_path,
                processing_time_seconds=total_timer.elapsed_seconds,
                inspector_name=inspector_name,
            )

        logger.info(
            f"Inspection complete for PCB '{pcb_id}': {verdict.result} "
            f"({verdict.total_defects} defects) in {total_timer.elapsed_seconds:.3f}s"
        )

        return InspectionOutput(
            pcb_id=pcb_id,
            preprocess_result=preprocess_result,
            annotated_image=annotated_image,
            annotated_image_path=annotated_path,
            verdict=verdict,
            total_processing_time_seconds=total_timer.elapsed_seconds,
            pdf_path=pdf_path,
            db_record_id=db_record_id,
            model_used=detection_result.model_used,
        )

    @staticmethod
    def _save_annotated_image(annotated_image: np.ndarray, pcb_id: str) -> str:
        from datetime import datetime

        safe_pcb_id = "".join(c for c in pcb_id if c.isalnum() or c in "-_") or "UNKNOWN"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{safe_pcb_id}_{timestamp}.png"
        path = os.path.join(str(config.ANNOTATED_DIR), filename)
        cv2.imwrite(path, annotated_image)
        return path
