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
from analysis.confidence_fusion import ConfidenceFusionEngine
from analysis.defect_knowledge import DefectAnalysisEngine, InspectionVerdict
from analysis.hybrid_analyzer import HybridAnalyzer
from analysis.repair_recommendation import RepairRecommendationEngine
from analysis.severity_index import SeverityIndexEngine
from database.db_client import InspectionDatabase
from detection.annotator import DefectAnnotator
from detection.yolo_detector import YOLODefectDetector
from preprocessing.adaptive_calibration import AdaptiveCalibrator, CalibrationResult
from preprocessing.image_processor import ImagePreprocessor, PreprocessResult
from reports.pdf_generator import PDFReportGenerator
from utils.logger import get_logger
from utils.timer import Timer

logger = get_logger(__name__)


@dataclass
class InspectionOutput:
    pcb_id: str
    calibration_result: CalibrationResult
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
        self.calibrator = AdaptiveCalibrator()                    # Novelty 1
        self.preprocessor = ImagePreprocessor()
        self.detector = YOLODefectDetector()
        self.hybrid_analyzer = HybridAnalyzer()
        self.confidence_fusion_engine = ConfidenceFusionEngine()  # Novelty 2
        self.severity_index_engine = SeverityIndexEngine()        # Novelty 3
        self.repair_recommendation_engine = RepairRecommendationEngine()  # Novelty 4
        self.analysis_engine = DefectAnalysisEngine()
        self.annotator = DefectAnnotator()
        self.report_generator = PDFReportGenerator()
        self.database = InspectionDatabase()
        logger.info(
            f"Pipeline ready. Detector ready={self.detector.is_ready}, "
            f"DB backend={self.database.backend_name}"
        )

    def set_calibration_reference(self, reference_image: np.ndarray) -> None:
        """
        Call once during fixed-rig setup so subsequent inspections can
        detect and compensate for camera shift/tilt (Novelty 1). Optional -
        the pipeline runs fine without it, just without shift detection.
        """
        self.calibrator.set_reference(reference_image)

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
            # 0: Adaptive self-calibration (Novelty 1) - lighting/exposure/
            # camera-shift correction, run before the standard preprocessing
            # chain so CLAHE/denoise/sharpen operate on a well-exposed image.
            calibration_result = self.calibrator.calibrate(image)
            if calibration_result.warnings:
                for w in calibration_result.warnings:
                    logger.info(f"Calibration note: {w}")

            # 1+2: Preprocessing
            preprocess_result = self.preprocessor.process(calibration_result.corrected_image)

            # 3: YOLOv8 detection
            detection_result = self.detector.detect(preprocess_result.final)

            # 4: Hybrid OpenCV verification
            verified = self.hybrid_analyzer.verify(preprocess_result.final, detection_result.detections)

            # Novelty 2: AI Confidence Verification / Fusion
            fusion_results = self.confidence_fusion_engine.fuse_all(preprocess_result.final, verified)

            # Novelty 3: Defect Severity Index (blends base severity + fused confidence)
            severity_results = self.severity_index_engine.score_all(verified, fusion_results)

            # Novelty 4: Repair Recommendation Engine
            repair_results = self.repair_recommendation_engine.recommend_all(verified)

            # 5+6: AI analysis panel + Pass/Fail verdict (now enriched with
            # fused confidence, severity index, and repair recommendations)
            verdict = self.analysis_engine.analyze(
                verified,
                fusion_results=fusion_results,
                severity_results=severity_results,
                repair_results=repair_results,
            )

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
            calibration_summary=calibration_result.summary(),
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
            calibration_result=calibration_result,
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
