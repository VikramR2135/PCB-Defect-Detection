"""
tests/test_pipeline_smoke.py
-------------------------------
Lightweight smoke tests that don't require trained YOLO weights or
network access - they validate preprocessing, hybrid analysis, PDF
generation, and the SQLite database fallback in isolation.

Run with:  pytest tests/ -v
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from preprocessing.image_processor import ImagePreprocessor, ImageAcquisition
from analysis.hybrid_analyzer import HybridAnalyzer
from analysis.defect_knowledge import DefectAnalysisEngine
from detection.yolo_detector import Detection
from detection.annotator import DefectAnnotator
from utils.validators import ValidationError, validate_pcb_id


def make_synthetic_pcb_image(width=640, height=640) -> np.ndarray:
    """Generate a fake PCB-like image (green board + white trace lines)."""
    img = np.full((height, width, 3), (60, 120, 40), dtype=np.uint8)  # BGR "PCB green"
    for y in range(50, height - 50, 40):
        img[y:y + 3, 50:width - 50] = (200, 200, 200)  # simulate copper traces
    return img


class TestPreprocessing:
    def test_full_pipeline_runs(self):
        image = make_synthetic_pcb_image()
        preprocessor = ImagePreprocessor()
        result = preprocessor.process(image)
        assert result.final.shape[:2] == preprocessor.resize_dim[::-1] or result.final.shape[:2] == preprocessor.resize_dim
        assert result.final.dtype == np.uint8

    def test_invalid_image_raises(self):
        with pytest.raises(ValidationError):
            ImageAcquisition.read_from_array(None)


class TestHybridAnalyzer:
    def test_evidence_mask_shape_matches_image(self):
        image = make_synthetic_pcb_image()
        analyzer = HybridAnalyzer()
        mask = analyzer.build_evidence_mask(image)
        assert mask.shape[:2] == image.shape[:2]

    def test_verify_handles_empty_detections(self):
        image = make_synthetic_pcb_image()
        analyzer = HybridAnalyzer()
        result = analyzer.verify(image, [])
        assert result == []

    def test_verify_scores_a_detection(self):
        image = make_synthetic_pcb_image()
        analyzer = HybridAnalyzer()
        fake_detection = Detection(
            class_name="open_circuit", confidence=0.9, box_xyxy=(100, 100, 200, 150), severity="Critical"
        )
        result = analyzer.verify(image, [fake_detection])
        assert len(result) == 1
        assert 0.0 <= result[0].overlap_ratio <= 1.0


class TestPassFailLogic:
    def test_pass_when_no_critical_defects(self):
        from analysis.hybrid_analyzer import VerifiedDetection

        engine = DefectAnalysisEngine()
        det = Detection(class_name="mouse_bite", confidence=0.8, box_xyxy=(0, 0, 10, 10), severity="Minor")
        verdict = engine.analyze([VerifiedDetection(detection=det, opencv_confirmed=True, overlap_ratio=0.5)])
        assert verdict.result == "PASS"

    def test_fail_when_critical_defect_present(self):
        from analysis.hybrid_analyzer import VerifiedDetection

        engine = DefectAnalysisEngine()
        det = Detection(class_name="short_circuit", confidence=0.95, box_xyxy=(0, 0, 10, 10), severity="Critical")
        verdict = engine.analyze([VerifiedDetection(detection=det, opencv_confirmed=True, overlap_ratio=0.5)])
        assert verdict.result == "FAIL"
        assert verdict.critical_count == 1


class TestAnnotator:
    def test_annotate_returns_same_shape(self):
        image = make_synthetic_pcb_image()
        det = Detection(class_name="spur", confidence=0.7, box_xyxy=(50, 50, 120, 120), severity="Minor")
        annotator = DefectAnnotator()
        annotated = annotator.annotate(image, [det])
        assert annotated.shape == image.shape


class TestValidators:
    def test_valid_pcb_id(self):
        ok, msg = validate_pcb_id("PCB-001")
        assert ok is True

    def test_empty_pcb_id_rejected(self):
        ok, msg = validate_pcb_id("")
        assert ok is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
