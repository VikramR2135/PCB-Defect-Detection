"""
analysis/confidence_fusion.py
--------------------------------
NOVELTY 2: AI Confidence Verification (Confidence Fusion).

Rather than trusting YOLO's raw confidence score directly, this module
combines it with independent evidence from the classical OpenCV
verification stage - contour match quality, edge match quality, and
region-fill (e.g. "is there solder/copper actually missing here")
- into a single fused confidence score.

    YOLO confidence
         |
    OpenCV verification (contour / edge / fill evidence)
         |
    Confidence Fusion  ->  Final confidence + fusion breakdown
         |
    Final Decision (feeds Pass/Fail + severity index)

The fusion uses a weighted, evidence-based model rather than a naive
average: strong agreement between YOLO and OpenCV pushes confidence up
(sometimes above the raw YOLO score, matching the "95% -> 99.2%" example
from the spec), while disagreement pulls it down and is surfaced to the
operator as "AI-only, unconfirmed" so it's never silently hidden.
"""

from dataclasses import dataclass
from typing import List

import cv2
import numpy as np

from analysis.hybrid_analyzer import VerifiedDetection
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class ConfidenceFusionResult:
    yolo_confidence: float
    contour_match_score: float   # 0-1, how well an OpenCV contour lines up with the YOLO box
    edge_match_score: float      # 0-1, edge-density evidence inside the box vs. surrounding area
    fill_evidence_score: float   # 0-1, how much of the box is "evidence" (missing/extra material)
    fused_confidence: float      # final 0-1 fused score
    agreement_level: str         # "strong" | "moderate" | "weak" | "conflicting"

    def as_percent(self) -> float:
        return round(self.fused_confidence * 100, 1)


class ConfidenceFusionEngine:
    """
    Computes a fused confidence score per detection by combining YOLO's
    output confidence with three independent OpenCV-derived evidence
    signals computed over the same bounding box region.
    """

    # Fusion weights: YOLO carries the most weight (it's a learned,
    # context-aware model) but classical evidence can meaningfully move
    # the needle in both directions.
    WEIGHT_YOLO = 0.55
    WEIGHT_CONTOUR = 0.20
    WEIGHT_EDGE = 0.15
    WEIGHT_FILL = 0.10

    # Small confidence boost applied only when ALL evidence sources agree
    # strongly - mirrors the spec's "95% -> 99.2%" corroboration example.
    STRONG_AGREEMENT_BONUS = 0.04

    def __init__(self, canny_thresh1: int = 50, canny_thresh2: int = 150):
        self.canny_thresh1 = canny_thresh1
        self.canny_thresh2 = canny_thresh2

    @staticmethod
    def _crop_box(image: np.ndarray, box_xyxy: tuple, pad: int = 6):
        h, w = image.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in box_xyxy]
        x1p, y1p = max(0, x1 - pad), max(0, y1 - pad)
        x2p, y2p = min(w, x2 + pad), min(h, y2 + pad)
        if x2p <= x1p or y2p <= y1p:
            return None, None
        inner = (max(0, x1 - x1p), max(0, y1 - y1p), (x2 - x1p), (y2 - y1p))
        return image[y1p:y2p, x1p:x2p], inner

    def _contour_match_score(self, crop: np.ndarray) -> float:
        """How much of a well-formed, closed contour sits inside the crop."""
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        edges = cv2.Canny(gray, self.canny_thresh1, self.canny_thresh2)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return 0.0
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        crop_area = crop.shape[0] * crop.shape[1]
        if crop_area == 0:
            return 0.0
        # A contour occupying a moderate, non-trivial fraction of the box is
        # good evidence; too small (noise) or the entire box (background) is not.
        ratio = area / crop_area
        score = 1.0 - abs(ratio - 0.35) / 0.35
        return float(np.clip(score, 0.0, 1.0))

    def _edge_match_score(self, crop: np.ndarray) -> float:
        """Edge density inside the box relative to a healthy defect signature."""
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        edges = cv2.Canny(gray, self.canny_thresh1, self.canny_thresh2)
        density = float(np.count_nonzero(edges)) / max(edges.size, 1)
        # Empirically, real defect regions show 5-30% edge density; very low
        # (uniform/background) or very high (noise) reduces confidence.
        if density < 0.02:
            return 0.1
        if density > 0.5:
            return 0.3
        score = 1.0 - abs(density - 0.15) / 0.35
        return float(np.clip(score, 0.0, 1.0))

    def _fill_evidence_score(self, crop: np.ndarray) -> float:
        """
        Approximates "missing material" evidence via Otsu thresholding -
        useful for defects like missing_hole / missing_conductor where an
        expected region should be uniformly one color and isn't.
        """
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        _, thresholded = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        white_ratio = float(np.count_nonzero(thresholded)) / max(thresholded.size, 1)
        # Balanced foreground/background split is the strongest "something is
        # structurally different here" evidence; near-uniform crops are weak.
        score = 1.0 - abs(white_ratio - 0.5) / 0.5
        return float(np.clip(score, 0.0, 1.0))

    def fuse_single(self, image: np.ndarray, verified_detection: VerifiedDetection) -> ConfidenceFusionResult:
        det = verified_detection.detection
        crop, _ = self._crop_box(image, det.box_xyxy)

        if crop is None or crop.size == 0:
            # No usable region - fall back to YOLO confidence alone, flagged weak.
            return ConfidenceFusionResult(
                yolo_confidence=det.confidence, contour_match_score=0.0,
                edge_match_score=0.0, fill_evidence_score=0.0,
                fused_confidence=det.confidence * 0.85, agreement_level="weak",
            )

        contour_score = self._contour_match_score(crop)
        edge_score = self._edge_match_score(crop)
        fill_score = self._fill_evidence_score(crop)

        fused = (
            self.WEIGHT_YOLO * det.confidence
            + self.WEIGHT_CONTOUR * contour_score
            + self.WEIGHT_EDGE * edge_score
            + self.WEIGHT_FILL * fill_score
        )

        evidence_avg = (contour_score + edge_score + fill_score) / 3.0
        if evidence_avg > 0.75 and det.confidence > 0.85:
            fused = min(1.0, fused + self.STRONG_AGREEMENT_BONUS)
            agreement = "strong"
        elif evidence_avg > 0.55:
            agreement = "moderate"
        elif evidence_avg > 0.3:
            agreement = "weak"
        else:
            agreement = "conflicting"

        fused = float(np.clip(fused, 0.0, 1.0))

        return ConfidenceFusionResult(
            yolo_confidence=det.confidence,
            contour_match_score=round(contour_score, 3),
            edge_match_score=round(edge_score, 3),
            fill_evidence_score=round(fill_score, 3),
            fused_confidence=fused,
            agreement_level=agreement,
        )

    def fuse_all(self, image: np.ndarray, verified_detections: List[VerifiedDetection]) -> List[ConfidenceFusionResult]:
        results = [self.fuse_single(image, vd) for vd in verified_detections]
        logger.info(
            f"Confidence fusion complete for {len(results)} detection(s): "
            f"{[r.as_percent() for r in results]}"
        )
        return results
