"""
hybrid_verifier.py
--------------------
Module 4: Hybrid Analysis.

After YOLOv8 proposes defect candidates, this module re-examines each
candidate's local image patch with classic OpenCV techniques (edges,
contours, morphology, connected components) and assigns a
`verified: bool` flag plus a `verification_score`. This acts as a
lightweight false-positive filter that doesn't require any additional
training data — useful on noisy, low-quality camera feeds.
"""

from dataclasses import dataclass
from typing import List

import cv2
import numpy as np

from detection.yolo_detector import Detection
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class VerifiedDetection:
    class_name: str
    confidence: float
    bbox: tuple
    verified: bool
    verification_score: float


class HybridVerifier:
    """
    Applies edge detection, contour analysis, morphological operations,
    and connected-component analysis to the region-of-interest (ROI) of
    each YOLO detection to confirm whether it corresponds to a genuine
    structural anomaly rather than noise, glare, or a misclassification.
    """

    def __init__(
        self,
        canny_low: int = 50,
        canny_high: int = 150,
        min_contour_area: float = 4.0,
        verification_threshold: float = 0.15,
    ):
        self.canny_low = canny_low
        self.canny_high = canny_high
        self.min_contour_area = min_contour_area
        self.verification_threshold = verification_threshold

    # ------------------------------------------------------------------
    def _extract_roi(self, image: np.ndarray, bbox: tuple, pad: int = 4) -> np.ndarray:
        h, w = image.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in bbox]
        x1 = max(0, x1 - pad)
        y1 = max(0, y1 - pad)
        x2 = min(w, x2 + pad)
        y2 = min(h, y2 + pad)
        if x2 <= x1 or y2 <= y1:
            return np.zeros((1, 1), dtype=np.uint8)
        return image[y1:y2, x1:x2]

    def _edge_density(self, roi_gray: np.ndarray) -> float:
        """Fraction of pixels that are edges — genuine defects (breaks,
        shorts, missing copper) usually produce a distinct edge signature."""
        edges = cv2.Canny(roi_gray, self.canny_low, self.canny_high)
        return float(np.count_nonzero(edges)) / edges.size

    def _contour_irregularity(self, roi_gray: np.ndarray) -> float:
        """
        Measures how irregular the dominant contour shape is
        (perimeter^2 / area). Regular PCB features (straight traces,
        circular holes) score low; irregular etching defects score high.
        """
        _, thresh = cv2.threshold(roi_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = [c for c in contours if cv2.contourArea(c) >= self.min_contour_area]
        if not contours:
            return 0.0
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        perimeter = cv2.arcLength(largest, True)
        if area == 0:
            return 0.0
        irregularity = (perimeter ** 2) / (4 * np.pi * area)  # 1.0 for a perfect circle
        return float(irregularity)

    def _morphological_signal(self, roi_gray: np.ndarray) -> float:
        """
        Opens/closes the thresholded ROI; a large difference between the
        original mask and its morphologically-cleaned version indicates
        small isolated artifacts (mouse bites, spurs, spurious copper).
        """
        _, mask = cv2.threshold(roi_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = np.ones((3, 3), np.uint8)
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        diff = cv2.absdiff(mask, opened)
        return float(np.count_nonzero(diff)) / diff.size if diff.size else 0.0

    def _connected_components_count(self, roi_gray: np.ndarray) -> int:
        """Number of disconnected foreground blobs — a proxy for broken
        traces (Open Circuit) vs. a single continuous trace."""
        _, mask = cv2.threshold(roi_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        num_labels, _ = cv2.connectedComponents(mask)
        return max(0, num_labels - 1)  # subtract background label

    # ------------------------------------------------------------------
    def verify(self, image: np.ndarray, detections: List[Detection]) -> List[VerifiedDetection]:
        """
        Run the hybrid OpenCV pipeline over each YOLO detection's ROI and
        return a verification-augmented detection list.
        """
        verified_list: List[VerifiedDetection] = []

        for det in detections:
            roi = self._extract_roi(image, det.bbox)
            if roi.size == 0 or roi.shape[0] < 2 or roi.shape[1] < 2:
                verified_list.append(
                    VerifiedDetection(det.class_name, det.confidence, det.bbox, False, 0.0)
                )
                continue

            roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi

            try:
                edge_density = self._edge_density(roi_gray)
                irregularity = self._contour_irregularity(roi_gray)
                morph_signal = self._morphological_signal(roi_gray)
                cc_count = self._connected_components_count(roi_gray)
            except cv2.error as e:
                logger.warning(f"Hybrid verification failed on ROI, skipping: {e}")
                verified_list.append(
                    VerifiedDetection(det.class_name, det.confidence, det.bbox, True, 0.0)
                )
                continue

            # Combine signals into a single normalized verification score.
            score = (
                0.4 * min(edge_density * 5, 1.0)
                + 0.3 * min(morph_signal * 5, 1.0)
                + 0.2 * min(irregularity / 3.0, 1.0)
                + 0.1 * min(cc_count / 5.0, 1.0)
            )
            score = float(np.clip(score, 0.0, 1.0))
            is_verified = score >= self.verification_threshold

            verified_list.append(
                VerifiedDetection(
                    class_name=det.class_name,
                    confidence=det.confidence,
                    bbox=det.bbox,
                    verified=is_verified,
                    verification_score=score,
                )
            )

        num_rejected = sum(1 for v in verified_list if not v.verified)
        if num_rejected:
            logger.info(f"Hybrid verifier flagged {num_rejected} likely false positive(s).")

        return verified_list
