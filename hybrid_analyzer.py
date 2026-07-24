"""
analysis/hybrid_analyzer.py
-----------------------------
Module 4: Hybrid Analysis.

After YOLOv8 proposes defect candidates, this module runs classical
OpenCV image-processing (edge detection, contour detection, morphological
operations, connected components) over the *same region* of the image
and checks whether there's real structural evidence (an actual blob/edge
irregularity) overlapping the YOLO box. Detections with no OpenCV-side
corroboration are flagged as low-confidence / potential false positives
rather than being silently trusted.

This does not replace YOLO - it's a second opinion that improves
precision, which matters a lot on a defect-detection line where a false
"Critical" verdict can needlessly scrap a good board.
"""

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

import config
from detection.yolo_detector import Detection
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class VerifiedDetection:
    detection: Detection
    opencv_confirmed: bool
    overlap_ratio: float  # IoU-like overlap between YOLO box and nearest OpenCV blob

    @property
    def class_name(self):
        return self.detection.class_name

    @property
    def confidence(self):
        return self.detection.confidence

    @property
    def severity(self):
        return self.detection.severity

    @property
    def box_xyxy(self):
        return self.detection.box_xyxy


class HybridAnalyzer:
    """
    Classical CV verification pipeline: grayscale -> Canny edges -> contours
    -> morphological cleanup -> connected components. Produces a binary
    "defect evidence mask" that YOLO boxes are checked against.
    """

    def __init__(
        self,
        canny_thresh1: int = config.CANNY_THRESH1,
        canny_thresh2: int = config.CANNY_THRESH2,
        min_contour_area: float = config.MIN_CONTOUR_AREA,
        morph_kernel_size: Tuple[int, int] = config.MORPH_KERNEL_SIZE,
        iou_threshold: float = config.IOU_VERIFICATION_THRESHOLD,
    ):
        self.canny_thresh1 = canny_thresh1
        self.canny_thresh2 = canny_thresh2
        self.min_contour_area = min_contour_area
        self.morph_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, morph_kernel_size)
        self.iou_threshold = iou_threshold

    # ---- individual CV stages, exposed separately for UI visualization ----

    def edge_detection(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, self.canny_thresh1, self.canny_thresh2)
        return edges

    def morphological_cleanup(self, edges: np.ndarray) -> np.ndarray:
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, self.morph_kernel, iterations=2)
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, self.morph_kernel, iterations=1)
        return opened

    def find_contours(self, mask: np.ndarray) -> List[np.ndarray]:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return [c for c in contours if cv2.contourArea(c) >= self.min_contour_area]

    def connected_components(self, mask: np.ndarray) -> Tuple[int, np.ndarray]:
        num_labels, labels = cv2.connectedComponents(mask)
        return num_labels, labels

    def build_evidence_mask(self, image: np.ndarray) -> np.ndarray:
        """Full CV pipeline: edges -> morphology -> filtered contour mask."""
        edges = self.edge_detection(image)
        cleaned = self.morphological_cleanup(edges)
        contours = self.find_contours(cleaned)

        evidence_mask = np.zeros(cleaned.shape, dtype=np.uint8)
        cv2.drawContours(evidence_mask, contours, -1, 255, thickness=cv2.FILLED)
        return evidence_mask

    # ---- verification logic ----

    @staticmethod
    def _box_mask_overlap(box_xyxy: tuple, mask: np.ndarray) -> float:
        """Fraction of the YOLO box area that has OpenCV evidence beneath it."""
        h, w = mask.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in box_xyxy]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return 0.0
        region = mask[y1:y2, x1:x2]
        box_area = (x2 - x1) * (y2 - y1)
        if box_area == 0:
            return 0.0
        evidence_pixels = int(np.count_nonzero(region))
        return evidence_pixels / box_area

    def verify(self, image: np.ndarray, detections: List[Detection]) -> List[VerifiedDetection]:
        """
        For each YOLO detection, check what fraction of its bounding box is
        backed by OpenCV edge/contour evidence. Flags detections with low
        overlap as unconfirmed, which the UI/report can surface as
        "AI-only, not OpenCV-verified" without discarding them outright
        (YOLO can legitimately see things classical CV misses).
        """
        evidence_mask = self.build_evidence_mask(image)

        verified: List[VerifiedDetection] = []
        for det in detections:
            overlap = self._box_mask_overlap(det.box_xyxy, evidence_mask)
            confirmed = overlap >= self.iou_threshold
            verified.append(
                VerifiedDetection(detection=det, opencv_confirmed=confirmed, overlap_ratio=overlap)
            )

        confirmed_count = sum(1 for v in verified if v.opencv_confirmed)
        logger.info(
            f"Hybrid analysis: {confirmed_count}/{len(verified)} detections OpenCV-confirmed."
        )
        return verified
