"""
detection/annotator.py
-----------------------
Draws colored bounding boxes, defect labels, and confidence scores onto
a PCB image. Box color is keyed to severity, so the visual result alone
communicates Critical vs Moderate vs Minor at a glance.
"""

from typing import List

import cv2
import numpy as np

from detection.yolo_detector import Detection

# BGR colors (OpenCV convention)
SEVERITY_COLORS = {
    "Critical": (0, 0, 255),    # red
    "Moderate": (0, 165, 255),  # orange
    "Minor": (0, 200, 0),       # green
}
DEFAULT_COLOR = (255, 255, 0)


class DefectAnnotator:
    """Renders detection boxes + labels onto a copy of the input image."""

    def __init__(self, font_scale: float = 0.55, thickness: int = 2):
        self.font_scale = font_scale
        self.thickness = thickness

    def annotate(self, image: np.ndarray, detections: List[Detection]) -> np.ndarray:
        annotated = image.copy()

        for det in detections:
            x1, y1, x2, y2 = [int(round(v)) for v in det.box_xyxy]
            color = SEVERITY_COLORS.get(det.severity, DEFAULT_COLOR)

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, self.thickness)

            label = f"{det.class_name} {det.confidence * 100:.1f}%"
            (text_w, text_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, self.thickness
            )
            label_y1 = max(y1 - text_h - baseline - 4, 0)
            cv2.rectangle(annotated, (x1, label_y1), (x1 + text_w + 4, y1), color, -1)
            text_color = (255, 255, 255) if color != (0, 200, 0) else (0, 0, 0)
            cv2.putText(
                annotated,
                label,
                (x1 + 2, y1 - 4 if y1 - 4 > 0 else y1 + text_h),
                cv2.FONT_HERSHEY_SIMPLEX,
                self.font_scale,
                text_color,
                self.thickness,
                cv2.LINE_AA,
            )

        return annotated

    @staticmethod
    def legend_text() -> str:
        return "Red = Critical | Orange = Moderate | Green = Minor"
