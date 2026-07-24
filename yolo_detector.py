"""
detection/yolo_detector.py
---------------------------
Module 3: AI Defect Detection (YOLOv8).

Wraps Ultralytics YOLOv8 for PCB defect detection. The detector is built
to fail *gracefully*:
    - If `ultralytics` is not installed, or
    - If no trained weights exist yet at config.YOLO_WEIGHTS_PATH
the system logs a clear warning and returns an empty detection list rather
than crashing the whole app - so Phase 1 (UI) works standalone before
Phase 2 (trained model) is ready, exactly as the roadmap intends.
"""

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

import config
from utils.logger import get_logger
from utils.timer import Timer

logger = get_logger(__name__)

try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except ImportError:  # pragma: no cover
    ULTRALYTICS_AVAILABLE = False
    logger.warning(
        "ultralytics is not installed. Run `pip install ultralytics` to enable "
        "YOLOv8 detection. The system will operate in OpenCV-only fallback mode."
    )


@dataclass
class Detection:
    """A single detected defect, in a UI/report-agnostic format."""
    class_name: str
    confidence: float
    box_xyxy: tuple  # (x1, y1, x2, y2) in pixel coordinates
    severity: str = ""

    def as_dict(self) -> dict:
        return {
            "class_name": self.class_name,
            "confidence": round(self.confidence, 4),
            "box_xyxy": self.box_xyxy,
            "severity": self.severity,
        }


@dataclass
class DetectionResult:
    detections: List[Detection] = field(default_factory=list)
    inference_time_seconds: float = 0.0
    model_used: str = "none"

    @property
    def count(self) -> int:
        return len(self.detections)


class YOLODefectDetector:
    """
    Loads a YOLOv8 model (trained PCB weights if available, else a generic
    fallback) and runs inference on a preprocessed PCB image.
    """

    def __init__(
        self,
        weights_path: str = config.YOLO_WEIGHTS_PATH,
        confidence_threshold: float = config.YOLO_CONFIDENCE_THRESHOLD,
        iou_threshold: float = config.YOLO_IOU_THRESHOLD,
        image_size: int = config.YOLO_IMAGE_SIZE,
        device: str = config.YOLO_DEVICE,
    ):
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.image_size = image_size
        self.device = device
        self.model = None
        self.model_path_used = "none"
        self.class_names = config.DEFECT_CLASSES

        if not ULTRALYTICS_AVAILABLE:
            return

        self._load_model(weights_path)

    def _load_model(self, weights_path: str) -> None:
        """Try trained PCB weights first; fall back to a base YOLOv8 model."""
        import os

        try:
            if os.path.exists(weights_path):
                self.model = YOLO(weights_path)
                self.model_path_used = weights_path
                # If custom-trained, the model's own names override config defaults
                if hasattr(self.model, "names") and self.model.names:
                    self.class_names = list(self.model.names.values())
                logger.info(f"Loaded trained PCB YOLOv8 weights: {weights_path}")
            else:
                logger.warning(
                    f"No trained weights found at '{weights_path}'. "
                    f"Falling back to base '{config.YOLO_FALLBACK_WEIGHTS}' "
                    "(will not recognize PCB-specific defect classes until trained - "
                    "see training/train_yolo.py)."
                )
                self.model = YOLO(config.YOLO_FALLBACK_WEIGHTS)
                self.model_path_used = config.YOLO_FALLBACK_WEIGHTS
        except Exception as exc:
            logger.error(f"Failed to load YOLOv8 model: {exc}")
            self.model = None

    @property
    def is_ready(self) -> bool:
        return self.model is not None

    def detect(self, image: np.ndarray) -> DetectionResult:
        """
        Run inference on a single BGR image (numpy array, as produced by
        the preprocessing module) and return structured Detection objects.
        """
        if not self.is_ready:
            logger.warning("Detector not ready (model missing) - returning empty result.")
            return DetectionResult(detections=[], inference_time_seconds=0.0, model_used="none")

        with Timer() as t:
            results = self.model.predict(
                source=image,
                conf=self.confidence_threshold,
                iou=self.iou_threshold,
                imgsz=self.image_size,
                device=self.device,
                verbose=False,
            )

        detections: List[Detection] = []
        if results:
            result = results[0]
            boxes = getattr(result, "boxes", None)
            if boxes is not None:
                for box in boxes:
                    cls_idx = int(box.cls.item())
                    conf = float(box.conf.item())
                    xyxy = tuple(float(v) for v in box.xyxy[0].tolist())
                    class_name = (
                        self.class_names[cls_idx]
                        if cls_idx < len(self.class_names)
                        else f"class_{cls_idx}"
                    )
                    severity = config.DEFECT_SEVERITY.get(class_name, "Moderate")
                    detections.append(
                        Detection(
                            class_name=class_name,
                            confidence=conf,
                            box_xyxy=xyxy,
                            severity=severity,
                        )
                    )

        logger.info(
            f"YOLOv8 inference complete: {len(detections)} detection(s) in "
            f"{t.elapsed_seconds:.3f}s using model '{self.model_path_used}'"
        )
        return DetectionResult(
            detections=detections,
            inference_time_seconds=t.elapsed_seconds,
            model_used=self.model_path_used,
        )
