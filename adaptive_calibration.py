"""
preprocessing/adaptive_calibration.py
----------------------------------------
NOVELTY 1: Adaptive Self-Calibration.

Most PCB inspection setups assume fixed lighting, a fixed camera
position, and manual exposure tuning. This module removes that
assumption by analyzing each incoming frame and automatically:

    1. Classifying the lighting condition (dark / normal / bright / uneven)
    2. Computing a corrective gain + gamma to normalize exposure
    3. Recalibrating brightness/contrast against a reference PCB profile
    4. Detecting camera shift/tilt relative to a reference frame (for
       fixed inspection rigs) and estimating a corrective homography

The output is a single `CalibrationResult` that both reports what it
found (so the UI can show *why* an image looked off) and hands back a
corrected image ready for the normal preprocessing pipeline.

Design note: this runs BEFORE `ImagePreprocessor` (resize/denoise/CLAHE/
sharpen) in the pipeline - self-calibration corrects *acquisition*
problems (bad lighting, camera drift), while `ImagePreprocessor` handles
*signal* problems (noise, low contrast, softness) on an already
well-exposed image. Doing both in one step would conflate two different
failure modes and make either one harder to tune.
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple

import cv2
import numpy as np

from utils.logger import get_logger

logger = get_logger(__name__)


LightingCondition = str  # "dark" | "normal" | "bright" | "uneven"


@dataclass
class CalibrationResult:
    corrected_image: np.ndarray
    lighting_condition: LightingCondition
    mean_brightness: float
    brightness_std: float
    gain_applied: float
    gamma_applied: float
    shift_detected: bool
    shift_offset_px: Tuple[float, float]
    rotation_detected_deg: float
    warnings: list = field(default_factory=list)

    def summary(self) -> str:
        parts = [f"Lighting: {self.lighting_condition}",
                 f"Gain: {self.gain_applied:.2f}x", f"Gamma: {self.gamma_applied:.2f}"]
        if self.shift_detected:
            dx, dy = self.shift_offset_px
            parts.append(f"Camera shift compensated: ({dx:.1f}px, {dy:.1f}px)")
        if abs(self.rotation_detected_deg) > 0.5:
            parts.append(f"Rotation compensated: {self.rotation_detected_deg:.1f}°")
        return " | ".join(parts)


class AdaptiveCalibrator:
    """
    Stateless-per-call calibrator with an optional persisted reference
    frame (for fixed inspection rigs) used to detect camera drift.
    Call `set_reference(image)` once during rig setup to enable shift
    detection; without a reference, shift/rotation detection is skipped
    and only lighting/exposure calibration runs (still fully functional
    for single-shot uploads with no fixed camera).
    """

    # Target brightness band a well-lit PCB image should sit in (0-255 scale)
    TARGET_MEAN_BRIGHTNESS = 130.0
    DARK_THRESHOLD = 80.0
    BRIGHT_THRESHOLD = 180.0
    UNEVEN_STD_THRESHOLD = 55.0  # high std across quadrants => uneven lighting

    def __init__(self):
        self._reference_gray: Optional[np.ndarray] = None
        self._orb = cv2.ORB_create(nfeatures=800)
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    # ---- reference / rig setup -------------------------------------------------

    def set_reference(self, image: np.ndarray) -> None:
        """Store a known-good reference frame for camera-shift detection."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        self._reference_gray = gray
        logger.info("Adaptive calibrator reference frame set for camera-shift detection.")

    def has_reference(self) -> bool:
        return self._reference_gray is not None

    # ---- lighting analysis -------------------------------------------------

    def _classify_lighting(self, gray: np.ndarray) -> Tuple[LightingCondition, float, float]:
        mean_brightness = float(np.mean(gray))

        h, w = gray.shape
        quadrants = [
            gray[0:h // 2, 0:w // 2], gray[0:h // 2, w // 2:],
            gray[h // 2:, 0:w // 2], gray[h // 2:, w // 2:],
        ]
        quadrant_means = [float(np.mean(q)) for q in quadrants]
        brightness_std = float(np.std(quadrant_means))

        if brightness_std > self.UNEVEN_STD_THRESHOLD:
            condition = "uneven"
        elif mean_brightness < self.DARK_THRESHOLD:
            condition = "dark"
        elif mean_brightness > self.BRIGHT_THRESHOLD:
            condition = "bright"
        else:
            condition = "normal"

        return condition, mean_brightness, brightness_std

    def _compute_correction(self, mean_brightness: float) -> Tuple[float, float]:
        """
        Derive a multiplicative gain and a gamma value that would push
        the image's mean brightness toward TARGET_MEAN_BRIGHTNESS.
        """
        mean_brightness = max(mean_brightness, 1.0)
        gain = self.TARGET_MEAN_BRIGHTNESS / mean_brightness
        gain = float(np.clip(gain, 0.5, 2.5))  # avoid extreme over-correction

        # Gamma correction: brighten shadows without blowing out highlights
        gamma = float(np.clip(np.log(self.TARGET_MEAN_BRIGHTNESS / 255.0) /
                               np.log(max(mean_brightness / 255.0, 1e-3)), 0.4, 2.5))
        return gain, gamma

    @staticmethod
    def _apply_gain_gamma(image: np.ndarray, gain: float, gamma: float) -> np.ndarray:
        gained = cv2.convertScaleAbs(image, alpha=gain, beta=0)
        inv_gamma = 1.0 / max(gamma, 1e-3)
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype("uint8")
        return cv2.LUT(gained, table)

    def _fix_uneven_lighting(self, image: np.ndarray) -> np.ndarray:
        """
        Corrects vignetting / uneven panel lighting by dividing out a
        heavily-blurred version of the image (illumination estimate),
        which flattens large-scale brightness gradients while preserving
        fine trace/defect detail.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        illumination = cv2.GaussianBlur(gray, (0, 0), sigmaX=gray.shape[1] / 6)
        illumination = np.clip(illumination.astype(np.float32), 10, 255)
        normalized = (gray.astype(np.float32) / illumination) * self.TARGET_MEAN_BRIGHTNESS
        normalized = np.clip(normalized, 0, 255).astype(np.uint8)

        # Re-apply the flattened luminance to the color image via LAB L-channel
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        lab_corrected = cv2.merge((normalized, a, b))
        return cv2.cvtColor(lab_corrected, cv2.COLOR_LAB2BGR)

    # ---- camera shift / tilt detection -------------------------------------------------

    def _detect_shift_and_rotation(self, image: np.ndarray) -> Tuple[bool, Tuple[float, float], float, Optional[np.ndarray]]:
        """
        Uses ORB feature matching against the stored reference frame to
        estimate a rigid transform (translation + rotation). Returns
        whether a meaningful shift was detected, the (dx, dy) offset,
        the rotation in degrees, and a corrective warp matrix (or None).
        """
        if self._reference_gray is None:
            return False, (0.0, 0.0), 0.0, None

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image

        kp1, des1 = self._orb.detectAndCompute(self._reference_gray, None)
        kp2, des2 = self._orb.detectAndCompute(gray, None)

        if des1 is None or des2 is None or len(kp1) < 10 or len(kp2) < 10:
            return False, (0.0, 0.0), 0.0, None

        matches = self._matcher.match(des1, des2)
        matches = sorted(matches, key=lambda m: m.distance)[:60]
        if len(matches) < 8:
            return False, (0.0, 0.0), 0.0, None

        src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

        transform, inliers = cv2.estimateAffinePartial2D(dst_pts, src_pts, method=cv2.RANSAC)
        if transform is None:
            return False, (0.0, 0.0), 0.0, None

        dx, dy = float(transform[0, 2]), float(transform[1, 2])
        rotation_rad = np.arctan2(transform[1, 0], transform[0, 0])
        rotation_deg = float(np.degrees(rotation_rad))

        shift_magnitude = (dx ** 2 + dy ** 2) ** 0.5
        shift_detected = shift_magnitude > 3.0 or abs(rotation_deg) > 0.5

        return shift_detected, (dx, dy), rotation_deg, transform

    # ---- public entrypoint -------------------------------------------------

    def calibrate(self, image: np.ndarray) -> CalibrationResult:
        """
        Run the full self-calibration pipeline on a raw acquired image
        and return the corrected image plus a report of what was fixed.
        """
        warnings = []
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        condition, mean_brightness, brightness_std = self._classify_lighting(gray)

        working = image.copy()

        # 1) Camera shift/rotation compensation (only if a reference exists)
        shift_detected, offset, rotation_deg, transform = self._detect_shift_and_rotation(working)
        if shift_detected and transform is not None:
            h, w = working.shape[:2]
            working = cv2.warpAffine(working, transform, (w, h), borderMode=cv2.BORDER_REPLICATE)
            logger.info(f"Camera shift compensated: offset={offset}, rotation={rotation_deg:.2f}deg")
        elif not self.has_reference():
            warnings.append("No reference frame set - camera shift/tilt detection skipped.")

        # 2) Uneven lighting flattening
        if condition == "uneven":
            working = self._fix_uneven_lighting(working)
            warnings.append("Uneven lighting detected across the panel - illumination flattened.")

        # 3) Global exposure/brightness correction (recompute after step 2)
        gray_after = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)
        recheck_mean = float(np.mean(gray_after))
        gain, gamma = self._compute_correction(recheck_mean)
        working = self._apply_gain_gamma(working, gain, gamma)

        if condition == "dark":
            warnings.append("Low-light input detected - exposure boosted automatically.")
        elif condition == "bright":
            warnings.append("Overexposed input detected - brightness reduced automatically.")

        logger.info(
            f"Adaptive calibration complete: condition={condition}, "
            f"mean_brightness={mean_brightness:.1f}, gain={gain:.2f}, gamma={gamma:.2f}"
        )

        return CalibrationResult(
            corrected_image=working,
            lighting_condition=condition,
            mean_brightness=mean_brightness,
            brightness_std=brightness_std,
            gain_applied=gain,
            gamma_applied=gamma,
            shift_detected=shift_detected,
            shift_offset_px=offset,
            rotation_detected_deg=rotation_deg,
            warnings=warnings,
        )
