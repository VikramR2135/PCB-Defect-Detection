"""
preprocessing/image_processor.py
---------------------------------
Module 1 (Image Acquisition) + Module 2 (Image Preprocessing).

Responsible for:
    - Reading images from an uploaded file / bytes / disk path via OpenCV
    - Validating that the image decoded correctly
    - Running the preprocessing pipeline: resize -> denoise -> CLAHE
      contrast enhancement -> sharpen -> color conversion

Designed as a standalone, testable class so it can later be reused
unchanged by the webcam live-feed module (Phase 7).
"""

from dataclasses import dataclass
from typing import Optional, Union

import cv2
import numpy as np

import config
from utils.logger import get_logger
from utils.validators import validate_image_array

logger = get_logger(__name__)


@dataclass
class PreprocessResult:
    """Container bundling every intermediate + final preprocessing output."""
    original: np.ndarray
    resized: np.ndarray
    denoised: np.ndarray
    contrast_enhanced: np.ndarray
    sharpened: np.ndarray
    final: np.ndarray  # what gets fed into the detector


class ImageAcquisition:
    """Handles reading & validating raw PCB images from various sources."""

    @staticmethod
    def read_from_bytes(file_bytes: bytes) -> np.ndarray:
        """Decode an in-memory image (e.g. from a Streamlit file_uploader)."""
        np_arr = np.frombuffer(file_bytes, np.uint8)
        image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        validate_image_array(image)
        logger.info(f"Decoded uploaded image, shape={image.shape}")
        return image

    @staticmethod
    def read_from_path(path: str) -> np.ndarray:
        """Read an image directly from disk (batch / folder inspection mode)."""
        image = cv2.imread(path, cv2.IMREAD_COLOR)
        validate_image_array(image)
        logger.info(f"Read image from disk: {path}, shape={image.shape}")
        return image

    @staticmethod
    def read_from_array(array: np.ndarray) -> np.ndarray:
        """Accept an already-decoded array (e.g. a webcam frame)."""
        validate_image_array(array)
        return array


class ImagePreprocessor:
    """
    Runs the full preprocessing chain required before defect detection:
    resize -> denoise -> CLAHE contrast enhancement -> sharpen.
    """

    def __init__(
        self,
        resize_dim=config.RESIZE_DIM,
        clahe_clip_limit=config.CLAHE_CLIP_LIMIT,
        clahe_tile_grid_size=config.CLAHE_TILE_GRID_SIZE,
        denoise_h=config.DENOISE_H,
        sharpen_strength=config.SHARPEN_STRENGTH,
    ):
        self.resize_dim = resize_dim
        self.clahe = cv2.createCLAHE(clipLimit=clahe_clip_limit, tileGridSize=clahe_tile_grid_size)
        self.denoise_h = denoise_h
        self.sharpen_strength = sharpen_strength

    def resize(self, image: np.ndarray) -> np.ndarray:
        return cv2.resize(image, self.resize_dim, interpolation=cv2.INTER_AREA)

    def denoise(self, image: np.ndarray) -> np.ndarray:
        """Fast Non-Local Means denoising - effective against sensor/PCB imaging noise."""
        if len(image.shape) == 3:
            return cv2.fastNlMeansDenoisingColored(image, None, self.denoise_h, self.denoise_h, 7, 21)
        return cv2.fastNlMeansDenoising(image, None, self.denoise_h, 7, 21)

    def enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """
        Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) on the
        L channel of LAB color space - improves visibility of fine copper
        traces without blowing out highlights on the PCB substrate.
        """
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        l_enhanced = self.clahe.apply(l_channel)
        merged = cv2.merge((l_enhanced, a_channel, b_channel))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    def sharpen(self, image: np.ndarray) -> np.ndarray:
        """Unsharp-mask style sharpening to bring out trace/edge definition."""
        blurred = cv2.GaussianBlur(image, (0, 0), 3)
        sharpened = cv2.addWeighted(
            image, 1 + self.sharpen_strength, blurred, -self.sharpen_strength, 0
        )
        return sharpened

    @staticmethod
    def to_rgb(image: np.ndarray) -> np.ndarray:
        """OpenCV loads BGR; convert to RGB for display in Streamlit/PIL."""
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def process(self, image: np.ndarray) -> PreprocessResult:
        """Run the full pipeline and return every intermediate stage."""
        validate_image_array(image)
        resized = self.resize(image)
        denoised = self.denoise(resized)
        contrast_enhanced = self.enhance_contrast(denoised)
        sharpened = self.sharpen(contrast_enhanced)

        logger.info("Preprocessing pipeline complete (resize -> denoise -> CLAHE -> sharpen)")
        return PreprocessResult(
            original=image,
            resized=resized,
            denoised=denoised,
            contrast_enhanced=contrast_enhanced,
            sharpened=sharpened,
            final=sharpened,
        )
