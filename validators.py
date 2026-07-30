"""
utils/validators.py
--------------------
Input validation helpers for uploaded files and images, used by the
Image Acquisition module before anything is handed to OpenCV / YOLO.
"""

import os
from pathlib import Path
from typing import Tuple

import numpy as np

from config import ALLOWED_IMAGE_EXTENSIONS, MAX_IMAGE_SIZE_MB


class ValidationError(Exception):
    """Raised when an uploaded file or image fails validation."""


def validate_file_extension(filename: str) -> None:
    """Raise ValidationError if the file extension is not an allowed image type."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise ValidationError(
            f"Unsupported file type '{ext}'. Allowed types: {', '.join(sorted(ALLOWED_IMAGE_EXTENSIONS))}"
        )


def validate_file_size(size_bytes: int) -> None:
    """Raise ValidationError if the file exceeds the configured size limit."""
    size_mb = size_bytes / (1024 * 1024)
    if size_mb > MAX_IMAGE_SIZE_MB:
        raise ValidationError(
            f"File too large ({size_mb:.1f} MB). Maximum allowed is {MAX_IMAGE_SIZE_MB} MB."
        )


def validate_image_array(image: np.ndarray) -> None:
    """Raise ValidationError if a decoded image array is invalid/corrupt/empty."""
    if image is None:
        raise ValidationError("Image could not be decoded. The file may be corrupted.")
    if not isinstance(image, np.ndarray):
        raise ValidationError("Decoded object is not a valid image array.")
    if image.size == 0:
        raise ValidationError("Decoded image is empty.")
    if image.ndim not in (2, 3):
        raise ValidationError(f"Unexpected image dimensionality: {image.ndim}")
    h, w = image.shape[:2]
    if h < 20 or w < 20:
        raise ValidationError(f"Image resolution too small ({w}x{h}). Minimum is 20x20 px.")


def validate_pcb_id(pcb_id: str) -> Tuple[bool, str]:
    """Lightweight validation for a user-entered PCB ID field."""
    pcb_id = (pcb_id or "").strip()
    if not pcb_id:
        return False, "PCB ID cannot be empty."
    if len(pcb_id) > 64:
        return False, "PCB ID is too long (max 64 characters)."
    if not all(c.isalnum() or c in "-_." for c in pcb_id):
        return False, "PCB ID may only contain letters, numbers, '-', '_' and '.'."
    return True, ""
