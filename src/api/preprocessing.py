"""Image preprocessing defined by CONTRACT.md.

Depends only on numpy and Pillow so that training code can import it and
produce exactly the same inputs and reference statistics as the API.
"""

import io

import numpy as np
from PIL import Image, ImageOps

IMAGE_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
LUMA_WEIGHTS = (0.299, 0.587, 0.114)


class InvalidImageError(ValueError):
    """The uploaded bytes cannot be decoded as an image."""


def load_image(data: bytes) -> np.ndarray:
    """Decode bytes to a float32 RGB array of shape [224, 224, 3] in [0, 1]."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise InvalidImageError("Invalid or unsupported image") from exc
    resized = rgb.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32) / 255.0


def compute_image_stats(pixels: np.ndarray) -> dict[str, float]:
    """Mean of each channel and mean luma (BT.601), all in [0, 1]."""
    red, green, blue = (float(value) for value in pixels.mean(axis=(0, 1), dtype=np.float64))
    brightness = sum(
        weight * value for weight, value in zip(LUMA_WEIGHTS, (red, green, blue), strict=True)
    )
    return {"mean_r": red, "mean_g": green, "mean_b": blue, "mean_brightness": brightness}


def to_model_input(pixels: np.ndarray) -> np.ndarray:
    """Apply ImageNet normalization and return a [1, 3, 224, 224] float32 tensor."""
    normalized = (pixels - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(normalized.transpose(2, 0, 1)[np.newaxis], dtype=np.float32)
