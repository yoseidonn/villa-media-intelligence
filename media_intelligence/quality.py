"""Image quality metrics using OpenCV.

Extracts: blur score (Laplacian variance), brightness, contrast,
colorfulness (Hasler & Süsstrunk), sharpness, and perceptual hash.
All metrics run at <5ms per image on CPU.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def pil_to_cv2(pil_image: Image.Image) -> np.ndarray:
    """Convert PIL Image to OpenCV BGR format."""
    rgb = np.array(pil_image.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def compute_blur(image: np.ndarray) -> float:
    """Compute blur score using Laplacian variance.

    Lower variance = more blur.
    Typical thresholds: <100 blurry, 100-500 acceptable, >500 sharp.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def compute_brightness(image: np.ndarray) -> float:
    """Compute mean brightness from grayscale (0-255)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray))


def compute_contrast(image: np.ndarray) -> float:
    """Compute RMS contrast (standard deviation of grayscale pixel values)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(np.std(gray))


def compute_colorfulness(image: np.ndarray) -> float:
    """Compute colorfulness using Hasler & Süsstrunk metric.

    Based on the paper: "Measuring colourfulness in natural images"
    Higher values = more colorful.
    """
    B, G, R = cv2.split(image.astype(np.float32))
    rg = cv2.absdiff(R, G)
    yb = cv2.absdiff(cv2.addWeighted(R, 0.5, G, 0.5, 0), B)

    rg_mean, rg_std = cv2.meanStdDev(rg)
    yb_mean, yb_std = cv2.meanStdDev(yb)

    std_root = np.sqrt(rg_std[0][0] ** 2 + yb_std[0][0] ** 2)
    mean_root = np.sqrt(rg_mean[0][0] ** 2 + yb_mean[0][0] ** 2)

    return float(std_root + 0.3 * mean_root)


def compute_sharpness(image: np.ndarray) -> float:
    """Compute sharpness using Sobel gradient magnitude.

    Higher values = sharper edges.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1)
    magnitude = np.sqrt(gx ** 2 + gy ** 2)
    return float(np.mean(magnitude))


def compute_perceptual_hash(image: np.ndarray, hash_size: int = 16) -> str:
    """Compute perceptual hash (pHash) using DCT.

    Returns hex string suitable for Hamming distance comparison.
    """
    import imagehash
    pil_img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    phash = imagehash.phash(pil_img, hash_size=hash_size)
    return str(phash)


def compute_all_quality_metrics(pil_image: Image.Image) -> dict:
    """Compute all quality metrics for an image.

    Returns a dict with blur_score, brightness, contrast, colorfulness,
    sharpness, and perceptual_hash.
    """
    cv_image = pil_to_cv2(pil_image)

    return {
        "blur_score": round(compute_blur(cv_image), 2),
        "brightness": round(compute_brightness(cv_image), 2),
        "contrast": round(compute_contrast(cv_image), 2),
        "colorfulness": round(compute_colorfulness(cv_image), 2),
        "sharpness": round(compute_sharpness(cv_image), 2),
        "perceptual_hash": compute_perceptual_hash(cv_image),
    }
