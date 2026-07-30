"""Aesthetic scoring using composition rules and visual appeal heuristics.

Estimates visual appeal from:
- Rule of thirds alignment
- Symmetry score
- Leading lines detection
- Color harmony
- Depth/foreground-background separation
- Edge density balance

Lightweight, no ML model needed. Complements the quality+marketing scores.
"""

from __future__ import annotations

import logging
from typing import Any

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def score_aesthetics(image: Image.Image | np.ndarray) -> dict[str, Any]:
    """Compute aesthetic quality scores for an image.

    Returns dict with overall aesthetic_score (0-1) and sub-scores.
    """
    if isinstance(image, Image.Image):
        cv_img = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    else:
        cv_img = image

    h, w = cv_img.shape[:2]

    # 1. Rule of thirds — check if salient points align with grid intersections
    rule_of_thirds = _score_rule_of_thirds(cv_img)

    # 2. Symmetry — horizontal and vertical symmetry
    symmetry = _score_symmetry(cv_img)

    # 3. Edge density — balanced distribution of edges across the frame
    edge_balance = _score_edge_balance(cv_img)

    # 4. Color harmony — complementary or analogous colors
    color_harmony = _score_color_harmony(cv_img)

    # 5. Depth cue — gradient from foreground to background
    depth = _score_depth(cv_img)

    # Composite aesthetic score (weighted)
    aesthetic_score = (
        rule_of_thirds * 0.25
        + symmetry * 0.20
        + edge_balance * 0.20
        + color_harmony * 0.20
        + depth * 0.15
    )

    return {
        "aesthetic_score": round(float(aesthetic_score), 4),
        "rule_of_thirds": round(float(rule_of_thirds), 4),
        "symmetry": round(float(symmetry), 4),
        "edge_balance": round(float(edge_balance), 4),
        "color_harmony": round(float(color_harmony), 4),
        "depth": round(float(depth), 4),
    }


def _score_rule_of_thirds(cv_img: np.ndarray) -> float:
    """Score alignment with rule of thirds grid.

    Checks if high-saliency regions fall near the 1/3 and 2/3 lines.
    """
    h, w = cv_img.shape[:2]
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)

    # Saliency via gradient magnitude
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    saliency = np.sqrt(gx ** 2 + gy ** 2)

    # Third positions
    third_h = h // 3
    third_w = w // 3

    # Saliency at intersections (four power points)
    intersections = [
        saliency[third_h, third_w],
        saliency[third_h, 2 * third_w],
        saliency[2 * third_h, third_w],
        saliency[2 * third_h, 2 * third_w],
    ]
    intersection_score = np.mean(intersections)

    # Average saliency
    avg_saliency = np.mean(saliency)

    # Higher ratio = salient points are at intersections
    if avg_saliency > 0:
        ratio = min(1.0, intersection_score / avg_saliency)
    else:
        ratio = 0.5

    # Also check thirds lines
    third_lines = np.concatenate([
        saliency[third_h, :],
        saliency[2 * third_h, :],
        saliency[:, third_w],
        saliency[:, 2 * third_w],
    ])
    line_score = np.mean(third_lines)
    if avg_saliency > 0:
        line_ratio = min(1.0, line_score / avg_saliency)
    else:
        line_ratio = 0.5

    return float(ratio * 0.6 + line_ratio * 0.4)


def _score_symmetry(cv_img: np.ndarray) -> float:
    """Score horizontal and vertical symmetry."""
    h, w = cv_img.shape[:2]
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)

    # Horizontal symmetry
    left = gray[:, :w // 2]
    right = cv2.flip(gray[:, w // 2:], 1)
    if left.shape[1] > right.shape[1]:
        left = left[:, :right.shape[1]]
    elif right.shape[1] > left.shape[1]:
        right = right[:, :left.shape[1]]
    h_sym = 1.0 - float(np.mean(np.abs(left.astype(float) - right.astype(float))) / 255.0)

    # Vertical symmetry
    top = gray[:h // 2, :]
    bottom = cv2.flip(gray[h // 2:, :], 0)
    if top.shape[0] > bottom.shape[0]:
        top = top[:bottom.shape[0], :]
    elif bottom.shape[0] > top.shape[0]:
        bottom = bottom[:top.shape[0], :]
    v_sym = 1.0 - float(np.mean(np.abs(top.astype(float) - bottom.astype(float))) / 255.0)

    return float((h_sym + v_sym) / 2.0)


def _score_edge_balance(cv_img: np.ndarray) -> float:
    """Score how evenly edges are distributed across the frame."""
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)

    h, w = edges.shape[:2]

    # Divide into 4 quadrants, compute edge density per quadrant
    quadrants = [
        edges[:h // 2, :w // 2],
        edges[:h // 2, w // 2:],
        edges[h // 2:, :w // 2],
        edges[h // 2:, w // 2:],
    ]

    densities = [np.mean(q) for q in quadrants]
    mean_density = np.mean(densities)

    if mean_density > 0:
        # Coefficient of variation — lower = more balanced
        cv_score = 1.0 - float(np.std(densities) / mean_density)
    else:
        cv_score = 0.5

    return max(0.0, min(1.0, cv_score))


def _score_color_harmony(cv_img: np.ndarray) -> float:
    """Score color harmony using hue distribution.

    Harmonious images have hues clustered in complementary or analogous groups.
    """
    hsv = cv2.cvtColor(cv_img, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0].flatten()
    saturation = hsv[:, :, 1].flatten()

    # Only consider saturated pixels (S > 50)
    mask = saturation > 50
    if mask.sum() < 100:
        return 0.5  # Nearly grayscale — neutral score

    hues = hue[mask].astype(float)

    # Histogram of hues (36 bins = 10° each)
    hist, _ = np.histogram(hues, bins=36, range=(0, 180))

    # Harmonic templates: complementary (180° apart → 18 bins) or
    # analogous (adjacent bins → low variance)
    # Count number of significant peaks
    threshold = np.mean(hist) + np.std(hist)
    peaks = np.sum(hist > threshold)
    peak_indices = np.where(hist > threshold)[0]

    if len(peak_indices) < 2:
        return 0.6  # Monochromatic — clean, but not exciting

    # Check if peaks are complementary (18 bins apart)
    from itertools import combinations
    complementary = False
    for a, b in combinations(peak_indices, 2):
        if abs(a - b) >= 15 and abs(a - b) <= 21:
            complementary = True
            break

    if complementary:
        return 0.85  # Complementary colors — very harmonious
    elif len(peak_indices) <= 3:
        return 0.7  # Few dominant hues — clean palette
    else:
        return 0.4  # Too many competing hues


def _score_depth(cv_img: np.ndarray) -> float:
    """Estimate depth/figure-ground separation.

    Higher score = clearer foreground-background distinction.
    Uses gradient of blur from top to bottom (foreground typically sharper).
    """
    h, w = cv_img.shape[:2]
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)

    # Divide into horizontal strips
    n_strips = 5
    strip_height = h // n_strips
    blur_values = []

    for i in range(n_strips):
        strip = gray[i * strip_height:(i + 1) * strip_height, :]
        blur = cv2.Laplacian(strip, cv2.CV_64F).var()
        blur_values.append(blur)

    # Higher variance in blur across strips = more depth
    blur_var = float(np.var(blur_values))

    # Normalize: typical range 100-10000
    depth = min(1.0, blur_var / 5000.0)

    return depth
