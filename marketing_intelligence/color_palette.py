"""Color palette extraction using K-means clustering.

Extracts dominant colors from images for branded graphic generation.
Stores as hex values with percentages for later use in template rendering.
"""

from __future__ import annotations

import logging
from typing import Any

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def extract_palette(
    image: Image.Image | np.ndarray,
    n_colors: int = 5,
    sample_size: int = 2000,
) -> dict[str, Any]:
    """Extract dominant color palette from an image.

    Uses K-means clustering on a random pixel sample for speed.
    Returns dominant colors as hex strings with percentage coverage.

    Args:
        image: PIL Image or OpenCV BGR array.
        n_colors: Number of dominant colors to extract.
        sample_size: Random pixels to sample (for speed).

    Returns:
        Dict with:
        - dominant_colors: list of hex strings
        - palette: list of {hex, rgb, pct} dicts
        - average_color: hex string of mean color
        - color_temperature: 'warm', 'cool', or 'neutral'
    """
    if isinstance(image, Image.Image):
        img_array = np.array(image.convert("RGB"))
    else:
        img_array = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Reshape to pixel list
    pixels = img_array.reshape(-1, 3).astype(np.float32)

    # Sample random pixels for speed
    if len(pixels) > sample_size:
        indices = np.random.choice(len(pixels), sample_size, replace=False)
        pixels = pixels[indices]

    # K-means clustering
    from sklearn.cluster import KMeans
    kmeans = KMeans(n_clusters=n_colors, random_state=42, n_init=3)
    kmeans.fit(pixels)

    colors = kmeans.cluster_centers_.astype(int)
    labels = kmeans.labels_

    # Count percentage per cluster
    counts = np.bincount(labels)
    total = len(labels)

    # Sort by dominance
    palette_data = []
    for i in np.argsort(counts)[::-1]:
        rgb = (int(colors[i][0]), int(colors[i][1]), int(colors[i][2]))
        hex_color = "#{:02X}{:02X}{:02X}".format(*rgb)
        pct = float(counts[i] / total)
        palette_data.append({
            "hex": hex_color,
            "rgb": list(rgb),
            "pct": round(pct, 3),
        })

    # Average color
    avg_rgb = (int(np.mean(pixels[:, 0])), int(np.mean(pixels[:, 1])), int(np.mean(pixels[:, 2])))
    avg_hex = "#{:02X}{:02X}{:02X}".format(*avg_rgb)

    # Color temperature from average
    temp = _classify_temperature(avg_rgb)

    return {
        "dominant_colors": [p["hex"] for p in palette_data],
        "palette": palette_data,
        "average_color": avg_hex,
        "color_temperature": temp,
    }


def _classify_temperature(rgb: tuple[int, int, int]) -> str:
    """Classify color temperature of RGB color."""
    r, g, b = rgb
    # Warm = red/yellow dominant, Cool = blue dominant
    if r > b + 30 and r > g:
        return "warm"
    elif b > r + 30 and b > g:
        return "cool"
    elif r > g > b and r - b > 20:
        return "warm"
    elif b > g > r and b - r > 20:
        return "cool"
    else:
        return "neutral"


def extract_palette_fast(
    image_path: str,
    n_colors: int = 5,
) -> dict[str, Any]:
    """Convenience function: extract palette from file path."""
    img = Image.open(image_path)
    result = extract_palette(img, n_colors=n_colors)
    img.close()
    return result
