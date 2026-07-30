"""Tests for the quality module (OpenCV metrics)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from media_intelligence.quality import (
    compute_blur,
    compute_brightness,
    compute_colorfulness,
    compute_contrast,
    compute_perceptual_hash,
    compute_sharpness,
    pil_to_cv2,
)


@pytest.fixture
def test_image():
    """Create a simple test image."""
    from PIL import Image
    img = Image.new("RGB", (200, 200), color=(100, 150, 200))
    return img


@pytest.fixture
def cv_image(test_image):
    """Convert test image to OpenCV format."""
    return pil_to_cv2(test_image)


class TestQualityMetrics:
    def test_pil_to_cv2(self, test_image):
        cv_img = pil_to_cv2(test_image)
        assert cv_img.shape == (200, 200, 3)
        assert cv_img.dtype == np.uint8

    def test_blur_metric(self, cv_image):
        score = compute_blur(cv_image)
        # Uniform color image should have very low blur score (no edges)
        assert score >= 0
        assert isinstance(score, float)

    def test_brightness(self, cv_image):
        brightness = compute_brightness(cv_image)
        assert 0 <= brightness <= 255
        # Our test image has mean ~150
        assert 100 <= brightness <= 200

    def test_contrast(self, cv_image):
        contrast = compute_contrast(cv_image)
        assert contrast >= 0
        assert isinstance(contrast, float)

    def test_colorfulness(self, cv_image):
        colorfulness = compute_colorfulness(cv_image)
        assert colorfulness >= 0
        assert isinstance(colorfulness, float)

    def test_sharpness(self, cv_image):
        sharpness = compute_sharpness(cv_image)
        assert sharpness >= 0
        assert isinstance(sharpness, float)

    def test_perceptual_hash_format(self, cv_image):
        phash = compute_perceptual_hash(cv_image)
        assert isinstance(phash, str)
        assert len(phash) > 0


class TestEdgeCases:
    def test_very_dark_image(self):
        from PIL import Image
        img = Image.new("RGB", (100, 100), color=(5, 5, 5))
        cv_img = pil_to_cv2(img)

        brightness = compute_brightness(cv_img)
        assert brightness < 20

    def test_very_bright_image(self):
        from PIL import Image
        img = Image.new("RGB", (100, 100), color=(250, 250, 250))
        cv_img = pil_to_cv2(img)

        brightness = compute_brightness(cv_img)
        assert brightness > 230

    def test_vertical_image(self):
        from PIL import Image
        img = Image.new("RGB", (100, 300), color=(128, 128, 128))
        cv_img = pil_to_cv2(img)
        assert cv_img.shape == (300, 100, 3)
