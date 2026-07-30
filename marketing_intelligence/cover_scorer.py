"""Cover scorer and hero image ranking.

Computes composite marketing scores from quality + vision + classification data.
- cover_probability: 0-1, how good as a cover image
- hero_image_score: 0-1, overall "wow" factor
- luxury_score: 0-1, luxury feel
- carousel/story/reel/thumbnail suitability scores
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


class CoverScorer:
    """Computes marketing scores from media quality and vision metadata."""

    # Weights for cover probability
    COVER_WEIGHTS = {
        "sharpness": 0.20,
        "colorfulness": 0.15,
        "brightness": 0.10,
        "contrast": 0.10,
        "blur_penalty": 0.15,
        "room_type_bonus": 0.15,
        "golden_hour_bonus": 0.10,
        "drone_bonus": 0.05,
    }

    # Room types that make great covers
    PREMIUM_COVER_ROOMS = {
        "Exterior": 1.0,
        "Pool Area": 0.95,
        "Sea View": 0.90,
        "Terrace": 0.85,
        "Aerial View": 0.80,
        "Garden": 0.70,
        "Living Room": 0.65,
        "Bedroom": 0.55,
        "Kitchen": 0.45,
        "Dining Room": 0.40,
        "Balcony": 0.50,
        "Mountain View": 0.75,
        "Bathroom": 0.25,
        "Amenities": 0.35,
        "Unknown": 0.30,
    }

    def score(
        self,
        quality: dict | None,
        vision: dict | None,
    ) -> dict:
        """Compute all marketing scores for a media item.

        Args:
            quality: Quality metrics dict with blur_score, brightness, contrast,
                     colorfulness, sharpness.
            vision: Vision metadata dict with room_type, is_golden_hour,
                    is_drone_shot, indoor_outdoor, is_pool, has_sea_view, etc.

        Returns:
            Dict with all marketing scores.
        """
        quality = quality or {}
        vision = vision or {}

        # Normalize quality metrics to 0-1 scales
        blur_norm = self._normalize_blur(quality.get("blur_score", 0))
        brightness_norm = self._normalize_brightness(quality.get("brightness", 0))
        contrast_norm = self._normalize_contrast(quality.get("contrast", 0))
        colorfulness_norm = self._normalize_colorfulness(quality.get("colorfulness", 0))
        sharpness_norm = self._normalize_sharpness(quality.get("sharpness", 0))

        # Room type bonus
        room_type = vision.get("room_type", "Unknown")
        room_bonus = self.PREMIUM_COVER_ROOMS.get(room_type, 0.30)

        # Scene bonuses
        golden_bonus = 1.0 if vision.get("is_golden_hour") else 0.0
        drone_bonus = 0.8 if vision.get("is_drone_shot") else 0.0
        pool_bonus = 0.7 if vision.get("is_pool") else 0.0
        sea_bonus = 0.8 if vision.get("has_sea_view") else 0.0

        # Composite cover probability
        cover_prob = (
            self.COVER_WEIGHTS["sharpness"] * sharpness_norm
            + self.COVER_WEIGHTS["colorfulness"] * colorfulness_norm
            + self.COVER_WEIGHTS["brightness"] * brightness_norm
            + self.COVER_WEIGHTS["contrast"] * contrast_norm
            - self.COVER_WEIGHTS["blur_penalty"] * (1 - blur_norm)
            + self.COVER_WEIGHTS["room_type_bonus"] * room_bonus
            + self.COVER_WEIGHTS["golden_hour_bonus"] * golden_bonus
            + self.COVER_WEIGHTS["drone_bonus"] * drone_bonus
        )

        # Clamp
        cover_prob = max(0.0, min(1.0, cover_prob))

        # Hero score — similar but rewards distinctive shots more
        hero_score = (
            cover_prob * 0.6
            + 0.15 * pool_bonus
            + 0.15 * sea_bonus
            + 0.10 * golden_bonus
        )
        hero_score = max(0.0, min(1.0, hero_score))

        # Luxury score — based on room type + quality + views
        luxury_rooms = {"Pool Area", "Sea View", "Terrace", "Exterior"}
        luxury_base = 0.7 if room_type in luxury_rooms else 0.4
        luxury_score = (
            luxury_base * 0.5
            + sharpness_norm * 0.2
            + pool_bonus * 0.15
            + sea_bonus * 0.15
        )
        luxury_score = max(0.0, min(1.0, luxury_score))

        # Suitability scores
        is_outdoor = vision.get("indoor_outdoor") == "outdoor"
        is_interior = vision.get("indoor_outdoor") == "indoor"
        is_vertical = quality.get("aspect_ratio", 1.5) < 1.0 if quality else False

        carousel_score = cover_prob * 0.8 + (0.2 if room_type != "Unknown" else 0)

        story_suitability = (
            (0.7 if is_vertical else 0.3)
            + (0.2 if is_outdoor else 0)
            + 0.1 * pool_bonus
        )
        story_suitability = max(0.0, min(1.0, story_suitability))

        reel_suitability = (
            (0.6 if is_outdoor else 0.3)
            + 0.2 * pool_bonus
            + 0.1 * golden_bonus
            + 0.1 * drone_bonus
        )
        reel_suitability = max(0.0, min(1.0, reel_suitability))

        thumbnail_suitability = cover_prob * 0.7 + 0.3 * room_bonus

        # Determine if hero candidate (top quality images per villa)
        is_hero = hero_score > 0.7 and blur_norm > 0.5

        return {
            "cover_probability": round(cover_prob, 4),
            "hero_image_score": round(hero_score, 4),
            "luxury_score": round(luxury_score, 4),
            "carousel_position_score": round(carousel_score, 4),
            "story_suitability": round(story_suitability, 4),
            "reel_suitability": round(reel_suitability, 4),
            "thumbnail_suitability": round(thumbnail_suitability, 4),
            "is_hero_candidate": is_hero,
        }

    # ── Normalization helpers ──────────────────────────────────────────

    @staticmethod
    def _normalize_blur(score: float) -> float:
        """Normalize Laplacian variance to 0-1 (higher = sharper)."""
        # <50 = very blurry, 50-200 = acceptable, 200-800 = sharp, >800 = very sharp
        return max(0.0, min(1.0, score / 800.0))

    @staticmethod
    def _normalize_brightness(brightness: float) -> float:
        """Normalize brightness to 0-1 (optimal around 100-180)."""
        if brightness < 30 or brightness > 240:
            return 0.2  # Too dark or overexposed
        if 100 <= brightness <= 180:
            return 1.0  # Ideal
        if brightness < 100:
            return brightness / 100.0
        return (255 - brightness) / 75.0

    @staticmethod
    def _normalize_contrast(contrast: float) -> float:
        """Normalize contrast to 0-1 (higher is better up to a point)."""
        if contrast < 10:
            return 0.1  # Flat
        if contrast > 80:
            return 0.7  # Very high contrast, may lose detail
        return max(0.0, min(1.0, contrast / 60.0))

    @staticmethod
    def _normalize_colorfulness(colorfulness: float) -> float:
        """Normalize Hasler & Süsstrunk metric to 0-1."""
        # Typical values: 0-50 low, 50-100 moderate, 100-200 colorful
        return max(0.0, min(1.0, colorfulness / 120.0))

    @staticmethod
    def _normalize_sharpness(sharpness: float) -> float:
        """Normalize Sobel magnitude to 0-1."""
        # Varies by resolution; at 2000px typical values are 10-80
        return max(0.0, min(1.0, sharpness / 60.0))
