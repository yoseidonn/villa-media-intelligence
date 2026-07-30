"""Emotional mood analyzer for villa images.

Infers emotional mood from:
- Color palette (warm = inviting, cool = serene, vibrant = energetic)
- Room type (bedroom = cozy, pool = refreshing, garden = peaceful)
- Time of day (golden hour = romantic, night = mysterious)
- View type (sea = calming, mountain = majestic)

Outputs one of: warm, luxurious, serene, vibrant, cozy, refreshing,
majestic, romantic, inviting, energetic, peaceful, mysterious.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# Mood definitions with triggering conditions
MOOD_PROFILES = {
    "warm": {
        "keywords": ["warm", "sun", "golden", "terracotta", "wood", "amber"],
        "color_temperature": "warm",
        "room_weight": {"Living Room": 0.5, "Kitchen": 0.4, "Terrace": 0.6},
        "time_weight": {"golden_hour": 0.4, "daytime": 0.3},
    },
    "luxurious": {
        "keywords": ["luxury", "elegant", "marble", "chandelier", "velvet", "gold"],
        "color_temperature": "neutral",
        "room_weight": {"Bedroom": 0.5, "Living Room": 0.5, "Bathroom": 0.6},
        "feature_weight": {"is_pool": 0.3, "has_sea_view": 0.4},
    },
    "serene": {
        "keywords": ["peaceful", "calm", "quiet", "minimal", "zen", "spa"],
        "color_temperature": "cool",
        "room_weight": {"Bedroom": 0.4, "Bathroom": 0.5, "Garden": 0.4},
        "view_weight": {"has_sea_view": 0.5, "has_mountain_view": 0.4},
    },
    "vibrant": {
        "keywords": ["colorful", "bright", "lively", "tropical", "bold"],
        "colorfulness_threshold": 80,  # Hasler metric > 80
        "room_weight": {"Pool Area": 0.5, "Garden": 0.5, "Exterior": 0.4},
    },
    "cozy": {
        "keywords": ["cozy", "comfortable", "warm", "intimate", "soft"],
        "color_temperature": "warm",
        "room_weight": {"Living Room": 0.6, "Bedroom": 0.6},
        "lighting_weight": {"night": 0.4},
    },
    "refreshing": {
        "keywords": ["pool", "water", "blue", "fresh", "clean", "bright"],
        "room_weight": {"Pool Area": 0.8},
        "feature_weight": {"is_pool": 0.7},
    },
    "majestic": {
        "keywords": ["grand", "sweeping", "panoramic", "vast", "impressive"],
        "room_weight": {"Aerial View": 0.7, "Mountain View": 0.6, "Exterior": 0.4},
        "feature_weight": {"is_drone_shot": 0.5, "has_mountain_view": 0.6},
    },
    "romantic": {
        "keywords": ["sunset", "candle", "intimate", "roses", "couple"],
        "time_weight": {"golden_hour": 0.6, "night": 0.3},
        "room_weight": {"Bedroom": 0.5, "Terrace": 0.4},
        "feature_weight": {"has_sea_view": 0.5},
    },
    "inviting": {
        "keywords": ["welcome", "open", "bright", "spacious", "comfortable"],
        "room_weight": {"Living Room": 0.5, "Kitchen": 0.4, "Terrace": 0.5, "Exterior": 0.5},
    },
    "energetic": {
        "keywords": ["action", "splash", "fun", "party", "sun", "bright"],
        "room_weight": {"Pool Area": 0.6},
        "feature_weight": {"is_pool": 0.5},
        "colorfulness_threshold": 90,
    },
    "peaceful": {
        "keywords": ["quiet", "tranquil", "still", "meditation", "nature"],
        "color_temperature": "cool",
        "room_weight": {"Garden": 0.6, "Sea View": 0.5, "Mountain View": 0.5},
        "view_weight": {"has_mountain_view": 0.5, "has_sea_view": 0.4},
    },
    "mysterious": {
        "keywords": ["night", "dramatic", "shadow", "dark", "moody"],
        "lighting_weight": {"night": 0.6},
        "brightness_threshold": 80,  # Low brightness
    },
}


class MoodAnalyzer:
    """Analyzes emotional mood from image metadata."""

    def analyze(
        self,
        quality: dict | None,
        vision: dict | None,
        caption: str | None = None,
    ) -> str:
        """Determine the dominant emotional mood.

        Args:
            quality: Quality metrics (brightness, contrast, colorfulness).
            vision: Vision metadata (room_type, is_pool, has_sea_view, etc.).
            caption: Optional Florence-2 caption text.

        Returns:
            Mood label string (e.g., "warm", "luxurious", "serene").
        """
        quality = quality or {}
        vision = vision or {}
        scores: dict[str, float] = {}

        brightness = quality.get("brightness", 128)
        colorfulness = quality.get("colorfulness", 50)
        room_type = vision.get("room_type", "Unknown")
        is_pool = vision.get("is_pool", False)
        has_sea = vision.get("has_sea_view", False)
        has_mountain = vision.get("has_mountain_view", False)
        is_golden = vision.get("is_golden_hour", False)
        is_night = vision.get("is_night", False)
        is_drone = vision.get("is_drone_shot", False)

        for mood, profile in MOOD_PROFILES.items():
            score = 0.0

            # Room type match
            room_weight = profile.get("room_weight", {})
            score += room_weight.get(room_type, 0.0)

            # Feature match
            feature_weight = profile.get("feature_weight", {})
            if is_pool:
                score += feature_weight.get("is_pool", 0.0)
            if has_sea:
                score += feature_weight.get("has_sea_view", 0.0)
            if has_mountain:
                score += feature_weight.get("has_mountain_view", 0.0)
            if is_drone:
                score += feature_weight.get("is_drone_shot", 0.0)

            # Time/lighting match
            time_weight = profile.get("time_weight", {})
            lighting_weight = profile.get("lighting_weight", {})
            if is_golden:
                score += time_weight.get("golden_hour", 0.0)
                score += lighting_weight.get("golden_hour", 0.0)
            if is_night:
                score += time_weight.get("night", 0.0)
                score += lighting_weight.get("night", 0.0)

            # View match
            view_weight = profile.get("view_weight", {})
            if has_sea:
                score += view_weight.get("has_sea_view", 0.0)
            if has_mountain:
                score += view_weight.get("has_mountain_view", 0.0)

            # Color temperature (approximate from brightness)
            color_temp = profile.get("color_temperature")
            if color_temp == "warm" and brightness > 100:
                score += 0.15
            elif color_temp == "cool" and brightness < 150:
                score += 0.15

            # Colorfulness threshold
            cf_threshold = profile.get("colorfulness_threshold")
            if cf_threshold and colorfulness > cf_threshold:
                score += 0.3

            # Brightness threshold
            b_threshold = profile.get("brightness_threshold")
            if b_threshold and brightness < b_threshold:
                score += 0.3

            # Caption keyword match
            if caption:
                keywords = profile.get("keywords", [])
                caption_lower = caption.lower()
                matches = sum(1 for kw in keywords if kw in caption_lower)
                score += min(matches * 0.1, 0.3)

            scores[mood] = score

        # Return the highest-scoring mood
        if scores:
            best_mood = max(scores, key=scores.get)
            best_score = scores[best_mood]
            if best_score > 0.1:
                return best_mood

        # Fallback mood based on simple rules
        if is_pool:
            return "refreshing"
        if has_sea:
            return "serene"
        if is_golden:
            return "romantic"
        if room_type == "Bedroom":
            return "cozy"
        if room_type == "Living Room":
            return "inviting"
        if is_drone:
            return "majestic"

        return "warm"  # Default for villa photography


    def infer_audience(self, vision: dict | None, mood: str) -> str:
        """Infer target audience from scene and mood."""
        vision = vision or {}
        room_type = vision.get("room_type", "")
        is_pool = vision.get("is_pool", False)

        # Mood → audience mapping
        mood_audience = {
            "romantic": "couples",
            "luxurious": "luxury travelers",
            "cozy": "families",
            "refreshing": "families",
            "vibrant": "groups",
            "energetic": "groups",
            "serene": "couples",
            "peaceful": "solo travelers",
            "majestic": "luxury travelers",
            "mysterious": "adventure seekers",
        }

        if mood in mood_audience:
            return mood_audience[mood]

        # Fallback classification
        if is_pool:
            return "families"
        if room_type in ("Bedroom", "Living Room"):
            return "couples"

        return "luxury travelers"


    def infer_seasonal_relevance(self, vision: dict | None) -> str:
        """Infer seasonal relevance for marketing."""
        vision = vision or {}
        is_pool = vision.get("is_pool", False)
        is_golden = vision.get("is_golden_hour", False)
        has_sea = vision.get("has_sea_view", False)
        room_type = vision.get("room_type", "")

        if is_pool or has_sea:
            return "summer"
        if is_golden and room_type == "Terrace":
            return "summer"
        if room_type in ("Living Room", "Bedroom") and not is_pool:
            return "all_season"
        if room_type == "Garden":
            return "spring"

        return "all_season"


    def compute_campaign_suitability(
        self, vision: dict | None, quality: dict | None, mood: str, audience: str
    ) -> dict[str, float]:
        """Compute suitability scores for different campaign types."""
        vision = vision or {}
        is_pool = vision.get("is_pool", False)
        has_sea = vision.get("has_sea_view", False)
        is_golden = vision.get("is_golden_hour", False)
        is_drone = vision.get("is_drone_shot", False)
        room_type = vision.get("room_type", "")

        scores = {}

        # Honeymoon campaign
        scores["honeymoon"] = round(
            0.5 * (1 if mood in ("romantic", "luxurious") else 0.3)
            + 0.3 * (1 if has_sea else 0.3)
            + 0.2 * (1 if is_golden else 0.3),
            3,
        )

        # Family campaign
        scores["family"] = round(
            0.4 * (1 if is_pool else 0.2)
            + 0.3 * (1 if room_type in ("Living Room", "Kitchen", "Garden", "Pool Area") else 0.3)
            + 0.3 * (1 if mood in ("inviting", "vibrant", "cozy") else 0.3),
            3,
        )

        # Luxury campaign
        scores["luxury"] = round(
            0.4 * (1 if mood == "luxurious" else 0.3)
            + 0.3 * (1 if has_sea else 0.4)
            + 0.3 * (1 if is_drone else 0.3),
            3,
        )

        # Summer campaign
        scores["summer"] = round(
            0.5 * (1 if is_pool else 0.2)
            + 0.3 * (1 if has_sea else 0.4)
            + 0.2 * (1 if room_type in ("Pool Area", "Terrace", "Garden", "Exterior") else 0.3),
            3,
        )

        # Winter sun campaign
        scores["winter_sun"] = round(
            0.4 * (1 if has_sea else 0.3)
            + 0.3 * (1 if is_golden else 0.2)
            + 0.3 * (1 if room_type in ("Living Room", "Bedroom", "Terrace") else 0.3),
            3,
        )

        return scores
