"""Marketing tag generator.

Generates structured marketing tags from vision classification + quality data.
Tags are categorized (amenity, mood, style, feature, lighting, perspective)
and stored with confidence scores.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# Tag vocabulary organized by category
TAG_VOCABULARY = {
    "amenity": [
        ("Infinity Pool", ["is_pool"]),
        ("Private Pool", ["is_pool"]),
        ("Jacuzzi", []),
        ("Sauna", []),
        ("Gym", []),
        ("BBQ Area", []),
        ("Fireplace", []),
        ("Outdoor Dining", []),
        ("Sun Loungers", ["is_pool"]),
        ("Pergola", []),
        ("Outdoor Shower", []),
        ("Garden", []),
        ("Terrace", []),
        ("Balcony", []),
        ("Sea View", ["has_sea_view"]),
        ("Mountain View", ["has_mountain_view"]),
        ("Panoramic View", ["has_sea_view", "is_drone_shot"]),
    ],
    "mood": [
        ("Warm & Inviting", []),
        ("Luxurious", []),
        ("Romantic", []),
        ("Serene", []),
        ("Vibrant", []),
        ("Cozy", []),
        ("Peaceful", []),
        ("Energetic", []),
    ],
    "style": [
        ("Modern", []),
        ("Minimalist", []),
        ("Mediterranean", []),
        ("Traditional", []),
        ("Contemporary", []),
        ("Architectural", []),
        ("Interior Design", []),
        ("Landscape", []),
        ("Bohemian", []),
    ],
    "feature": [
        ("Open Plan", []),
        ("High Ceilings", []),
        ("Floor-to-Ceiling Windows", []),
        ("Marble", []),
        ("Wood Accents", []),
        ("Natural Stone", []),
        ("LED Lighting", []),
        ("Smart Home", []),
    ],
    "lighting": [
        ("Golden Hour", ["is_golden_hour"]),
        ("Blue Hour", []),
        ("Natural Light", []),
        ("Twilight", []),
        ("Night", ["is_night"]),
        ("Sunset", ["is_golden_hour"]),
        ("Sunrise", []),
    ],
    "perspective": [
        ("Drone Shot", ["is_drone_shot"]),
        ("Wide Angle", []),
        ("Close-up", []),
        ("Aerial", ["is_drone_shot"]),
        ("Interior", []),
        ("Exterior", []),
    ],
    "audience": [
        ("Families", []),
        ("Couples", []),
        ("Honeymoon", []),
        ("Luxury Travelers", []),
        ("Groups", []),
        ("Solo Travelers", []),
        ("Digital Nomads", []),
        ("Pet Friendly", []),
    ],
    "seasonal": [
        ("Summer", []),
        ("Winter Sun", []),
        ("Spring", []),
        ("Autumn", []),
        ("All Season", []),
        ("Holiday Season", []),
    ],
}


class TagGenerator:
    """Generates marketing tags from media metadata."""

    def generate(
        self,
        vision: dict | None = None,
        quality: dict | None = None,
        marketing: dict | None = None,
        caption: str | None = None,
    ) -> list[dict]:
        """Generate tags for a media item.

        Returns list of {tag_name, tag_category, confidence} dicts.
        """
        vision = vision or {}
        quality = quality or {}
        marketing = marketing or {}
        tags = []

        # Generate from vocabulary
        for category, tag_list in TAG_VOCABULARY.items():
            for tag_name, trigger_fields in tag_list:
                confidence = self._evaluate_confidence(
                    tag_name, category, trigger_fields, vision, quality, marketing, caption
                )
                if confidence > 0.3:
                    tags.append({
                        "tag_name": tag_name,
                        "tag_category": category,
                        "confidence": round(confidence, 3),
                    })

        # Room type tag (always add if high confidence)
        room_type = vision.get("room_type", "")
        room_confidence = vision.get("room_type_confidence", 0)
        if room_type and room_type != "Unknown" and room_confidence > 0.4:
            tags.append({
                "tag_name": room_type,
                "tag_category": "room",
                "confidence": round(room_confidence, 3),
            })

        # Mood tag
        mood = marketing.get("emotional_mood", "")
        if mood:
            tags.append({
                "tag_name": mood.title(),
                "tag_category": "mood",
                "confidence": 0.8,
            })

        # Audience tag
        audience = marketing.get("target_audience", "")
        if audience:
            tags.append({
                "tag_name": audience.title(),
                "tag_category": "audience",
                "confidence": 0.7,
            })

        # Seasonal tag
        season = marketing.get("seasonal_relevance", "")
        if season and season != "all_season":
            tags.append({
                "tag_name": season.replace("_", " ").title(),
                "tag_category": "seasonal",
                "confidence": 0.7,
            })

        # Indoor/outdoor tag
        indoor_outdoor = vision.get("indoor_outdoor", "")
        if indoor_outdoor == "outdoor":
            tags.append({"tag_name": "Outdoor", "tag_category": "perspective", "confidence": 0.9})
        elif indoor_outdoor == "indoor":
            tags.append({"tag_name": "Interior", "tag_category": "perspective", "confidence": 0.9})

        # Deduplicate by tag_name, keeping highest confidence
        seen = {}
        for tag in tags:
            key = (tag["tag_name"], tag["tag_category"])
            if key not in seen or tag["confidence"] > seen[key]["confidence"]:
                seen[key] = tag

        return sorted(seen.values(), key=lambda t: t["confidence"], reverse=True)

    def _evaluate_confidence(
        self,
        tag_name: str,
        category: str,
        trigger_fields: list[str],
        vision: dict,
        quality: dict,
        marketing: dict,
        caption: str | None,
    ) -> float:
        """Compute confidence score for a tag based on all available data."""
        confidence = 0.0

        # Check vision boolean triggers
        for field in trigger_fields:
            if vision.get(field, False):
                confidence += 0.5

        # Boost based on room type relevance
        room_type = vision.get("room_type", "")
        room_tag_boost = {
            "Infinity Pool": "Pool Area",
            "Private Pool": "Pool Area",
            "Sun Loungers": "Pool Area",
            "Garden": "Garden",
            "Terrace": "Terrace",
            "Balcony": "Balcony",
            "Sea View": "Sea View",
            "Mountain View": "Mountain View",
            "Drone Shot": "Aerial View",
            "Aerial": "Aerial View",
            "Interior": "indoor",
            "Exterior": "Exterior",
        }
        if tag_name in room_tag_boost:
            expected = room_tag_boost[tag_name]
            if expected == room_type or (expected == "indoor" and vision.get("indoor_outdoor") == "indoor"):
                confidence += 0.4

        # Boost from marketing scores
        if marketing.get("hero_image_score", 0) > 0.7:
            confidence += 0.1
        if marketing.get("luxury_score", 0) > 0.6 and category in ("amenity", "style"):
            confidence += 0.1

        # Caption keyword matching
        if caption:
            caption_lower = caption.lower()
            tag_lower = tag_name.lower()
            if tag_lower in caption_lower:
                confidence += 0.3
            # Check individual words
            tag_words = tag_lower.split()
            matches = sum(1 for w in tag_words if w in caption_lower)
            confidence += min(matches * 0.1, 0.2)

        # Base confidence for common tags
        if not trigger_fields and confidence == 0.0:
            confidence = 0.2  # Low base for unverified tags

        return min(1.0, confidence)
