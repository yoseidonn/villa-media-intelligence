"""Tiered hashtag strategy generator.

Produces Instagram hashtags organized in 3 tiers:
- Tier 1: Broad reach (5-10 hashtags, 500K-1M+ posts)
- Tier 2: Niche (5-10 hashtags, 50K-500K posts)
- Tier 3: Local/specific (3-5 hashtags, <50K posts)

Strategy: Broad for discovery, niche for engagement, local for community.
"""

from __future__ import annotations

import logging
import random
from typing import Any

from campaign_engine.deepseek_client import DeepSeekClient

logger = logging.getLogger(__name__)

# Static hashtag pools by category
HASHTAG_POOLS = {
    "luxury": {
        "broad": [
            "LuxuryVilla", "LuxuryTravel", "VillaLife", "LuxuryLiving",
            "TravelGoals", "DreamVilla", "LuxuryHoliday", "ParadiseFound",
            "BoutiqueHotel", "LuxuryEscape",
        ],
        "niche": [
            "LuxuryVillaTurkey", "TurkishRiviera", "KalkanLuxury",
            "MediterraneanVilla", "VillaRental", "PrivateVilla",
            "VillaHoliday", "LuxuryAccommodation", "TurkeyVillaHoliday",
            "ExclusiveVilla",
        ],
        "local": [
            "KalkanHoliday", "KasTurkey", "AntalyaVilla",
            "TurkishCoast", "MediterraneanTurkey",
        ],
    },
    "honeymoon": {
        "broad": [
            "HoneymoonVilla", "RomanticGetaway", "CouplesTravel",
            "HoneymoonGoals", "RomanticEscape", "LoversParadise",
            "JustMarried", "CoupleGoals",
        ],
        "niche": [
            "HoneymoonTurkey", "RomanticVilla", "CouplesRetreat",
            "TurkeyHoneymoon", "HoneymoonDestination", "RomanticHoliday",
        ],
        "local": [
            "KalkanHoneymoon", "TurkeyWeddings", "MediterraneanRomance",
        ],
    },
    "family": {
        "broad": [
            "FamilyTravel", "FamilyHoliday", "TravelWithKids",
            "FamilyTime", "FamilyVacation", "KidFriendly",
            "FamilyGoals", "MakingMemories",
        ],
        "niche": [
            "FamilyVilla", "TurkeyFamilyHoliday", "VillaWithPool",
            "FamilyFriendlyTravel", "FamilyGetaway", "SummerFamilyFun",
        ],
        "local": [
            "KalkanFamily", "TurkeyWithKids", "AntalyaFamily",
        ],
    },
    "summer": {
        "broad": [
            "SummerVibes", "SummerHoliday", "SunnyDays", "PoolDay",
            "SummerTime", "Sunshine", "VacationMode", "BeachLife",
        ],
        "niche": [
            "SummerVilla", "TurkishSummer", "MediterraneanSummer",
            "PoolVilla", "SummerEscape", "SunHoliday",
        ],
        "local": [
            "KalkanSummer", "KasBeach", "TurkishCoastSummer",
        ],
    },
    "winter_sun": {
        "broad": [
            "WinterSun", "WinterEscape", "SunnyWinter", "EscapeTheCold",
            "WinterGetaway", "ChasingTheSun",
        ],
        "niche": [
            "TurkeyWinter", "WinterVilla", "WinterHolidayDestination",
            "OffSeasonTravel", "WinterInTurkey",
        ],
        "local": [
            "KalkanWinter", "MediterraneanWinter", "TurkishRivieraWinter",
        ],
    },
}

# Hashtag count recommendations
TIER_COUNTS = {
    "broad": {"min": 5, "max": 8},
    "niche": {"min": 5, "max": 8},
    "local": {"min": 2, "max": 4},
}


class HashtagGenerator:
    """Generates tiered hashtag strategies for Instagram posts."""

    def __init__(self, client: DeepSeekClient | None = None):
        self._client = client or DeepSeekClient()

    def generate(
        self,
        campaign_type: str = "luxury",
        villa_name: str = "",
        features: list[str] | None = None,
        post_type: str = "carousel",
    ) -> dict[str, Any]:
        """Generate hashtag strategy for a post.

        Returns dict with tiered hashtag lists and recommendations.
        """
        campaign_type = campaign_type.lower().replace(" ", "_")

        # Get static pool
        pool = HASHTAG_POOLS.get(campaign_type, HASHTAG_POOLS["luxury"])

        # Add villa-specific hashtags
        villa_tag = villa_name.replace(" ", "") if villa_name else ""
        custom_tags = []
        if villa_tag:
            custom_tags.append(villa_tag)

        # Feature-based hashtags
        feature_tags = []
        if features:
            for f in features[:3]:
                tag = f.replace(" ", "")
                if len(tag) <= 30:
                    feature_tags.append(tag)

        # Build tiers
        broad = self._pick_tags(pool["broad"], TIER_COUNTS["broad"])
        niche = self._pick_tags(pool["niche"], TIER_COUNTS["niche"])
        local = self._pick_tags(pool["local"], TIER_COUNTS["local"])

        # Add custom tags to niche/local tiers
        niche = custom_tags + niche[:7]
        local = feature_tags + local[:3]

        # Deduplicate
        all_tags = []
        seen = set()
        for tag_list in [broad, niche, local]:
            deduped = []
            for tag in tag_list:
                tag_lower = tag.lower()
                if tag_lower not in seen:
                    deduped.append(tag)
                    seen.add(tag_lower)
            all_tags.append(deduped)

        broad, niche, local = all_tags[0], all_tags[1], all_tags[2]

        # Format hashtags with #
        formatted_broad = [f"#{t}" for t in broad]
        formatted_niche = [f"#{t}" for t in niche]
        formatted_local = [f"#{t}" for t in local]

        return {
            "broad": formatted_broad,
            "niche": formatted_niche,
            "local": formatted_local,
            "all": formatted_broad + formatted_niche + formatted_local,
            "recommendation": (
                f"Use 3-5 from broad for reach, 3-5 from niche for engagement, "
                f"and 2-3 from local for community. Total: 15-20 hashtags."
            ),
            "caption_block": (
                ".\n.\n.\n"
                + " ".join(formatted_broad[:6])
                + "\n"
                + " ".join(formatted_niche[:5])
                + "\n"
                + " ".join(formatted_local[:3])
            ),
        }

    def generate_ai_hashtags(
        self,
        villa_name: str,
        campaign_type: str,
        features: list[str] | None = None,
    ) -> list[str]:
        """Use DeepSeek to generate creative hashtags (supplement to static pools)."""
        if not self._client.is_available:
            return []

        features_text = ", ".join(features) if features else ""
        prompt = (
            f"Generate 10 Instagram hashtags for a {campaign_type} villa called "
            f"\"{villa_name}\" in Kaş/Kalkan, Turkey. "
            f"Features: {features_text}. "
            f"Return as a comma-separated list. No # symbols. No numbering."
        )

        try:
            response = self._client.chat(
                messages=[
                    {"role": "system", "content": "You are a social media hashtag expert. Return ONLY comma-separated hashtags, no other text."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.8,
                max_tokens=200,
            )
            # Parse comma-separated
            tags = [t.strip().replace("#", "") for t in response.split(",")]
            return [t for t in tags if t and len(t) <= 30]
        except Exception:
            return []

    def _pick_tags(self, pool: list[str], counts: dict) -> list[str]:
        """Pick random tags from a pool within count range."""
        n = random.randint(counts["min"], min(counts["max"], len(pool)))
        return random.sample(pool, min(n, len(pool)))
