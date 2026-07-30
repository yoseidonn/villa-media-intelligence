"""Caption generator using DeepSeek/LLM.

Generates engaging Instagram captions from villa metadata,
tailored to campaign type and target audience.
"""

from __future__ import annotations

import logging
from typing import Any

from campaign_engine.deepseek_client import DeepSeekClient

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a luxury villa marketing copywriter specializing in Instagram content for Turkish Mediterranean villas (Kaş, Kalkan, Fethiye region).

Your captions should be:
- Warm, inviting, and aspirational
- 150-250 characters for Instagram
- Include a subtle call to action
- Match the campaign vibe (luxury, honeymoon, family, summer, winter sun)
- Use emojis naturally (1-3 per caption)
- Reference specific features when provided
- Write in English with occasional Turkish hospitality terms

Return ONLY the caption text, no quotes, no commentary."""


class CaptionGenerator:
    """Generates Instagram captions from villa marketing data."""

    def __init__(self, client: DeepSeekClient | None = None):
        self._client = client or DeepSeekClient()

    def generate(
        self,
        villa_name: str,
        campaign_type: str = "luxury",
        features: list[str] | None = None,
        mood: str = "warm",
        audience: str = "luxury travelers",
        post_type: str = "carousel",
    ) -> str:
        """Generate a caption for a single post.

        Args:
            villa_name: Villa name.
            campaign_type: 'luxury', 'honeymoon', 'family', 'summer', 'winter_sun'.
            features: List of villa features/highlights.
            mood: Emotional mood of the post.
            audience: Target audience.
            post_type: 'carousel', 'reel', or 'story'.

        Returns:
            Instagram caption string.
        """
        if not self._client.is_available:
            return self._fallback_caption(villa_name, campaign_type, features)

        features_text = ""
        if features:
            features_text = "Key features: " + ", ".join(features[:5])

        prompt = f"""Write an Instagram caption for a {post_type} about "{villa_name}".

Campaign: {campaign_type}
Mood: {mood}
Target audience: {audience}
{features_text}

The caption should make people want to visit this villa."""

        try:
            caption = self._client.chat(
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.8,
                max_tokens=300,
            )
            return caption.strip()
        except Exception as e:
            logger.error(f"Caption generation failed: {e}")
            return self._fallback_caption(villa_name, campaign_type, features)

    def generate_batch(
        self,
        villa_name: str,
        post_specs: list[dict[str, Any]],
    ) -> list[str]:
        """Generate captions for multiple posts.

        Args:
            villa_name: Villa name.
            post_specs: List of post specification dicts.

        Returns:
            List of caption strings.
        """
        captions = []
        for spec in post_specs:
            caption = self.generate(
                villa_name=villa_name,
                campaign_type=spec.get("campaign_type", "luxury"),
                features=spec.get("features"),
                mood=spec.get("mood", "warm"),
                audience=spec.get("audience", "luxury travelers"),
                post_type=spec.get("post_type", "carousel"),
            )
            captions.append(caption)
        return captions

    def _fallback_caption(
        self,
        villa_name: str,
        campaign_type: str,
        features: list[str] | None = None,
    ) -> str:
        """Generate a rule-based caption when LLM is unavailable."""
        templates = {
            "luxury": f"✨ Experience the extraordinary at {villa_name}. "
                      f"Where luxury meets the Mediterranean. "
                      f"Your private paradise awaits. "
                      f"Tap the link in bio to book. 🌊 #LuxuryVilla #KalkanHoliday",

            "honeymoon": f"💕 Begin your forever at {villa_name}. "
                         f"Intimate moments, breathtaking views, and unforgettable sunsets. "
                         f"Your honeymoon deserves this. "
                         f"Reserve your dates now. 🌅 #HoneymoonVilla #RomanticGetaway",

            "family": f"👨‍👩‍👧‍👦 Make memories that last a lifetime at {villa_name}. "
                      f"Space for everyone, moments for you. "
                      f"The perfect family escape on the Turkish coast. "
                      f"Book your family holiday today. 🏊‍♂️ #FamilyVilla #SummerHoliday",

            "summer": f"☀️ Summer days, Mediterranean ways at {villa_name}. "
                      f"Dive into crystal waters, lounge by the pool, "
                      f"and soak up endless sunshine. "
                      f"Your summer story starts here. 🔗 #SummerVibes #VillaLife",

            "winter_sun": f"🌤 Escape the cold at {villa_name}. "
                          f"Winter sunshine, mild days, and cozy evenings "
                          f"on the Turkish Riviera. "
                          f"Your winter sun retreat is calling. ✨ #WinterSun #TurkishRiviera",
        }

        template = templates.get(campaign_type, templates["luxury"])

        if features:
            feature_text = " ✦ ".join(features[:3])
            template += f"\n\n✦ {feature_text}"

        return template
