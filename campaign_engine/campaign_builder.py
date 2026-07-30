"""Campaign builder — assembles complete campaign JSON per villa.

Combines captions, hashtags, assets, and scheduling into
a ready-to-post campaign manifest.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from campaign_engine.caption_generator import CaptionGenerator
from campaign_engine.deepseek_client import DeepSeekClient
from campaign_engine.hashtag_generator import HashtagGenerator

logger = logging.getLogger(__name__)


class CampaignBuilder:
    """Assembles complete marketing campaigns for villas."""

    def __init__(
        self,
        deepseek_client: DeepSeekClient | None = None,
        output_dir: str | None = None,
    ):
        client = deepseek_client or DeepSeekClient()
        self._caption_gen = CaptionGenerator(client)
        self._hashtag_gen = HashtagGenerator(client)
        self._client = client

        if output_dir is None:
            output_dir = Path(__file__).parent.parent / "artifacts" / "campaigns"
        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)

    def build(
        self,
        villa_name: str,
        villa_slug: str,
        campaign_type: str = "luxury",
        target_audience: str = "luxury travelers",
        assets: dict[str, Any] | None = None,
        covers: list[str] | None = None,
        start_date: str | None = None,
        duration_days: int = 14,
    ) -> dict[str, Any]:
        """Build a complete campaign for a villa.

        Args:
            villa_name: Villa display name.
            villa_slug: URL-safe slug.
            campaign_type: 'luxury', 'honeymoon', 'family', 'summer', 'winter_sun'.
            target_audience: Target demographic.
            assets: Dict of generated assets (carousels, reels, stories, thumbnails).
            covers: List of cover image paths.
            start_date: ISO date string for campaign start. Default: tomorrow.
            duration_days: Campaign duration in days.

        Returns:
            Complete campaign dict ready for export.
        """
        logger.info(f"Building {campaign_type} campaign for {villa_name}...")

        assets = assets or {}

        # Determine post schedule
        if start_date is None:
            start = datetime.now() + timedelta(days=1)
        else:
            start = datetime.fromisoformat(start_date)

        # Build post plan
        posts = self._build_post_plan(
            villa_name=villa_name,
            campaign_type=campaign_type,
            target_audience=target_audience,
            assets=assets,
            start_date=start,
            duration_days=duration_days,
        )

        # Assemble campaign
        campaign = {
            "campaign_name": f"{campaign_type.title().replace('_', ' ')} - {villa_name}",
            "villa_name": villa_name,
            "villa_slug": villa_slug,
            "campaign_type": campaign_type,
            "target_audience": target_audience,
            "duration_days": duration_days,
            "start_date": start.date().isoformat(),
            "end_date": (start + timedelta(days=duration_days)).date().isoformat(),
            "total_posts": len(posts),
            "posts": posts,
            "generated_at": datetime.now().isoformat(),
        }

        # Save to file
        output_path = self._output_dir / f"{villa_slug}_{campaign_type}_campaign.json"
        with open(output_path, "w") as f:
            json.dump(campaign, f, indent=2, ensure_ascii=False)

        logger.info(f"✓ Campaign: {output_path} ({len(posts)} posts)")
        return campaign

    def _build_post_plan(
        self,
        villa_name: str,
        campaign_type: str,
        target_audience: str,
        assets: dict[str, Any],
        start_date: datetime,
        duration_days: int,
    ) -> list[dict[str, Any]]:
        """Generate the sequence of posts for the campaign."""

        # Post types and their frequency
        post_schedule = self._get_schedule(campaign_type, duration_days)

        posts = []
        current_date = start_date

        for i, post_spec in enumerate(post_schedule):
            post_type = post_spec["type"]
            mood = post_spec.get("mood", "warm")
            features = post_spec.get("features", [])

            # Generate caption
            caption = self._caption_gen.generate(
                villa_name=villa_name,
                campaign_type=campaign_type,
                features=features,
                mood=mood,
                audience=target_audience,
                post_type=post_type,
            )

            # Generate hashtags
            hashtags = self._hashtag_gen.generate(
                campaign_type=campaign_type,
                villa_name=villa_name,
                features=features,
                post_type=post_type,
            )

            # Determine asset
            asset_ref = self._pick_asset(post_type, assets)

            # Pick posting time
            post_time = self._best_posting_time(campaign_type, post_type)

            posts.append({
                "post_number": i + 1,
                "date": current_date.strftime("%Y-%m-%d"),
                "time": post_time,
                "platform": "instagram",
                "post_type": post_type,
                "caption": caption,
                "hashtags": hashtags["all"][:20],  # Max 20
                "hashtag_tiers": {
                    "broad": hashtags["broad"],
                    "niche": hashtags["niche"],
                    "local": hashtags["local"],
                },
                "cta": "Book now — link in bio 🔗",
                "asset": asset_ref,
                "mood": mood,
                "features": features,
            })

            # Advance date (post every 1-3 days)
            days_gap = post_spec.get("gap_days", 2)
            current_date += timedelta(days=days_gap)

        return posts

    def _get_schedule(self, campaign_type: str, duration_days: int) -> list[dict]:
        """Get the post schedule for a campaign type."""
        num_posts = max(3, duration_days // 2)

        # Base schedule templates
        base_schedules = {
            "luxury": [
                {"type": "carousel", "mood": "majestic", "features": ["Exterior", "Pool", "Views"], "gap_days": 2},
                {"type": "reel", "mood": "vibrant", "features": ["Pool Area"], "gap_days": 1},
                {"type": "story", "mood": "luxurious", "features": ["Living Room", "Interior"], "gap_days": 2},
                {"type": "carousel", "mood": "serene", "features": ["Bedroom", "Terrace", "Sea View"], "gap_days": 2},
                {"type": "story", "mood": "romantic", "features": ["Sunset", "Golden Hour"], "gap_days": 2},
                {"type": "reel", "mood": "majestic", "features": ["Aerial", "Drone"], "gap_days": 3},
                {"type": "carousel", "mood": "inviting", "features": ["Kitchen", "Dining", "Garden"], "gap_days": 2},
            ],
            "honeymoon": [
                {"type": "carousel", "mood": "romantic", "features": ["Bedroom", "Sunset", "Sea View"], "gap_days": 2},
                {"type": "story", "mood": "luxurious", "features": ["Bathroom", "Terrace"], "gap_days": 2},
                {"type": "reel", "mood": "serene", "features": ["Pool", "Garden"], "gap_days": 2},
                {"type": "carousel", "mood": "romantic", "features": ["Dining", "Living", "Views"], "gap_days": 3},
            ],
            "family": [
                {"type": "carousel", "mood": "inviting", "features": ["Pool", "Garden", "Living Room"], "gap_days": 2},
                {"type": "story", "mood": "vibrant", "features": ["Pool Area"], "gap_days": 2},
                {"type": "reel", "mood": "energetic", "features": ["Exterior", "Pool"], "gap_days": 2},
                {"type": "carousel", "mood": "cozy", "features": ["Bedroom", "Kitchen", "Dining"], "gap_days": 3},
            ],
            "summer": [
                {"type": "reel", "mood": "vibrant", "features": ["Pool", "Sun", "Sea"], "gap_days": 1},
                {"type": "story", "mood": "energetic", "features": ["Pool Area", "Terrace"], "gap_days": 1},
                {"type": "carousel", "mood": "refreshing", "features": ["Pool", "Sea View", "Garden"], "gap_days": 2},
                {"type": "reel", "mood": "vibrant", "features": ["Exterior", "Views"], "gap_days": 2},
                {"type": "story", "mood": "romantic", "features": ["Sunset", "Golden Hour"], "gap_days": 2},
            ],
            "winter_sun": [
                {"type": "carousel", "mood": "cozy", "features": ["Living Room", "Fireplace", "Views"], "gap_days": 2},
                {"type": "story", "mood": "warm", "features": ["Terrace", "Sea View"], "gap_days": 3},
                {"type": "reel", "mood": "peaceful", "features": ["Exterior", "Garden", "Sea"], "gap_days": 3},
            ],
        }

        schedule = base_schedules.get(campaign_type, base_schedules["luxury"])

        # Ensure we have posts for the duration
        while len(schedule) < num_posts:
            # Repeat with variations
            base = schedule[len(schedule) % len(schedule)]
            schedule.append({**base, "gap_days": (len(schedule) % 3) + 1})

        return schedule[:num_posts]

    def _pick_asset(
        self, post_type: str, assets: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Pick the appropriate asset for a post type."""
        if post_type == "carousel" and assets.get("carousels"):
            return {"type": "carousel", "path": assets["carousels"][0]}
        elif post_type == "reel" and assets.get("reels"):
            return {"type": "reel", "path": assets["reels"][0]}
        elif post_type == "story" and assets.get("stories"):
            return {"type": "story", "path": assets["stories"][0]}
        elif assets.get("thumbnails"):
            return {"type": "image", "path": assets["thumbnails"][0]}
        return None

    @staticmethod
    def _best_posting_time(campaign_type: str, post_type: str) -> str:
        """Determine best posting time (Turkish time, UTC+3)."""
        # Instagram best times for travel/hospitality in Turkey
        morning = "09:00+03:00"
        afternoon = "15:00+03:00"
        evening = "18:30+03:00"
        night = "21:00+03:00"

        if post_type == "story":
            return afternoon
        if post_type == "reel":
            return evening
        if campaign_type == "honeymoon":
            return evening
        if campaign_type == "summer":
            return afternoon

        return evening
