"""Per-villa media ranker.

Ranks media within a villa:
- Top 5 cover images
- Top 3 hero candidates
- Carousel ordering (optimal slide sequence)
- Promotional priority (1-10)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class RankedMedia:
    """A media item with its scores for ranking."""
    media_id: int
    cover_probability: float = 0.0
    hero_image_score: float = 0.0
    luxury_score: float = 0.0
    carousel_position_score: float = 0.0
    story_suitability: float = 0.0
    reel_suitability: float = 0.0
    thumbnail_suitability: float = 0.0
    room_type: str = "Unknown"
    is_hero_candidate: bool = False
    promotional_priority: int = 5
    tags: list[dict] = field(default_factory=list)


class Ranker:
    """Ranks media within a villa for marketing purposes."""

    def rank_villa(
        self,
        media_items: list[dict],
    ) -> list[dict]:
        """Rank all media in a villa.

        Args:
            media_items: List of dicts with media id + all marketing/vision scores.

        Returns:
            Same list with ranking fields added (cover_rank, hero_rank, etc.).
        """
        if not media_items:
            return []

        # Convert to RankedMedia objects
        ranked = []
        for item in media_items:
            marketing = item.get("marketing", {}) or {}
            vision = item.get("vision", {}) or {}

            rm = RankedMedia(
                media_id=item.get("media_id", item.get("id", 0)),
                cover_probability=marketing.get("cover_probability", 0),
                hero_image_score=marketing.get("hero_image_score", 0),
                luxury_score=marketing.get("luxury_score", 0),
                carousel_position_score=marketing.get("carousel_position_score", 0),
                story_suitability=marketing.get("story_suitability", 0),
                reel_suitability=marketing.get("reel_suitability", 0),
                thumbnail_suitability=marketing.get("thumbnail_suitability", 0),
                room_type=vision.get("room_type", "Unknown"),
                is_hero_candidate=marketing.get("is_hero_candidate", False),
                tags=item.get("tags", []),
            )
            ranked.append(rm)

        # Rank by cover probability → top covers
        covers = sorted(ranked, key=lambda x: x.cover_probability, reverse=True)
        for i, rm in enumerate(covers):
            rm.cover_rank = i + 1  # type: ignore[attr-defined]

        # Rank by hero score → top heroes
        heroes = sorted(ranked, key=lambda x: x.hero_image_score, reverse=True)
        for i, rm in enumerate(heroes):
            rm.hero_rank = i + 1  # type: ignore[attr-defined]

        # Carousel order (optimal sequence for 10-slide layout)
        carousel = self._order_carousel(ranked)

        # Promotional priority (1-10)
        for rm in ranked:
            rm.promotional_priority = self._compute_promotional_priority(rm)

        # Build output
        result = []
        for rm in ranked:
            result.append({
                "media_id": rm.media_id,
                "cover_rank": getattr(rm, "cover_rank", 0),
                "hero_rank": getattr(rm, "hero_rank", 0),
                "carousel_position": carousel.get(rm.media_id, 0),
                "promotional_priority": rm.promotional_priority,
                "is_hero_candidate": rm.is_hero_candidate,
            })

        return result

    def get_top_covers(self, media_items: list[dict], n: int = 5) -> list[int]:
        """Get top N cover image ids."""
        if not media_items:
            return []
        sorted_items = sorted(
            media_items,
            key=lambda x: (x.get("marketing", {}) or {}).get("cover_probability", 0),
            reverse=True,
        )
        return [item["media_id"] for item in sorted_items[:n]]

    def get_top_heroes(self, media_items: list[dict], n: int = 3) -> list[int]:
        """Get top N hero image ids."""
        if not media_items:
            return []
        sorted_items = sorted(
            media_items,
            key=lambda x: (x.get("marketing", {}) or {}).get("hero_image_score", 0),
            reverse=True,
        )
        return [item["media_id"] for item in sorted_items[:n]]

    def _order_carousel(self, ranked: list[RankedMedia]) -> dict[int, int]:
        """Determine optimal carousel slide ordering.

        Strategy:
        1. Exterior / best cover first (hook)
        2-3. Pool / sea view (wow factor)
        4-6. Living room, kitchen (interior flow)
        7-8. Bedroom, bathroom (intimate)
        9. Terrace / garden / view (close)
        10. CTA slide (best overall image)
        """
        desired_order = [
            "Exterior",     # Slide 1: Hook
            "Pool Area",    # Slide 2: Wow
            "Sea View",     # Slide 3: Dream
            "Living Room",  # Slide 4
            "Kitchen",      # Slide 5
            "Dining Room",  # Slide 6
            "Bedroom",      # Slide 7
            "Bathroom",     # Slide 8
            "Terrace",      # Slide 9
            "Garden",       # Slide 10 (or best of rest)
        ]

        # Group by room type
        by_room: dict[str, list[RankedMedia]] = {}
        for rm in ranked:
            room = rm.room_type or "Unknown"
            if room not in by_room:
                by_room[room] = []
            by_room[room].append(rm)

        # Sort each group by carousel score
        for room in by_room:
            by_room[room].sort(key=lambda x: x.carousel_position_score, reverse=True)

        # Assign positions
        positions: dict[int, int] = {}
        used: set[int] = set()

        for position, desired_room in enumerate(desired_order, start=1):
            candidates = by_room.get(desired_room, [])
            for rm in candidates:
                if rm.media_id not in used:
                    positions[rm.media_id] = position
                    used.add(rm.media_id)
                    break

        # Fill remaining positions
        remaining = [rm for rm in ranked if rm.media_id not in used]
        remaining.sort(key=lambda x: x.carousel_position_score, reverse=True)
        next_pos = len(positions) + 1
        for rm in remaining:
            positions[rm.media_id] = next_pos
            next_pos += 1

        return positions

    @staticmethod
    def _compute_promotional_priority(rm: RankedMedia) -> int:
        """Compute promotional priority score (1-10).

        Factors: cover probability, hero score, luxury score, room type.
        """
        score = (
            rm.cover_probability * 4
            + rm.hero_image_score * 3
            + rm.luxury_score * 2
            + rm.carousel_position_score * 1
        )
        # Map 0-10 scale to 1-10
        priority = int(round(score)) + 1
        return max(1, min(10, priority))
