"""Thumbnail builder for cover images.

Generates 1:1 branded thumbnail/cover images suitable for
social media profiles, listing covers, and search results.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from PIL import Image

from creative_engine.branding import Branding

logger = logging.getLogger(__name__)


class ThumbnailBuilder:
    """Builds branded thumbnail/cover images."""

    OUTPUT_FORMAT = (1080, 1080)  # 1:1

    def __init__(self, output_dir: str | None = None):
        if output_dir is None:
            output_dir = Path(__file__).parent.parent / "artifacts" / "thumbnails"
        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)

        self._branding = Branding()

    def build(
        self,
        villa_name: str,
        villa_slug: str,
        image_path: str,
        overlay_title: bool = True,
        overlay_logo: bool = True,
    ) -> dict[str, Any]:
        """Build a branded thumbnail for a villa.

        Args:
            villa_name: Villa display name.
            villa_slug: URL-safe slug.
            image_path: Path to the cover image.
            overlay_title: Add villa name overlay.
            overlay_logo: Add brand logo.

        Returns:
            Dict with thumbnail metadata and output path.
        """
        if not os.path.exists(image_path):
            return {"error": "Image not found"}

        try:
            img = Image.open(image_path).convert("RGB")
            canvas = Image.new("RGBA", self.OUTPUT_FORMAT, (0, 0, 0, 255))

            # Resize to fill canvas
            img = self._cover_fit(img, self.OUTPUT_FORMAT)
            canvas.paste(img, (0, 0))

            # Gradient overlay for text
            canvas = self._branding.apply_gradient_overlay(
                canvas, direction="bottom", intensity=0.5
            )

            # Villa name
            if overlay_title:
                canvas = self._branding.apply_text(
                    canvas,
                    villa_name,
                    position=(540, self.OUTPUT_FORMAT[1] - 120),
                    font_size=52,
                    font_weight="display",
                    color="#FFFFFF",
                    align="center",
                )

            # Logo
            if overlay_logo:
                canvas = self._branding.apply_logo(
                    canvas,
                    position=(self.OUTPUT_FORMAT[0] - 120, 40),
                    size=(80, 80),
                    opacity=0.9,
                )

            # Save
            output_path = self._output_dir / f"{villa_slug}_thumb.jpg"
            canvas.convert("RGB").save(output_path, "JPEG", quality=92)

            return {
                "villa_name": villa_name,
                "villa_slug": villa_slug,
                "output_path": str(output_path),
                "format": f"{self.OUTPUT_FORMAT[0]}x{self.OUTPUT_FORMAT[1]}",
            }

        except Exception as e:
            logger.error(f"Thumbnail build failed: {e}")
            return {"error": str(e)}

    def _cover_fit(
        self, img: Image.Image, target_size: tuple[int, int]
    ) -> Image.Image:
        """Resize image to cover target (may crop edges)."""
        img_ratio = img.width / img.height
        target_ratio = target_size[0] / target_size[1]

        if img_ratio > target_ratio:
            # Wider — fit to height, crop width
            new_height = target_size[1]
            new_width = int(new_height * img_ratio)
        else:
            # Taller — fit to width, crop height
            new_width = target_size[0]
            new_height = int(new_width / img_ratio)

        img = img.resize((new_width, new_height), Image.LANCZOS)

        # Center crop
        left = (new_width - target_size[0]) // 2
        top = (new_height - target_size[1]) // 2
        img = img.crop((left, top, left + target_size[0], top + target_size[1]))

        return img
