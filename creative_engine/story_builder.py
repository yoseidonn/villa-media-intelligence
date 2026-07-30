"""Instagram story builder.

Generates Instagram story images (1080x1920, 9:16 vertical format)
with branding, text overlays, and CTA elements.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from PIL import Image

from creative_engine.branding import Branding
from creative_engine.template_engine import TemplateEngine

logger = logging.getLogger(__name__)


class StoryBuilder:
    """Builds Instagram story images from villa media."""

    OUTPUT_FORMAT = (1080, 1920)  # 9:16 vertical

    def __init__(self, output_dir: str | None = None):
        if output_dir is None:
            output_dir = Path(__file__).parent.parent / "artifacts" / "stories"
        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)

        self._template_engine = TemplateEngine()
        self._branding = Branding()

    def build(
        self,
        villa_name: str,
        villa_slug: str,
        image_path: str,
        template_name: str = "instagram/stories/feature.yaml",
        variables: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Build a single story image.

        Args:
            villa_name: Villa display name.
            villa_slug: URL-safe slug.
            image_path: Path to the hero image.
            template_name: Template path.
            variables: Variable substitutions.

        Returns:
            Dict with story metadata and output path.
        """
        logger.info(f"Building story for {villa_name}...")

        if not os.path.exists(image_path):
            logger.error(f"Image not found: {image_path}")
            return {"error": "Image not found", "villa_name": villa_name}

        # Try to load template, fall back to basic design
        try:
            template = self._template_engine.load(template_name)
        except FileNotFoundError:
            template = self._default_story_template()

        vars_dict = {
            "villa_name": villa_name,
            "title": variables.get("title", villa_name),
            "subtitle": variables.get("subtitle", "Now Available"),
            "cta": variables.get("cta", "Book Now → Link in Bio"),
        }
        if variables:
            vars_dict.update(variables)

        try:
            # Open and process image
            img = Image.open(image_path).convert("RGB")
            img = self._fit_to_story(img)

            # Create canvas
            canvas = Image.new("RGBA", self.OUTPUT_FORMAT, (0, 0, 0, 255))

            # Position image in upper 70% of story
            image_area_height = int(self.OUTPUT_FORMAT[1] * 0.70)
            img = img.resize(
                (self.OUTPUT_FORMAT[0], image_area_height), Image.LANCZOS
            )
            canvas.paste(img, (0, 0))

            # Gradient overlay on bottom 30%
            canvas = self._branding.apply_gradient_overlay(
                canvas, direction="bottom", intensity=0.6
            )

            # Text bar for info
            info_y = image_area_height + 40

            # Villa name
            canvas = self._branding.apply_text(
                canvas,
                vars_dict["villa_name"],
                position=(540, info_y),
                font_size=48,
                font_weight="display",
                color="#FFFFFF",
                align="center",
            )

            # Subtitle
            canvas = self._branding.apply_text(
                canvas,
                vars_dict["subtitle"],
                position=(540, info_y + 60),
                font_size=24,
                font_weight="regular",
                color="#FFFFFFCC",
                align="center",
            )

            # CTA
            cta_y = self.OUTPUT_FORMAT[1] - 120
            canvas = self._branding.apply_text(
                canvas,
                vars_dict["cta"],
                position=(540, cta_y),
                font_size=28,
                font_weight="bold",
                color="#FFFFFF",
                align="center",
            )

            # Logo
            canvas = self._branding.apply_logo(
                canvas,
                position=(self.OUTPUT_FORMAT[0] - 120, 40),
                size=(80, 80),
                opacity=0.9,
            )

            # Save
            output_path = self._output_dir / f"{villa_slug}_story.jpg"
            canvas.convert("RGB").save(output_path, "JPEG", quality=92)

            logger.info(f"✓ Story: {output_path}")
            return {
                "villa_name": villa_name,
                "villa_slug": villa_slug,
                "output_path": str(output_path),
                "format": f"{self.OUTPUT_FORMAT[0]}x{self.OUTPUT_FORMAT[1]}",
                "template": template_name,
            }

        except Exception as e:
            logger.error(f"Story build failed: {e}")
            return {"error": str(e), "villa_name": villa_name}

    def _fit_to_story(self, img: Image.Image) -> Image.Image:
        """Resize image to fit story format."""
        target_w, target_h = self.OUTPUT_FORMAT[0], int(self.OUTPUT_FORMAT[1] * 0.70)
        img_ratio = img.width / img.height
        target_ratio = target_w / target_h

        if img_ratio > target_ratio:
            new_width = int(target_h * img_ratio)
            new_height = target_h
        else:
            new_width = target_w
            new_height = int(target_w / img_ratio)

        img = img.resize((new_width, new_height), Image.LANCZOS)
        return img

    def _default_story_template(self) -> dict:
        """Fallback basic story template."""
        return {
            "name": "Default Story",
            "format": "1080x1920",
            "slides": 1,
            "slide_1": {
                "layout": "image_top_text_bottom",
                "image_position": "cover",
                "overlay": "gradient_bottom",
            },
        }
