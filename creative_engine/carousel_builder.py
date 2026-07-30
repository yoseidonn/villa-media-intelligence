"""Instagram carousel builder.

Generates 10-slide Instagram carousels (1080x1080 or 1080x1350)
from villa images using template definitions and Pillow.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from PIL import Image

from creative_engine.template_engine import TemplateEngine
from creative_engine.branding import Branding

logger = logging.getLogger(__name__)


class CarouselBuilder:
    """Builds Instagram carousel posts from villa media."""

    OUTPUT_FORMAT = (1080, 1080)  # Default 1:1

    def __init__(self, output_dir: str | None = None):
        if output_dir is None:
            output_dir = Path(__file__).parent.parent / "artifacts" / "carousels"
        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)

        self._template_engine = TemplateEngine()
        self._branding = Branding()

    def build(
        self,
        villa_name: str,
        villa_slug: str,
        images: list[str],
        template_name: str = "instagram/carousel/luxury_villa.yaml",
        variables: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Build a carousel for a villa.

        Args:
            villa_name: Display name of the villa.
            villa_slug: URL-safe slug for file naming.
            images: Ordered list of 10 image paths for slides.
            template_name: Template path relative to templates root.
            variables: Additional variable substitutions.

        Returns:
            Dict with carousel metadata and output paths.
        """
        logger.info(f"Building carousel for {villa_name}...")

        template = self._template_engine.load(template_name)

        # Prepare variables
        vars_dict = {
            "villa_name": villa_name,
            "villa_location": variables.get("villa_location", "Kaş/Kalkan"),
            "feature_name": variables.get("feature_name", ""),
        }
        if variables:
            vars_dict.update(variables)

        # Ensure we have 10 images (repeat last if needed)
        padded_images = self._pad_images(images, 10)

        # Render all slides
        slides = self._template_engine.render_all_slides(
            template, vars_dict, padded_images
        )

        # Generate each slide
        output_paths = []
        villa_dir = self._output_dir / villa_slug
        villa_dir.mkdir(parents=True, exist_ok=True)

        for slide in slides:
            slide_path = self._render_slide(slide, villa_dir)
            if slide_path:
                output_paths.append(str(slide_path))

        result = {
            "villa_name": villa_name,
            "villa_slug": villa_slug,
            "template": template_name,
            "slide_count": len(output_paths),
            "slides": [str(p) for p in output_paths],
            "format": f"{self.OUTPUT_FORMAT[0]}x{self.OUTPUT_FORMAT[1]}",
        }

        logger.info(f"✓ Carousel: {len(output_paths)} slides generated")
        return result

    def _render_slide(self, slide: dict, output_dir: Path) -> Path | None:
        """Render a single carousel slide."""
        image_path = slide.get("image_path")
        if not image_path or not os.path.exists(image_path):
            logger.warning(f"Image not found: {image_path}")
            return None

        try:
            # Open and resize image
            img = Image.open(image_path).convert("RGB")
            img = self._fit_image(img, self.OUTPUT_FORMAT)

            # Create canvas
            canvas = Image.new("RGBA", self.OUTPUT_FORMAT, (0, 0, 0, 255))
            canvas.paste(img, self._center_position(img.size, self.OUTPUT_FORMAT))

            # Apply overlay
            overlay_type = slide.get("overlay")
            if overlay_type == "gradient_bottom":
                canvas = self._branding.apply_gradient_overlay(
                    canvas, direction="bottom", intensity=0.5
                )

            # Apply text bar
            if slide.get("layout") == "image_dominant":
                canvas = self._branding.apply_text_bar(canvas, position="bottom")

            # Render text elements
            for text_elem in slide.get("text_elements", []):
                canvas = self._branding.apply_text(
                    canvas,
                    text_elem["content"],
                    position=tuple(text_elem["position"]),
                    font_size=text_elem.get("size", 36),
                    font_weight=text_elem.get("font", "bold").split()[-1].lower(),
                    color=text_elem.get("color", "#FFFFFF"),
                    align=text_elem.get("align", "left"),
                )

            # Apply logo
            logo_cfg = slide.get("logo")
            if logo_cfg:
                canvas = self._branding.apply_logo(
                    canvas,
                    position=tuple(logo_cfg.get("position", [980, 60])),
                    size=tuple(logo_cfg.get("size", [80, 80])),
                    opacity=logo_cfg.get("opacity", 0.9),
                )

            # Save
            slide_num = slide.get("slide_number", 1)
            output_path = output_dir / f"slide_{slide_num:02d}.jpg"
            canvas.convert("RGB").save(output_path, "JPEG", quality=92)

            return output_path

        except Exception as e:
            logger.error(f"Failed to render slide: {e}")
            return None

    def _fit_image(self, img: Image.Image, target_size: tuple[int, int]) -> Image.Image:
        """Resize image to fit target, maintaining aspect ratio, cropping excess."""
        img_ratio = img.width / img.height
        target_ratio = target_size[0] / target_size[1]

        if img_ratio > target_ratio:
            # Image is wider — resize by height
            new_height = target_size[1]
            new_width = int(new_height * img_ratio)
        else:
            # Image is taller — resize by width
            new_width = target_size[0]
            new_height = int(new_width / img_ratio)

        img = img.resize((new_width, new_height), Image.LANCZOS)

        # Center crop
        left = (new_width - target_size[0]) // 2
        top = (new_height - target_size[1]) // 2
        img = img.crop((left, top, left + target_size[0], top + target_size[1]))

        return img

    def _center_position(
        self, img_size: tuple[int, int], canvas_size: tuple[int, int]
    ) -> tuple[int, int]:
        """Center an image on a canvas."""
        x = (canvas_size[0] - img_size[0]) // 2
        y = (canvas_size[1] - img_size[1]) // 2
        return (x, y)

    def _pad_images(self, images: list[str], target_count: int) -> list[str]:
        """Pad image list to target count by repeating last image."""
        if len(images) >= target_count:
            return images[:target_count]
        result = list(images)
        while len(result) < target_count:
            result.append(images[-1] if images else "")
        return result
