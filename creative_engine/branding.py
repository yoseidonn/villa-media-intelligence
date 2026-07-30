"""Branding utilities for creative assets.

Applies brand colors, logos, typography, and overlays to generated images.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml
from PIL import Image, ImageDraw, ImageFont, ImageFilter

logger = logging.getLogger(__name__)


class Branding:
    """Applies brand identity to generated creative assets."""

    def __init__(self, templates_root: str | None = None):
        if templates_root is None:
            templates_root = Path(__file__).parent.parent / "templates"
        self._root = Path(templates_root) / "branding"

        self._colors: dict[str, str] = {}
        self._style: dict[str, Any] = {}
        self._logo: Image.Image | None = None

        self._load_configs()

    def _load_configs(self) -> None:
        """Load colors, style, and logo."""
        # Colors
        colors_path = self._root / "colors.yaml"
        if colors_path.exists():
            with open(colors_path) as f:
                self._colors = yaml.safe_load(f).get("palette", {})

        # Style
        style_path = self._root / "style.yaml"
        if style_path.exists():
            with open(style_path) as f:
                self._style = yaml.safe_load(f)

        # Logo
        logo_dir = self._root / "logos"
        logo_files = list(logo_dir.glob("*.png")) + list(logo_dir.glob("*.svg"))
        if logo_files:
            try:
                self._logo = Image.open(logo_files[0]).convert("RGBA")
            except Exception as e:
                logger.warning(f"Could not load logo: {e}")

    def get_color(self, name: str) -> str:
        """Get a brand color by name (e.g., 'primary', 'accent', 'text_light')."""
        return self._colors.get(name, "#FFFFFF")

    def get_font(self, weight: str = "regular", size: int = 24) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        """Get a font for text rendering.

        Tries to load custom fonts, falls back to PIL defaults.
        """
        fonts_dir = self._root / "fonts"
        font_map = {
            "regular": fonts_dir / "Inter-Regular.ttf",
            "bold": fonts_dir / "Inter-Bold.ttf",
            "semibold": fonts_dir / "Inter-SemiBold.ttf",
            "display": fonts_dir / "PlayfairDisplay-Bold.ttf",
        }

        font_path = font_map.get(weight)
        if font_path and font_path.exists():
            try:
                return ImageFont.truetype(str(font_path), size)
            except Exception:
                pass

        # Fallback
        try:
            return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)
        except Exception:
            return ImageFont.load_default()

    def apply_logo(
        self,
        image: Image.Image,
        position: tuple[int, int] | None = None,
        size: tuple[int, int] | None = None,
        opacity: float = 0.9,
    ) -> Image.Image:
        """Apply brand logo to an image.

        Args:
            image: PIL Image to apply logo to.
            position: (x, y) from top-left. Default: top-right corner.
            size: (w, h) for logo resize. Default: (80, 80).
            opacity: Logo opacity (0-1).

        Returns:
            Image with logo applied (new image).
        """
        if self._logo is None:
            logger.debug("No logo available, skipping logo placement")
            return image

        result = image.copy()

        # Resize logo
        logo = self._logo.copy()
        if size:
            logo = logo.resize(size, Image.LANCZOS)
        else:
            logo = logo.resize((80, 80), Image.LANCZOS)

        # Apply opacity
        if opacity < 1.0:
            logo.putalpha(int(255 * opacity))

        # Position
        if position is None:
            x = image.width - logo.width - 40  # 40px from right
            y = 40  # 40px from top
        else:
            x, y = position

        # Ensure RGBA
        if result.mode != "RGBA":
            result = result.convert("RGBA")

        result.paste(logo, (x, y), logo)
        return result

    def apply_gradient_overlay(
        self,
        image: Image.Image,
        direction: str = "bottom",
        intensity: float = 0.4,
        color: tuple[int, int, int] = (0, 0, 0),
    ) -> Image.Image:
        """Apply a gradient overlay for text legibility.

        Args:
            image: PIL Image.
            direction: 'bottom', 'top', 'left', 'right'.
            intensity: Overlay intensity at maximum (0-1).
            color: RGB color tuple.

        Returns:
            Image with gradient overlay.
        """
        result = image.convert("RGBA")
        overlay = Image.new("RGBA", result.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        width, height = result.size
        max_alpha = int(255 * intensity)

        if direction == "bottom":
            for y in range(height):
                alpha = int(max_alpha * (y / height))
                if alpha > 0:
                    draw.line([(0, y), (width, y)], fill=(*color, min(alpha, 255)))

        elif direction == "top":
            for y in range(height):
                alpha = int(max_alpha * ((height - y) / height))
                if alpha > 0:
                    draw.line([(0, y), (width, y)], fill=(*color, min(alpha, 255)))

        result = Image.alpha_composite(result, overlay)
        return result

    def apply_text_bar(
        self,
        image: Image.Image,
        position: str = "bottom",
        height_ratio: float = 0.2,
        color: str | None = None,
        opacity: float = 0.6,
    ) -> Image.Image:
        """Apply a semi-transparent text bar at the bottom/top.

        Args:
            image: PIL Image.
            position: 'bottom' or 'top'.
            height_ratio: Bar height as fraction of image height.
            color: CSS color string. Default: brand primary.
            opacity: Bar opacity.

        Returns:
            Image with text bar.
        """
        result = image.convert("RGBA")

        bar_height = int(result.height * height_ratio)
        bar = Image.new("RGBA", (result.width, bar_height), (0, 0, 0, 0))
        bar_draw = ImageDraw.Draw(bar)

        if color is None:
            color = self._colors.get("primary", "#1A1A2E")

        # Parse hex color
        hex_color = color.lstrip("#")
        rgb = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
        alpha = int(255 * opacity)

        bar_draw.rectangle([(0, 0), (result.width, bar_height)], fill=(*rgb, alpha))

        y_pos = result.height - bar_height if position == "bottom" else 0
        result.paste(bar, (0, y_pos), bar)

        return result

    def apply_text(
        self,
        image: Image.Image,
        text: str,
        position: tuple[int, int],
        font_size: int = 36,
        font_weight: str = "bold",
        color: str = "#FFFFFF",
        align: str = "left",
    ) -> Image.Image:
        """Render text onto an image.

        Args:
            image: PIL Image.
            text: Text to render.
            position: (x, y) position.
            font_size: Font size in pixels.
            font_weight: 'regular', 'bold', 'semibold', 'display'.
            color: Text color (CSS hex).
            align: 'left', 'center', 'right'.

        Returns:
            Image with text rendered.
        """
        result = image.convert("RGBA")
        draw = ImageDraw.Draw(result)
        font = self.get_font(font_weight, font_size)

        # Parse color
        hex_color = color.lstrip("#")
        rgb = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
        if len(hex_color) == 8:  # RGBA
            rgb = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4, 6))

        if align == "center":
            bbox = draw.textbbox((0, 0), text, font=font)
            text_width = bbox[2] - bbox[0]
            x = position[0] - text_width // 2
        elif align == "right":
            bbox = draw.textbbox((0, 0), text, font=font)
            text_width = bbox[2] - bbox[0]
            x = position[0] - text_width
        else:
            x = position[0]

        draw.text((x, position[1]), text, fill=rgb, font=font)
        return result
