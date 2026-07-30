"""Template engine for loading and rendering design templates.

Templates are YAML files defining layouts for Instagram formats.
Supports variable substitution ({villa_name}, {feature_name}, etc.).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


class TemplateEngine:
    """Loads, validates, and renders design templates."""

    def __init__(self, templates_root: str | None = None):
        if templates_root is None:
            templates_root = Path(__file__).parent.parent / "templates"
        self._root = Path(templates_root)
        self._cache: dict[str, dict] = {}

    def load(self, template_path: str) -> dict[str, Any]:
        """Load a template by relative path from templates root.

        Example: "instagram/carousel/luxury_villa.yaml"
        """
        if template_path in self._cache:
            return self._cache[template_path]

        full_path = self._root / template_path
        if not full_path.exists():
            raise FileNotFoundError(f"Template not found: {full_path}")

        with open(full_path) as f:
            template = yaml.safe_load(f)

        self._validate(template, template_path)
        self._cache[template_path] = template
        return template

    def list_templates(self, category: str | None = None) -> list[str]:
        """List available templates, optionally filtered by category."""
        templates = []
        search_path = self._root
        if category:
            search_path = search_path / category

        for yaml_file in search_path.rglob("*.yaml"):
            rel_path = yaml_file.relative_to(self._root)
            templates.append(str(rel_path))

        return sorted(templates)

    def render_slide(
        self,
        template: dict,
        slide_key: str,
        variables: dict[str, str],
    ) -> dict[str, Any]:
        """Render a single slide from a template with variable substitution.

        Args:
            template: Loaded template dict.
            slide_key: Key like "slide_1", "slide_2_9", "slide_10".
            variables: Dict of variable name → value for substitution.

        Returns:
            Rendered slide dict ready for the builder to use.
        """
        slide = template.get(slide_key, {})
        if not slide:
            return {}

        rendered = {
            "layout": slide.get("layout", "full_bleed"),
            "image_position": slide.get("image_position", "center"),
            "overlay": slide.get("overlay"),
            "background": slide.get("background"),
            "text_elements": [],
            "logo": slide.get("logo"),
        }

        # Substitute variables in text elements
        for text_elem in slide.get("text_elements", []):
            content = text_elem.get("content", "")
            for key, value in variables.items():
                content = content.replace(f"{{{key}}}", str(value))
            rendered["text_elements"].append({
                **text_elem,
                "content": content,
            })

        # Substitute in logo
        if rendered.get("logo"):
            logo = rendered["logo"]
            for key, value in variables.items():
                if isinstance(logo.get("position"), list):
                    logo["position"] = [str(p).replace(f"{{{key}}}", str(value)) for p in logo["position"]]

        return rendered

    def render_all_slides(
        self,
        template: dict,
        variables: dict[str, str],
        images: list[str],
    ) -> list[dict[str, Any]]:
        """Render all slides for a template with images assigned.

        Args:
            template: Loaded template dict.
            variables: Variable substitutions.
            images: Ordered list of image paths for each slide.

        Returns:
            List of rendered slide dicts, each with 'image_path' added.
        """
        num_slides = template.get("slides", 10)
        slides = []

        for i in range(1, num_slides + 1):
            # Determine slide key (handles ranges like slide_2_9)
            slide_key = self._get_slide_key(template, i)

            rendered = self.render_slide(template, slide_key, variables)
            if not rendered:
                continue

            # Assign image
            if i - 1 < len(images):
                rendered["image_path"] = images[i - 1]
            elif images:
                rendered["image_path"] = images[-1]  # Reuse last

            rendered["slide_number"] = i
            slides.append(rendered)

        return slides

    def _get_slide_key(self, template: dict, slide_num: int) -> str:
        """Find the correct slide key for a given number.

        Handles range keys like slide_2_9.
        """
        # Direct match first
        direct = f"slide_{slide_num}"
        if direct in template:
            return direct

        # Check range keys
        for key in template:
            if key.startswith("slide_") and "_" in key[6:]:
                parts = key.split("_")
                try:
                    start = int(parts[1])
                    end = int(parts[2])
                    if start <= slide_num <= end:
                        return key
                except (IndexError, ValueError):
                    continue

        # Fall back to slide_1 if not found
        return "slide_1"

    def _validate(self, template: dict, name: str) -> None:
        """Basic template validation."""
        required = ["name", "format", "slides"]
        for field in required:
            if field not in template:
                logger.warning(f"Template '{name}' missing required field: {field}")

    def get_branding(self) -> dict[str, Any]:
        """Load branding configuration."""
        branding_path = self._root / "branding"
        colors_path = branding_path / "colors.yaml"
        style_path = branding_path / "style.yaml"

        branding = {}
        if colors_path.exists():
            with open(colors_path) as f:
                branding["colors"] = yaml.safe_load(f)
        if style_path.exists():
            with open(style_path) as f:
                branding["style"] = yaml.safe_load(f)

        return branding
