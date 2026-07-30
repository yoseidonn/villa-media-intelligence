"""File discovery and management for the media directory.

Handles scanning villa directories, filtering duplicates (kucuk/, output/ subdirs),
and tracking file paths without duplicating data.
"""

import hashlib
import os
from pathlib import Path
from typing import Iterator

import yaml


def load_config() -> dict:
    config_path = Path(__file__).parent.parent / "configs" / "pipeline.yaml"
    with open(config_path) as f:
        return yaml.safe_load(f)


def discover_villas(media_root: str | None = None) -> list[dict]:
    """Scan media_root and return list of villa directories with metadata.

    Returns:
        List of dicts with: name, slug, path, file_count
    """
    if media_root is None:
        config = load_config()
        media_root = config["paths"]["media_root"]

    root = Path(media_root)
    if not root.exists():
        raise FileNotFoundError(f"Media root not found: {media_root}")

    villas = []
    for entry in sorted(root.iterdir()):
        if entry.is_dir():
            # Count only image files (not subdirectories)
            files = [
                f for f in entry.iterdir()
                if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg"}
            ]
            if files:
                villas.append({
                    "name": entry.name,
                    "slug": _slugify(entry.name),
                    "path": str(entry),
                    "file_count": len(files),
                })

    return villas


def discover_media_files(
    villa_path: str,
    skip_duplicates: bool = True,
    skip_kucuk: bool = True,
    skip_output: bool = True,
) -> list[dict]:
    """Discover all unique media files in a villa directory.

    Skips files in kucuk/ and output/ subdirectories by default (those are copies).

    Returns:
        List of dicts with: file_path, filename, extension, size_bytes, is_original
    """
    config = load_config()
    skip_duplicates = config["processing"].get("skip_duplicates", skip_duplicates)
    skip_kucuk = config["processing"].get("skip_kucuk_subdirs", skip_kucuk)
    skip_output = config["processing"].get("skip_output_subdirs", skip_output)

    path = Path(villa_path)
    media_files = []

    for entry in sorted(path.rglob("*")):
        if not entry.is_file():
            continue
        if entry.suffix.lower() not in {".jpg", ".jpeg"}:
            continue

        # Determine if this is a copy
        is_kucuk = "kucuk" in entry.parts
        is_output = "output" in entry.parts
        is_original = not (is_kucuk or is_output)

        if skip_kucuk and is_kucuk:
            continue
        if skip_output and is_output:
            continue

        media_files.append({
            "file_path": str(entry),
            "filename": entry.name,
            "extension": entry.suffix.lower().lstrip("."),
            "size_bytes": entry.stat().st_size,
            "is_original": is_original,
            "source_type": _detect_source_type(entry),
        })

    return media_files


def _slugify(name: str) -> str:
    """Convert villa name to URL-safe slug."""
    import re
    slug = name.lower().strip()
    # Replace Turkish characters
    replacements = {
        "ı": "i", "ğ": "g", "ü": "u", "ş": "s", "ö": "o", "ç": "c",
        "İ": "i", "Ğ": "g", "Ü": "u", "Ş": "s", "Ö": "o", "Ç": "c",
    }
    for tr, en in replacements.items():
        slug = slug.replace(tr, en)
    slug = re.sub(r"[^a-z0-9]+", "-", slug)
    slug = slug.strip("-")
    return slug


def _detect_source_type(file_path: Path) -> str:
    """Detect image source type from filename patterns."""
    name = file_path.name.upper()

    if "DJI_" in name or "FC" in name:
        return "drone"
    if "IMG-" in name and "WA" in name:
        return "whatsapp"
    if name.startswith("DSC") or name.startswith("DSCF"):
        return "camera"
    if name.startswith("ER0A") or name.startswith("EA"):
        return "camera"
    if name.startswith("OVRS"):
        return "camera"
    if "BATCH_" in name:
        return "batch_export"

    return "camera"  # Default for professional photos


def compute_file_hash(file_path: str, algorithm: str = "md5") -> str:
    """Compute hash of a file for deduplication."""
    h = hashlib.new(algorithm)
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()
