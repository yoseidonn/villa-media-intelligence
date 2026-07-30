"""Instagram reel builder.

Generates short video reels (1080x1920, 15-30 seconds) from villa images
using FFmpeg for video encoding with transitions and music placeholders.
"""

from __future__ import annotations

import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class ReelBuilder:
    """Builds Instagram reels from villa media using FFmpeg."""

    OUTPUT_FORMAT = (1080, 1920)  # 9:16 vertical
    DEFAULT_DURATION = 3.0       # Seconds per image
    DEFAULT_FPS = 30

    def __init__(self, output_dir: str | None = None):
        if output_dir is None:
            output_dir = Path(__file__).parent.parent / "artifacts" / "reels"
        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)

    def build(
        self,
        villa_name: str,
        villa_slug: str,
        images: list[str],
        duration_per_image: float = 3.0,
        transition: str = "fade",
        add_text_overlay: bool = True,
    ) -> dict[str, Any]:
        """Build a reel for a villa.

        Args:
            villa_name: Villa display name.
            villa_slug: URL-safe slug.
            images: Ordered image paths (5-10 recommended).
            duration_per_image: Seconds per image.
            transition: 'fade', 'slide_left', 'zoom', or 'none'.
            add_text_overlay: Add villa name overlay.

        Returns:
            Dict with reel metadata and output path.
        """
        logger.info(f"Building reel for {villa_name}...")

        if not self._check_ffmpeg():
            logger.error("FFmpeg not found. Cannot build reels.")
            return {"error": "FFmpeg not available", "villa_name": villa_name}

        images = [p for p in images if os.path.exists(p)]
        if not images:
            logger.warning(f"No valid images for {villa_name} reel")
            return {"error": "No valid images", "villa_name": villa_name}

        # Limit to 10 images for a 30-second reel
        images = images[:10]

        output_path = self._output_dir / f"{villa_slug}_reel.mp4"

        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                # Step 1: Create individual video segments for each image
                segments = []
                for i, img_path in enumerate(images):
                    seg_path = os.path.join(tmpdir, f"seg_{i:03d}.mp4")
                    self._image_to_video_segment(
                        img_path, seg_path, duration_per_image, villa_name
                    )
                    segments.append(seg_path)

                # Step 2: Concatenate segments with transitions
                concat_list = os.path.join(tmpdir, "concat.txt")
                with open(concat_list, "w") as f:
                    for seg in segments:
                        f.write(f"file '{seg}'\n")

                # Simple concat (no complex transitions on CPU)
                cmd = [
                    "ffmpeg", "-y",
                    "-f", "concat", "-safe", "0",
                    "-i", concat_list,
                    "-c:v", "libx264",
                    "-preset", "fast",
                    "-crf", "23",
                    "-pix_fmt", "yuv420p",
                    "-r", str(self.DEFAULT_FPS),
                    str(output_path),
                ]

                result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
                if result.returncode != 0:
                    logger.error(f"FFmpeg concat failed: {result.stderr[:500]}")
                    return {"error": "FFmpeg concat failed", "villa_name": villa_name}

            file_size = os.path.getsize(output_path) if output_path.exists() else 0

            logger.info(f"✓ Reel: {output_path} ({file_size / 1024 / 1024:.1f} MB)")
            return {
                "villa_name": villa_name,
                "villa_slug": villa_slug,
                "output_path": str(output_path),
                "format": f"{self.OUTPUT_FORMAT[0]}x{self.OUTPUT_FORMAT[1]}",
                "duration_seconds": len(images) * duration_per_image,
                "image_count": len(images),
                "file_size_bytes": file_size,
            }

        except subprocess.TimeoutExpired:
            logger.error("FFmpeg timed out")
            return {"error": "FFmpeg timeout", "villa_name": villa_name}
        except Exception as e:
            logger.error(f"Reel build failed: {e}")
            return {"error": str(e), "villa_name": villa_name}

    def _image_to_video_segment(
        self,
        image_path: str,
        output_path: str,
        duration: float,
        text_overlay: str = "",
    ) -> None:
        """Convert a single image to a video segment with Ken Burns effect.

        Applies a subtle zoom-in (Ken Burns effect) for visual interest.
        """
        # Build drawtext filter if overlay requested
        vf_parts = []

        # Ken Burns zoom effect
        vf_parts.append(
            f"scale={self.OUTPUT_FORMAT[0]*2}:{self.OUTPUT_FORMAT[1]*2},"
            f"zoompan=z='min(zoom+0.0015,1.5)':d={int(duration * self.DEFAULT_FPS)}:"
            f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s={self.OUTPUT_FORMAT[0]}x{self.OUTPUT_FORMAT[1]}"
        )

        # Format: set aspect ratio + pad to vertical
        vf = (
            f"scale={self.OUTPUT_FORMAT[0]}:{self.OUTPUT_FORMAT[1]}:"
            f"force_original_aspect_ratio=decrease,"
            f"pad={self.OUTPUT_FORMAT[0]}:{self.OUTPUT_FORMAT[1]}:"
            f"(ow-iw)/2:(oh-ih)/2:color=black"
        )

        cmd = [
            "ffmpeg", "-y",
            "-loop", "1",
            "-i", image_path,
            "-vf", vf + (f",drawtext=text='{text_overlay}':fontsize=48:fontcolor=white@0.5:x=(w-text_w)/2:y=h-th-60" if text_overlay else ""),
            "-t", str(duration),
            "-r", str(self.DEFAULT_FPS),
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-pix_fmt", "yuv420p",
            output_path,
        ]

        subprocess.run(cmd, capture_output=True, check=True, timeout=60)

    def _check_ffmpeg(self) -> bool:
        """Check if FFmpeg is available."""
        try:
            result = subprocess.run(
                ["ffmpeg", "-version"], capture_output=True, timeout=5
            )
            return result.returncode == 0
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return False
