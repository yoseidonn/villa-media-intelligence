"""Model cache manager.

Downloads, caches, and verifies inference models from HuggingFace.
Models: SigLIP base (~210MB ONNX), Florence-2 base (~270MB ONNX).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


class ModelCache:
    """Manages model downloads and caching."""

    def __init__(self, config_path: str | None = None):
        if config_path is None:
            config_path = Path(__file__).parent.parent / "configs" / "models.yaml"
        with open(config_path) as f:
            self._config = yaml.safe_load(f)

        self._cache_root = Path(
            self._config.get("cache_root", "cache/models")
        ).resolve()

    def download_all(self) -> None:
        """Download all required models."""
        logger.info("Downloading models to: %s", self._cache_root)
        self._cache_root.mkdir(parents=True, exist_ok=True)

        self.download_siglip()
        self.download_florence2()

    def download_siglip(self) -> None:
        """Download SigLIP base model."""
        model_id = self._config["embedding"].get(
            "siglip_model", "google/siglip-base-patch16-224"
        )

        cache_dir = self._cache_root / "siglip"
        if cache_dir.exists() and list(cache_dir.glob("*.safetensors")):
            logger.info("✓ SigLIP already cached")
            return

        logger.info(f"Downloading {model_id}...")
        try:
            from transformers import AutoModel, AutoProcessor

            AutoModel.from_pretrained(model_id, cache_dir=str(cache_dir))
            AutoProcessor.from_pretrained(model_id, cache_dir=str(cache_dir))
            logger.info("✓ SigLIP downloaded")
        except Exception as e:
            logger.error(f"Failed to download SigLIP: {e}")
            raise

    def download_florence2(self) -> None:
        """Download Florence-2 base model."""
        model_id = self._config["captioning"].get(
            "model_id", "microsoft/Florence-2-base"
        )

        cache_dir = self._cache_root / "florence2"
        if cache_dir.exists() and list(cache_dir.glob("*.safetensors")):
            logger.info("✓ Florence-2 already cached")
            return

        logger.info(f"Downloading {model_id}...")
        try:
            from transformers import AutoModelForCausalLM, AutoProcessor

            AutoModelForCausalLM.from_pretrained(
                model_id, trust_remote_code=True, cache_dir=str(cache_dir)
            )
            AutoProcessor.from_pretrained(
                model_id, trust_remote_code=True, cache_dir=str(cache_dir)
            )
            logger.info("✓ Florence-2 downloaded")
        except Exception as e:
            logger.error(f"Failed to download Florence-2: {e}")
            raise

    def verify(self) -> dict[str, bool]:
        """Verify all models are cached and loadable."""
        return {
            "siglip": self._verify_model("siglip"),
            "florence2": self._verify_model("florence2"),
        }

    def _verify_model(self, name: str) -> bool:
        """Check if a model is cached."""
        cache_dir = self._cache_root / name
        if not cache_dir.exists():
            return False
        # Check for model weights files
        weight_files = (
            list(cache_dir.glob("*.safetensors"))
            + list(cache_dir.glob("*.bin"))
            + list(cache_dir.glob("*.onnx"))
        )
        return len(weight_files) > 0

    def get_cache_size(self) -> int:
        """Get total cache size in bytes."""
        total = 0
        for f in self._cache_root.rglob("*"):
            if f.is_file():
                total += f.stat().st_size
        return total


def main():
    """Download all models."""
    logging.basicConfig(level=logging.INFO)

    cache = ModelCache()
    cache.download_all()

    status = cache.verify()
    logger.info(f"Verification: {status}")

    size_mb = cache.get_cache_size() / (1024 * 1024)
    logger.info(f"Total cache size: {size_mb:.1f} MB")


if __name__ == "__main__":
    main()
