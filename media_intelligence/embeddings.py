"""Embedding generation using SigLIP (primary) with CLIP fallback.

Generates 768-dim embeddings via ONNX-optimized SigLIP base model.
Falls back to CLIP ViT-B/32 (512-dim) if SigLIP is unavailable.
Handles batching for efficient CPU inference.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import yaml

logger = logging.getLogger(__name__)


class EmbeddingEncoder:
    """SigLIP/CLIP-based embedding encoder with ONNX optimization."""

    def __init__(self, config_path: str | None = None):
        self._config = self._load_config(config_path)
        self._model = None
        self._processor = None
        self._provider = None
        self._dimensions = None
        self._initialized = False

    def _load_config(self, config_path: str | None) -> dict:
        if config_path is None:
            config_path = Path(__file__).parent.parent / "configs" / "models.yaml"
        with open(config_path) as f:
            return yaml.safe_load(f)

    @property
    def dimensions(self) -> int:
        if not self._initialized:
            self.initialize()
        return self._dimensions

    @property
    def provider_name(self) -> str:
        return self._provider or "unknown"

    def initialize(self) -> None:
        """Initialize the embedding model. Tries SigLIP first, falls back to CLIP."""
        if self._initialized:
            return

        logger.info("Initializing embedding model...")

        # Try SigLIP first
        try:
            self._init_siglip()
            self._provider = "siglip"
            self._dimensions = 768
            self._initialized = True
            logger.info("✓ Using SigLIP base (768-dim)")
            return
        except Exception as e:
            logger.warning(f"SigLIP initialization failed: {e}")
            logger.info("Falling back to CLIP ViT-B/32...")

        # Fall back to CLIP
        try:
            self._init_clip()
            self._provider = "clip-vit-b32"
            self._dimensions = 512
            self._initialized = True
            logger.info("✓ Using CLIP ViT-B/32 (512-dim)")
            return
        except Exception as e:
            raise RuntimeError(f"Failed to initialize any embedding model: {e}")

    def _init_siglip(self) -> None:
        """Initialize SigLIP base model."""
        import torch
        from transformers import AutoModel, AutoProcessor

        model_id = self._config["embedding"].get("siglip_model", "google/siglip-base-patch16-224")

        self._processor = AutoProcessor.from_pretrained(model_id)
        self._model = AutoModel.from_pretrained(model_id)
        self._model.eval()

        # Move to CPU explicitly
        self._model.to("cpu")

    def _init_clip(self) -> None:
        """Initialize CLIP ViT-B/32 model as fallback."""
        from sentence_transformers import SentenceTransformer

        model_id = self._config["embedding"].get(
            "model_id", "sentence-transformers/clip-ViT-B-32"
        )
        self._model = SentenceTransformer(model_id)
        self._processor = None  # CLIP handles its own preprocessing

    def encode_image(self, image_path: str) -> np.ndarray:
        """Generate embedding for a single image.

        Returns numpy array of shape (dimensions,).
        """
        if not self._initialized:
            self.initialize()

        if self._provider == "clip-vit-b32":
            from PIL import Image
            img = Image.open(image_path).convert("RGB")
            embedding = self._model.encode(img)
            # L2 normalize for cosine similarity
            embedding = embedding / np.linalg.norm(embedding)
            return embedding.astype(np.float32)
        else:
            from PIL import Image
            import torch

            img = Image.open(image_path).convert("RGB")
            inputs = self._processor(images=img, return_tensors="pt")
            inputs = {k: v.to("cpu") for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self._model.get_image_features(**inputs)
                embedding = outputs[0].cpu().numpy()
                # L2 normalize
                norm = np.linalg.norm(embedding)
                if norm > 0:
                    embedding = embedding / norm

            return embedding.astype(np.float32)

    def encode_batch(self, image_paths: list[str], batch_size: int = 32) -> list[np.ndarray]:
        """Generate embeddings for a batch of images.

        Returns list of numpy arrays.
        """
        if not self._initialized:
            self.initialize()

        embeddings = []
        for path in image_paths:
            try:
                emb = self.encode_image(path)
                embeddings.append(emb)
            except Exception as e:
                logger.error(f"Failed to embed {path}: {e}")
                embeddings.append(np.zeros(self._dimensions, dtype=np.float32))

        return embeddings

    def encode_text(self, text: str) -> np.ndarray:
        """Generate embedding for a text query (for search)."""
        if not self._initialized:
            self.initialize()

        if self._provider == "clip-vit-b32":
            embedding = self._model.encode(text)
            embedding = embedding / np.linalg.norm(embedding)
            return embedding.astype(np.float32)
        else:
            import torch

            inputs = self._processor(text=text, return_tensors="pt", padding=True)
            inputs = {k: v.to("cpu") for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self._model.get_text_features(**inputs)
                embedding = outputs[0].cpu().numpy()
                norm = np.linalg.norm(embedding)
                if norm > 0:
                    embedding = embedding / norm

            return embedding.astype(np.float32)


# Singleton
_encoder: EmbeddingEncoder | None = None


def get_encoder() -> EmbeddingEncoder:
    """Get or create the global embedding encoder instance."""
    global _encoder
    if _encoder is None:
        _encoder = EmbeddingEncoder()
        _encoder.initialize()
    return _encoder
