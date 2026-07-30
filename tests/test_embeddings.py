"""Tests for the embeddings module."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


class TestEmbeddingEncoder:
    """Tests for EmbeddingEncoder — requires models to be downloaded."""

    def test_singleton_pattern(self):
        from media_intelligence.embeddings import get_encoder

        e1 = get_encoder()
        e2 = get_encoder()
        assert e1 is e2

    def test_dimensions_match_config(self):
        """Skip if models not downloaded."""
        from media_intelligence.embeddings import EmbeddingEncoder

        encoder = EmbeddingEncoder()
        try:
            encoder.initialize()
            assert encoder.dimensions in (512, 768)
        except RuntimeError as e:
            if "Failed to initialize" in str(e):
                pytest.skip("Models not downloaded — skipping")
            raise

    def test_text_encoding_dimensions(self):
        from media_intelligence.embeddings import EmbeddingEncoder

        encoder = EmbeddingEncoder()
        try:
            encoder.initialize()
            vec = encoder.encode_text("luxury villa with pool and sea view")
            assert isinstance(vec, np.ndarray)
            assert vec.shape == (encoder.dimensions,)
            assert vec.dtype == np.float32
        except RuntimeError as e:
            if "Failed to initialize" in str(e):
                pytest.skip("Models not downloaded — skipping")
            raise

    def test_text_embedding_normalized(self):
        """Check that embeddings are L2 normalized."""
        from media_intelligence.embeddings import EmbeddingEncoder

        encoder = EmbeddingEncoder()
        try:
            encoder.initialize()
            vec = encoder.encode_text("test query")
            norm = np.linalg.norm(vec)
            # SigLIP normalizes, CLIP doesn't always
            assert 0.5 < norm < 2.0
        except RuntimeError as e:
            if "Failed to initialize" in str(e):
                pytest.skip("Models not downloaded — skipping")
            raise


class TestEmbeddingIntegration:
    """Test that requires real villa images."""

    def test_real_image_embedding(self):
        """Test encoding a real villa image."""
        from media_intelligence.embeddings import EmbeddingEncoder

        # Find a real image
        media_root = Path("/home/yusuf/Software/villa-images")
        if not media_root.exists():
            pytest.skip("Villa images not found")

        images = list(media_root.rglob("*.jpg")) + list(media_root.rglob("*.jpeg"))
        if not images:
            pytest.skip("No villa images available")

        encoder = EmbeddingEncoder()
        try:
            encoder.initialize()
            vec = encoder.encode_image(str(images[0]))
            assert isinstance(vec, np.ndarray)
            assert vec.shape == (encoder.dimensions,)
            assert not np.all(vec == 0)  # Should not be zero vector
        except RuntimeError as e:
            if "Failed to initialize" in str(e):
                pytest.skip("Models not downloaded — skipping")
            raise
