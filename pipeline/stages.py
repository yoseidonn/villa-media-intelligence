"""Pipeline stage definitions and execution order.

Each stage is independent, checkpointed, and idempotent.
Stages can be run individually or as part of a full pipeline.
"""

from __future__ import annotations

import logging
from enum import Enum
from typing import Any, Callable

logger = logging.getLogger(__name__)


class StageStatus(Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    DONE = "done"
    FAILED = "failed"


class PipelineStage:
    """A single processing stage in the pipeline."""

    def __init__(
        self,
        name: str,
        description: str,
        requires_models: bool = False,
        requires_embeddings: bool = False,
    ):
        self.name = name
        self.description = description
        self.requires_models = requires_models
        self.requires_embeddings = requires_embeddings


# ── Stage Definitions ─────────────────────────────────────────────────────

STAGES = [
    PipelineStage(
        "discover",
        "Scan villa directories, create Villa + Media records in database",
        requires_models=False,
    ),
    PipelineStage(
        "quality",
        "Extract EXIF, compute quality metrics (blur, brightness, contrast, colorfulness, sharpness, pHash)",
        requires_models=False,
    ),
    PipelineStage(
        "deduplicate",
        "Group images by perceptual hash, mark duplicates, keep best quality",
        requires_models=False,
    ),
    PipelineStage(
        "embed",
        "Generate SigLIP/CLIP embeddings for all unique images, insert to pgvector",
        requires_models=True,
        requires_embeddings=True,
    ),
    PipelineStage(
        "zero_shot",
        "Zero-shot classification: room type, pool, views, golden hour, drone detection",
        requires_models=True,
        requires_embeddings=True,
    ),
    PipelineStage(
        "caption",
        "Selective Florence-2 captioning for top-quality images only (~30%)",
        requires_models=True,
    ),
    PipelineStage(
        "marketing",
        "Marketing scoring: cover probability, hero score, luxury score, mood, audience, tags",
        requires_models=False,
    ),
    PipelineStage(
        "ranking",
        "Per-villa ranking: top covers, hero candidates, carousel ordering, promotional priority",
        requires_models=False,
    ),
    PipelineStage(
        "creative",
        "Asset generation: carousels, reels, stories, thumbnails for each villa",
        requires_models=False,
    ),
    PipelineStage(
        "campaign",
        "Campaign generation: captions, hashtags, campaign JSON per villa",
        requires_models=True,  # DeepSeek API or Ollama
    ),
    PipelineStage(
        "artifact",
        "Export all data to artifact directory: SQL dump, JSON exports, embeddings, statistics",
        requires_models=False,
    ),
]

# Order matters: each stage depends on previous stages
STAGE_ORDER = [s.name for s in STAGES]


def get_stage(name: str) -> PipelineStage | None:
    """Get a stage by name."""
    for stage in STAGES:
        if stage.name == name:
            return stage
    return None


def get_stages_until(target: str) -> list[PipelineStage]:
    """Get all stages up to and including the target stage."""
    result = []
    for stage in STAGES:
        result.append(stage)
        if stage.name == target:
            break
    return result
