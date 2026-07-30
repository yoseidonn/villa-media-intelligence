"""SQLAlchemy ORM models for the Media Intelligence Platform."""

from datetime import datetime

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from pgvector.sqlalchemy import Vector


class Base(DeclarativeBase):
    pass


# ── Core ────────────────────────────────────────────────────────────────────


class Villa(Base):
    __tablename__ = "villas"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(500), nullable=False, unique=True)
    slug: Mapped[str] = mapped_column(String(500), nullable=False, unique=True, index=True)
    path: Mapped[str] = mapped_column(Text, nullable=False)
    media_count: Mapped[int] = mapped_column(Integer, default=0)
    unique_media_count: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), onupdate=func.now())

    media = relationship("Media", back_populates="villa", cascade="all, delete-orphan")
    assets = relationship("GeneratedAsset", back_populates="villa", cascade="all, delete-orphan")
    campaigns = relationship("CampaignPost", back_populates="villa", cascade="all, delete-orphan")


class Media(Base):
    __tablename__ = "media"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    villa_id: Mapped[int] = mapped_column(Integer, ForeignKey("villas.id", ondelete="CASCADE"), nullable=False, index=True)
    file_path: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    filename: Mapped[str] = mapped_column(String(500), nullable=False)
    extension: Mapped[str] = mapped_column(String(20), nullable=False)
    size_bytes: Mapped[int] = mapped_column(Integer, default=0)
    width: Mapped[int] = mapped_column(Integer, default=0)
    height: Mapped[int] = mapped_column(Integer, default=0)
    aspect_ratio: Mapped[float] = mapped_column(Float, default=0.0)
    is_original: Mapped[bool] = mapped_column(Boolean, default=True)
    is_duplicate: Mapped[bool] = mapped_column(Boolean, default=False)
    duplicate_group_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    source_type: Mapped[str | None] = mapped_column(String(50), nullable=True)  # camera, phone, drone, whatsapp, batch_export
    perceptual_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    villa = relationship("Villa", back_populates="media")
    quality = relationship("QualityMetric", back_populates="media", uselist=False, cascade="all, delete-orphan")
    embedding = relationship("Embedding", back_populates="media", uselist=False, cascade="all, delete-orphan")
    vision = relationship("VisionMetadata", back_populates="media", uselist=False, cascade="all, delete-orphan")
    marketing = relationship("MarketingMetadata", back_populates="media", uselist=False, cascade="all, delete-orphan")
    tags = relationship("Tag", back_populates="media", cascade="all, delete-orphan")


# ── S1: Media Intelligence ─────────────────────────────────────────────────


class QualityMetric(Base):
    __tablename__ = "quality_metrics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    media_id: Mapped[int] = mapped_column(Integer, ForeignKey("media.id", ondelete="CASCADE"), nullable=False, unique=True, index=True)
    blur_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    brightness: Mapped[float | None] = mapped_column(Float, nullable=True)
    contrast: Mapped[float | None] = mapped_column(Float, nullable=True)
    colorfulness: Mapped[float | None] = mapped_column(Float, nullable=True)
    sharpness: Mapped[float | None] = mapped_column(Float, nullable=True)
    exif_jsonb: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    orientation: Mapped[int | None] = mapped_column(Integer, nullable=True, default=1)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    media = relationship("Media", back_populates="quality")


class Embedding(Base):
    __tablename__ = "embeddings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    media_id: Mapped[int] = mapped_column(Integer, ForeignKey("media.id", ondelete="CASCADE"), nullable=False, unique=True, index=True)
    provider: Mapped[str] = mapped_column(String(50), nullable=False)
    dimensions: Mapped[int] = mapped_column(Integer, nullable=False)
    vector = mapped_column(Vector(512), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    media = relationship("Media", back_populates="embedding")


class VisionMetadata(Base):
    __tablename__ = "vision_metadata"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    media_id: Mapped[int] = mapped_column(Integer, ForeignKey("media.id", ondelete="CASCADE"), nullable=False, unique=True, index=True)
    caption: Mapped[str | None] = mapped_column(Text, nullable=True)
    detailed_caption: Mapped[str | None] = mapped_column(Text, nullable=True)
    objects_jsonb: Mapped[list | None] = mapped_column(JSONB, nullable=True)
    ocr_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    indoor_outdoor: Mapped[str | None] = mapped_column(String(20), nullable=True)
    room_type: Mapped[str | None] = mapped_column(String(50), nullable=True)
    scene_labels: Mapped[list | None] = mapped_column(ARRAY(String), nullable=True)
    is_pool: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    has_sea_view: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    has_mountain_view: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    is_golden_hour: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    is_drone_shot: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    is_night: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    confidence_jsonb: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    media = relationship("Media", back_populates="vision")


# ── Phase 5: Aesthetic + Color + Similarity ──────────────────────────────────


class AestheticScore(Base):
    __tablename__ = "aesthetic_scores"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    media_id: Mapped[int] = mapped_column(Integer, ForeignKey("media.id", ondelete="CASCADE"), nullable=False, unique=True, index=True)
    aesthetic_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    rule_of_thirds: Mapped[float | None] = mapped_column(Float, nullable=True)
    symmetry: Mapped[float | None] = mapped_column(Float, nullable=True)
    edge_balance: Mapped[float | None] = mapped_column(Float, nullable=True)
    color_harmony: Mapped[float | None] = mapped_column(Float, nullable=True)
    depth: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    media = relationship("Media")


class ColorPalette(Base):
    __tablename__ = "color_palettes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    media_id: Mapped[int] = mapped_column(Integer, ForeignKey("media.id", ondelete="CASCADE"), nullable=False, unique=True, index=True)
    dominant_colors: Mapped[list | None] = mapped_column(ARRAY(String), nullable=True)
    palette_jsonb: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    average_color: Mapped[str | None] = mapped_column(String(7), nullable=True)
    color_temperature: Mapped[str | None] = mapped_column(String(10), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    media = relationship("Media")


class SimilarityEdge(Base):
    __tablename__ = "similarity_edges"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    media_id: Mapped[int] = mapped_column(Integer, ForeignKey("media.id", ondelete="CASCADE"), nullable=False, index=True)
    neighbor_id: Mapped[int] = mapped_column(Integer, ForeignKey("media.id", ondelete="CASCADE"), nullable=False)
    similarity: Mapped[float] = mapped_column(Float, nullable=False)
    rank: Mapped[int] = mapped_column(Integer, nullable=False)  # 1-20
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class MediaCollection(Base):
    __tablename__ = "media_collections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    slug: Mapped[str] = mapped_column(String(100), nullable=False, unique=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    cover_media_id: Mapped[int | None] = mapped_column(Integer, ForeignKey("media.id"), nullable=True)
    media_ids: Mapped[list | None] = mapped_column(ARRAY(Integer), nullable=True)
    media_count: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


# ── S2: Marketing Intelligence ──────────────────────────────────────────────


class MarketingMetadata(Base):
    __tablename__ = "marketing_metadata"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    media_id: Mapped[int] = mapped_column(Integer, ForeignKey("media.id", ondelete="CASCADE"), nullable=False, unique=True, index=True)
    cover_probability: Mapped[float | None] = mapped_column(Float, nullable=True)
    hero_image_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    luxury_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    carousel_position_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    story_suitability: Mapped[float | None] = mapped_column(Float, nullable=True)
    reel_suitability: Mapped[float | None] = mapped_column(Float, nullable=True)
    thumbnail_suitability: Mapped[float | None] = mapped_column(Float, nullable=True)
    emotional_mood: Mapped[str | None] = mapped_column(String(50), nullable=True)
    target_audience: Mapped[str | None] = mapped_column(String(50), nullable=True)
    seasonal_relevance: Mapped[str | None] = mapped_column(String(50), nullable=True)
    campaign_suitability: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    promotional_priority: Mapped[int | None] = mapped_column(Integer, nullable=True)
    is_hero_candidate: Mapped[bool | None] = mapped_column(Boolean, nullable=True, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    media = relationship("Media", back_populates="marketing")


class Tag(Base):
    __tablename__ = "tags"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    media_id: Mapped[int] = mapped_column(Integer, ForeignKey("media.id", ondelete="CASCADE"), nullable=False, index=True)
    tag_name: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    tag_category: Mapped[str] = mapped_column(String(50), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, default=1.0)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    media = relationship("Media", back_populates="tags")


# ── S3: Creative Engine ─────────────────────────────────────────────────────


class GeneratedAsset(Base):
    __tablename__ = "generated_assets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    villa_id: Mapped[int] = mapped_column(Integer, ForeignKey("villas.id", ondelete="CASCADE"), nullable=False, index=True)
    asset_type: Mapped[str] = mapped_column(String(50), nullable=False)  # carousel, reel, story, thumbnail
    file_path: Mapped[str] = mapped_column(Text, nullable=False)
    template_used: Mapped[str | None] = mapped_column(String(200), nullable=True)
    source_media_ids: Mapped[list | None] = mapped_column(ARRAY(Integer), nullable=True)
    metadata_jsonb: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    villa = relationship("Villa", back_populates="assets")


# ── S4: Campaign Engine ────────────────────────────────────────────────────


class CampaignPost(Base):
    __tablename__ = "campaign_posts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    villa_id: Mapped[int] = mapped_column(Integer, ForeignKey("villas.id", ondelete="CASCADE"), nullable=False, index=True)
    campaign_type: Mapped[str | None] = mapped_column(String(50), nullable=True)
    post_type: Mapped[str | None] = mapped_column(String(50), nullable=True)  # carousel, reel, story
    caption: Mapped[str | None] = mapped_column(Text, nullable=True)
    hashtags: Mapped[list | None] = mapped_column(ARRAY(String), nullable=True)
    cta: Mapped[str | None] = mapped_column(String(200), nullable=True)
    asset_paths: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    scheduled_date: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    platform: Mapped[str | None] = mapped_column(String(50), nullable=True)
    target_audience: Mapped[str | None] = mapped_column(String(50), nullable=True)
    metadata_jsonb: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    villa = relationship("Villa", back_populates="campaigns")


# ── Processing ──────────────────────────────────────────────────────────────


class ProcessingCheckpoint(Base):
    __tablename__ = "processing_checkpoint"

    media_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    stage: Mapped[str] = mapped_column(String(50), primary_key=True)
    status: Mapped[str] = mapped_column(String(20), default="pending")  # pending, processing, done, failed
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    retry_count: Mapped[int] = mapped_column(Integer, default=0)
    updated_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), onupdate=func.now())
