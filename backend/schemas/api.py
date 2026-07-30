"""Pydantic schemas for API responses."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel


class VillaSummary(BaseModel):
    id: int
    name: str
    slug: str
    media_count: int
    unique_media_count: int

    class Config:
        from_attributes = True


class VillaDetail(VillaSummary):
    path: str
    created_at: datetime | None = None

    class Config:
        from_attributes = True


class MediaSummary(BaseModel):
    id: int
    villa_id: int
    filename: str
    file_path: str
    width: int | None = None
    height: int | None = None
    aspect_ratio: float | None = None
    source_type: str | None = None
    room_type: str | None = None
    cover_probability: float | None = None
    hero_image_score: float | None = None
    emotional_mood: str | None = None

    class Config:
        from_attributes = True


class MediaDetail(MediaSummary):
    size_bytes: int | None = None
    is_duplicate: bool = False
    perceptual_hash: str | None = None
    blur_score: float | None = None
    brightness: float | None = None
    contrast: float | None = None
    colorfulness: float | None = None
    sharpness: float | None = None
    caption: str | None = None
    detailed_caption: str | None = None
    indoor_outdoor: str | None = None
    is_pool: bool | None = None
    has_sea_view: bool | None = None
    has_mountain_view: bool | None = None
    is_golden_hour: bool | None = None
    is_drone_shot: bool | None = None
    luxury_score: float | None = None
    story_suitability: float | None = None
    reel_suitability: float | None = None
    target_audience: str | None = None
    seasonal_relevance: str | None = None
    promotional_priority: int | None = None
    tags: list[dict[str, Any]] = []
    exif: dict[str, Any] | None = None
    confidence_jsonb: dict[str, Any] | None = None

    class Config:
        from_attributes = True


class SearchResult(BaseModel):
    media_id: int
    villa_id: int
    filename: str
    file_path: str
    similarity: float
    room_type: str | None = None
    cover_probability: float | None = None

    class Config:
        from_attributes = True


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult]
    total: int


class CampaignPostSummary(BaseModel):
    id: int
    post_type: str | None = None
    caption: str | None = None
    hashtags: list[str] | None = None
    scheduled_date: datetime | None = None

    class Config:
        from_attributes = True


class StatsResponse(BaseModel):
    villas: int
    media_total: int
    media_unique: int
    embeddings: int
    captioned: int
    marketing_scored: int
    campaigns: int


class ErrorResponse(BaseModel):
    error: str
    detail: str | None = None
