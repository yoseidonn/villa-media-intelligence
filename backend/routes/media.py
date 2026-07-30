"""Media detail and similar-images endpoints."""

import logging

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.dependencies import get_db
from backend.schemas.api import MediaDetail, StatsResponse
from database.models import (
    CampaignPost,
    Embedding,
    GeneratedAsset,
    MarketingMetadata,
    Media,
    QualityMetric,
    Tag,
    Villa,
    VisionMetadata,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["media"])


@router.get("/media/{media_id}", response_model=MediaDetail)
def get_media(media_id: int, db: Session = Depends(get_db)):
    """Get full detail for a media item."""
    media = db.query(Media).get(media_id)
    if not media:
        raise HTTPException(status_code=404, detail="Media not found")

    # Get related data
    quality = db.query(QualityMetric).filter_by(media_id=media_id).first()
    vision = db.query(VisionMetadata).filter_by(media_id=media_id).first()
    marketing = db.query(MarketingMetadata).filter_by(media_id=media_id).first()
    tags = db.query(Tag).filter_by(media_id=media_id).all()

    return MediaDetail(
        id=media.id,
        villa_id=media.villa_id,
        filename=media.filename,
        file_path=media.file_path,
        width=media.width,
        height=media.height,
        aspect_ratio=media.aspect_ratio,
        source_type=media.source_type,
        size_bytes=media.size_bytes,
        is_duplicate=media.is_duplicate,
        perceptual_hash=media.perceptual_hash,
        room_type=vision.room_type if vision else None,
        blur_score=quality.blur_score if quality else None,
        brightness=quality.brightness if quality else None,
        contrast=quality.contrast if quality else None,
        colorfulness=quality.colorfulness if quality else None,
        sharpness=quality.sharpness if quality else None,
        caption=vision.caption if vision else None,
        detailed_caption=vision.detailed_caption if vision else None,
        indoor_outdoor=vision.indoor_outdoor if vision else None,
        is_pool=vision.is_pool if vision else None,
        has_sea_view=vision.has_sea_view if vision else None,
        has_mountain_view=vision.has_mountain_view if vision else None,
        is_golden_hour=vision.is_golden_hour if vision else None,
        is_drone_shot=vision.is_drone_shot if vision else None,
        cover_probability=marketing.cover_probability if marketing else None,
        hero_image_score=marketing.hero_image_score if marketing else None,
        luxury_score=marketing.luxury_score if marketing else None,
        story_suitability=marketing.story_suitability if marketing else None,
        reel_suitability=marketing.reel_suitability if marketing else None,
        target_audience=marketing.target_audience if marketing else None,
        seasonal_relevance=marketing.seasonal_relevance if marketing else None,
        promotional_priority=marketing.promotional_priority if marketing else None,
        emotional_mood=marketing.emotional_mood if marketing else None,
        tags=[
            {"tag_name": t.tag_name, "tag_category": t.tag_category, "confidence": t.confidence}
            for t in tags
        ],
        exif=quality.exif_jsonb if quality else None,
        confidence_jsonb=vision.confidence_jsonb if vision else None,
    )


@router.get("/media/{media_id}/similar")
def get_similar_media(
    media_id: int,
    top_k: int = Query(10, ge=1, le=50),
    db: Session = Depends(get_db),
):
    """Find similar images by embedding distance."""
    # Get the embedding for this media
    emb = db.query(Embedding).filter_by(media_id=media_id).first()
    if not emb:
        raise HTTPException(status_code=404, detail="No embedding found for this media")

    sql = text("""
        SELECT
            m.id as media_id,
            m.villa_id,
            m.filename,
            m.file_path,
            1 - (e.vector <=> :query_vec) as similarity,
            vm.room_type
        FROM embeddings e
        JOIN media m ON m.id = e.media_id
        LEFT JOIN vision_metadata vm ON vm.media_id = m.id
        WHERE m.id != :media_id
          AND m.is_duplicate = FALSE
        ORDER BY e.vector <=> :query_vec
        LIMIT :top_k
    """)

    result = db.execute(
        sql,
        {
            "query_vec": emb.vector,
            "media_id": media_id,
            "top_k": top_k,
        },
    )

    results = []
    for row in result:
        results.append({
            "media_id": row.media_id,
            "villa_id": row.villa_id,
            "filename": row.filename,
            "file_path": row.file_path,
            "similarity": round(row.similarity, 4),
            "room_type": row.room_type,
        })

    return {"media_id": media_id, "similar": results}


@router.get("/assets/carousels")
def list_carousels(villa_id: int | None = None, db: Session = Depends(get_db)):
    """List generated carousels."""
    query = db.query(GeneratedAsset).filter_by(asset_type="carousel")
    if villa_id:
        query = query.filter_by(villa_id=villa_id)

    assets = query.all()
    return {
        "assets": [
            {
                "id": a.id,
                "villa_id": a.villa_id,
                "file_path": a.file_path,
                "template_used": a.template_used,
                "created_at": a.created_at.isoformat() if a.created_at else None,
            }
            for a in assets
        ]
    }


@router.get("/stats", response_model=StatsResponse)
def get_stats(db: Session = Depends(get_db)):
    """Get database statistics."""
    return StatsResponse(
        villas=db.query(Villa).count(),
        media_total=db.query(Media).count(),
        media_unique=db.query(Media).filter_by(is_duplicate=False).count(),
        embeddings=db.query(Embedding).count(),
        captioned=db.query(VisionMetadata).filter(VisionMetadata.caption.isnot(None)).count(),
        marketing_scored=db.query(MarketingMetadata).count(),
        campaigns=db.query(CampaignPost).count(),
    )
