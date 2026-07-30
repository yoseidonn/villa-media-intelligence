"""Villa listing and detail endpoints."""

import logging

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.dependencies import get_db
from backend.schemas.api import (
    CampaignPostSummary,
    VillaDetail,
    VillaSummary,
)
from database.models import CampaignPost, MarketingMetadata, Media, Villa, VisionMetadata

logger = logging.getLogger(__name__)

router = APIRouter(tags=["villas"])


@router.get("/villas", response_model=list[VillaSummary])
def list_villas(db: Session = Depends(get_db)):
    """List all villas with summary info."""
    villas = db.query(Villa).order_by(Villa.name).all()
    return [VillaSummary.model_validate(v) for v in villas]


@router.get("/villas/{villa_id}", response_model=VillaDetail)
def get_villa(villa_id: int, db: Session = Depends(get_db)):
    """Get villa details."""
    villa = db.query(Villa).get(villa_id)
    if not villa:
        raise HTTPException(status_code=404, detail="Villa not found")
    return VillaDetail.model_validate(villa)


@router.get("/villas/{villa_id}/media")
def list_villa_media(
    villa_id: int,
    limit: int = 50,
    offset: int = 0,
    db: Session = Depends(get_db),
):
    """List media for a villa."""
    media_items = (
        db.query(Media)
        .filter(
            Media.villa_id == villa_id,
            Media.is_duplicate == False,
        )
        .order_by(Media.id)
        .offset(offset)
        .limit(limit)
        .all()
    )

    results = []
    for m in media_items:
        vm = db.query(VisionMetadata).filter_by(media_id=m.id).first()
        mm = db.query(MarketingMetadata).filter_by(media_id=m.id).first()

        results.append({
            "id": m.id,
            "filename": m.filename,
            "file_path": m.file_path,
            "width": m.width,
            "height": m.height,
            "room_type": vm.room_type if vm else None,
            "cover_probability": mm.cover_probability if mm else None,
            "hero_image_score": mm.hero_image_score if mm else None,
        })

    return {
        "villa_id": villa_id,
        "total": len(results),
        "offset": offset,
        "limit": limit,
        "media": results,
    }


@router.get("/villas/{villa_id}/covers")
def get_villa_covers(villa_id: int, n: int = 5, db: Session = Depends(get_db)):
    """Get the best cover images for a villa."""
    media_items = (
        db.query(Media)
        .join(MarketingMetadata)
        .filter(
            Media.villa_id == villa_id,
            Media.is_duplicate == False,
        )
        .order_by(MarketingMetadata.cover_probability.desc())
        .limit(n)
        .all()
    )

    results = []
    for m in media_items:
        results.append({
            "id": m.id,
            "filename": m.filename,
            "file_path": m.file_path,
            "cover_probability": m.marketing.cover_probability if m.marketing else None,
            "hero_image_score": m.marketing.hero_image_score if m.marketing else None,
            "luxury_score": m.marketing.luxury_score if m.marketing else None,
            "emotional_mood": m.marketing.emotional_mood if m.marketing else None,
            "room_type": m.vision.room_type if m.vision else None,
        })

    return {
        "villa_id": villa_id,
        "covers": results,
    }


@router.get("/villas/{villa_id}/campaign")
def get_villa_campaign(villa_id: int, db: Session = Depends(get_db)):
    """Get generated campaign posts for a villa."""
    posts = (
        db.query(CampaignPost)
        .filter_by(villa_id=villa_id)
        .order_by(CampaignPost.scheduled_date)
        .all()
    )

    if not posts:
        raise HTTPException(status_code=404, detail="No campaign found for this villa")

    return {
        "villa_id": villa_id,
        "posts": [CampaignPostSummary.model_validate(p) for p in posts],
    }
