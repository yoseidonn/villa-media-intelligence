"""Pipeline orchestrator — ties all subsystems together.

Usage:
    python -m pipeline.orchestrator --full          # Run all stages
    python -m pipeline.orchestrator --stage quality # Run specific stage
    python -m pipeline.orchestrator --resume        # Resume from checkpoint
    python -m pipeline.orchestrator --retry-failed  # Retry failed items
"""

from __future__ import annotations

import json
import logging
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from database.models import (
    CampaignPost,
    Embedding,
    GeneratedAsset,
    MarketingMetadata,
    Media,
    ProcessingCheckpoint,
    QualityMetric,
    Tag,
    Villa,
    VisionMetadata,
)
from database.session import create_engine_and_session
from storage.file_manager import discover_media_files, discover_villas

logger = logging.getLogger(__name__)


class PipelineOrchestrator:
    """Main pipeline runner. Coordinates all stages across all subsystems."""

    def __init__(
        self,
        config_path: str | None = None,
        workers: int | None = None,
    ):
        if config_path is None:
            config_path = Path(__file__).parent.parent / "configs" / "pipeline.yaml"
        with open(config_path) as f:
            self._config = yaml.safe_load(f)

        self._workers = workers or self._config["pipeline"]["workers"]
        self._media_root = self._config["paths"]["media_root"]

        # DB
        self._engine, self._SessionLocal = create_engine_and_session()

        # Checkpoint
        from pipeline.checkpoint import Checkpoint
        self._checkpoint = Checkpoint()

        # Model singletons (lazy init)
        self._encoder = None
        self._classifier = None
        self._captioner = None

        self._villa_cache: dict[str, Villa] = {}

    # ── STAGE 0: Discover ───────────────────────────────────────────────

    def stage_discover(self) -> list[dict]:
        """Scan media root, create Villa and Media records in DB."""
        logger.info("=" * 60)
        logger.info("STAGE 0: DISCOVER — Scanning villa directories...")
        logger.info("=" * 60)

        villas_data = discover_villas(self._media_root)
        logger.info(f"Found {len(villas_data)} villa directories")

        session = self._SessionLocal()
        total_media = 0

        try:
            for vd in villas_data:
                villa = Villa(
                    name=vd["name"],
                    slug=vd["slug"],
                    path=vd["path"],
                    media_count=vd["file_count"],
                )
                # Upsert
                existing = session.query(Villa).filter_by(slug=vd["slug"]).first()
                if existing:
                    existing.media_count = vd["file_count"]
                    existing.path = vd["path"]
                    villa = existing
                else:
                    session.add(villa)
                    session.flush()

                self._villa_cache[vd["name"]] = villa

                # Discover media files
                media_files = discover_media_files(vd["path"])
                villa.unique_media_count = len(media_files)

                for mf in media_files:
                    existing_media = session.query(Media).filter_by(
                        file_path=mf["file_path"]
                    ).first()
                    if existing_media:
                        continue  # Skip if already exists

                    media = Media(
                        villa_id=villa.id,
                        file_path=mf["file_path"],
                        filename=mf["filename"],
                        extension=mf["extension"],
                        size_bytes=mf["size_bytes"],
                        is_original=mf["is_original"],
                        source_type=mf.get("source_type", "camera"),
                    )
                    session.add(media)
                    total_media += 1

            session.commit()
            logger.info(f"✓ Created {total_media} new media records "
                       f"across {len(villas_data)} villas")
        finally:
            session.close()

        return villas_data

    # ── STAGE 1: Quality ────────────────────────────────────────────────

    def stage_quality(self) -> None:
        """Compute quality metrics for all media items."""
        logger.info("STAGE 1: QUALITY — Computing image quality metrics...")

        from media_intelligence.quality import compute_all_quality_metrics
        from media_intelligence.exif_reader import read_exif
        from PIL import Image

        session = self._SessionLocal()
        try:
            all_media = session.query(Media).filter_by(is_duplicate=False).all()
            pending = self._checkpoint.get_pending("quality", [m.id for m in all_media])

            if not pending:
                logger.info("✓ All images already processed (quality)")
                return

            logger.info(f"Processing {len(pending)} images for quality...")
            count = 0

            batch_size = 100
            for i, mid in enumerate(pending):
                media = session.query(Media).get(mid)
                if not media:
                    continue

                try:
                    self._checkpoint.mark_processing(mid, "quality")

                    # Open image and store originals
                    img = Image.open(media.file_path)
                    media.width = img.width
                    media.height = img.height
                    media.aspect_ratio = round(img.width / max(img.height, 1), 4)

                    # Resize huge images for faster quality computation
                    max_dim = self._config["processing"].get("max_inference_dimension", 2048)
                    if max(img.width, img.height) > max_dim:
                        ratio = max_dim / max(img.width, img.height)
                        new_size = (int(img.width * ratio), int(img.height * ratio))
                        img_for_quality = img.resize(new_size, Image.LANCZOS)
                    else:
                        img_for_quality = img

                    # Quality metrics (on resized image for speed)
                    quality = compute_all_quality_metrics(img_for_quality)
                    media.perceptual_hash = quality["perceptual_hash"]

                    # EXIF (original file)
                    exif_data = read_exif(media.file_path)

                    # Close images
                    img.close()
                    if img_for_quality is not img:
                        img_for_quality.close()

                    # Insert quality metrics
                    qm = QualityMetric(
                        media_id=mid,
                        blur_score=quality["blur_score"],
                        brightness=quality["brightness"],
                        contrast=quality["contrast"],
                        colorfulness=quality["colorfulness"],
                        sharpness=quality["sharpness"],
                        exif_jsonb=exif_data,
                        orientation=exif_data.get("orientation", 1),
                    )
                    session.add(qm)

                    # Determine source type from EXIF
                    if exif_data.get("camera_make") == "DJI":
                        media.source_type = "drone"

                    self._checkpoint.mark_done(mid, "quality")
                    count += 1

                    # Batch commit every 100 images
                    if count % batch_size == 0:
                        session.commit()
                        logger.info(f"  Quality: {count}/{len(pending)}")

                except Exception as e:
                    session.rollback()
                    self._checkpoint.mark_failed(mid, "quality", str(e))
                    logger.error(f"  Quality failed for media {mid}: {e}")

            # Final commit
            if count % batch_size != 0:
                session.commit()
                logger.info(f"  Quality: {count}/{len(pending)}")

            logger.info(f"✓ Quality metrics computed for {count} images")

        finally:
            session.close()

    # ── STAGE 2: Deduplicate ────────────────────────────────────────────

    def stage_deduplicate(self) -> None:
        """Group images by perceptual hash, mark duplicates."""
        logger.info("STAGE 2: DEDUPLICATE — Finding duplicate images...")

        session = self._SessionLocal()
        try:
            # Group by perceptual hash
            media_list = session.query(Media).filter_by(is_duplicate=False).all()
            hash_groups: dict[str, list[Media]] = {}

            for m in media_list:
                phash = m.perceptual_hash
                if phash:
                    if phash not in hash_groups:
                        hash_groups[phash] = []
                    hash_groups[phash].append(m)

            duplicate_count = 0
            for phash, group in hash_groups.items():
                if len(group) > 1:
                    # Keep the largest file as primary, mark others as duplicates
                    group.sort(key=lambda x: x.size_bytes, reverse=True)
                    for dup in group[1:]:
                        dup.is_duplicate = True
                        dup.duplicate_group_id = group[0].id  # Reference primary
                        duplicate_count += 1

            session.commit()
            logger.info(f"✓ Marked {duplicate_count} duplicates in "
                       f"{len([g for g in hash_groups.values() if len(g) > 1])} groups")

        finally:
            session.close()

    # ── STAGE 3: Embed ──────────────────────────────────────────────────

    def stage_embed(self) -> None:
        """Generate embeddings for all unique, non-duplicate images."""
        logger.info("STAGE 3: EMBED — Generating SigLIP embeddings...")

        from media_intelligence.embeddings import get_encoder

        encoder = get_encoder()

        session = self._SessionLocal()
        try:
            all_media = session.query(Media).filter_by(is_duplicate=False).all()
            pending = self._checkpoint.get_pending("embed", [m.id for m in all_media])

            if not pending:
                logger.info("✓ All embeddings already generated")
                return

            logger.info(f"Generating embeddings for {len(pending)} images...")
            batch_size = self._config["pipeline"]["batch_size_embedding"]
            embed_batch = min(50, batch_size)  # Commit batch
            count = 0

            for i in range(0, len(pending), batch_size):
                batch_ids = pending[i:i + batch_size]
                for mid in batch_ids:
                    media = session.query(Media).get(mid)
                    if not media:
                        continue

                    try:
                        self._checkpoint.mark_processing(mid, "embed")

                        embedding_vec = encoder.encode_image(media.file_path)

                        # Insert embedding
                        emb = Embedding(
                            media_id=mid,
                            provider=encoder.provider_name,
                            dimensions=encoder.dimensions,
                            vector=embedding_vec.tolist(),  # type: ignore[arg-type]
                        )
                        session.add(emb)
                        self._checkpoint.mark_done(mid, "embed")
                        count += 1

                        # Batch commit
                        if count % embed_batch == 0:
                            session.commit()

                    except Exception as e:
                        session.rollback()
                        self._checkpoint.mark_failed(mid, "embed", str(e))

                if count % 100 == 0:
                    logger.info(f"  Embeddings: {count}/{len(pending)}")

            # Final commit
            if count % embed_batch != 0:
                session.commit()

            logger.info(f"✓ Generated {count} embeddings")

        finally:
            session.close()

    # ── STAGE 4: Zero-Shot ──────────────────────────────────────────────

    def stage_zero_shot(self) -> None:
        """Zero-shot classification for all images."""
        logger.info("STAGE 4: ZERO-SHOT — Classifying room types, scenes...")

        from media_intelligence.zero_shot import get_classifier

        classifier = get_classifier()

        session = self._SessionLocal()
        try:
            all_media = session.query(Media).filter_by(is_duplicate=False).all()
            pending = self._checkpoint.get_pending("zero_shot", [m.id for m in all_media])

            if not pending:
                logger.info("✓ All zero-shot already done")
                return

            logger.info(f"Classifying {len(pending)} images...")
            count = 0
            batch_write = 50

            for mid in pending:
                media = session.query(Media).get(mid)
                if not media:
                    continue

                try:
                    self._checkpoint.mark_processing(mid, "zero_shot")

                    # Get embedding from DB
                    emb_record = session.query(Embedding).filter_by(media_id=mid).first()
                    if not emb_record:
                        self._checkpoint.mark_failed(mid, "zero_shot", "No embedding found")
                        continue

                    import numpy as np
                    embedding = np.array(emb_record.vector, dtype=np.float32)

                    # Classify
                    result = classifier.classify(embedding)

                    # Filename/source heuristics override CLIP
                    fn_upper = media.filename.upper() if media.filename else ""
                    if media.source_type == "drone" or "DJI_" in fn_upper:
                        result["is_drone_shot"] = True
                        if result["room_type"] == "Amenities":
                            result["room_type"] = "Aerial View"

                    # Insert vision metadata
                    vm = VisionMetadata(
                        media_id=mid,
                        indoor_outdoor=result["indoor_outdoor"],
                        room_type=result["room_type"],
                        scene_labels=result["scene_labels"],
                        is_pool=result["is_pool"],
                        has_sea_view=result["has_sea_view"],
                        has_mountain_view=result["has_mountain_view"],
                        is_golden_hour=result["is_golden_hour"],
                        is_drone_shot=result["is_drone_shot"],
                        is_night=result.get("is_night", False),
                        confidence_jsonb=result["confidence_jsonb"],
                    )
                    session.add(vm)
                    self._checkpoint.mark_done(mid, "zero_shot")
                    count += 1

                    # Batch commit
                    if count % batch_write == 0:
                        session.commit()

                    if count % 500 == 0:
                        logger.info(f"  Zero-shot: {count}/{len(pending)}")

                except Exception as e:
                    session.rollback()
                    self._checkpoint.mark_failed(mid, "zero_shot", str(e))
                    logger.debug(f"  Zero-shot failed for media {mid}: {e}")

            # Final commit
            if count % batch_write != 0:
                session.commit()

            logger.info(f"✓ Classified {count} images")

        finally:
            session.close()

    # ── STAGE 5: Caption ────────────────────────────────────────────────

    def stage_caption(self) -> None:
        """Selective Florence-2 captioning for top images."""
        logger.info("STAGE 5: CAPTION — Selective Florence-2 captioning...")

        from media_intelligence.captioner import get_captioner

        try:
            captioner = get_captioner()
            captioner.initialize()
        except Exception as e:
            logger.warning(f"Florence-2 not available, skipping captioning: {e}")
            logger.warning("This is non-critical — zero-shot classification still provides room types.")
            return

        session = self._SessionLocal()
        try:
            # Get all non-duplicate media with vision metadata
            all_media = (
                session.query(Media)
                .join(VisionMetadata)
                .filter(Media.is_duplicate == False)
                .all()
            )

            # Select which images to caption
            to_caption = []
            max_per_villa = self._config["pipeline"]["captioning"]["max_captioned_per_villa"]
            hero_threshold = self._config["pipeline"]["captioning"]["hero_score_threshold"]
            cover_threshold = self._config["pipeline"]["captioning"]["cover_prob_threshold"]

            # Group by villa
            from collections import defaultdict
            by_villa = defaultdict(list)
            for m in all_media:
                by_villa[m.villa_id].append(m)

            for villa_id, media_list in by_villa.items():
                # Sort by potential quality (we don't have marketing scores yet,
                # so use zero-shot confidence)
                scored = []
                for m in media_list:
                    if m.vision and m.vision.confidence_jsonb:
                        conf = m.vision.confidence_jsonb.get("room_type", 0.5)
                        scored.append((m, conf))
                    else:
                        scored.append((m, 0.5))

                scored.sort(key=lambda x: x[1], reverse=True)
                selected = [m for m, _ in scored[:max_per_villa]]
                to_caption.extend(selected)

            # Filter by checkpoint
            pending = self._checkpoint.get_pending("caption", [m.id for m in to_caption])

            if not pending:
                logger.info("✓ All captions already generated")
                return

            logger.info(f"Captioning {len(pending)} selected images "
                       f"(from {len(to_caption)} candidates)...")
            count = 0

            for mid in pending:
                media = session.query(Media).get(mid)
                if not media:
                    continue

                try:
                    self._checkpoint.mark_processing(mid, "caption")
                    result = captioner.analyze(media.file_path)

                    # Update vision metadata with caption
                    vm = session.query(VisionMetadata).filter_by(media_id=mid).first()
                    if vm and result:
                        vm.caption = result.get("caption")
                        vm.detailed_caption = result.get("detailed_caption")
                        vm.objects_jsonb = result.get("objects_jsonb")
                        vm.ocr_text = result.get("ocr_text")

                    session.commit()
                    self._checkpoint.mark_done(mid, "caption")
                    count += 1

                    if count % 50 == 0:
                        logger.info(f"  Captions: {count}/{len(pending)}")

                except Exception as e:
                    session.rollback()
                    self._checkpoint.mark_failed(mid, "caption", str(e))

            logger.info(f"✓ Generated {count} captions")

        finally:
            session.close()

    # ── STAGE 6: Marketing ──────────────────────────────────────────────

    def stage_marketing(self) -> None:
        """Marketing scoring for all images."""
        logger.info("STAGE 6: MARKETING — Computing marketing scores...")

        from marketing_intelligence.cover_scorer import CoverScorer
        from marketing_intelligence.mood_analyzer import MoodAnalyzer
        from marketing_intelligence.tag_generator import TagGenerator

        scorer = CoverScorer()
        mood_analyzer = MoodAnalyzer()
        tag_gen = TagGenerator()

        session = self._SessionLocal()
        try:
            all_media = session.query(Media).filter_by(is_duplicate=False).all()
            pending = self._checkpoint.get_pending("marketing", [m.id for m in all_media])

            if not pending:
                logger.info("✓ All marketing scores already computed")
                return

            logger.info(f"Computing marketing scores for {len(pending)} images...")
            count = 0

            for mid in pending:
                media = session.query(Media).get(mid)
                if not media:
                    continue

                try:
                    self._checkpoint.mark_processing(mid, "marketing")

                    # Get quality and vision data
                    quality = session.query(QualityMetric).filter_by(media_id=mid).first()
                    vision = session.query(VisionMetadata).filter_by(media_id=mid).first()

                    quality_dict = {
                        "blur_score": quality.blur_score if quality else 0,
                        "brightness": quality.brightness if quality else 128,
                        "contrast": quality.contrast if quality else 30,
                        "colorfulness": quality.colorfulness if quality else 50,
                        "sharpness": quality.sharpness if quality else 30,
                        "aspect_ratio": media.aspect_ratio,
                    }

                    vision_dict = {
                        "room_type": vision.room_type if vision else "Unknown",
                        "room_type_confidence": vision.confidence_jsonb.get("room_type", 0.5) if vision and vision.confidence_jsonb else 0.5,
                        "indoor_outdoor": vision.indoor_outdoor if vision else None,
                        "is_pool": vision.is_pool if vision else False,
                        "has_sea_view": vision.has_sea_view if vision else False,
                        "has_mountain_view": vision.has_mountain_view if vision else False,
                        "is_golden_hour": vision.is_golden_hour if vision else False,
                        "is_drone_shot": vision.is_drone_shot if vision else False,
                        "is_night": vision.is_night if vision else False,
                    }

                    # Compute scores
                    scores = scorer.score(quality_dict, vision_dict)

                    # Mood + audience + seasonal
                    caption_text = vision.caption if vision else None
                    mood = mood_analyzer.analyze(quality_dict, vision_dict, caption_text)
                    audience = mood_analyzer.infer_audience(vision_dict, mood)
                    seasonal = mood_analyzer.infer_seasonal_relevance(vision_dict)
                    campaign_suitability = mood_analyzer.compute_campaign_suitability(
                        vision_dict, quality_dict, mood, audience
                    )

                    # Insert marketing metadata
                    mm = MarketingMetadata(
                        media_id=mid,
                        cover_probability=scores["cover_probability"],
                        hero_image_score=scores["hero_image_score"],
                        luxury_score=scores["luxury_score"],
                        carousel_position_score=scores["carousel_position_score"],
                        story_suitability=scores["story_suitability"],
                        reel_suitability=scores["reel_suitability"],
                        thumbnail_suitability=scores["thumbnail_suitability"],
                        emotional_mood=mood,
                        target_audience=audience,
                        seasonal_relevance=seasonal,
                        campaign_suitability=campaign_suitability,
                        is_hero_candidate=scores["is_hero_candidate"],
                    )
                    session.add(mm)

                    # Generate tags
                    marketing_dict = {
                        "hero_image_score": scores["hero_image_score"],
                        "luxury_score": scores["luxury_score"],
                        "emotional_mood": mood,
                        "target_audience": audience,
                        "seasonal_relevance": seasonal,
                    }
                    tags = tag_gen.generate(vision_dict, quality_dict, marketing_dict, caption_text)
                    for tag_data in tags:
                        tag = Tag(
                            media_id=mid,
                            tag_name=tag_data["tag_name"],
                            tag_category=tag_data["tag_category"],
                            confidence=tag_data["confidence"],
                        )
                        session.add(tag)

                    session.commit()
                    self._checkpoint.mark_done(mid, "marketing")
                    count += 1

                    if count % 200 == 0:
                        logger.info(f"  Marketing: {count}/{len(pending)}")

                except Exception as e:
                    session.rollback()
                    self._checkpoint.mark_failed(mid, "marketing", str(e))

            logger.info(f"✓ Computed marketing scores for {count} images")

        finally:
            session.close()

    # ── STAGE 7: Ranking ────────────────────────────────────────────────

    def stage_ranking(self) -> None:
        """Per-villa ranking of media."""
        logger.info("STAGE 7: RANKING — Computing per-villa rankings...")

        from marketing_intelligence.ranker import Ranker

        ranker = Ranker()

        session = self._SessionLocal()
        try:
            villas = session.query(Villa).all()

            for villa in villas:
                media_list = (
                    session.query(Media)
                    .filter(Media.villa_id == villa.id, Media.is_duplicate == False)
                    .all()
                )

                # Build media items for ranking
                items = []
                for m in media_list:
                    marketing = session.query(MarketingMetadata).filter_by(media_id=m.id).first()
                    vision = session.query(VisionMetadata).filter_by(media_id=m.id).first()
                    tags = session.query(Tag).filter_by(media_id=m.id).all()

                    items.append({
                        "media_id": m.id,
                        "marketing": {
                            "cover_probability": marketing.cover_probability if marketing else 0,
                            "hero_image_score": marketing.hero_image_score if marketing else 0,
                            "luxury_score": marketing.luxury_score if marketing else 0,
                            "carousel_position_score": marketing.carousel_position_score if marketing else 0,
                            "story_suitability": marketing.story_suitability if marketing else 0,
                            "reel_suitability": marketing.reel_suitability if marketing else 0,
                            "thumbnail_suitability": marketing.thumbnail_suitability if marketing else 0,
                            "is_hero_candidate": marketing.is_hero_candidate if marketing else False,
                        },
                        "vision": {
                            "room_type": vision.room_type if vision else "Unknown",
                        },
                        "tags": [{"tag_name": t.tag_name, "tag_category": t.tag_category} for t in tags],
                    })

                # Rank
                rankings = ranker.rank_villa(items)

                # Update marketing metadata with rankings
                for rank_info in rankings:
                    marketing = session.query(MarketingMetadata).filter_by(
                        media_id=rank_info["media_id"]
                    ).first()
                    if marketing:
                        marketing.promotional_priority = rank_info.get("promotional_priority", 5)

                session.commit()

            logger.info(f"✓ Ranked media across {len(villas)} villas")

        finally:
            session.close()

    # ── STAGES 8-10: Creative, Campaign, Artifact ──────────────────────

    def stage_creative(self) -> None:
        """Generate creative assets for each villa."""
        logger.info("STAGE 8: CREATIVE — Generating assets for villas...")

        from creative_engine.carousel_builder import CarouselBuilder
        from creative_engine.reel_builder import ReelBuilder
        from creative_engine.story_builder import StoryBuilder
        from creative_engine.thumbnail_builder import ThumbnailBuilder

        carousel_builder = CarouselBuilder()
        reel_builder = ReelBuilder()
        story_builder = StoryBuilder()
        thumbnail_builder = ThumbnailBuilder()

        session = self._SessionLocal()
        try:
            villas = session.query(Villa).all()

            for villa in villas:
                logger.info(f"  Generating assets for {villa.name}...")

                # Get top covers
                media_items = (
                    session.query(Media)
                    .join(MarketingMetadata)
                    .filter(Media.villa_id == villa.id, Media.is_duplicate == False)
                    .order_by(MarketingMetadata.cover_probability.desc())
                    .limit(20)
                    .all()
                )

                if not media_items:
                    logger.warning(f"  No media for {villa.name}")
                    continue

                image_paths = [m.file_path for m in media_items]

                # Carousel
                carousel_result = carousel_builder.build(
                    villa_name=villa.name,
                    villa_slug=villa.slug,
                    images=image_paths[:10],
                )

                # Reel
                reel_result = reel_builder.build(
                    villa_name=villa.name,
                    villa_slug=villa.slug,
                    images=image_paths[:10],
                )

                # Story (best hero image)
                heroes = sorted(
                    media_items,
                    key=lambda m: m.marketing.hero_image_score if m.marketing else 0,
                    reverse=True,
                )
                if heroes:
                    story_result = story_builder.build(
                        villa_name=villa.name,
                        villa_slug=villa.slug,
                        image_path=heroes[0].file_path,
                    )

                    # Thumbnail
                    thumb_result = thumbnail_builder.build(
                        villa_name=villa.name,
                        villa_slug=villa.slug,
                        image_path=heroes[0].file_path,
                    )

                # Record generated assets
                if "error" not in carousel_result:
                    asset = GeneratedAsset(
                        villa_id=villa.id,
                        asset_type="carousel",
                        file_path=str(carousel_result.get("slides", [""])[0]) if carousel_result.get("slides") else "",
                        template_used="instagram/carousel/luxury_villa.yaml",
                        source_media_ids=[m.id for m in media_items[:10]],
                        metadata_jsonb=carousel_result,
                    )
                    session.add(asset)

                if "error" not in reel_result:
                    asset = GeneratedAsset(
                        villa_id=villa.id,
                        asset_type="reel",
                        file_path=reel_result.get("output_path", ""),
                        source_media_ids=[m.id for m in media_items[:10]],
                        metadata_jsonb=reel_result,
                    )
                    session.add(asset)

                session.commit()

            logger.info("✓ Creative assets generated")

        finally:
            session.close()

    def stage_campaign(self) -> None:
        """Generate campaigns for each villa."""
        logger.info("STAGE 9: CAMPAIGN — Generating campaigns...")

        from campaign_engine.campaign_builder import CampaignBuilder

        builder = CampaignBuilder()

        session = self._SessionLocal()
        try:
            villas = session.query(Villa).all()

            for villa in villas:
                # Determine best campaign type from marketing data
                media_sample = (
                    session.query(MarketingMetadata)
                    .join(Media)
                    .filter(Media.villa_id == villa.id)
                    .all()
                )

                if not media_sample:
                    continue

                # Find dominant campaign suitability
                best_campaign = "luxury"
                best_score = 0
                for mm in media_sample:
                    if mm.campaign_suitability:
                        for campaign, score in mm.campaign_suitability.items():
                            if score > best_score:
                                best_score = score
                                best_campaign = campaign

                # Build campaign
                campaign = builder.build(
                    villa_name=villa.name,
                    villa_slug=villa.slug,
                    campaign_type=best_campaign,
                    target_audience="luxury travelers",
                )

                # Store campaign posts
                for post in campaign.get("posts", []):
                    cp = CampaignPost(
                        villa_id=villa.id,
                        campaign_type=best_campaign,
                        post_type=post.get("post_type"),
                        caption=post.get("caption"),
                        hashtags=post.get("hashtags"),
                        cta=post.get("cta"),
                        asset_paths=post.get("asset"),
                        scheduled_date=datetime.fromisoformat(post.get("date", datetime.now().isoformat())),
                        platform=post.get("platform", "instagram"),
                        target_audience="luxury travelers",
                        metadata_jsonb=post,
                    )
                    session.add(cp)

                session.commit()
                logger.info(f"  Campaign for {villa.name}: {best_campaign} ({len(campaign['posts'])} posts)")

            logger.info("✓ Campaigns generated")

        finally:
            session.close()

    def stage_artifact(self) -> None:
        """Generate final artifacts."""
        logger.info("STAGE 10: ARTIFACT — Exporting artifacts...")

        from pipeline.artifact import ArtifactExporter
        exporter = ArtifactExporter()
        exporter.export_all()

    # ── Main Runner ─────────────────────────────────────────────────────

    def run_full(self) -> None:
        """Run all pipeline stages in order."""
        stages = [
            ("discover", self.stage_discover),
            ("quality", self.stage_quality),
            ("deduplicate", self.stage_deduplicate),
            ("embed", self.stage_embed),
            ("zero_shot", self.stage_zero_shot),
            ("caption", self.stage_caption),
            ("marketing", self.stage_marketing),
            ("ranking", self.stage_ranking),
            ("creative", self.stage_creative),
            ("campaign", self.stage_campaign),
            ("artifact", self.stage_artifact),
        ]

        t0 = time.time()

        for name, func in stages:
            t1 = time.time()
            logger.info(f"\n{'='*60}")
            logger.info(f"STARTING: {name.upper()}")
            logger.info(f"{'='*60}")

            try:
                func()
                elapsed = time.time() - t1
                logger.info(f"✓ Stage '{name}' completed in {elapsed:.1f}s")
            except Exception as e:
                logger.error(f"✗ Stage '{name}' FAILED: {e}")
                logger.exception(e)
                # Continue to next stage — partial data > no data

        total = time.time() - t0
        logger.info(f"\n{'='*60}")
        logger.info(f"PIPELINE COMPLETE in {total:.1f}s ({total/60:.1f}m)")
        logger.info(f"{'='*60}")

    def run_stage(self, stage_name: str) -> None:
        """Run a single pipeline stage."""
        stage_map = {
            "discover": self.stage_discover,
            "quality": self.stage_quality,
            "deduplicate": self.stage_deduplicate,
            "embed": self.stage_embed,
            "zero_shot": self.stage_zero_shot,
            "caption": self.stage_caption,
            "marketing": self.stage_marketing,
            "ranking": self.stage_ranking,
            "creative": self.stage_creative,
            "campaign": self.stage_campaign,
            "artifact": self.stage_artifact,
        }

        func = stage_map.get(stage_name)
        if func is None:
            logger.error(f"Unknown stage: {stage_name}")
            logger.info(f"Available stages: {list(stage_map.keys())}")
            return

        t0 = time.time()
        func()
        logger.info(f"✓ Stage '{stage_name}' completed in {time.time() - t0:.1f}s")

    def retry_failed(self) -> None:
        """Retry all failed items."""
        for stage_name in ["quality", "embed", "zero_shot", "caption", "marketing"]:
            failed = self._checkpoint.get_failed(stage_name)
            if failed:
                logger.info(f"Retrying {len(failed)} failed items for stage '{stage_name}'")
                self._checkpoint.reset_failed(stage_name)
                self.run_stage(stage_name)

    def close(self) -> None:
        """Clean up resources."""
        self._checkpoint.close()
        self._engine.dispose()


def main():
    """CLI entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Media Intelligence Pipeline")
    parser.add_argument("--full", action="store_true", help="Run full pipeline")
    parser.add_argument("--stage", type=str, help="Run specific stage")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    parser.add_argument("--retry-failed", action="store_true", help="Retry failed items")
    parser.add_argument("--workers", type=int, default=None, help="Number of workers")

    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler("artifacts/pipeline.log"),
        ],
    )

    orch = PipelineOrchestrator(workers=args.workers)

    try:
        if args.retry_failed:
            orch.retry_failed()
        elif args.stage:
            orch.run_stage(args.stage)
        elif args.resume:
            # Resuming = run all stages (checkpoints handle skipping)
            orch.run_full()
        elif args.full:
            orch.run_full()
        else:
            parser.print_help()
    finally:
        orch.close()


if __name__ == "__main__":
    main()
