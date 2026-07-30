"""Artifact exporter — dumps the complete indexed database to portable files.

Generates: database.sql, media_index.json, embeddings.npy, captions.jsonl,
vision_metadata.jsonl, quality_metrics.jsonl, statistics/summary.json,
duplicates/duplicate_groups.json, campaigns/*.json, README.md, restore.sh
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

logger = logging.getLogger(__name__)


class ArtifactExporter:
    """Exports all indexed data to a portable artifact directory."""

    def __init__(self, artifact_dir: str | None = None):
        if artifact_dir is None:
            artifact_dir = Path(__file__).parent.parent / "artifacts"
        self._artifact_dir = Path(artifact_dir)
        self._artifact_dir.mkdir(parents=True, exist_ok=True)

        from database.session import create_engine_and_session
        self._engine, self._SessionLocal = create_engine_and_session()

        from database.models import Base
        self._Base = Base

    def export_all(self) -> None:
        """Run all export steps."""
        logger.info("=" * 60)
        logger.info("ARTIFACT EXPORT")
        logger.info("=" * 60)

        steps = [
            ("SQL dump", self.export_sql_dump),
            ("Schema documentation", self.export_schema_docs),
            ("Media index JSON", self.export_media_index),
            ("Embeddings NPY", self.export_embeddings),
            ("Captions JSONL", self.export_captions),
            ("Vision metadata JSONL", self.export_vision_metadata),
            ("Quality metrics JSONL", self.export_quality_metrics),
            ("Statistics", self.export_statistics),
            ("Duplicate groups", self.export_duplicates),
            ("Campaigns", self.export_campaigns),
            ("Summary", self.export_summary),
            ("README", self.export_readme),
            ("Restore script", self.export_restore_script),
        ]

        for name, func in steps:
            try:
                logger.info(f"  Exporting: {name}...")
                func()
            except Exception as e:
                logger.error(f"  ✗ {name} failed: {e}")

        logger.info("=" * 60)
        logger.info(f"Artifacts exported to: {self._artifact_dir}")
        logger.info("=" * 60)

    def export_sql_dump(self) -> None:
        """Dump database using pg_dump."""
        # Load db config
        import os as _os
        config_path = Path(__file__).parent.parent / "configs" / "database.yaml"
        with open(config_path) as f:
            config = yaml.safe_load(f)

        if _os.environ.get("DOCKER_ENV") or _os.path.exists("/.dockerenv"):
            section = config.get("docker", config["database"])
        else:
            section = config["database"]

        host = _os.environ.get("DB_HOST", section["host"])
        port = str(_os.environ.get("DB_PORT", section["port"]))
        name = _os.environ.get("DB_NAME", section["name"])
        user = _os.environ.get("DB_USER", section["user"])
        password = _os.environ.get("MEDIA_INTEL_DB_PASSWORD", section["password"])

        output_path = self._artifact_dir / "database.sql"
        env = {**_os.environ, "PGPASSWORD": password}

        try:
            result = subprocess.run(
                [
                    "pg_dump", "-h", host, "-p", port, "-U", user,
                    "-d", name, "--no-owner", "--no-acl",
                    "-f", str(output_path),
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
            )
            if result.returncode == 0:
                file_size = output_path.stat().st_size
                logger.info(f"    SQL dump: {output_path} ({file_size / 1024:.1f} KB)")
            else:
                logger.warning(f"    pg_dump failed: {result.stderr[:200]}")
                # Fall back to SQLite-like export
                self._fallback_json_dump()
        except FileNotFoundError:
            logger.warning("    pg_dump not found — exporting JSON instead")
            self._fallback_json_dump()

    def _fallback_json_dump(self) -> None:
        """Export all tables as JSON files when pg_dump unavailable."""
        session = self._SessionLocal()
        try:
            from database.models import (
                Villa, Media, QualityMetric, Embedding, VisionMetadata,
                MarketingMetadata, Tag, GeneratedAsset, CampaignPost,
            )

            tables = {
                "villas": (Villa, ["id", "name", "slug", "path", "media_count", "unique_media_count"]),
                "media": (Media, ["id", "villa_id", "file_path", "filename", "width", "height", "is_duplicate", "source_type"]),
            }

            export_dir = self._artifact_dir / "exports"
            export_dir.mkdir(exist_ok=True)

            for table_name, (model, columns) in tables.items():
                rows = session.query(model).all()
                data = [
                    {col: getattr(row, col) for col in columns}
                    for row in rows
                ]
                with open(export_dir / f"{table_name}.json", "w") as f:
                    json.dump(data, f, indent=2, default=str)

            logger.info(f"    JSON exports written to {export_dir}")
        finally:
            session.close()

    def export_schema_docs(self) -> None:
        """Generate schema documentation markdown."""
        schema_md = """# Media Intelligence Database Schema

Generated: {date}

## Tables

### villas
Villa property listings.
| Column | Type | Description |
|--------|------|-------------|
| id | INTEGER PK | Auto-increment ID |
| name | VARCHAR(500) | Villa display name |
| slug | VARCHAR(500) | URL-safe identifier |
| path | TEXT | Filesystem path |
| media_count | INTEGER | Total files in directory |
| unique_media_count | INTEGER | Unique images (excl. duplicates) |

### media
Individual media files.
| Column | Type | Description |
|--------|------|-------------|
| id | INTEGER PK | Auto-increment ID |
| villa_id | INTEGER FK→villas | Parent villa |
| file_path | TEXT UNIQUE | Full file path |
| filename | VARCHAR(500) | File name |
| extension | VARCHAR(20) | File extension |
| size_bytes | INTEGER | File size |
| width | INTEGER | Image width in pixels |
| height | INTEGER | Image height in pixels |
| aspect_ratio | FLOAT | width/height |
| is_original | BOOLEAN | Not a copy |
| is_duplicate | BOOLEAN | Marked as duplicate |
| duplicate_group_id | INTEGER | Reference to primary |
| source_type | VARCHAR(50) | camera/drone/whatsapp |
| perceptual_hash | VARCHAR(64) | pHash for dedup |

### quality_metrics
Quality analysis per media.
| Column | Type | Description |
|--------|------|-------------|
| media_id | INTEGER FK→media | Media reference |
| blur_score | FLOAT | Laplacian variance |
| brightness | FLOAT | Mean grayscale (0-255) |
| contrast | FLOAT | RMS contrast |
| colorfulness | FLOAT | Hasler & Süsstrunk metric |
| sharpness | FLOAT | Sobel gradient magnitude |
| exif_jsonb | JSONB | Full EXIF data |
| orientation | INTEGER | EXIF orientation |

### embeddings
Vector embeddings for semantic search.
| Column | Type | Description |
|--------|------|-------------|
| media_id | INTEGER FK→media | Media reference |
| provider | VARCHAR(50) | siglip or clip-vit-b32 |
| dimensions | INTEGER | Vector dimensions (768) |
| vector | vector(768) | pgvector embedding |

### vision_metadata
Vision model analysis.
| Column | Type | Description |
|--------|------|-------------|
| media_id | INTEGER FK→media | Media reference |
| caption | TEXT | Short caption |
| detailed_caption | TEXT | Detailed caption (Florence-2) |
| objects_jsonb | JSONB | Detected objects |
| ocr_text | TEXT | Extracted text |
| indoor_outdoor | VARCHAR(20) | Scene type |
| room_type | VARCHAR(50) | Room classification |
| is_pool/has_sea_view/etc | BOOLEAN | Scene attributes |
| confidence_jsonb | JSONB | Classification confidence |

### marketing_metadata
Marketing intelligence scores.
| Column | Type | Description |
|--------|------|-------------|
| media_id | INTEGER FK→media | Media reference |
| cover_probability | FLOAT | Cover image suitability (0-1) |
| hero_image_score | FLOAT | Overall wow factor (0-1) |
| luxury_score | FLOAT | Luxury feel (0-1) |
| emotional_mood | VARCHAR(50) | Mood classification |
| target_audience | VARCHAR(50) | Target demographic |
| seasonal_relevance | VARCHAR(50) | Season fit |
| campaign_suitability | JSONB | Campaign type scores |
| promotional_priority | INTEGER | 1-10 marketing value |

### tags
Marketing tags per media.
| Column | Type | Description |
|--------|------|-------------|
| media_id | INTEGER FK→media | Media reference |
| tag_name | VARCHAR(100) | Tag label |
| tag_category | VARCHAR(50) | amenity/mood/style/etc |
| confidence | FLOAT | Tag confidence |

### generated_assets
Creative assets.
| Column | Type | Description |
|--------|------|-------------|
| villa_id | INTEGER FK→villas | Parent villa |
| asset_type | VARCHAR(50) | carousel/reel/story/thumbnail |
| file_path | TEXT | Asset file path |
| template_used | VARCHAR(200) | Template name |
| source_media_ids | INTEGER[] | Source media IDs |

### campaign_posts
Campaign content.
| Column | Type | Description |
|--------|------|-------------|
| villa_id | INTEGER FK→villas | Parent villa |
| campaign_type | VARCHAR(50) | Campaign type |
| caption | TEXT | Post caption |
| hashtags | TEXT[] | Hashtag array |
| cta | VARCHAR(200) | Call to action |
| scheduled_date | DATE | Posting date |

### processing_checkpoint
Pipeline checkpoint tracking.
| Column | Type | Description |
|--------|------|-------------|
| media_id + stage | COMPOSITE PK | Checkpoint key |
| status | VARCHAR(20) | pending/processing/done/failed |
| error | TEXT | Error message if failed |
| retry_count | INTEGER | Retry attempts |
""".format(date=datetime.now().strftime("%Y-%m-%d %H:%M"))

        output_path = self._artifact_dir / "database_schema.md"
        with open(output_path, "w") as f:
            f.write(schema_md)
        logger.info(f"    Schema docs: {output_path}")

    def export_media_index(self) -> None:
        """Export complete media index as JSON."""
        session = self._SessionLocal()
        try:
            from database.models import Media, QualityMetric, MarketingMetadata, VisionMetadata

            rows = session.query(Media).filter_by(is_duplicate=False).all()
            index = []
            for m in rows:
                index.append({
                    "id": m.id,
                    "villa_id": m.villa_id,
                    "file_path": m.file_path,
                    "filename": m.filename,
                    "width": m.width,
                    "height": m.height,
                    "aspect_ratio": m.aspect_ratio,
                    "source_type": m.source_type,
                    "cover_probability": m.marketing.cover_probability if m.marketing else None,
                    "hero_image_score": m.marketing.hero_image_score if m.marketing else None,
                    "room_type": m.vision.room_type if m.vision else None,
                    "emotional_mood": m.marketing.emotional_mood if m.marketing else None,
                })

            output_path = self._artifact_dir / "media_index.json"
            with open(output_path, "w") as f:
                json.dump(index, f, indent=2, default=str)
            logger.info(f"    Media index: {len(index)} entries")

        finally:
            session.close()

    def export_embeddings(self) -> None:
        """Export embeddings as numpy array."""
        session = self._SessionLocal()
        try:
            from database.models import Embedding

            rows = session.query(Embedding).order_by(Embedding.media_id).all()
            if not rows:
                return

            vectors = np.array([np.array(r.vector, dtype=np.float32) for r in rows])
            media_ids = np.array([r.media_id for r in rows], dtype=np.int32)

            emb_dir = self._artifact_dir / "embeddings"
            emb_dir.mkdir(exist_ok=True)

            np.save(emb_dir / "embeddings.npy", vectors)
            np.save(emb_dir / "media_ids.npy", media_ids)

            # Also save metadata
            meta = {
                "count": len(rows),
                "dimensions": rows[0].dimensions if rows else 0,
                "provider": rows[0].provider if rows else "unknown",
                "exported_at": datetime.now().isoformat(),
            }
            with open(emb_dir / "metadata.json", "w") as f:
                json.dump(meta, f, indent=2)

            logger.info(f"    Embeddings: {len(rows)} vectors × {meta['dimensions']}d")

        finally:
            session.close()

    def export_captions(self) -> None:
        """Export captions as JSONL."""
        self._export_model_as_jsonl(
            "VisionMetadata",
            "captions",
            ["media_id", "caption", "detailed_caption"],
        )

    def export_vision_metadata(self) -> None:
        """Export vision metadata as JSONL."""
        self._export_model_as_jsonl(
            "VisionMetadata",
            "vision",
            None,  # All columns
        )

    def export_quality_metrics(self) -> None:
        """Export quality metrics as JSONL."""
        self._export_model_as_jsonl(
            "QualityMetric",
            "quality",
            None,
        )

    def export_statistics(self) -> None:
        """Generate aggregate statistics."""
        session = self._SessionLocal()
        try:
            from database.models import (
                Villa, Media, Embedding, MarketingMetadata, VisionMetadata,
                Tag, GeneratedAsset, CampaignPost,
            )
            from sqlalchemy import func

            stats = {
                "villas": session.query(func.count(Villa.id)).scalar(),
                "media": {
                    "total": session.query(func.count(Media.id)).scalar(),
                    "unique": session.query(func.count(Media.id)).filter_by(is_duplicate=False).scalar(),
                    "duplicates": session.query(func.count(Media.id)).filter_by(is_duplicate=True).scalar(),
                },
                "quality_metrics": session.query(func.count(Media.id)).join(
                    QualityMetric
                ).scalar(),
                "embeddings": session.query(func.count(Embedding.media_id)).scalar(),
                "captioned": session.query(func.count(VisionMetadata.media_id)).filter(
                    VisionMetadata.caption.isnot(None)
                ).scalar(),
                "marketing": session.query(func.count(MarketingMetadata.media_id)).scalar(),
                "tags": session.query(func.count(Tag.id)).scalar(),
                "assets": session.query(func.count(GeneratedAsset.id)).scalar(),
                "campaign_posts": session.query(func.count(CampaignPost.id)).scalar(),
                # Mood distribution
                "moods": dict(
                    session.query(
                        MarketingMetadata.emotional_mood,
                        func.count(MarketingMetadata.emotional_mood),
                    )
                    .filter(MarketingMetadata.emotional_mood.isnot(None))
                    .group_by(MarketingMetadata.emotional_mood)
                    .all()
                ),
                # Room type distribution
                "room_types": dict(
                    session.query(
                        VisionMetadata.room_type,
                        func.count(VisionMetadata.room_type),
                    )
                    .filter(VisionMetadata.room_type.isnot(None))
                    .group_by(VisionMetadata.room_type)
                    .all()
                ),
            }

            stats_dir = self._artifact_dir / "statistics"
            stats_dir.mkdir(exist_ok=True)

            with open(stats_dir / "summary.json", "w") as f:
                json.dump(stats, f, indent=2, default=str)

            logger.info(f"    Statistics: {stats['villas']} villas, "
                       f"{stats['media']['unique']} unique images")

        finally:
            session.close()

    def export_duplicates(self) -> None:
        """Export duplicate groups."""
        session = self._SessionLocal()
        try:
            from database.models import Media
            from sqlalchemy import func

            groups = (
                session.query(
                    Media.duplicate_group_id,
                    func.array_agg(Media.id),
                    func.count(Media.id),
                )
                .filter(Media.is_duplicate == True)
                .group_by(Media.duplicate_group_id)
                .all()
            )

            dup_data = [
                {"group_id": g[0], "media_ids": g[1], "count": g[2]}
                for g in groups
            ]

            dup_dir = self._artifact_dir / "duplicates"
            dup_dir.mkdir(exist_ok=True)

            with open(dup_dir / "duplicate_groups.json", "w") as f:
                json.dump(dup_data, f, indent=2, default=str)

            logger.info(f"    Duplicates: {len(dup_data)} groups")

        finally:
            session.close()

    def export_campaigns(self) -> None:
        """Export campaigns as JSON files."""
        session = self._SessionLocal()
        try:
            from database.models import CampaignPost, Villa

            villas = session.query(Villa).all()

            for villa in villas:
                posts = (
                    session.query(CampaignPost)
                    .filter_by(villa_id=villa.id)
                    .order_by(CampaignPost.scheduled_date)
                    .all()
                )

                if not posts:
                    continue

                campaign_data = {
                    "villa_name": villa.name,
                    "villa_slug": villa.slug,
                    "posts": [
                        {
                            "date": p.scheduled_date.isoformat() if p.scheduled_date else None,
                            "type": p.post_type,
                            "caption": p.caption,
                            "hashtags": p.hashtags,
                            "cta": p.cta,
                            "platform": p.platform,
                        }
                        for p in posts
                    ],
                }

                campaign_dir = self._artifact_dir / "campaigns"
                campaign_dir.mkdir(exist_ok=True)

                output_path = campaign_dir / f"{villa.slug}_campaign.json"
                with open(output_path, "w") as f:
                    json.dump(campaign_data, f, indent=2, default=str)

            logger.info(f"    Campaigns exported for {len(villas)} villas")

        finally:
            session.close()

    def export_summary(self) -> None:
        """Generate a human-readable summary."""
        session = self._SessionLocal()
        try:
            from database.models import Villa, Media

            villas = session.query(Villa).order_by(Villa.name).all()

            lines = [
                "# Media Intelligence — Index Summary",
                "",
                f"Exported: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                "",
                f"Total villas: {len(villas)}",
                "",
                "## Villa Breakdown",
                "",
            ]

            for v in villas:
                unique = session.query(Media).filter_by(
                    villa_id=v.id, is_duplicate=False
                ).count()
                duplicates = session.query(Media).filter_by(
                    villa_id=v.id, is_duplicate=True
                ).count()

                # Get top cover
                from database.models import MarketingMetadata
                top_cover = (
                    session.query(Media.filename)
                    .join(MarketingMetadata)
                    .filter(Media.villa_id == v.id)
                    .order_by(MarketingMetadata.cover_probability.desc())
                    .first()
                )
                cover_name = top_cover[0] if top_cover else "N/A"

                lines.append(f"### {v.name}")
                lines.append(f"- Unique images: {unique}")
                lines.append(f"- Duplicates: {duplicates}")
                lines.append(f"- Top cover: {cover_name}")
                lines.append("")

            summary_path = self._artifact_dir / "SUMMARY.md"
            with open(summary_path, "w") as f:
                f.write("\n".join(lines))

        finally:
            session.close()

    def export_readme(self) -> None:
        """Generate artifact README."""
        readme = f"""# Media Intelligence Artifact

Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Contents

| File/Directory | Description |
|----------------|-------------|
| `database.sql` | PostgreSQL dump (pg_dump) |
| `exports/` | JSON table exports (fallback if pg_dump unavailable) |
| `database_schema.md` | Full schema documentation |
| `media_index.json` | All media files with key metadata |
| `embeddings/` | Embedding vectors (NPY) + metadata |
| `captions/` | Image captions (JSONL) |
| `vision/` | Vision analysis results (JSONL) |
| `quality/` | Quality metrics (JSONL) |
| `statistics/` | Aggregate statistics |
| `duplicates/` | Duplicate groups |
| `campaigns/` | Generated marketing campaigns |
| `SUMMARY.md` | Human-readable summary |
| `restore.sh` | One-command restore script |

## How to Restore

### Option 1: Using PostgreSQL dump

```bash
./restore.sh
```

### Option 2: Manual restore

```bash
# 1. Create database
createdb media_intelligence
psql media_intelligence -c "CREATE EXTENSION IF NOT EXISTS vector"

# 2. Import SQL dump
psql media_intelligence < database.sql

# 3. Start API
docker compose -f docker-compose.restore.yml up -d
```

## Search Examples

Once restored, you can query via the API:

```bash
# Semantic search
curl "http://localhost:8000/api/v1/search?q=infinity pool sunset&top_k=10"

# List villas
curl "http://localhost:8000/api/v1/villas"

# Get villa covers
curl "http://localhost:8000/api/v1/villas/1/covers"
```
"""

        output_path = self._artifact_dir / "README.md"
        with open(output_path, "w") as f:
            f.write(readme)

    def export_restore_script(self) -> None:
        """Generate restore script."""
        script = """#!/bin/bash
# Media Intelligence — Artifact Restore Script
# Restores the searchable database from artifact files.

set -e

ARTIFACT_DIR="$(cd "$(dirname "$0")" && pwd)"
echo "Restoring Media Intelligence from: $ARTIFACT_DIR"

# Load database config
if [ -f "$ARTIFACT_DIR/../configs/database.yaml" ]; then
    echo "Using project database config..."
else
    echo "Set database connection via environment:"
    echo "  DB_HOST, DB_PORT, DB_NAME, DB_USER, MEDIA_INTEL_DB_PASSWORD"
fi

DB_HOST="${DB_HOST:-localhost}"
DB_PORT="${DB_PORT:-5432}"
DB_NAME="${DB_NAME:-media_intelligence}"
DB_USER="${DB_USER:-media_intel}"
DB_PASSWORD="${MEDIA_INTEL_DB_PASSWORD:-media_intel_dev}"

export PGPASSWORD="$DB_PASSWORD"

# 1. Create database if needed
echo "Step 1: Setting up database..."
psql -h "$DB_HOST" -p "$DB_PORT" -U "$DB_USER" -d postgres -tc \
    "SELECT 1 FROM pg_database WHERE datname = '$DB_NAME'" | grep -q 1 || \
    psql -h "$DB_HOST" -p "$DB_PORT" -U "$DB_USER" -d postgres -c \
    "CREATE DATABASE $DB_NAME"

# 2. Enable extensions
echo "Step 2: Enabling extensions..."
psql -h "$DB_HOST" -p "$DB_PORT" -U "$DB_USER" -d "$DB_NAME" -c \
    "CREATE EXTENSION IF NOT EXISTS vector; CREATE EXTENSION IF NOT EXISTS pg_trgm;"

# 3. Import SQL dump
if [ -f "$ARTIFACT_DIR/database.sql" ]; then
    echo "Step 3: Importing SQL dump..."
    psql -h "$DB_HOST" -p "$DB_PORT" -U "$DB_USER" -d "$DB_NAME" < "$ARTIFACT_DIR/database.sql"
    echo "✓ Database restored"
elif [ -d "$ARTIFACT_DIR/exports" ]; then
    echo "Step 3: SQL dump not found — use JSON exports for manual import"
    echo "  See $ARTIFACT_DIR/exports/"
    echo "  JSON restore not yet automated."
fi

# 4. Verify
echo "Step 4: Verifying..."
psql -h "$DB_HOST" -p "$DB_PORT" -U "$DB_USER" -d "$DB_NAME" -c \
    "SELECT 'villas' as table_name, COUNT(*) FROM villas
     UNION ALL SELECT 'media', COUNT(*) FROM media
     UNION ALL SELECT 'embeddings', COUNT(*) FROM embeddings;"

echo ""
echo "Restore complete! Start the API with:"
echo "  cd $ARTIFACT_DIR/.. && uvicorn backend.main:app --host 0.0.0.0 --port 8000"
"""

        output_path = self._artifact_dir / "restore.sh"
        with open(output_path, "w") as f:
            f.write(script)
        os.chmod(output_path, 0o755)

    def _export_model_as_jsonl(
        self, model_name: str, output_subdir: str, columns: list[str] | None
    ) -> None:
        """Generic JSONL exporter for any model."""
        session = self._SessionLocal()
        try:
            from database import models as db_models
            Model = getattr(db_models, model_name, None)
            if Model is None:
                return

            rows = session.query(Model).all()
            output_dir = self._artifact_dir / output_subdir
            output_dir.mkdir(exist_ok=True)

            output_path = output_dir / f"{output_subdir}.jsonl"
            with open(output_path, "w") as f:
                for row in rows:
                    if columns:
                        data = {c: getattr(row, c, None) for c in columns}
                    else:
                        data = {
                            c.name: getattr(row, c.name, None)
                            for c in row.__table__.columns
                            if c.name != "vector"  # Skip vector column
                        }
                    # Convert non-serializable types
                    data = json.loads(json.dumps(data, default=str))
                    f.write(json.dumps(data) + "\n")

            logger.info(f"    {model_name}: {len(rows)} rows → {output_path}")

        finally:
            session.close()
