# Media Intelligence Platform

AI-powered villa media indexing, marketing intelligence, creative asset generation, and campaign recommendations.

Built for **Resital Villa** — converting raw villa images into a permanent searchable marketing intelligence database.

## Architecture

```
villa-images/ → Media Intelligence → Marketing Intelligence → Creative Engine → Campaign Engine → Artifacts
                      (S1)                  (S2)                  (S3)              (S4)
```

### Subsystems

| Subsystem | Purpose | Key Output |
|-----------|---------|-----------|
| **Media Intelligence (S1)** | Ingest, embed, classify, caption | Quality metrics, 768-dim embeddings, room type, scene labels |
| **Marketing Intelligence (S2)** | Score, rank, tag, analyze mood | Cover probability, hero score, mood, audience, tags |
| **Creative Engine (S3)** | Generate Instagram assets | Carousels, reels, stories, thumbnails |
| **Campaign Engine (S4)** | Create marketing campaigns | Captions, hashtags, campaign JSON |

### Model Stack

| Model | Use | Speed |
|-------|-----|-------|
| SigLIP base INT8 | Embeddings + zero-shot classification | ~50ms/img |
| Florence-2 base | Selective captioning (top 30%) | ~2s/img |
| OpenCV | Quality metrics | <5ms/img |
| DeepSeek API | Campaign text generation | ~2s/call |

## Quick Start

### 1. Install

```bash
cd media-intelligence
pip install -e .
```

### 2. Initialize Database

```bash
# Requires PostgreSQL running with pgvector
make db-init
```

### 3. Run Pipeline

```bash
# Full pipeline (all stages)
make pipeline

# Resume from checkpoint
make pipeline-resume

# Specific stage
make pipeline-stage STAGE=quality

# Retry failed items only
python -m pipeline.orchestrator --retry-failed
```

### 4. Start API

```bash
make api
# → http://localhost:8000
```

### 5. Search

```bash
curl "http://localhost:8000/api/v1/search?q=infinity pool sunset&top_k=10"
```

### 6. Docker

```bash
make docker-up      # Start all services
make docker-down    # Stop
```

## API Endpoints

```
GET  /api/v1/search?q=...&top_k=20        Semantic search
GET  /api/v1/villas                        List villas
GET  /api/v1/villas/{id}                   Villa detail
GET  /api/v1/villas/{id}/media             Villa media
GET  /api/v1/villas/{id}/covers            Best covers
GET  /api/v1/villas/{id}/campaign          Campaign posts
GET  /api/v1/media/{id}                    Media detail
GET  /api/v1/media/{id}/similar            Similar images
GET  /api/v1/assets/carousels              Generated assets
GET  /api/v1/stats                         DB statistics
GET  /api/v1/health                        Health check
```

## Pipeline Stages

```
STAGE 0: Discover → Scan directories, create DB records
STAGE 1: Quality  → EXIF, blur, brightness, contrast, pHash
STAGE 2: Dedup    → Perceptual hash grouping
STAGE 3: Embed    → SigLIP embeddings → pgvector
STAGE 4: Zero-Shot→ Room type, pool, views, drone
STAGE 5: Caption  → Florence-2 (selective, top 30%)
STAGE 6: Marketing→ Cover score, hero score, mood, tags
STAGE 7: Ranking  → Per-villa top covers, carousel ordering
STAGE 8: Creative → Carousels, reels, stories, thumbnails
STAGE 9: Campaign → DeepSeek captions, hashtags, campaign JSON
STAGE 10: Artifact→ Export everything to artifacts/
```

## Artifact

After indexing completes:

```
artifacts/
├── database.sql              # PostgreSQL dump
├── database_schema.md        # Schema docs
├── media_index.json          # All media metadata
├── embeddings/               # Vector embeddings (NPY)
├── captions/                 # Captions (JSONL)
├── vision/                   # Vision analysis (JSONL)
├── quality/                  # Quality metrics (JSONL)
├── statistics/               # Summary stats
├── duplicates/               # Duplicate groups
├── campaigns/                # Campaign JSON per villa
├── carousels/                # Generated Instagram carousels
├── reels/                    # Generated video reels
├── stories/                  # Generated story images
├── thumbnails/               # Branded thumbnails
├── SUMMARY.md                # Human-readable summary
├── README.md                 # Artifact usage
└── restore.sh                # One-command restore
```

### Restore

```bash
cd artifacts
./restore.sh
```

The restore script recreates the database from the SQL dump without needing inference containers.

## Configuration

All configuration is in `configs/`:

| File | Purpose |
|------|---------|
| `pipeline.yaml` | Workers, batch sizes, paths, thresholds |
| `models.yaml` | Model selection, dimensions, API keys |
| `database.yaml` | PostgreSQL connection, pool settings |

## Requirements

- Python ≥ 3.11
- PostgreSQL 17 + pgvector
- FFmpeg (for reels)
- ~1.5 GB RAM for inference
- DeepSeek API key (optional, for campaign generation)

## Project Structure

```
media-intelligence/
├── media_intelligence/     # S1: Quality, embeddings, zero-shot, captions
├── marketing_intelligence/ # S2: Scoring, ranking, mood, tags
├── creative_engine/        # S3: Carousel, reel, story, thumbnail builders
├── campaign_engine/        # S4: Caption, hashtag, campaign generation
├── pipeline/               # Orchestration, stages, checkpointing
├── database/               # SQLAlchemy models, sessions, migrations
├── backend/                # FastAPI REST API
├── storage/                # File discovery and management
├── cache/                  # Model download and caching
├── templates/              # Design templates (YAML)
│   ├── branding/           # Colors, typography, logos
│   └── instagram/          # Carousel, story, reel templates
├── docker/                 # Docker Compose + Dockerfile
├── configs/                # YAML configuration
├── scripts/                # Utilities
└── artifacts/              # Generated output (persistent)
```
