# Multi-stage Dockerfile for Media Intelligence Platform
# Stage 1: Base (all dependencies)
# Stage 2: API-only (lightweight, no ML models)

FROM python:3.12-slim AS base

# System dependencies for OpenCV, FFmpeg, and PostgreSQL
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    ffmpeg \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
COPY pyproject.toml .
RUN pip install --no-cache-dir -e ".[dev]" || pip install --no-cache-dir \
    opencv-python-headless \
    Pillow \
    numpy \
    scipy \
    transformers \
    torch \
    onnxruntime \
    sentence-transformers \
    sqlalchemy \
    psycopg2-binary \
    pgvector \
    fastapi \
    uvicorn \
    pydantic \
    pyyaml \
    piexif \
    imagehash \
    httpx \
    tqdm \
    rich

# Copy source code
COPY . .

# Environment
ENV PYTHONUNBUFFERED=1
ENV DOCKER_ENV=1

# ── API-only stage ─────────────────────────────────────────────────────
FROM base AS api

# Remove heavy ML dependencies in API-only mode
# (keep them if you want to serve embeddings from API)
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
