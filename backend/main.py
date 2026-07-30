"""FastAPI backend for querying the Media Intelligence database.

Provides semantic search, villa listing, media detail, and asset retrieval.
No inference — only queries the existing database.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.dependencies import engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup/shutdown lifecycle."""
    yield
    engine.dispose()


app = FastAPI(
    title="Media Intelligence API",
    version="0.1.0",
    description="Query the AI-powered villa media intelligence database",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/v1/health")
def health():
    """Health check."""
    return {"status": "ok", "version": "0.1.0"}


# Register routes
from backend.routes import search, villas, media
app.include_router(search.router, prefix="/api/v1")
app.include_router(villas.router, prefix="/api/v1")
app.include_router(media.router, prefix="/api/v1")
