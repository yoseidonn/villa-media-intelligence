"""Semantic search endpoint using pgvector embeddings."""

import logging

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.dependencies import get_db
from backend.schemas.api import SearchResponse, SearchResult

logger = logging.getLogger(__name__)

router = APIRouter(tags=["search"])


@router.get("/search", response_model=SearchResponse)
def semantic_search(
    q: str = Query(..., description="Search query text", min_length=2),
    top_k: int = Query(20, description="Number of results", ge=1, le=100),
    min_similarity: float = Query(0.3, description="Minimum similarity threshold", ge=0, le=1),
    db: Session = Depends(get_db),
):
    """Semantic search for villa media using embeddings.

    Encodes the query text and finds the most similar image embeddings
    using pgvector cosine distance.
    """
    try:
        # Encode query text
        from media_intelligence.embeddings import get_encoder
        encoder = get_encoder()
        query_embedding = encoder.encode_text(q)

        # Search using pgvector
        # Use cosine distance: <=> operator
        sql = text("""
            SELECT
                m.id as media_id,
                m.villa_id,
                m.filename,
                m.file_path,
                1 - (e.vector <=> :query_vec) as similarity,
                vm.room_type,
                mm.cover_probability
            FROM embeddings e
            JOIN media m ON m.id = e.media_id
            LEFT JOIN vision_metadata vm ON vm.media_id = m.id
            LEFT JOIN marketing_metadata mm ON mm.media_id = m.id
            WHERE m.is_duplicate = FALSE
              AND 1 - (e.vector <=> :query_vec) >= :min_sim
            ORDER BY e.vector <=> :query_vec
            LIMIT :top_k
        """)

        result = db.execute(
            sql,
            {
                "query_vec": query_embedding.tolist(),
                "min_sim": min_similarity,
                "top_k": top_k,
            },
        )

        results = []
        for row in result:
            results.append(SearchResult(
                media_id=row.media_id,
                villa_id=row.villa_id,
                filename=row.filename,
                file_path=row.file_path,
                similarity=round(row.similarity, 4),
                room_type=row.room_type,
                cover_probability=row.cover_probability,
            ))

        return SearchResponse(
            query=q,
            results=results,
            total=len(results),
        )

    except Exception as e:
        logger.error(f"Search failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
