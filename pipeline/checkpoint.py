"""SQLite-based checkpoint system for resumable pipeline execution.

Tracks (media_id, stage, status) tuples.
Enables pipeline to resume from last successful stage without re-processing.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from pathlib import Path
from typing import Iterator

logger = logging.getLogger(__name__)


class Checkpoint:
    """SQLite-backed checkpoint tracker for pipeline stages."""

    def __init__(self, db_path: str = "artifacts/checkpoint.db"):
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: sqlite3.Connection | None = None
        self._init_db()

    def _init_db(self) -> None:
        """Create checkpoint table if not exists."""
        conn = self._get_conn()
        conn.execute("""
            CREATE TABLE IF NOT EXISTS checkpoint (
                media_id INTEGER NOT NULL,
                stage TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                error TEXT,
                retry_count INTEGER DEFAULT 0,
                updated_at REAL,
                PRIMARY KEY (media_id, stage)
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_checkpoint_stage_status
            ON checkpoint(stage, status)
        """)
        conn.commit()

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(str(self._db_path))
        return self._conn

    def is_done(self, media_id: int, stage: str) -> bool:
        """Check if a media item is done for a stage."""
        conn = self._get_conn()
        row = conn.execute(
            "SELECT status FROM checkpoint WHERE media_id = ? AND stage = ?",
            (media_id, stage),
        ).fetchone()
        return row is not None and row[0] == "done"

    def mark_processing(self, media_id: int, stage: str) -> None:
        """Mark a media item as being processed."""
        conn = self._get_conn()
        conn.execute(
            """INSERT OR REPLACE INTO checkpoint (media_id, stage, status, updated_at)
               VALUES (?, ?, 'processing', ?)""",
            (media_id, stage, time.time()),
        )
        conn.commit()

    def mark_done(self, media_id: int, stage: str) -> None:
        """Mark a media item as done."""
        conn = self._get_conn()
        conn.execute(
            """INSERT OR REPLACE INTO checkpoint (media_id, stage, status, retry_count, updated_at)
               VALUES (?, ?, 'done', 0, ?)""",
            (media_id, stage, time.time()),
        )
        conn.commit()

    def mark_failed(self, media_id: int, stage: str, error: str = "") -> None:
        """Mark a media item as failed with an error message."""
        conn = self._get_conn()
        conn.execute(
            """INSERT OR REPLACE INTO checkpoint (media_id, stage, status, error, retry_count, updated_at)
               VALUES (?, ?, 'failed', ?,
                       COALESCE((SELECT retry_count + 1 FROM checkpoint WHERE media_id = ? AND stage = ?), 1),
                       ?)""",
            (media_id, stage, error[:500], media_id, stage, time.time()),
        )
        conn.commit()

    def get_pending(self, stage: str, media_ids: list[int]) -> list[int]:
        """Get media IDs that are still pending for a stage."""
        if not media_ids:
            return []

        conn = self._get_conn()
        placeholders = ",".join("?" * len(media_ids))
        rows = conn.execute(
            f"""SELECT media_id FROM checkpoint
                WHERE stage = ? AND status = 'done' AND media_id IN ({placeholders})""",
            (stage, *media_ids),
        ).fetchall()

        done_ids = {row[0] for row in rows}
        return [mid for mid in media_ids if mid not in done_ids]

    def get_failed(self, stage: str) -> list[tuple[int, str, int]]:
        """Get failed items for a stage. Returns (media_id, error, retry_count)."""
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT media_id, error, retry_count FROM checkpoint WHERE stage = ? AND status = 'failed'",
            (stage,),
        ).fetchall()
        return [(row[0], row[1] or "", row[2]) for row in rows]

    def reset_failed(self, stage: str) -> None:
        """Reset all failed items for a stage back to pending."""
        conn = self._get_conn()
        conn.execute(
            "UPDATE checkpoint SET status = 'pending' WHERE stage = ? AND status = 'failed'",
            (stage,),
        )
        conn.commit()

    def stage_progress(self, stage: str) -> dict:
        """Get progress stats for a stage."""
        conn = self._get_conn()
        total = conn.execute(
            "SELECT COUNT(*) FROM checkpoint WHERE stage = ?", (stage,)
        ).fetchone()[0]

        done = conn.execute(
            "SELECT COUNT(*) FROM checkpoint WHERE stage = ? AND status = 'done'",
            (stage,),
        ).fetchone()[0]

        failed = conn.execute(
            "SELECT COUNT(*) FROM checkpoint WHERE stage = ? AND status = 'failed'",
            (stage,),
        ).fetchone()[0]

        return {
            "stage": stage,
            "total": total,
            "done": done,
            "failed": failed,
            "pending": total - done - failed,
            "progress_pct": round(done / max(total, 1) * 100, 1),
        }

    def close(self) -> None:
        """Close the database connection."""
        if self._conn:
            self._conn.close()
            self._conn = None
