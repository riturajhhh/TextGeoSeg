
"""SQLite persistence for uploaded satellite imagery and segmentation query history."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional


class GeoSegDatabase:
    """Lightweight SQLite store for image metadata and query history."""

    def __init__(self, db_path: str | Path = "data/textgeoseg.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS images (
                    image_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    channels INTEGER NOT NULL,
                    is_georeferenced INTEGER NOT NULL,
                    crs TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS query_history (
                    job_id TEXT PRIMARY KEY,
                    image_id TEXT NOT NULL,
                    query TEXT NOT NULL,
                    threshold REAL NOT NULL,
                    refine_mask INTEGER NOT NULL,
                    confidence_score REAL NOT NULL,
                    segmented_area_ratio REAL NOT NULL,
                    segmented_pixels INTEGER NOT NULL,
                    inference_time_ms REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (image_id) REFERENCES images (image_id)
                );
                """
            )

    def insert_image(
        self,
        image_id: str,
        filename: str,
        file_path: str,
        width: int,
        height: int,
        channels: int,
        is_georeferenced: bool,
        crs: Optional[str],
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO images
                (image_id, filename, file_path, width, height, channels, is_georeferenced, crs, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    image_id,
                    filename,
                    file_path,
                    width,
                    height,
                    channels,
                    int(is_georeferenced),
                    crs,
                    now,
                ),
            )

    def get_image(self, image_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM images WHERE image_id = ?", (image_id,)
            ).fetchone()
            return dict(row) if row is not None else None

    def insert_history(
        self,
        job_id: str,
        image_id: str,
        query: str,
        threshold: float,
        refine_mask: bool,
        confidence_score: float,
        segmented_area_ratio: float,
        segmented_pixels: int,
        inference_time_ms: float,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO query_history
                (job_id, image_id, query, threshold, refine_mask, confidence_score,
                 segmented_area_ratio, segmented_pixels, inference_time_ms, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    image_id,
                    query,
                    threshold,
                    int(refine_mask),
                    confidence_score,
                    segmented_area_ratio,
                    segmented_pixels,
                    inference_time_ms,
                    now,
                ),
            )

    def list_history(self, limit: int = 30) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT h.*, i.filename, i.width, i.height
                FROM query_history h
                LEFT JOIN images i ON h.image_id = i.image_id
                ORDER BY h.created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]
