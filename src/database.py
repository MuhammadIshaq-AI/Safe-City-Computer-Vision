"""
SQLite store for vehicle sightings — police lookup POC.

Each upload is tied to a location/camera. Plate detections are upserted
per job so police can search by plate, place, and time window.
"""
from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SightingsDB:
    def __init__(self, db_path: str | Path) -> None:
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS scan_sessions (
                        job_id TEXT PRIMARY KEY,
                        location_name TEXT NOT NULL,
                        camera_id TEXT,
                        direction TEXT NOT NULL DEFAULT 'unknown',
                        source_filename TEXT,
                        started_at TEXT NOT NULL,
                        finished_at TEXT
                    );

                    CREATE TABLE IF NOT EXISTS vehicle_sightings (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        job_id TEXT NOT NULL,
                        plate_number TEXT NOT NULL,
                        location_name TEXT NOT NULL,
                        camera_id TEXT,
                        direction TEXT NOT NULL DEFAULT 'unknown',
                        first_seen_at TEXT NOT NULL,
                        last_seen_at TEXT NOT NULL,
                        first_frame INTEGER,
                        last_frame INTEGER,
                        video_time_start_s REAL,
                        video_time_end_s REAL,
                        confidence REAL,
                        source_filename TEXT,
                        UNIQUE(job_id, plate_number)
                    );

                    CREATE INDEX IF NOT EXISTS idx_sightings_plate
                        ON vehicle_sightings(plate_number);
                    CREATE INDEX IF NOT EXISTS idx_sightings_location
                        ON vehicle_sightings(location_name);
                    CREATE INDEX IF NOT EXISTS idx_sightings_last_seen
                        ON vehicle_sightings(last_seen_at);
                    """
                )
                conn.commit()
            finally:
                conn.close()

    def start_session(
        self,
        job_id: str,
        location_name: str,
        camera_id: str,
        direction: str,
        source_filename: str,
    ) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO scan_sessions
                        (job_id, location_name, camera_id, direction,
                         source_filename, started_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        job_id,
                        location_name,
                        camera_id or None,
                        direction,
                        source_filename,
                        _utc_now(),
                    ),
                )
                conn.commit()
            finally:
                conn.close()

    def finish_session(self, job_id: str) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "UPDATE scan_sessions SET finished_at = ? WHERE job_id = ?",
                    (_utc_now(), job_id),
                )
                conn.commit()
            finally:
                conn.close()

    def record_sighting(
        self,
        job_id: str,
        plate_number: str,
        location_name: str,
        camera_id: str,
        direction: str,
        source_filename: str,
        frame_number: int,
        video_timestamp_s: float,
        confidence: float,
    ) -> None:
        now = _utc_now()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO vehicle_sightings (
                        job_id, plate_number, location_name, camera_id, direction,
                        first_seen_at, last_seen_at, first_frame, last_frame,
                        video_time_start_s, video_time_end_s, confidence,
                        source_filename
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(job_id, plate_number) DO UPDATE SET
                        last_seen_at = excluded.last_seen_at,
                        last_frame = excluded.last_frame,
                        video_time_end_s = excluded.video_time_end_s,
                        confidence = MAX(vehicle_sightings.confidence, excluded.confidence)
                    """,
                    (
                        job_id,
                        plate_number,
                        location_name,
                        camera_id or None,
                        direction,
                        now,
                        now,
                        frame_number,
                        frame_number,
                        video_timestamp_s,
                        video_timestamp_s,
                        confidence,
                        source_filename,
                    ),
                )
                conn.commit()
            finally:
                conn.close()

    def search_sightings(
        self,
        plate: str | None = None,
        location: str | None = None,
        direction: str | None = None,
        from_time: str | None = None,
        to_time: str | None = None,
        limit: int = 200,
    ) -> list[dict]:
        clauses: list[str] = []
        params: list[object] = []

        if plate:
            clauses.append("plate_number LIKE ?")
            params.append(f"%{plate.upper()}%")
        if location:
            clauses.append("location_name LIKE ?")
            params.append(f"%{location}%")
        if direction:
            clauses.append("direction = ?")
            params.append(direction.lower())
        if from_time:
            clauses.append("last_seen_at >= ?")
            params.append(from_time)
        if to_time:
            clauses.append("first_seen_at <= ?")
            params.append(to_time)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"""
            SELECT *
            FROM vehicle_sightings
            {where}
            ORDER BY last_seen_at DESC
            LIMIT ?
        """
        params.append(limit)

        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(query, params).fetchall()
                return [dict(row) for row in rows]
            finally:
                conn.close()

    def get_stats(self) -> dict:
        with self._lock:
            conn = self._connect()
            try:
                total = conn.execute(
                    "SELECT COUNT(*) AS c FROM vehicle_sightings"
                ).fetchone()["c"]
                unique_plates = conn.execute(
                    "SELECT COUNT(DISTINCT plate_number) AS c FROM vehicle_sightings"
                ).fetchone()["c"]
                locations = conn.execute(
                    "SELECT COUNT(DISTINCT location_name) AS c FROM vehicle_sightings"
                ).fetchone()["c"]
                return {
                    "total_sightings": total,
                    "unique_plates": unique_plates,
                    "locations": locations,
                }
            finally:
                conn.close()

    def list_locations(self) -> list[str]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT DISTINCT location_name
                    FROM vehicle_sightings
                    ORDER BY location_name
                    """
                ).fetchall()
                return [row["location_name"] for row in rows]
            finally:
                conn.close()
