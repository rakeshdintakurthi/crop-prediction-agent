from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).resolve().parent
DATABASE_DIR = BASE_DIR / "database"
DATABASE_PATH = DATABASE_DIR / "records.db"

_db_lock = threading.Lock()


def ensure_database_directory() -> None:
    """Create the database folder if it does not already exist."""
    DATABASE_DIR.mkdir(parents=True, exist_ok=True)


def get_connection() -> sqlite3.Connection:
    """Open a new SQLite connection for a single operation."""
    ensure_database_directory()
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database() -> None:
    """Create the cultivation_records table on startup."""
    ensure_database_directory()
    with _db_lock:
        with get_connection() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS cultivation_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    N REAL NOT NULL,
                    P REAL NOT NULL,
                    K REAL NOT NULL,
                    temperature REAL NOT NULL,
                    humidity REAL NOT NULL,
                    ph REAL NOT NULL,
                    rainfall REAL NOT NULL,
                    recommended_crop TEXT NOT NULL
                )
                """
            )
            connection.commit()


def save_cultivation_record(
    timestamp: str,
    nitrogen: float,
    phosphorus: float,
    potassium: float,
    temperature: float,
    humidity: float,
    ph: float,
    rainfall: float,
    recommended_crop: str,
) -> int:
    """Persist a prediction in the SQLite database and return the inserted row id."""
    with _db_lock:
        with get_connection() as connection:
            cursor = connection.execute(
                """
                INSERT INTO cultivation_records (
                    timestamp, N, P, K, temperature, humidity, ph, rainfall, recommended_crop
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    timestamp,
                    nitrogen,
                    phosphorus,
                    potassium,
                    temperature,
                    humidity,
                    ph,
                    rainfall,
                    recommended_crop,
                ),
            )
            connection.commit()
            return int(cursor.lastrowid)


def fetch_all_records() -> list[dict[str, Any]]:
    """Return all cultivation history rows ordered from newest to oldest."""
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT id, timestamp, N, P, K, temperature, humidity, ph, rainfall, recommended_crop
            FROM cultivation_records
            ORDER BY id DESC
            """
        ).fetchall()

    return [dict(row) for row in rows]


def search_records_by_crop(crop_name: str) -> list[dict[str, Any]]:
    """Search for records by crop name."""
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT id, timestamp, N, P, K, temperature, humidity, ph, rainfall, recommended_crop
            FROM cultivation_records
            WHERE recommended_crop LIKE ?
            ORDER BY id DESC
            """,
            (f"%{crop_name}%",),
        ).fetchall()
    return [dict(row) for row in rows]


def get_total_recommendations() -> int:
    """Get total number of recommendations made."""
    with get_connection() as connection:
        count = connection.execute(
            "SELECT COUNT(*) FROM cultivation_records"
        ).fetchone()[0]
    return count


def get_most_recommended_crop() -> str | None:
    """Get the most frequently recommended crop."""
    with get_connection() as connection:
        result = connection.execute(
            """
            SELECT recommended_crop, COUNT(*) as count
            FROM cultivation_records
            GROUP BY recommended_crop
            ORDER BY count DESC
            LIMIT 1
            """
        ).fetchone()
    return result[0] if result else None


def get_crop_statistics() -> list[dict[str, Any]]:
    """Get statistics of all recommended crops."""
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT recommended_crop, COUNT(*) as count
            FROM cultivation_records
            GROUP BY recommended_crop
            ORDER BY count DESC
            """
        ).fetchall()
    return [{"crop": row[0], "count": row[1]} for row in rows]


def get_recent_records(limit: int = 5) -> list[dict[str, Any]]:
    """Get the most recent recommendations."""
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT id, timestamp, N, P, K, temperature, humidity, ph, rainfall, recommended_crop
            FROM cultivation_records
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def delete_record(record_id: int) -> bool:
    """Delete a record from the database."""
    with _db_lock:
        with get_connection() as connection:
            cursor = connection.execute(
                "DELETE FROM cultivation_records WHERE id = ?",
                (record_id,),
            )
            connection.commit()
            return cursor.rowcount > 0