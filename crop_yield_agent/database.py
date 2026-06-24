from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).resolve().parent
DATABASE_DIR = BASE_DIR / "database"
DATABASE_PATH = DATABASE_DIR / "yield_agent.db"

_db_lock = threading.Lock()


def ensure_database_directory() -> None:
    DATABASE_DIR.mkdir(parents=True, exist_ok=True)


def get_connection() -> sqlite3.Connection:
    ensure_database_directory()
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database() -> None:
    ensure_database_directory()
    with _db_lock:
        with get_connection() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS prediction_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    features_json TEXT NOT NULL,
                    predicted_yield REAL NOT NULL,
                    confidence REAL NOT NULL,
                    report TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS model_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_name TEXT NOT NULL,
                    mae REAL NOT NULL,
                    rmse REAL NOT NULL,
                    r2 REAL NOT NULL,
                    is_best INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            connection.commit()


def save_prediction(timestamp: str, features_json: str, predicted_yield: float, confidence: float, report: str) -> int:
    with _db_lock:
        with get_connection() as connection:
            cursor = connection.execute(
                """
                INSERT INTO prediction_history (timestamp, features_json, predicted_yield, confidence, report)
                VALUES (?, ?, ?, ?, ?)
                """,
                (timestamp, features_json, predicted_yield, confidence, report),
            )
            connection.commit()
            return int(cursor.lastrowid)


def save_model_metrics(metrics: list[dict[str, Any]], best_model_name: str, created_at: str) -> None:
    with _db_lock:
        with get_connection() as connection:
            connection.execute("DELETE FROM model_metrics")
            for metric in metrics:
                connection.execute(
                    """
                    INSERT INTO model_metrics (model_name, mae, rmse, r2, is_best, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        metric["model_name"],
                        metric["mae"],
                        metric["rmse"],
                        metric["r2"],
                        1 if metric["model_name"] == best_model_name else 0,
                        created_at,
                    ),
                )
            connection.commit()


def fetch_prediction_history() -> list[dict[str, Any]]:
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT id, timestamp, features_json, predicted_yield, confidence, report
            FROM prediction_history
            ORDER BY id DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def fetch_model_metrics() -> list[dict[str, Any]]:
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT model_name, mae, rmse, r2, is_best, created_at
            FROM model_metrics
            ORDER BY is_best DESC, r2 DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]
