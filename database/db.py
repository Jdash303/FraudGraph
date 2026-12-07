
import os
import sqlite3
from pathlib import Path
from datetime import datetime

DB_PATH = Path(os.getenv("FRAUDGRAPH_DB_PATH", "data/fraudgraph.db"))


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                transaction_index INTEGER,
                actual_class INTEGER,
                prediction TEXT,
                fraud_probability REAL,
                threshold REAL,
                created_at TEXT
            )
        """)


def save_transaction(index, actual_class, result):
    with get_connection() as conn:
        conn.execute("""
            INSERT INTO transactions (
                transaction_index, actual_class, prediction,
                fraud_probability, threshold, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            index,
            actual_class,
            result["prediction"],
            result["fraud_probability"],
            result["threshold"],
            datetime.now().isoformat()
        ))


def get_history():
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM transactions ORDER BY id DESC"
        ).fetchall()

    return [dict(row) for row in rows]
