"""Thread-safe SQLite key-value cache — safe under concurrent jobs / 10k+ keys."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path


class SqliteKeyValueCache:
    def __init__(self, path: str | Path = ".cache_analyzer.sqlite3"):
        self.path = Path(path)
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kv (
                    namespace TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    PRIMARY KEY (namespace, key)
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=60, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def get_many(self, namespace: str, keys: list[str]) -> dict[str, object]:
        if not keys:
            return {}
        out: dict[str, object] = {}
        with self._lock, self._connect() as conn:
            # Chunk IN clauses for very large key lists (10k titles)
            chunk = 500
            for i in range(0, len(keys), chunk):
                part = keys[i : i + chunk]
                placeholders = ",".join("?" * len(part))
                rows = conn.execute(
                    f"SELECT key, value FROM kv WHERE namespace=? AND key IN ({placeholders})",
                    (namespace, *part),
                ).fetchall()
                for k, v in rows:
                    out[k] = json.loads(v)
        return out

    def set_many(self, namespace: str, mapping: dict[str, object]) -> None:
        if not mapping:
            return
        rows = [(namespace, k, json.dumps(v)) for k, v in mapping.items()]
        with self._lock, self._connect() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO kv(namespace, key, value) VALUES (?, ?, ?)",
                rows,
            )
            conn.commit()
