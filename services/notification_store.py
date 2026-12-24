import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator

from services.notification_events import NotificationEvent


class NotificationStore:
    def __init__(self, state_dir: Path) -> None:
        state_dir.mkdir(parents=True, exist_ok=True)
        self.path = state_dir / "notifications.sqlite3"
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
        os.close(fd)
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY,
                    payload TEXT NOT NULL,
                    sent INTEGER NOT NULL DEFAULT 0,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    next_attempt TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            """)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=5)
        try:
            with db:
                yield db
        finally:
            db.close()

    def enqueue(self, event: NotificationEvent) -> None:
        with self.connect() as db:
            db.execute(
                "INSERT OR IGNORE INTO events(event_id, payload, next_attempt) VALUES (?, ?, ?)",
                (event.event_id, event.model_dump_json(), datetime.now(timezone.utc).isoformat()),
            )

    def pending(self, now: datetime, limit: int = 50) -> list[tuple[NotificationEvent, int]]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT payload, attempts FROM events WHERE sent = 0 AND next_attempt <= ? "
                "ORDER BY next_attempt, rowid LIMIT ?", (now.isoformat(), limit),
            ).fetchall()
        return [(NotificationEvent.model_validate_json(payload), attempts) for payload, attempts in rows]

    def sent(self, event_id: str) -> None:
        with self.connect() as db:
            db.execute("UPDATE events SET sent = 1 WHERE event_id = ?", (event_id,))

    def retry(self, event_id: str, attempts: int, now: datetime, base_seconds: int) -> None:
        delay = min(base_seconds * (2 ** min(attempts, 10)), 86400)
        with self.connect() as db:
            db.execute(
                "UPDATE events SET attempts = attempts + 1, next_attempt = ? WHERE event_id = ?",
                ((now + timedelta(seconds=delay)).isoformat(), event_id),
            )

    def get(self, key: str) -> str | None:
        with self.connect() as db:
            row = db.execute("SELECT value FROM metadata WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def set(self, key: str, value: str) -> None:
        with self.connect() as db:
            db.execute(
                "INSERT INTO metadata(key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (key, value),
            )

    def health_transition(self, status: str, event: NotificationEvent | None = None) -> None:
        with self.connect() as db:
            previous = db.execute("SELECT value FROM metadata WHERE key = 'runner_health'").fetchone()
            if status == "down" and (not previous or previous[0] != "down") and event:
                db.execute(
                    "INSERT OR IGNORE INTO events(event_id, payload, next_attempt) VALUES (?, ?, ?)",
                    (event.event_id, event.model_dump_json(), event.occurred_at.isoformat()),
                )
            db.execute(
                "INSERT INTO metadata(key, value) VALUES ('runner_health', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (status,),
            )
