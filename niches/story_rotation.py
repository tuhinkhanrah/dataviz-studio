import fcntl
import os
import random
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from pydantic import BaseModel, Field

from core.models import Topic


class StoryEntry(BaseModel):
    topic_id: str
    title: str
    generated_at: datetime


class StoryHistory(BaseModel):
    entries: list[StoryEntry] = Field(default_factory=list)


class StoryRotation:
    def __init__(self, state_dir: Path, niche: str) -> None:
        if not niche or not niche.replace("_", "").isalnum():
            raise ValueError(f"Invalid story niche name: {niche!r}")
        self.state_dir = state_dir
        self.history_path = state_dir / f"{niche}_story_history.json"
        self.lock_path = state_dir / f"{niche}_story.lock"
        self.history = StoryHistory()

    @contextmanager
    def locked(self) -> Iterator["StoryRotation"]:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a", encoding="utf-8") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                self.history = (
                    StoryHistory.model_validate_json(self.history_path.read_text(encoding="utf-8"))
                    if self.history_path.exists() else StoryHistory()
                )
                yield self
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def available(self, topics: list[Topic]) -> list[Topic]:
        ids = {topic.id for topic in topics}
        if not ids or len(ids) != len(topics):
            raise ValueError("Story catalog must have distinct topic IDs and cannot be empty.")
        used: set[str] = set()
        for entry in self.history.entries:
            if entry.topic_id not in ids:
                continue
            if used == ids:
                used.clear()
            used.add(entry.topic_id)
        return [topic for topic in topics if topic.id not in used] or topics

    def select(self, topics: list[Topic], *, allowed_ids: set[str] | None = None) -> Topic:
        available = self.available(topics)
        if allowed_ids is not None:
            available = [topic for topic in available if topic.id in allowed_ids]
            if not available:
                raise RuntimeError(
                    "No unused topics remain in this category during the current global cycle. "
                    "Generate other topics before this category can repeat."
                )
        return random.SystemRandom().choice(available)

    def record(self, topic: Topic, title: str) -> None:
        history = self.history.model_copy(deep=True)
        history.entries.append(StoryEntry(
            topic_id=topic.id, title=title, generated_at=datetime.now(timezone.utc),
        ))
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.state_dir, delete=False,
            ) as file:
                temporary = Path(file.name)
                file.write(history.model_dump_json(indent=2))
                file.flush()
                os.fsync(file.fileno())
            temporary.replace(self.history_path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        self.history = history
