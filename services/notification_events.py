from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict


class NotificationEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: str
    kind: Literal[
        "uploaded", "scheduled", "published", "publication_unconfirmed", "job_failed",
        "runner_failed", "runner_stopped", "test",
    ]
    occurred_at: datetime
    job_id: str | None = None
    niche: str | None = None
    stage: str | None = None
    video_id: str | None = None
    publish_at: datetime | None = None


def slot_event(
    kind: Literal["uploaded", "scheduled", "job_failed"], *,
    job_id: str, niche: str, slot: datetime, stage: str, video_id: str | None,
) -> NotificationEvent:
    suffix = f":{stage}" if kind == "job_failed" else ""
    return NotificationEvent(
        event_id=f"{job_id}:{slot.isoformat()}:{kind}{suffix}",
        kind=kind, occurred_at=datetime.now(timezone.utc), job_id=job_id, niche=niche,
        stage=stage, video_id=video_id, publish_at=slot,
    )
