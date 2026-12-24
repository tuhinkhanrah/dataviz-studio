from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from services.notification_events import NotificationEvent


class UploadProgress(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fraction: float = Field(ge=0, le=1, allow_inf_nan=False)
    eta_seconds: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    observed_at: datetime


class SlotState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    niche: str
    channel_id: str
    config_hash: str
    publish_at: datetime
    stage: Literal[
        "generating", "validating", "uploading", "uploaded", "awaiting_review", "thumbnailing", "captioning",
        "scheduling", "scheduled", "resolved",
    ]
    video_path: str | None = None
    video_id: str | None = None
    captions_done: bool = False
    thumbnail_done: bool = False
    resolved_at: datetime | None = None
    review_approved_at: datetime | None = None
    upload_progress: UploadProgress | None = None
    notification_events: list[NotificationEvent] = Field(default_factory=list)
