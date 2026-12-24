import json
import logging
import smtplib
from datetime import datetime, timedelta, timezone
from typing import Protocol
from uuid import uuid4

from config.notifications import NotificationSettings
from config.settings import Settings
from services.schedule_state import SlotState
from services.notification_events import NotificationEvent
from services.notification_store import NotificationStore
from services.youtube_publisher import YouTubePublisher

logger = logging.getLogger(__name__)
UTC = timezone.utc


class NotificationSender(Protocol):
    def send(self, event: NotificationEvent) -> None: ...


class NotificationWorker:
    def __init__(
        self, settings: Settings, config: NotificationSettings, store: NotificationStore,
        sender: NotificationSender, *, started_at: datetime | None = None,
    ):
        self.settings = settings
        self.config = config
        self.store = store
        self.sender = sender
        self.started_at = started_at or datetime.now(UTC)
        self.seen_healthy = False

    def collect(self, now: datetime) -> None:
        root = self.settings.state_dir / "scheduled_uploads"
        for path in sorted(root.glob("*/*.json")):
            try:
                state = SlotState.model_validate_json(path.read_text(encoding="utf-8"))
                for event in state.notification_events:
                    self.store.enqueue(event)
                    if event.kind == "scheduled":
                        self.check_publication(state, event, now)
            except (OSError, ValueError):
                logger.error("Could not read notification events from %s; will retry.", path)

    def check_publication(self, state: SlotState, event: NotificationEvent, now: datetime) -> None:
        if (
            state.stage != "scheduled" or not state.video_id or state.video_id != event.video_id
            or state.publish_at.tzinfo is None or state.publish_at > now
        ):
            return
        key = f"publication:{event.event_id}"
        last = self.store.get(key)
        if last in {"confirmed", "expired"}:
            return
        if last and now < datetime.fromisoformat(last) + timedelta(
            seconds=self.config.notification_publication_poll_seconds,
        ):
            return
        self.store.set(key, now.isoformat())
        try:
            if self.settings.require_youtube_channel_id(state.niche) != state.channel_id:
                raise ValueError("Configured channel differs from the scheduled channel.")
            publisher = YouTubePublisher.authorize(self.settings, state.niche, allow_interactive=False)
            status = publisher.get_video(state.video_id).get("status", {})
            if not isinstance(status, dict):
                raise ValueError("Invalid YouTube video status.")
        except Exception:
            logger.error("Could not check publication for job %s; will retry.", state.job_id)
            return
        if status.get("privacyStatus") != "public":
            if now >= state.publish_at + timedelta(days=7):
                self.store.enqueue(NotificationEvent(
                    event_id=f"{event.event_id}:publication_unconfirmed", kind="publication_unconfirmed",
                    occurred_at=now, job_id=state.job_id, niche=state.niche, stage="scheduled",
                    video_id=state.video_id, publish_at=state.publish_at,
                ))
                self.store.set(key, "expired")
            return
        self.store.enqueue(NotificationEvent(
            event_id=f"{event.event_id}:published", kind="published", occurred_at=now,
            job_id=state.job_id, niche=state.niche, stage="scheduled",
            video_id=state.video_id, publish_at=state.publish_at,
        ))
        self.store.set(key, "confirmed")

    def monitor_runner(self, now: datetime) -> None:
        path = self.settings.state_dir / "runner-heartbeat.json"
        healthy = False
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            observed = datetime.fromisoformat(data["observed_at"])
            age = (now - observed).total_seconds()
            healthy = data["stopped"] is False and -30 <= age <= self.config.notification_runner_timeout_seconds
        except (OSError, ValueError, TypeError, KeyError):
            pass
        if healthy:
            self.seen_healthy = True
            self.store.health_transition("healthy")
        elif self.seen_healthy or now >= self.started_at + timedelta(
            seconds=self.config.notification_runner_timeout_seconds,
        ):
            self.store.health_transition("down", NotificationEvent(
                event_id=f"runner_stopped:{uuid4()}", kind="runner_stopped", occurred_at=now,
            ))

    def deliver(self, now: datetime) -> bool:
        success = True
        for event, attempts in self.store.pending(now):
            try:
                self.sender.send(event)
            except (smtplib.SMTPException, OSError, ValueError):
                success = False
                logger.error("Could not send %s notification; will retry.", event.kind)
                self.store.retry(event.event_id, attempts, now, self.config.notification_retry_seconds)
            else:
                self.store.sent(event.event_id)
        return success

    def run_once(self, now: datetime | None = None) -> bool:
        now = now or datetime.now(UTC)
        self.collect(now)
        self.monitor_runner(now)
        return self.deliver(now)
