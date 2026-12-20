import argparse
import fcntl
import hashlib
import json
import logging
import os
import re
import tempfile
import time as time_module
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from config.settings import Settings
from niches.factory import NicheFactory
from niches.story_niche import ScienceSpaceStoryNiche, StoryNiche
from pipeline.orchestrator import VideoPipeline
from pipeline.story_pipeline import StoryPipeline
from services.thumbnail import create_thumbnail
from services.video_budget import video_budget_summary
from services.youtube_publisher import (
    VideoMetadata, YouTubePublisher, validate_caption_file, validate_thumbnail_file,
    validate_video_file,
)
from youtube import _run_metadata

logger = logging.getLogger(__name__)
WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
UTC = timezone.utc
PROGRESS_STALE_SECONDS = 60
STORY_NICHES = frozenset({
    "nostalgia", "mythology", "world_history", "city_history", "world_land_animals",
    "world_aquatic_animals", "world_trees", "world_birds", "world_flowers",
})


class ScheduleJob(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    enabled: bool = Field(default=False, strict=True)
    niche: Literal[
        "economics", "tech_sec", "science_space", "nostalgia", "mythology",
        "world_history", "city_history", "world_land_animals", "world_aquatic_animals",
        "world_trees", "world_birds", "world_flowers",
    ]
    format: Literal["short", "long"] = "short"
    days: list[Literal["mon", "tue", "wed", "thu", "fri", "sat", "sun"]] = Field(min_length=1)
    time: str = Field(pattern=r"^(?:[01][0-9]|2[0-3]):[0-5][0-9]$")
    timezone: str = "America/New_York"
    lead_minutes: int = Field(default=180, ge=2, le=1440, strict=True)
    min_lead_minutes: int = Field(default=30, ge=2, le=1439, strict=True)
    motion: bool = Field(default=True, strict=True)
    burn_captions: bool = Field(default=False, strict=True)
    captions: Literal["none", "draft", "published"] = "none"
    thumbnail: bool = Field(default=False, strict=True)
    processing_timeout_seconds: int = Field(default=1800, ge=1, strict=True)
    made_for_kids: bool | None = Field(default=None, strict=True)
    tags: list[str] = Field(default_factory=list)
    ai_video: bool = Field(default=False, strict=True)
    chart_mode: Literal["chart-only", "split", "ai-generated", "timed-overlay"] | None = None
    space_stories: bool = Field(default=False, strict=True)
    allow_paid_video: bool = Field(default=False, strict=True)
    max_video_clips: int = Field(default=6, ge=1, strict=True)

    @field_validator("time", mode="before")
    @classmethod
    def valid_time(cls, value: object) -> object:
        if not isinstance(value, str) or re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", value) is None:
            raise ValueError('Use quoted 24-hour HH:MM only, e.g. "11:58"; set days and timezone separately.')
        return value

    @field_validator("timezone")
    @classmethod
    def valid_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as error:
            raise ValueError(f"Unknown IANA time zone: {value}") from error
        return value

    @model_validator(mode="after")
    def valid_window(self) -> "ScheduleJob":
        if self.min_lead_minutes >= self.lead_minutes:
            raise ValueError("min_lead_minutes must be less than lead_minutes.")
        if len(set(self.days)) != len(self.days):
            raise ValueError("Scheduled days must not be repeated.")
        if self.chart_mode is not None:
            if self.niche not in {"economics", "tech_sec"}:
                raise ValueError("chart_mode is supported only for economics and tech_sec.")
            if (self.chart_mode == "chart-only") == self.ai_video:
                raise ValueError("chart-only requires ai_video: false; other chart modes require ai_video: true.")
        if self.space_stories:
            if self.niche != "science_space" or self.ai_video:
                raise ValueError("space_stories requires science_space and ai_video: false.")
            if self.format != "short" or self.motion:
                raise ValueError("Scheduled space stories require format: short and motion: false.")
            if self.enabled and not self.allow_paid_video:
                raise ValueError("Enabled space stories require allow_paid_video: true.")
        elif self.niche in STORY_NICHES:
            if self.ai_video:
                raise ValueError("Storytelling jobs already use AI video; omit ai_video.")
            if self.format != "short":
                raise ValueError("Scheduled storytelling jobs currently support Shorts only.")
            if self.enabled and not self.allow_paid_video:
                raise ValueError("Enabled storytelling jobs require allow_paid_video: true.")
            if self.motion:
                raise ValueError("Storytelling jobs require motion: false.")
        elif self.ai_video:
            if self.enabled and not self.allow_paid_video:
                raise ValueError("Enabled AI video jobs require allow_paid_video: true.")
        elif self.allow_paid_video or self.max_video_clips != 6:
            raise ValueError("Data jobs require ai_video: true to configure paid video.")
        return self


class ScheduleConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    poll_seconds: int = Field(default=900, ge=5, le=86400, strict=True)
    jobs: list[ScheduleJob]

    @model_validator(mode="after")
    def unique_ids(self) -> "ScheduleConfig":
        if len({job.id for job in self.jobs}) != len(self.jobs):
            raise ValueError("Schedule job IDs must be unique.")
        return self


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
        "generating", "uploading", "uploaded", "thumbnailing", "captioning",
        "scheduling", "scheduled", "resolved",
    ]
    video_path: str | None = None
    video_id: str | None = None
    captions_done: bool = False
    thumbnail_done: bool = False
    resolved_at: datetime | None = None
    upload_progress: UploadProgress | None = None


def load_config(path: Path) -> ScheduleConfig:
    return ScheduleConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def _local_slot(day: datetime, clock: time, zone: ZoneInfo) -> datetime:
    local = datetime.combine(day.date(), clock)
    choices = [local.replace(tzinfo=zone, fold=fold) for fold in (0, 1)]
    valid = [
        value for value in choices
        if value.astimezone(UTC).astimezone(zone).replace(tzinfo=None) == local
    ]
    if not valid:
        raise ValueError(f"Scheduled local time {local} does not exist in {zone.key}.")
    if len({value.utcoffset() for value in valid}) != 1:
        raise ValueError(f"Scheduled local time {local} is ambiguous in {zone.key}.")
    return valid[0].astimezone(UTC)


def due_slot(job: ScheduleJob, now: datetime) -> datetime | None:
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("Current time must include a time zone.")
    now = now.astimezone(UTC)
    zone = ZoneInfo(job.timezone)
    local_now = now.astimezone(zone)
    hour, minute = map(int, job.time.split(":"))
    clock = time(hour, minute)
    candidates = []
    for offset in range(3):
        day = local_now + timedelta(days=offset)
        if WEEKDAYS[day.weekday()] not in job.days:
            continue
        naive_slot = datetime.combine(day.date(), clock)
        if not (local_now.replace(tzinfo=None) - timedelta(hours=2) <= naive_slot
                <= local_now.replace(tzinfo=None) + timedelta(minutes=job.lead_minutes, hours=2)):
            continue
        slot = _local_slot(day, clock, zone)
        if now + timedelta(minutes=job.min_lead_minutes) <= slot <= now + timedelta(minutes=job.lead_minutes):
            candidates.append(slot)
    return min(candidates) if candidates else None


def _config_hash(job: ScheduleJob) -> str:
    values = job.model_dump(mode="json")
    if not job.thumbnail:
        values.pop("thumbnail")
    if not job.ai_video:
        values.pop("ai_video")
    if job.chart_mode is None or job.chart_mode == "chart-only":
        values.pop("chart_mode")
    elif job.chart_mode == "split":
        values.pop("chart_mode")
        # Preserve the hash of previously scheduled split-mode slots.
        values["hybrid_charts"] = True
    if not job.space_stories:
        values.pop("space_stories")
    if not job.allow_paid_video:
        values.pop("allow_paid_video")
    if job.max_video_clips == 6:
        values.pop("max_video_clips")
    data = json.dumps(values, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _write_state(path: Path, state: SlotState) -> None:
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            file.write(state.model_dump_json(indent=2))
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(path)
        directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _confirmed_schedule(publisher: YouTubePublisher, state: SlotState) -> bool:
    assert state.video_id is not None
    status = publisher.get_video(state.video_id).get("status", {})
    published_at = status.get("publishAt")
    if status.get("privacyStatus") != "private" or not isinstance(published_at, str):
        return False
    try:
        value = datetime.fromisoformat(published_at.replace("Z", "+00:00"))
    except ValueError:
        return False
    return value.tzinfo is not None and value.astimezone(UTC) == state.publish_at.astimezone(UTC)


def _wait_for_schedule_confirmation(publisher: YouTubePublisher, state: SlotState) -> bool:
    for delay in (0, 2, 4, 8, 15):
        if delay:
            if datetime.now(UTC) + timedelta(seconds=delay) >= state.publish_at:
                break
            time_module.sleep(delay)
        if _confirmed_schedule(publisher, state):
            return True
        logger.info("Waiting for YouTube to confirm the schedule for %s", state.video_id)
    return False


def _lock_held(directory: Path) -> bool:
    try:
        with (directory / "job.lock").open("r", encoding="utf-8") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            fcntl.flock(lock, fcntl.LOCK_UN)
            return False
    except FileNotFoundError:
        return False


def _upcoming(job: ScheduleJob, now: datetime, days: int) -> list[dict]:
    zone = ZoneInfo(job.timezone)
    india = ZoneInfo("Asia/Kolkata")
    local_now = now.astimezone(zone)
    end = now + timedelta(days=days)
    local_end = end.astimezone(zone)
    hour, minute = map(int, job.time.split(":"))
    clock = time(hour, minute)
    result = []
    last_offset = (local_end.date() - local_now.date()).days
    for offset in range(last_offset + 1):
        day = local_now + timedelta(days=offset)
        if WEEKDAYS[day.weekday()] not in job.days:
            continue
        try:
            slot = _local_slot(day, clock, zone)
        except ValueError as error:
            wall_time = datetime.combine(day.date(), clock)
            if any(
                now <= wall_time.replace(tzinfo=zone, fold=fold).astimezone(UTC) < end
                for fold in (0, 1)
            ):
                result.append({"local_date": day.date().isoformat(), "error": str(error)})
            continue
        if not now <= slot < end:
            continue
        opens = slot - timedelta(minutes=job.lead_minutes)
        closes = slot - timedelta(minutes=job.min_lead_minutes)
        result.append({
            "publish_local": slot.astimezone(zone).isoformat(),
            "publish_india": slot.astimezone(india).isoformat(),
            "publish_utc": slot.isoformat(),
            "start_window_opens_local": opens.astimezone(zone).isoformat(),
            "start_window_opens_india": opens.astimezone(india).isoformat(),
            "start_window_opens_utc": opens.isoformat(),
            "start_window_closes_local": closes.astimezone(zone).isoformat(),
            "start_window_closes_india": closes.astimezone(india).isoformat(),
            "start_window_closes_utc": closes.isoformat(),
            "start_window": "upcoming" if now < opens else "open" if now <= closes else "closed",
        })
    return result


def _progress_status(progress: UploadProgress, locked: bool, now: datetime) -> dict:
    observed = progress.observed_at
    if observed.tzinfo is None or observed.utcoffset() is None:
        raise ValueError("Saved upload progress timestamp must include a time zone.")
    age = (now - observed.astimezone(UTC)).total_seconds()
    current = locked and 0 <= age <= PROGRESS_STALE_SECONDS
    return {
        "percent": round(progress.fraction * 100, 1),
        "observed_at": observed.isoformat(),
        "current": current,
        "estimated_transfer_seconds_remaining": (
            round(progress.eta_seconds) if current and progress.eta_seconds is not None else None
        ),
    }


def status_report(config: ScheduleConfig, state_dir: Path, now: datetime, days: int) -> dict:
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("Current time must include a time zone.")
    if not 1 <= days <= 90:
        raise ValueError("Status days must be between 1 and 90.")
    now = now.astimezone(UTC)
    root = state_dir / "scheduled_uploads"
    jobs = {job.id: job for job in config.jobs}
    directories = {path.name: path for path in root.iterdir() if path.is_dir()} if root.exists() else {}
    entries = []
    for job_id in sorted(jobs.keys() | directories.keys()):
        job = jobs.get(job_id)
        directory = directories.get(job_id)
        locked = _lock_held(directory) if directory is not None else False
        records = []
        if directory is not None:
            for path in sorted(directory.glob("*.json")):
                state = SlotState.model_validate_json(path.read_text(encoding="utf-8"))
                if state.publish_at.tzinfo is None or state.publish_at.utcoffset() is None:
                    raise ValueError(f"Saved publish time must include a time zone: {path}")
                if state.stage == "resolved" or (state.stage == "scheduled" and state.publish_at <= now):
                    continue
                record = {
                    "slot_date": path.stem,
                    "niche": state.niche,
                    "stage": state.stage,
                    "publish_utc": state.publish_at.astimezone(UTC).isoformat(),
                    "video_id": state.video_id,
                }
                if state.stage == "uploading":
                    record["upload_progress"] = (
                        _progress_status(state.upload_progress, locked, now)
                        if state.upload_progress is not None else None
                    )
                records.append(record)
        entries.append({
            "job_id": job_id,
            "configured": job is not None,
            "niche": job.niche if job is not None else None,
            "enabled": job.enabled if job is not None else False,
            "timezone": job.timezone if job is not None else None,
            "job_lock_held": locked,
            "planned_slots": _upcoming(job, now, days) if job is not None else [],
            "local_records": records,
        })
    stage_counts: dict[str, int] = {}
    for entry in entries:
        for record in entry["local_records"]:
            stage = record["stage"]
            stage_counts[stage] = stage_counts.get(stage, 0) + 1
    return {
        "as_of_utc": now.isoformat(),
        "days": days,
        "note": (
            "Planned slots come from configuration; local records may not match YouTube. "
            "Open windows do not guarantee eligibility. Upload ETA estimates transfer only, "
            "after progress is reported, not processing or publication."
        ),
        "summary": {
            "local_records_by_stage": stage_counts,
            "job_locks_held": sum(entry["job_lock_held"] for entry in entries),
            "open_start_windows": sum(
                slot.get("start_window") == "open"
                for entry in entries if entry["enabled"] for slot in entry["planned_slots"]
            ),
        },
        "video_budget": video_budget_summary(state_dir, now),
        "jobs": entries,
    }


def run_slot(
    job: ScheduleJob, slot: datetime, settings: Settings, *, reconcile_only: bool = False,
) -> None:
    zone = ZoneInfo(job.timezone)
    slot_date = slot.astimezone(zone).date().isoformat()
    directory = settings.state_dir / "scheduled_uploads" / job.id
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{slot_date}.json"
    lock_path = directory / "job.lock"
    with lock_path.open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            for other_path in directory.glob("*.json"):
                if other_path == path:
                    continue
                previous = SlotState.model_validate_json(other_path.read_text(encoding="utf-8"))
                if previous.stage not in ("scheduled", "resolved"):
                    raise RuntimeError(
                        f"Unfinished earlier slot {other_path} is in stage {previous.stage}. "
                        "Inspect it and YouTube Studio before running this job again."
                    )
            state = SlotState.model_validate_json(path.read_text(encoding="utf-8")) if path.exists() else None
            if reconcile_only and state is None:
                raise RuntimeError(f"Scheduling state disappeared during reconciliation: {path}")
            if state is not None and state.stage in ("scheduled", "resolved"):
                logger.info("Slot %s is already %s: %s", path, state.stage, state.video_id)
                return
            if reconcile_only and state is not None and state.stage != "scheduling":
                raise RuntimeError(f"Scheduling state changed during reconciliation: {path}")
            channel_id = settings.require_youtube_channel_id(job.niche)
            if state is not None:
                if (state.job_id != job.id or state.niche != job.niche or state.channel_id != channel_id
                        or state.config_hash != _config_hash(job) or state.publish_at != slot):
                    raise RuntimeError(f"Schedule configuration changed for unfinished slot {path}; inspect it.")
                if state.stage in ("generating", "uploading", "thumbnailing", "captioning"):
                    raise RuntimeError(
                        f"Previous {state.stage} outcome is uncertain for {path}. "
                        "Inspect local output and YouTube Studio before any manual recovery."
                    )
            is_story = job.niche in STORY_NICHES or job.space_stories
            category_id = "27" if job.niche == "economics" or (is_story and job.niche != "science_space") else "28"
            VideoMetadata(
                title="Schedule validation", category_id=category_id,
                tags=job.tags, made_for_kids=job.made_for_kids,
            )
            publisher = YouTubePublisher.authorize(settings, job.niche, allow_interactive=False)
            if state is not None and state.stage == "scheduling":
                if not _confirmed_schedule(publisher, state):
                    raise RuntimeError(
                        f"Schedule outcome for video {state.video_id} is uncertain. "
                        "Check YouTube Studio before any manual recovery."
                    )
                state.stage = "scheduled"
                _write_state(path, state)
                logger.info("Confirmed scheduled video %s", state.video_id)
                return
            if state is None:
                settings.require_gemini_api_key()
                if job.niche == "economics":
                    settings.require_fred_api_key()
                elif job.niche == "tech_sec":
                    settings.require_sec_user_agent()
                if is_story or job.ai_video:
                    settings.require_gemini_video_api_key()
                state = SlotState(
                    job_id=job.id, niche=job.niche, channel_id=channel_id,
                    config_hash=_config_hash(job), publish_at=slot, stage="generating",
                )
                _write_state(path, state)
                run_settings = settings.model_copy(update={
                    "video_motion": job.motion, "burn_captions": job.burn_captions,
                })
                niche = (ScienceSpaceStoryNiche(run_settings) if job.space_stories
                         else NicheFactory.create(job.niche, run_settings))
                if is_story:
                    if not isinstance(niche, StoryNiche):
                        raise TypeError(f"Expected a storytelling niche for {job.niche}.")
                    outputs = StoryPipeline(niche, run_settings).run(
                        job.format, max_video_clips=job.max_video_clips,
                    )
                else:
                    if isinstance(niche, StoryNiche):
                        raise TypeError(f"Expected a data niche for {job.niche}.")
                    pipeline = VideoPipeline(niche, run_settings)
                    if job.ai_video:
                        outputs = pipeline.run(
                            job.format, ai_video=True, max_video_clips=job.max_video_clips,
                            **({"chart_mode": job.chart_mode} if job.chart_mode else {}),
                        )
                    else:
                        outputs = pipeline.run(job.format)
                video = outputs["short" if job.format == "short" else "video"].resolve()
                validate_video_file(video)
                title, description = _run_metadata(video.parent, job.niche)
                metadata = VideoMetadata(
                    title=title, description=description,
                    category_id=category_id,
                    tags=job.tags, made_for_kids=job.made_for_kids, privacy="private",
                    synthetic_media=True if is_story or job.ai_video else None,
                )
                if job.captions != "none":
                    validate_caption_file(video.parent / "subtitles.srt")
                if job.thumbnail:
                    if is_story or job.ai_video:
                        thumbnail = create_thumbnail(video.parent, job.format, video_path=video)
                    else:
                        thumbnail = create_thumbnail(video.parent, job.format)
                    validate_thumbnail_file(thumbnail)
                    logger.info("Generated thumbnail: %s", thumbnail)
                state.video_path = str(video)
                state.stage = "uploading"
                _write_state(path, state)

                def record_progress(fraction: float, eta: float | None) -> None:
                    assert state is not None
                    state.upload_progress = UploadProgress(
                        fraction=fraction, eta_seconds=eta, observed_at=datetime.now(UTC),
                    )
                    _write_state(path, state)

                result = publisher.create_video(video, metadata, on_progress=record_progress)
                video_id = result.get("id")
                if not isinstance(video_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", video_id):
                    raise RuntimeError("YouTube returned an invalid video ID; check Studio before retrying.")
                state.video_id = video_id
                state.stage = "uploaded"
                _write_state(path, state)
                logger.info("Uploaded privately: https://youtu.be/%s", video_id)
            if state.stage != "uploaded" or not state.video_id or not state.video_path:
                raise RuntimeError(f"Invalid upload state in {path}; inspect it before proceeding.")
            status = publisher.get_video(state.video_id).get("status", {})
            if status.get("privacyStatus") != "private" or status.get("publishAt"):
                raise RuntimeError(
                    f"Video {state.video_id} is not an unscheduled private video; check YouTube Studio."
                )
            publisher.wait_for_processing(state.video_id, timeout=job.processing_timeout_seconds)
            if job.thumbnail and not state.thumbnail_done:
                thumbnail = Path(state.video_path).parent / "thumbnail.png"
                validate_thumbnail_file(thumbnail)
                state.stage = "thumbnailing"
                _write_state(path, state)
                publisher.set_thumbnail(state.video_id, thumbnail)
                state.thumbnail_done = True
                state.stage = "uploaded"
                _write_state(path, state)
                logger.info("Uploaded thumbnail for video %s", state.video_id)
            if job.captions != "none" and not state.captions_done:
                captions = Path(state.video_path).parent / "subtitles.srt"
                validate_caption_file(captions)
                state.stage = "captioning"
                _write_state(path, state)
                publisher.upload_captions(state.video_id, captions, draft=job.captions == "draft")
                state.captions_done = True
                state.stage = "uploaded"
                _write_state(path, state)
            if slot <= datetime.now(UTC) + timedelta(minutes=1):
                raise RuntimeError(
                    f"Publishing time passed or is too close for video {state.video_id}; "
                    "it remains private. Schedule it manually in YouTube Studio."
                )
            state.stage = "scheduling"
            _write_state(path, state)
            publisher.update_video(state.video_id, publish_at=slot)
            if not _wait_for_schedule_confirmation(publisher, state):
                raise RuntimeError(
                    f"YouTube did not confirm the requested schedule for {state.video_id}. Check Studio."
                )
            state.stage = "scheduled"
            _write_state(path, state)
            logger.info("Scheduled %s for %s", state.video_id, slot.astimezone(zone).isoformat())
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def resolve_slot(job: ScheduleJob, day: date, settings: Settings) -> None:
    directory = settings.state_dir / "scheduled_uploads" / job.id
    path = directory / f"{day.isoformat()}.json"
    if not directory.is_dir():
        raise ValueError(f"No scheduling state exists for job {job.id}.")
    with (directory / "job.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            if not path.is_file():
                raise ValueError(f"No scheduling state exists for slot {path}.")
            state = SlotState.model_validate_json(path.read_text(encoding="utf-8"))
            if state.job_id != job.id or state.niche != job.niche:
                raise ValueError(f"Scheduling state does not match job {job.id}.")
            if state.stage in ("scheduled", "resolved"):
                raise ValueError(f"Slot {path} is already {state.stage}.")
            state.stage = "resolved"
            state.resolved_at = datetime.now(UTC)
            _write_state(path, state)
            logger.warning(
                "Manually skipped %s; existing YouTube videos or schedules were not changed.", path,
            )
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def reconcile_pending_schedules(job: ScheduleJob, settings: Settings, now: datetime) -> None:
    directory = settings.state_dir / "scheduled_uploads" / job.id
    if not directory.is_dir():
        return
    for path in sorted(directory.glob("*.json")):
        state = SlotState.model_validate_json(path.read_text(encoding="utf-8"))
        if state.stage != "scheduling":
            continue
        if state.publish_at.tzinfo is None or state.publish_at.utcoffset() is None:
            raise ValueError(f"Saved publish time must include a time zone: {path}")
        if state.publish_at <= now:
            continue
        day = state.publish_at.astimezone(ZoneInfo(job.timezone)).date().isoformat()
        if path.name != f"{day}.json":
            raise ValueError(f"Scheduling state filename does not match its publish date: {path}")
        logger.info("Checking unconfirmed schedule for job %s: %s", job.id, path)
        run_slot(job, state.publish_at, settings, reconcile_only=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate and schedule configured videos.")
    parser.add_argument("--config", type=Path, required=True, help="YAML schedule configuration.")
    parser.add_argument("--dry-run", action="store_true", help="Show due slots without generating or uploading.")
    parser.add_argument("--status", action="store_true", help="Read upcoming slots and local upload status.")
    parser.add_argument("--days", type=int, help="Future days to show with --status (default: 7; maximum: 90).")
    parser.add_argument("--resolve-job", help="Job ID for a manually inspected, unfinished slot.")
    parser.add_argument("--resolve-date", type=date.fromisoformat, help="Slot's local date (YYYY-MM-DD).")
    parser.add_argument(
        "--confirm-skip", action="store_true",
        help="Mark the slot skipped; does not change any existing YouTube video or schedule.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config = load_config(args.config)
    settings = Settings(_env_file=os.environ.get("DATAVIZ_ENV_FILE", ".env"))
    if args.status:
        if args.dry_run or args.resolve_job or args.resolve_date or args.confirm_skip:
            parser.error("--status cannot be combined with --dry-run or slot recovery.")
        if args.days is not None and not 1 <= args.days <= 90:
            parser.error("--days must be between 1 and 90.")
        print(json.dumps(status_report(config, settings.state_dir, datetime.now(UTC), args.days or 7), indent=2))
        return 0
    if args.days is not None:
        parser.error("--days requires --status.")
    if args.resolve_job or args.resolve_date or args.confirm_skip:
        if args.dry_run or not (args.resolve_job and args.resolve_date and args.confirm_skip):
            parser.error("--resolve-job, --resolve-date and --confirm-skip must be used together without --dry-run.")
        selected = next((job for job in config.jobs if job.id == args.resolve_job), None)
        if selected is None:
            parser.error("The requested job ID is not in the schedule configuration.")
        resolve_slot(selected, args.resolve_date, settings)
        return 0
    now = datetime.now(UTC)
    due_count = 0
    for job in config.jobs:
        if not job.enabled:
            continue
        if not args.dry_run:
            reconcile_pending_schedules(job, settings, now)
        slot = due_slot(job, now)
        if slot is None:
            continue
        due_count += 1
        logger.info("Due job %s: %s", job.id, slot.astimezone(ZoneInfo(job.timezone)).isoformat())
        if not args.dry_run:
            run_slot(job, slot, settings)
    if not due_count:
        logger.info("No enabled schedule slots are due.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
