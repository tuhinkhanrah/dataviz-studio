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
from zoneinfo import ZoneInfo

from config.schedule import ScheduleConfig, ScheduleJob, StoryboardOptions
from config.settings import Settings
from core.niche_policy import PLUGINS, STORY_NICHES, get_plugin
from niches.factory import NicheFactory
from niches.story_niche import ScienceSpaceStoryNiche, StoryNiche
from pipeline.automated_storyboard import AutomatedStoryboardPipeline
from pipeline.orchestrator import VideoPipeline
from pipeline.story_pipeline import StoryPipeline
from services.thumbnail import create_thumbnail
from services.video_hashtags import append_video_hashtags
from services.video_budget import video_budget_summary
from services.video_validation import VideoValidator
from services.visual_quality import VisualQualityGate
from services.youtube_categories import YouTubeCategories
from services.notification_events import slot_event
from services.run_metadata import run_metadata as _run_metadata
from services.schedule_state import SlotState, UploadProgress
from services.timelapse_audio import TimeLapseAudio
from services.youtube_publisher import (
    VideoMetadata, YouTubePublisher, validate_caption_file, validate_thumbnail_file,
    validate_video_file,
)

logger = logging.getLogger(__name__)
WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
UTC = timezone.utc
PROGRESS_STALE_SECONDS = 60


def _add_notification(state: SlotState, kind: Literal["uploaded", "scheduled", "job_failed"]) -> None:
    event = slot_event(
        kind, job_id=state.job_id, niche=state.niche, slot=state.publish_at,
        stage=state.stage, video_id=state.video_id,
    )
    if not any(item.event_id == event.event_id for item in state.notification_events):
        state.notification_events.append(event)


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
    if job.chart_mode is None:
        values.pop("chart_mode")
    if not job.space_stories:
        values.pop("space_stories")
    if not job.allow_paid_video:
        values.pop("allow_paid_video")
    if job.max_video_clips == 6:
        values.pop("max_video_clips")
    if job.visual_mode == "video":
        values.pop("visual_mode")
    if not job.allow_paid_images:
        values.pop("allow_paid_images")
    if job.max_images == 31:
        values.pop("max_images")
    if job.duration_seconds is None:
        values.pop("duration_seconds")
    if not job.continuous_video:
        values.pop("continuous_video")
    if job.continuous_video_max_slowdown == 1.0:
        values.pop("continuous_video_max_slowdown")
    if job.storyboard is None:
        values.pop("storyboard")
    if not job.time_lapse:
        values.pop("time_lapse")
    if job.audio_mode == "narration":
        values.pop("audio_mode")
    if job.music_file is None:
        values.pop("music_file")
    if job.music_credit is None:
        values.pop("music_credit")
    if not job.review_required:
        values.pop("review_required")
    values["all_ai_video_version"] = 1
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


class ScheduledVideoGeneration:
    def __init__(self, job: ScheduleJob, settings: Settings) -> None:
        self.job = job
        self.settings = settings

    def preflight(self) -> None:
        job, settings = self.job, self.settings
        if job.visual_mode in ("video", "hybrid") and not job.allow_paid_video:
            raise ValueError("AI video generation requires allow_paid_video: true.")
        if job.visual_mode in ("images", "hybrid") and not job.allow_paid_images:
            raise ValueError("Image generation requires allow_paid_images: true.")
        if job.storyboard is not None and (
            not job.storyboard.allow_paid_character_images or job.storyboard.max_character_images < 1
        ):
            raise ValueError("Storyboard generation requires allow_paid_character_images and max_character_images.")
        if job.music_file is not None:
            TimeLapseAudio().validate_music(job.music_file)
            assert job.music_credit is not None
            VideoMetadata(title="Music credit validation", category_id="27", description=job.music_credit)
        get_plugin(job.niche)
        settings.require_gemini_api_key()
        if job.storyboard is not None and settings.video_provider != "gemini":
            raise ValueError("Storyboard video shots require the Gemini provider.")
        if job.visual_mode == "hybrid" and settings.video_provider != "gemini":
            raise ValueError("Hybrid image-to-video generation requires the Gemini provider.")
        if job.continuous_video and (
            settings.video_provider != "gemini"
            or not 3 <= settings.gemini_video_duration_seconds <= 10
        ):
            raise ValueError("continuous_video requires Gemini and 3–10 second clips.")
        adapter = PLUGINS[job.niche].adapter if job.niche in PLUGINS else job.niche
        if adapter in ("economics", "fred"):
            settings.require_fred_api_key()
        elif adapter in ("tech_sec", "sec"):
            settings.require_sec_user_agent()
        if job.visual_mode in ("video", "hybrid"):
            settings.require_gemini_video_api_key()

    def generate(self) -> dict[str, Path]:
        job = self.job
        run_settings = self.settings.model_copy(update={
            "video_motion": job.motion,
            "burn_captions": job.burn_captions,
        })
        niche = (ScienceSpaceStoryNiche(run_settings) if job.space_stories
                 else NicheFactory.create(job.niche, run_settings))
        if job.niche in STORY_NICHES or job.space_stories:
            if not isinstance(niche, StoryNiche):
                raise TypeError(f"Expected a storytelling niche for {job.niche}.")
            if job.storyboard is not None:
                return AutomatedStoryboardPipeline(niche, run_settings).run(
                    max_video_clips=job.max_video_clips,
                    max_character_images=job.storyboard.max_character_images,
                    allow_character_images=job.storyboard.allow_paid_character_images,
                )
            return StoryPipeline(niche, run_settings).run(
                job.format, max_video_clips=job.max_video_clips,
                **({"visual_mode": job.visual_mode, "allow_paid_images": True, "max_images": job.max_images}
                   if job.visual_mode in ("images", "hybrid") else {}),
                **({"allow_paid_video": True} if job.visual_mode == "hybrid" or job.time_lapse else {}),
                **({f"{job.format}_duration": job.duration_seconds}
                   if job.duration_seconds is not None else {}),
                **({"continuous_video": True,
                    "continuous_video_max_slowdown": job.continuous_video_max_slowdown}
                   if job.continuous_video else {}),
                **({"time_lapse": True, "audio_mode": job.audio_mode, "music_file": job.music_file}
                   if job.time_lapse else {}),
            )
        if isinstance(niche, StoryNiche):
            raise TypeError(f"Expected a data niche for {job.niche}.")
        return VideoPipeline(niche, run_settings).run(
            job.format, ai_video=job.visual_mode != "images", max_video_clips=job.max_video_clips,
            **({"visual_mode": job.visual_mode, "allow_paid_images": True, "max_images": job.max_images}
               if job.visual_mode in ("images", "hybrid") else {}),
            **({"allow_paid_video": True} if job.visual_mode == "hybrid" else {}),
            **({"chart_mode": job.chart_mode} if job.chart_mode else {}),
            **({"continuous_video": True,
                "continuous_video_max_slowdown": job.continuous_video_max_slowdown}
               if job.continuous_video else {}),
        )


class ScheduledVideoPublication:
    def __init__(
        self, job: ScheduleJob, settings: Settings, publisher: YouTubePublisher,
        path: Path, slot: datetime,
    ) -> None:
        self.job = job
        self.settings = settings
        self.publisher = publisher
        self.path = path
        self.slot = slot

    def generate_and_upload(self, channel_id: str, category_id: str) -> SlotState:
        job, settings, path = self.job, self.settings, self.path
        generation = ScheduledVideoGeneration(job, settings)
        generation.preflight()
        state = SlotState(
            job_id=job.id, niche=job.niche, channel_id=channel_id,
            config_hash=_config_hash(job), publish_at=self.slot, stage="generating",
        )
        _write_state(path, state)
        outputs = generation.generate()
        video = outputs["short" if job.format == "short" else "video"].resolve()
        state.video_path = str(video)
        state.stage = "validating"
        _write_state(path, state)
        validate_video_file(video)
        VideoValidator().validate(video)
        if job.continuous_video:
            VisualQualityGate().validate(video.parent / "visual_quality.json", video)
        title, description = _run_metadata(video.parent, job.niche)
        if job.music_credit is not None:
            description += f"\n\nMusic:\n{job.music_credit}"
        metadata = VideoMetadata(
            title=title, description=append_video_hashtags(job.niche, title, description),
            category_id=category_id,
            tags=job.tags, made_for_kids=job.made_for_kids, privacy="private",
            synthetic_media=True,
        )
        if job.captions != "none":
            validate_caption_file(video.parent / "subtitles.srt")
        if job.thumbnail:
            thumbnail = create_thumbnail(video.parent, job.format, video_path=video)
            validate_thumbnail_file(thumbnail)
            logger.info("Generated thumbnail: %s", thumbnail)
        state.stage = "uploading"
        _write_state(path, state)

        def record_progress(fraction: float, eta: float | None) -> None:
            state.upload_progress = UploadProgress(
                fraction=fraction, eta_seconds=eta, observed_at=datetime.now(UTC),
            )
            _write_state(path, state)

        result = self.publisher.create_video(video, metadata, on_progress=record_progress)
        video_id = result.get("id")
        if not isinstance(video_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", video_id):
            raise RuntimeError("YouTube returned an invalid video ID; check Studio before retrying.")
        state.video_id = video_id
        state.stage = "awaiting_review" if job.review_required else "uploaded"
        if settings.notifications_enabled:
            _add_notification(state, "uploaded")
        _write_state(path, state)
        logger.info("Uploaded privately: https://youtu.be/%s%s", video_id,
                    " (awaiting review)" if job.review_required else "")
        return state

    def schedule_uploaded(self, state: SlotState) -> None:
        job, settings, path, slot = self.job, self.settings, self.path, self.slot
        publisher = self.publisher
        if state.stage != "uploaded" or not state.video_id or not state.video_path:
            raise RuntimeError(f"Invalid upload state in {path}; inspect it before proceeding.")
        if job.review_required and (
            state.review_approved_at is None or state.review_approved_at.tzinfo is None
            or state.review_approved_at.utcoffset() is None
        ):
            raise RuntimeError(f"Explicit review approval is required for {path}.")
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
        if settings.notifications_enabled:
            _add_notification(state, "scheduled")
        _write_state(path, state)
        logger.info("Scheduled %s for %s", state.video_id, slot.astimezone(ZoneInfo(job.timezone)).isoformat())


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
            if reconcile_only and state is not None and not (
                state.stage == "scheduling"
                or (state.stage == "uploaded" and job.review_required and state.review_approved_at is not None)
            ):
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
                if state.stage == "validating":
                    raise RuntimeError(
                        f"Previous pre-upload validation or preparation stopped for {path}. "
                        f"Inspect the saved video at {state.video_path} before manual recovery."
                    )
                if state.stage == "awaiting_review":
                    if not job.review_required or state.review_approved_at is not None:
                        raise RuntimeError(f"Invalid review state for {path}; inspect it.")
                    logger.info("Slot %s is awaiting explicit review approval.", path)
                    return
            category_id = YouTubeCategories().category_for(job.niche)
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
                if settings.notifications_enabled:
                    _add_notification(state, "scheduled")
                _write_state(path, state)
                logger.info("Confirmed scheduled video %s", state.video_id)
                return
            publication = ScheduledVideoPublication(job, settings, publisher, path, slot)
            if state is None:
                state = publication.generate_and_upload(channel_id, category_id)
            if state.stage == "awaiting_review":
                return
            publication.schedule_uploaded(state)
        except Exception:
            if settings.notifications_enabled:
                try:
                    if path.is_file():
                        failed = SlotState.model_validate_json(path.read_text(encoding="utf-8"))
                        _add_notification(failed, "job_failed")
                        _write_state(path, failed)
                except (OSError, ValueError):
                    logger.error("Could not save failure notification for job %s.", job.id)
            raise
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


class ScheduledReview:
    def __init__(self, job: ScheduleJob, settings: Settings) -> None:
        self.job = job
        self.settings = settings

    def approve(self, day: date) -> None:
        job, settings = self.job, self.settings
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
                self._validate(state, path, day)
                state.review_approved_at = datetime.now(UTC)
                state.stage = "uploaded"
                _write_state(path, state)
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
        run_slot(job, state.publish_at, settings)

    def _validate(self, state: SlotState, path: Path, day: date) -> None:
        job, settings = self.job, self.settings
        if (not job.enabled or not job.review_required or state.stage != "awaiting_review"
                or state.review_approved_at is not None or not state.video_id or not state.video_path):
            raise ValueError(f"Slot {path} is not awaiting approval for an enabled review job.")
        if (state.job_id != job.id or state.niche != job.niche
                or state.channel_id != settings.require_youtube_channel_id(job.niche)
                or state.config_hash != _config_hash(job)):
            raise ValueError(f"Schedule configuration changed for unfinished slot {path}; inspect it.")
        if state.publish_at.tzinfo is None or state.publish_at.utcoffset() is None:
            raise ValueError("The scheduled publication time is invalid; the video remains private.")
        expected = _local_slot(datetime.combine(day, time.min), time.fromisoformat(job.time), ZoneInfo(job.timezone))
        if (WEEKDAYS[day.weekday()] not in job.days or state.publish_at.astimezone(UTC) != expected
                or state.publish_at <= datetime.now(UTC) + timedelta(minutes=1)):
            raise ValueError("The scheduled publication time is invalid or too close; the video remains private.")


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
        if state.stage != "scheduling" and not (
            state.stage == "uploaded" and job.review_required and state.review_approved_at is not None
        ):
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


