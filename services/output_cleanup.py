import fcntl
import os
import re
import stat
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import IO, Callable

from config.settings import Settings
from niches.factory import NicheFactory
from services.schedule_state import SlotState
from services.youtube_publisher import YouTubePublisher

UTC = timezone.utc
JOB_ID = re.compile(r"[a-z][a-z0-9_]{0,63}")
SLOT_FILE = re.compile(r"\d{4}-\d{2}-\d{2}\.json")
RUN_NAME = re.compile(r"\d{8}T\d{12}Z")
REWRITE = re.compile(r"rewrite_0[12]")
SCENE_AUDIO = re.compile(r"scene_\d{2,}\.mp3")
SCENE_CHART = re.compile(r"scene_\d{2,}\.png")
SCENE_VISUAL = re.compile(r"scene_\d{2,}\.(?:jpg|mp4)")
STORYBOARD_VISUAL = re.compile(r"(?:shot_\d{4,}\.(?:jpg|mp4)|character_[a-z][a-z0-9_-]{0,63}\.jpg)")
DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


@dataclass(frozen=True)
class Candidate:
    record: Path
    state: SlotState
    parts: tuple[str, ...]


@dataclass(frozen=True)
class FileEntry:
    directory: int
    name: str
    display_path: Path
    size: int
    device: int
    inode: int
    modified_ns: int


def _read_state(path: Path) -> SlotState:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "r", encoding="utf-8") as file:
        if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
            raise ValueError(f"Invalid scheduler state file: {path}")
        return SlotState.model_validate_json(file.read())


def _overlap(first: Path, second: Path) -> bool:
    return first == second or first in second.parents or second in first.parents


def _output_root(settings: Settings) -> Path:
    root = settings.output_base_dir.resolve(strict=True)
    if not root.is_dir() or root == Path(root.anchor):
        raise ValueError(f"Unsafe output directory: {root}")
    protected_paths = (
        settings.state_dir, settings.youtube_token_dir, settings.youtube_client_secrets_file,
        Path(os.environ.get("DATAVIZ_ENV_FILE", ".env")),
    )
    for protected in protected_paths:
        if _overlap(root, protected.resolve()):
            raise ValueError(f"Output directory overlaps protected state or secrets: {root}")
    return root


def _run_parts(root: Path, state: SlotState) -> tuple[str, ...]:
    if not state.video_path:
        raise ValueError("Slot has no recorded video path")
    video = Path(state.video_path)
    if not video.is_absolute() or ".." in video.parts:
        raise ValueError("Recorded video path must be absolute and contain no '..'")
    try:
        parts = video.relative_to(root).parts
    except ValueError as error:
        raise ValueError("Recorded video path is outside the configured output directory") from error
    if (
        state.niche not in NicheFactory.names()
        or len(parts) not in (3, 4)
        or parts[0] != state.niche
        or not RUN_NAME.fullmatch(parts[1])
        or parts[-1] not in ("final_short.mp4", "final_longform.mp4")
        or (len(parts) == 4 and not REWRITE.fullmatch(parts[2]))
    ):
        raise ValueError("Recorded video path does not match a scheduler run")
    return parts


def _records(settings: Settings, root: Path) -> list[Candidate]:
    base = settings.state_dir / "scheduled_uploads"
    if not base.exists():
        return []
    if base.is_symlink() or not base.is_dir():
        raise ValueError(f"Invalid scheduler state directory: {base}")
    result = []
    for directory in sorted(base.iterdir()):
        if directory.is_symlink():
            raise ValueError(f"Refusing symlink in scheduler state: {directory}")
        if not directory.is_dir() or not JOB_ID.fullmatch(directory.name):
            continue
        for path in sorted(directory.iterdir()):
            if not SLOT_FILE.fullmatch(path.name):
                continue
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Invalid scheduler state file: {path}")
            state = _read_state(path)
            if state.job_id != directory.name:
                raise ValueError(f"Job ID does not match scheduler state directory: {path}")
            if state.video_path:
                try:
                    parts = _run_parts(root, state)
                except ValueError as error:
                    print(f"SKIP {path}: {error}")
                    continue
                result.append(Candidate(path, state, parts))
            else:
                print(f"SKIP {path}: slot has no recorded video path")
    return result


def _lock(stack: ExitStack, path: Path) -> bool:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return False
    handle: IO[bytes] = stack.enter_context(os.fdopen(fd, "rb"))
    if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
        raise ValueError(f"Invalid lock file: {path}")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def _open_directory(stack: ExitStack, parent: int, name: str, *, optional: bool = False) -> int | None:
    try:
        fd = os.open(name, DIRECTORY_FLAGS, dir_fd=parent)
    except FileNotFoundError:
        if optional:
            return None
        raise
    stack.callback(os.close, fd)
    return fd


def _collect_files(stack: ExitStack, root: Path, candidate: Candidate) -> tuple[list[FileEntry], bool]:
    root_fd = os.open(root, DIRECTORY_FLAGS)
    stack.callback(os.close, root_fd)
    niche_fd = _open_directory(stack, root_fd, candidate.parts[0])
    assert niche_fd is not None
    run_fd = _open_directory(stack, niche_fd, candidate.parts[1])
    assert run_fd is not None
    run_dir = root / candidate.parts[0] / candidate.parts[1]
    folders = [(run_fd, run_dir)]
    rewrites = ("rewrite_01", "rewrite_02")
    if len(candidate.parts) == 4:
        rewrites = rewrites[:int(candidate.parts[2][-2:])]
    else:
        rewrites = ()
    for name in rewrites:
        fd = _open_directory(stack, run_fd, name, optional=True)
        if fd is not None:
            folders.append((fd, run_dir / name))

    recorded = next(
        (fd for fd, directory in folders if tuple(directory.relative_to(root).parts) == candidate.parts[:-1]),
        None,
    )
    if recorded is None:
        raise ValueError(f"Recorded run directory is missing: {candidate.record}")
    marker_names = []
    for name in ("dataset_summary.json", "story_context.json"):
        try:
            info = os.stat(name, dir_fd=recorded, follow_symlinks=False)
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"Invalid run metadata file: {name}")
        marker_names.append(name)
    if len(marker_names) != 1:
        raise ValueError(f"Run must contain exactly one dataset or story metadata file: {candidate.record}")

    entries: list[FileEntry] = []

    def collect(fd: int, directory: Path, pattern: re.Pattern[str]) -> None:
        for name in sorted(os.listdir(fd)):
            if not pattern.fullmatch(name):
                continue
            info = os.stat(name, dir_fd=fd, follow_symlinks=False)
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f"Refusing non-regular generated file: {directory / name}")
            entries.append(FileEntry(
                fd, name, directory / name, info.st_size, info.st_dev, info.st_ino, info.st_mtime_ns,
            ))

    for fd, directory in folders:
        if tuple(directory.relative_to(root).parts) == candidate.parts[:-1]:
            collect(fd, directory, re.compile(re.escape(candidate.parts[-1])))
        for name, pattern in (("audio", SCENE_AUDIO), ("charts", SCENE_CHART),
                              ("hybrid_charts", SCENE_CHART), ("visuals", SCENE_VISUAL),
                              ("storyboard_media", STORYBOARD_VISUAL)):
            child_fd = _open_directory(stack, fd, name, optional=True)
            if child_fd is not None:
                collect(child_fd, directory / name, pattern)
    return entries, marker_names[0] == "story_context.json"


def _publication_time(video: dict, video_id: str) -> datetime | None:
    if video.get("id") != video_id or video.get("status", {}).get("privacyStatus") != "public":
        return None
    value = video.get("snippet", {}).get("publishedAt")
    if not isinstance(value, str):
        return None
    try:
        published = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if published.tzinfo is None or published.utcoffset() is None:
        return None
    return published.astimezone(UTC)


def _authorize_publisher(settings: Settings, niche: str) -> YouTubePublisher:
    return YouTubePublisher.authorize(settings, niche, allow_interactive=False)


class OutputCleanupService:
    def __init__(
        self, settings: Settings, *,
        publisher_factory: Callable[[Settings, str], YouTubePublisher] = _authorize_publisher,
    ) -> None:
        self.settings = settings
        self.publisher_factory = publisher_factory

    def run(self, *, retention_days: int, apply: bool = False, now: datetime | None = None) -> None:
        if type(retention_days) is not int or retention_days < 0:
            raise ValueError("Retention days must be nonnegative.")
        if type(apply) is not bool:
            raise ValueError("Apply must be a boolean.")
        now = now or datetime.now(UTC)
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("Current time must include a timezone.")
        try:
            cutoff = now.astimezone(UTC) - timedelta(days=retention_days)
        except OverflowError as error:
            raise ValueError("Retention days exceed the supported date range.") from error
        settings = self.settings
        root = _output_root(settings)
        records = _records(settings, root)
        counts: dict[tuple[str, str], int] = {}
        for candidate in records:
            key = candidate.parts[:2]
            counts[key] = counts.get(key, 0) + 1
        publishers: dict[str, YouTubePublisher] = {}
        total_files = total_bytes = 0
        for candidate in records:
            state = candidate.state
            if state.stage != "scheduled":
                print(f"SKIP {candidate.record}: slot is {state.stage}")
                continue
            if counts[candidate.parts[:2]] != 1:
                print(f"SKIP {candidate.record}: run is referenced by multiple slots")
                continue
            if not state.video_id or not re.fullmatch(r"[A-Za-z0-9_-]+", state.video_id):
                print(f"SKIP {candidate.record}: missing or invalid video ID")
                continue
            if state.publish_at.tzinfo is None or state.publish_at.utcoffset() is None:
                print(f"SKIP {candidate.record}: scheduled time has no timezone")
                continue
            if state.publish_at.astimezone(UTC) > cutoff:
                print(f"SKIP {candidate.record}: scheduled time is within retention period")
                continue
            with ExitStack() as stack:
                if not _lock(stack, candidate.record.parent / "job.lock"):
                    print(f"SKIP {candidate.record}: job lock is held or missing")
                    continue
                current = _read_state(candidate.record)
                if current != state:
                    print(f"SKIP {candidate.record}: slot changed")
                    continue
                lock_paths = [
                    settings.state_dir / f"{state.niche}.lock",
                    settings.state_dir / f"{state.niche}_story.lock",
                ]
                existing_locks = [path for path in lock_paths if path.exists()]
                if not existing_locks or any(not _lock(stack, path) for path in existing_locks):
                    print(f"SKIP {candidate.record}: pipeline lock is held or missing")
                    continue
                if settings.require_youtube_channel_id(state.niche) != state.channel_id:
                    print(f"SKIP {candidate.record}: configured channel does not match slot")
                    continue
                if state.niche not in publishers:
                    publishers[state.niche] = self.publisher_factory(settings, state.niche)
                video = publishers[state.niche].get_video(state.video_id)
                published = _publication_time(video, state.video_id)
                if published is None or published > cutoff:
                    print(f"SKIP {candidate.record}: public publication date is unavailable or within retention")
                    continue
                try:
                    files, is_story = _collect_files(stack, root, candidate)
                except FileNotFoundError:
                    print(f"SKIP {candidate.record}: recorded run directory no longer exists")
                    continue
                required_lock = settings.state_dir / f"{state.niche}{'_story' if is_story else ''}.lock"
                if required_lock not in existing_locks:
                    print(f"SKIP {candidate.record}: required pipeline lock is missing")
                    continue
                for entry in files:
                    if apply:
                        current_file = os.stat(entry.name, dir_fd=entry.directory, follow_symlinks=False)
                        if (not stat.S_ISREG(current_file.st_mode)
                                or (current_file.st_dev, current_file.st_ino, current_file.st_size,
                                    current_file.st_mtime_ns)
                                != (entry.device, entry.inode, entry.size, entry.modified_ns)):
                            raise RuntimeError(f"File changed before deletion: {entry.display_path}")
                        os.unlink(entry.name, dir_fd=entry.directory)
                    print(f'{"DELETED" if apply else "PREVIEW"} {entry.display_path} ({entry.size} bytes)', flush=True)
                    total_files += 1
                    total_bytes += entry.size
        print(f'{"Deleted" if apply else "Would delete"} {total_files} files ({total_bytes} bytes).')
