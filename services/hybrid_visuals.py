import hashlib
import heapq
import json
import logging
import math
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

from config.settings import Settings
from core.interfaces import AdvancedVideoAssembler, ImageGenerator, VideoGenerator
from core.models import VideoFormat
from services.atomic_file import atomic_write
from services.image_generator import GeneratedImages
from services.paid_request import PaidRequestGuard
from services.prompt_factory import PromptFactory
from services.video_budget import VideoBudgetExceeded
from services.video_generator import GeneratedVisuals, VideoGeneratorFactory

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HybridShot:
    frames: int
    video: bool


@dataclass(frozen=True)
class HybridJob:
    name: str
    prompt: str
    video_prompt: str
    vertical: bool
    frames: int
    shots: list[HybridShot]


class HybridVisuals:
    def __init__(
        self, settings: Settings, assembler: AdvancedVideoAssembler, *,
        image_generator: ImageGenerator | None = None, video_generator: VideoGenerator | None = None,
    ) -> None:
        self.settings = settings
        self.assembler = assembler
        self.image_generator = image_generator
        self.video_generator = video_generator

    @staticmethod
    def plan(frames: list[int], max_clip_frames: int) -> list[list[tuple[int, bool]]]:
        if not frames or any(value < 1 for value in frames) or max_clip_frames < 1:
            raise ValueError("Hybrid planning requires positive scene and clip lengths.")
        capacities = [value // max_clip_frames for value in frames]
        available = sum(capacities)
        if not available:
            return [[(value, False)] for value in frames]
        target, remainder = divmod(sum(frames), 5 * max_clip_frames)
        count = min(available, max(1, target + (2 * remainder > 5 * max_clip_frames)))
        allocations = [0] * len(frames)
        candidates = [(-value, index) for index, value in enumerate(frames) if capacities[index]]
        heapq.heapify(candidates)
        for _ in range(count):
            _, index = heapq.heappop(candidates)
            allocations[index] += 1
            if allocations[index] < capacities[index]:
                heapq.heappush(candidates, (-frames[index] / (allocations[index] + 1), index))
        return [
            HybridVisuals._full_clip_shots(length, count, max_clip_frames)
            for length, count in zip(frames, allocations)
        ]

    @staticmethod
    def _full_clip_shots(frames: int, count: int, clip_frames: int) -> list[tuple[int, bool]]:
        remaining = frames - count * clip_frames
        if frames < 1 or count < 0 or clip_frames < 1 or remaining < 0:
            raise ValueError("Full hybrid clips must fit within their scene.")
        base, extra = divmod(remaining, count + 1)
        shots = []
        for index in range(count + 1):
            still = base + (index < extra)
            if still:
                shots.append((still, False))
            if index < count:
                shots.append((clip_frames, True))
        return shots

    @staticmethod
    def _opening_plan(frames: list[int], clip_frames: int, fps: int) -> list[list[tuple[int, bool]]]:
        if not frames or any(value < 1 for value in frames) or clip_frames < 1:
            raise ValueError("Hybrid planning requires positive scene and clip lengths.")
        capacities = [value // clip_frames for value in frames]
        start = 0
        opening = None
        for index, length in enumerate(frames):
            if start >= 3 * fps:
                break
            if capacities[index]:
                opening = index
                break
            start += length
        if opening is None:
            raise ValueError("No opening scene within 3 seconds can fit a full hybrid video clip.")
        target, remainder = divmod(sum(frames), 5 * clip_frames)
        count = min(sum(capacities), max(1, target + (2 * remainder > 5 * clip_frames)))
        allocations = [0] * len(frames)
        allocations[opening] = 1
        candidates = [
            (-value / (allocations[index] + 1), index)
            for index, value in enumerate(frames) if allocations[index] < capacities[index]
        ]
        heapq.heapify(candidates)
        for _ in range(count - 1):
            _, index = heapq.heappop(candidates)
            allocations[index] += 1
            if allocations[index] < capacities[index]:
                heapq.heappush(candidates, (-frames[index] / (allocations[index] + 1), index))
        plans = []
        for index, (length, count) in enumerate(zip(frames, allocations)):
            if index == opening:
                remainder_frames = length - clip_frames
                shots = [(clip_frames, True)]
                if remainder_frames:
                    shots.extend(HybridVisuals._full_clip_shots(remainder_frames, count - 1, clip_frames))
            else:
                shots = HybridVisuals._full_clip_shots(length, count, clip_frames)
            plans.append(shots)
        return plans

    @staticmethod
    def _legacy_plan(frames: list[int], max_clip_frames: int) -> list[list[tuple[int, bool]]]:
        if not frames or any(value < 1 for value in frames) or max_clip_frames < 1:
            raise ValueError("Hybrid planning requires positive scene and clip lengths.")
        total = sum(frames)
        if total < 5:
            raise ValueError("Hybrid output needs at least five frames to allocate a video share.")
        period = max_clip_frames * 5
        windows = []
        for start in range(0, total, period):
            span = min(period, total - start)
            moving = max(1, round(span / 5))
            offset = (span - moving) // 2
            windows.append((start + offset, start + offset + moving))
        jobs = []
        start = 0
        window_index = 0
        for count in frames:
            end = start + count
            shots = []
            position = start
            while window_index < len(windows) and windows[window_index][1] <= start:
                window_index += 1
            while window_index < len(windows) and windows[window_index][0] < end:
                left, right = windows[window_index]
                if position < left:
                    shots.append((min(left, end) - position, False))
                    position = min(left, end)
                if position < end and position < right:
                    next_position = min(right, end)
                    shots.append((next_position - position, True))
                    position = next_position
                if right > end:
                    break
                window_index += 1
            if position < end:
                shots.append((end - position, False))
            jobs.append(shots)
            start = end
        return jobs

    def render(
        self, prompts: list[str], audio_files: list[Path], output_dir: Path,
        video_format: VideoFormat, short_index: int, max_images: int, max_video_clips: int, *,
        allow_paid_images: bool, allow_paid_video: bool, flexible_duration: bool = False,
        short_duration: int | None = None, long_duration: int | None = None,
        image_prompts: list[str] | None = None,
    ) -> tuple[list[Path], Path | None]:
        if not allow_paid_images or not allow_paid_video:
            raise ValueError("Hybrid mode requires explicit consent for both image and video requests.")
        if self.settings.video_provider != "gemini":
            raise ValueError("Hybrid image-to-video generation requires the Gemini provider.")
        if not prompts or len(prompts) != len(audio_files) or any(not item.strip() for item in prompts):
            raise ValueError("Hybrid mode needs a prompt and narration for every scene.")
        if image_prompts is not None and (
            len(image_prompts) != len(prompts) or any(not item.strip() for item in image_prompts)
        ):
            raise ValueError("Hybrid image directions must match the scene count.")
        if not 0 <= short_index < len(prompts):
            raise ValueError("Short highlight index is out of range.")
        image_count = len(prompts) + (video_format == "all")
        if max_images < image_count:
            raise ValueError(f"This run needs {image_count} images, exceeding the limit of {max_images}.")
        durations, speed = self.assembler.validate_narration(
            audio_files, video_format, flexible_duration=flexible_duration,
            **({"short_duration": short_duration, "highlight_index": short_index}
               if short_duration is not None else {}),
            **({"long_duration": long_duration} if long_duration is not None else {}),
        )
        if len(durations) != len(prompts):
            raise ValueError("Hybrid narration durations must match the scene count.")
        original_durations = durations[:]
        if speed is not None:
            with tempfile.TemporaryDirectory(prefix="hybrid-audio-") as tmp:
                adjusted = []
                for index, audio in enumerate(audio_files):
                    path = Path(tmp) / f"audio_{index:03d}.wav"
                    self.assembler.adjust_narration(audio, path, speed)
                    adjusted.append(self.assembler.media_duration(path))
                durations = adjusted
        fps = self.settings.video_fps
        if any(not math.isfinite(value) or value <= 0 for value in durations + original_durations):
            raise ValueError("Hybrid mode requires finite positive narration durations.")
        root = output_dir / "hybrid_visuals"
        root.mkdir(parents=True, exist_ok=True)
        plan_path = root / "plan.json"
        plan_guard = PaidRequestGuard(root / "plan.pending")
        plan_guard.begin()
        try:
            saved = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.exists() else None
            if saved is not None and not isinstance(saved, dict):
                raise ValueError("Invalid saved hybrid plan.")
            version = saved.get("version") if saved is not None else 3
            if type(version) is not int or version not in (1, 2, 3):
                raise ValueError("Unknown saved hybrid plan version.")
            scene_frames = [math.ceil(value * fps) + 1 for value in durations]
            video_seconds = self.settings.gemini_video_duration_seconds
            if version == 3:
                if not 3 <= video_seconds <= 10:
                    raise ValueError("Hybrid opening clips require a configured duration of 3–10 seconds.")
                start = 0
                opening_seconds = None
                for frames in scene_frames:
                    if start >= 3 * fps:
                        break
                    available_seconds = (frames - 1) // fps
                    if available_seconds >= 3:
                        opening_seconds = available_seconds
                        break
                    start += frames
                if opening_seconds is None:
                    raise ValueError(
                        "No scene starting within the first 3 seconds can fit the minimum 3-second video. "
                        "Use a longer opening scene or a different visual mode."
                    )
                video_seconds = min(video_seconds, opening_seconds)
                if video_format == "all":
                    highlight_seconds = 45.0 if short_duration is None else original_durations[short_index]
                    video_seconds = min(video_seconds, math.ceil(highlight_seconds * fps) // fps)
                if video_seconds < 3:
                    raise ValueError(
                        "The Short highlight is under 3 seconds; a full hybrid opening clip cannot fit. "
                        "Use a longer highlight or a different visual mode."
                    )
                if video_seconds != self.settings.gemini_video_duration_seconds:
                    logger.warning("Using %d-second hybrid clips so the opening clip fits in full.", video_seconds)
            planner = (self._legacy_plan if version == 1 else self.plan if version == 2
                       else lambda frames, length: self._opening_plan(frames, length, fps))
            plans = planner(scene_frames, video_seconds * fps)
            jobs: list[HybridJob] = []
            for index, (prompt, frames, shots) in enumerate(zip(prompts, scene_frames, plans), 1):
                jobs.append(HybridJob(
                    name=f"scene_{index:03d}", prompt=prompt,
                    video_prompt=PromptFactory.build_video_reference_prompt(prompt),
                    vertical=video_format == "short", frames=frames,
                    shots=[HybridShot(count, video) for count, video in shots],
                ))
            if video_format == "all":
                seconds = 45.0 if short_duration is None else original_durations[short_index]
                frames = math.ceil(seconds * fps) + 1
                jobs.append(HybridJob(
                    name="highlight", prompt=prompts[short_index],
                    video_prompt=PromptFactory.build_video_reference_prompt(prompts[short_index]),
                    vertical=True, frames=frames,
                    shots=[HybridShot(count, video)
                           for count, video in planner([frames], video_seconds * fps)[0]],
                ))
            requests = sum(shot.video for job in jobs for shot in job.shots)
            GeneratedVisuals.validate_limit(requests, "short", max_video_clips)
            image_template = PromptFactory.build_scene_image_prompt("")
            plan = {
                "version": version, "fps": fps, "video_model": self.settings.gemini_video_model,
                "video_provider": self.settings.video_provider,
                "video_seconds": video_seconds,
                "image_model": self.settings.gemini_scene_image_model,
                "image_template": image_template,
                "audio_sha256": [hashlib.sha256(path.read_bytes()).hexdigest() for path in audio_files],
                "short_duration": short_duration, "long_duration": long_duration,
                "jobs": [asdict(job) for job in jobs],
            }
            if image_prompts is not None:
                plan["image_prompts"] = image_prompts
            if plan_path.exists():
                if saved != plan:
                    raise ValueError("Saved hybrid plan does not match this run.")
            else:
                if any(path != plan_guard.marker for path in root.iterdir()):
                    raise ValueError("Cannot resume hybrid visuals without their saved plan.")
                atomic_write(plan_path, json.dumps(plan, indent=2).encode("utf-8"))
        finally:
            plan_guard.complete()
        if not any(shot.video for job in jobs[:len(prompts)] for shot in job.shots):
            logger.warning("No full video clip fits the main output; it will use still images only.")
        if video_format == "all" and not any(shot.video for shot in jobs[-1].shots):
            logger.warning("No full video clip fits the Short highlight; it will use a still image only.")
        logger.warning(
            "Hybrid plan: %d image requests and %d video requests, up to %d requested video seconds. "
            "Image charges are separate from the video budget; check provider pricing.",
            image_count, requests, requests * video_seconds,
        )
        if self.settings.video_price_per_second_usd is not None:
            estimate = self.settings.video_price_per_second_usd * (
                requests * video_seconds
            )
            logger.warning(
                "Plan-wide video output estimate at the configured rate: $%.2f; "
                "excludes image and input charges and may include already saved clips.", estimate,
            )
        for job in jobs:
            for index, shot in enumerate(job.shots, 1):
                if not shot.video:
                    continue
                path = root / f"{job.name}_{index:03d}.mp4"
                PaidRequestGuard(path.with_suffix(".pending")).ensure_clear()
                record = path.with_suffix(".json")
                requested = path.with_suffix(".requested")
                if requested.exists() and not path.exists():
                    raise ValueError(f"A previously requested hybrid video is missing: {path}. Inspect billing before retrying.")
                if path.exists() != record.exists():
                    raise ValueError(f"Incomplete saved hybrid video or metadata: {path}.")
                if path.exists():
                    image = output_dir / "scene_images" / f"{job.name}.png"
                    if not image.is_file():
                        raise ValueError(f"A hybrid video's reference image is missing: {image}.")
                    self._validate_record(path, hashlib.sha256(image.read_bytes()).hexdigest(), shot.frames, fps)
                    if not requested.exists():
                        atomic_write(requested, b"{}")
        images, short_image = GeneratedImages(self.settings, self.image_generator).render(
            image_prompts if image_prompts is not None else prompts,
            output_dir, video_format, short_index, max_images, allow_paid_images=True,
            expected_template=image_template,
        )
        references = [*images, *([short_image] if short_image is not None else [])]
        outputs = []
        video_generator = self.video_generator
        for job, image in zip(jobs, references):
            reference_hash = hashlib.sha256(image.read_bytes()).hexdigest()
            sources = []
            for index, shot in enumerate(job.shots, 1):
                if not shot.video:
                    sources.append((image, shot.frames))
                    continue
                path = root / f"{job.name}_{index:03d}.mp4"
                record = path.with_suffix(".json")
                if not path.exists():
                    if video_generator is None:
                        video_settings = self.settings.model_copy(update={"gemini_video_duration_seconds": video_seconds})
                        video_generator = VideoGeneratorFactory.create(video_settings)
                    guard = PaidRequestGuard(path.with_suffix(".pending"))
                    guard.begin()
                    if path.exists():
                        self._validate_record(path, reference_hash, shot.frames, fps)
                        guard.complete()
                    else:
                        PaidRequestGuard(path.with_suffix(".requested")).begin()
                        try:
                            video_generator.generate_from_image(
                                job.video_prompt, image, path, vertical=job.vertical,
                            )
                        except VideoBudgetExceeded:
                            path.with_suffix(".requested").unlink()
                            guard.complete()
                            raise
                        self._validate_clip(path, shot.frames, fps)
                        atomic_write(record, json.dumps({
                            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                            "reference_sha256": reference_hash,
                        }, indent=2).encode("utf-8"))
                        guard.complete()
                self._validate_record(path, reference_hash, shot.frames, fps)
                sources.append((path, shot.frames))
            destination = root / f"assembled_{job.name}.mp4"
            with tempfile.TemporaryDirectory(prefix="hybrid-render-", dir=root) as temporary:
                tmp = Path(temporary)
                clips = []
                for index, (source, frames) in enumerate(sources, 1):
                    clip = tmp / f"shot_{index:03d}.mp4"
                    self.assembler.encode_hybrid_shot(source, clip, frames, fps, vertical=job.vertical)
                    self._validate_clip(clip, frames, fps)
                    clips.append(clip)
                rendered = tmp / "assembled.mp4"
                self.assembler.concatenate_storyboard_shots(clips, rendered, tmp / "concat.txt")
                self._validate_clip(rendered, job.frames, fps)
                rendered.replace(destination)
            outputs.append(destination)
        return outputs[:len(prompts)], outputs[-1] if video_format == "all" else None

    def _validate_clip(self, path: Path, frames: int, fps: int) -> None:
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Hybrid video is missing or empty: {path}.")
        duration = self.assembler.media_duration(path)
        if not math.isfinite(duration) or duration + 0.001 < frames / fps:
            raise ValueError(f"Hybrid video is too short for its planned shot: {path}.")

    def _validate_record(self, path: Path, reference_hash: str, frames: int, fps: int) -> None:
        self._validate_clip(path, frames, fps)
        record = path.with_suffix(".json")
        if not record.is_file() or json.loads(record.read_text(encoding="utf-8")) != {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "reference_sha256": reference_hash,
        }:
            raise ValueError(f"Saved hybrid video or reference does not match its metadata: {path}.")
