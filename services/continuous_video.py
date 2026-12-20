import json
import logging
import math
import os
import tempfile
from pathlib import Path

from config.settings import Settings
from core.interfaces import VideoGenerator
from core.models import VideoFormat
from services.video_assembler import FFmpegVideoAssembler
from services.video_generator import GeneratedVisuals, GeminiVideoGenerator, VideoGeneratorFactory
from services.video_budget import VideoBudgetExceeded

logger = logging.getLogger(__name__)


class ContinuousVideo:
    def __init__(
        self, settings: Settings, assembler: FFmpegVideoAssembler,
        generator: VideoGenerator | None,
    ) -> None:
        self.settings = settings
        self.assembler = assembler
        self.generator = generator

    def render(
        self, prompts: list[str], audio_files: list[Path], output_dir: Path,
        video_format: VideoFormat, short_index: int, max_video_clips: int,
    ) -> tuple[list[Path], Path | None]:
        duration = self.settings.gemini_video_duration_seconds
        if self.settings.video_provider != "gemini" or not 3 <= duration <= 10:
            raise ValueError("Continuous video requires Gemini and a clip duration of 3–10 seconds.")
        if not prompts or len(prompts) != len(audio_files) or any(not p.strip() for p in prompts):
            raise ValueError("Continuous video needs a visual prompt and narration for every scene.")
        if not 0 <= short_index < len(prompts):
            raise ValueError("Short highlight index is out of range.")
        durations = [self.assembler._media_duration(path) for path in audio_files]
        jobs = [(f"scene_{index:03d}", prompt, seconds, video_format == "short")
                for index, (prompt, seconds) in enumerate(zip(prompts, durations), 1)]
        if video_format == "all":
            jobs.append(("highlight", prompts[short_index], 45.0, True))
        turns_per_group = 30 // duration
        job_plan = []
        requests = 0
        billed_seconds_max = 0
        for name, prompt, seconds, vertical in jobs:
            turns = max(1, math.ceil(seconds / duration))
            groups = []
            while turns:
                count = min(turns, turns_per_group)
                groups.append(count)
                requests += count
                billed_seconds_max += duration * count * (count + 1) / 2
                turns -= count
            job_plan.append({
                "name": name, "prompt": prompt, "vertical": vertical,
                "groups": groups, "target_seconds": seconds,
            })
        GeneratedVisuals.validate_limit(requests, "short", max_video_clips)
        if self.settings.gemini_video_model == "gemini-omni-1.2-flash":
            estimated_min = requests * duration * 0.069504
            estimated_max = billed_seconds_max * 0.069504
            logger.warning(
                "Continuous video plans %d requests. Approximate 720p output cost: "
                "$%.2f–$%.2f at published $0.069504/sec; input, retries, pricing changes "
                "and actual billing are excluded. Check provider pricing.",
                requests, estimated_min, estimated_max,
            )
        else:
            logger.warning(
                "Continuous video plans %d requests; no cost estimate is available for model %s. "
                "Check provider pricing before proceeding.",
                requests, self.settings.gemini_video_model,
            )
        root = output_dir / "continuous_visuals"
        root.mkdir(parents=True, exist_ok=True)
        plan = {"version": 1, "duration": duration, "model": self.settings.gemini_video_model,
                "jobs": job_plan}
        plan_path = root / "plan.json"
        if plan_path.exists():
            if json.loads(plan_path.read_text(encoding="utf-8")) != plan:
                raise ValueError("Saved continuous video plan does not match this run.")
        else:
            if any(root.iterdir()):
                raise ValueError("Cannot resume continuous video without its saved plan.")
            self._write_json(plan_path, plan)

        missing = False
        for job in job_plan:
            for group_index, count in enumerate(job["groups"], 1):
                previous_id = None
                for turn in range(1, count + 1):
                    clip = root / f"{job['name']}_{group_index:03d}_{turn:02d}.mp4"
                    state = clip.with_suffix(".json")
                    if clip.with_suffix(".pending").exists():
                        raise ValueError(
                            f"A prior request for {clip} may have been billed. "
                            "Inspect the saved media and provider history before removing its pending marker."
                        )
                    if clip.exists() != state.exists():
                        raise ValueError(f"Incomplete saved video or interaction metadata: {clip}.")
                    if clip.exists():
                        if missing:
                            raise ValueError(f"Saved continuous video has a missing preceding turn: {clip}.")
                        saved = json.loads(state.read_text(encoding="utf-8"))
                        if not isinstance(saved, dict) or not isinstance(saved.get("id"), str) or not saved["id"]:
                            raise ValueError(f"Invalid saved interaction metadata: {state}.")
                        if saved.get("previous_id") != previous_id:
                            raise ValueError(f"Saved interaction chain does not match: {state}.")
                        self._validate_duration(clip, duration * turn)
                        previous_id = saved["id"]
                    else:
                        missing = True

        outputs = []
        provider = None
        previous_group: Path | None = None
        previous_vertical: bool | None = None
        for job in job_plan:
            groups = []
            for group_index, count in enumerate(job["groups"], 1):
                previous_id = None
                for turn in range(1, count + 1):
                    clip = root / f"{job['name']}_{group_index:03d}_{turn:02d}.mp4"
                    state = clip.with_suffix(".json")
                    if not clip.exists():
                        if provider is None:
                            provider = self.generator or VideoGeneratorFactory.create(self.settings)
                            if not isinstance(provider, GeminiVideoGenerator):
                                raise ValueError("Continuous video requires a Gemini video generator.")
                        prompt = job["prompt"] if turn == 1 else (
                            "Extend the previous video smoothly from its final frame. "
                            "Preserve the subject, environment, lighting, and camera style. "
                            f"Continue this scene: {job['prompt']}"
                        )
                        reference = None
                        if turn == 1 and previous_group is not None and previous_vertical == job["vertical"]:
                            reference = self._reference_frame(previous_group)
                        logger.info("Generating continuous video %s group %d turn %d/%d",
                                    job["name"], group_index, turn, count)
                        pending = clip.with_suffix(".pending")
                        self._write_json(pending, {"previous_id": previous_id})
                        try:
                            interaction_id = provider.generate_continuation(
                                prompt, clip, vertical=job["vertical"], previous_interaction_id=previous_id,
                                reference_image=reference, max_output_seconds=duration * turn,
                            )
                        except VideoBudgetExceeded:
                            pending.unlink()
                            raise
                        if not interaction_id:
                            raise RuntimeError(f"Gemini returned no interaction ID; inspect {clip} before retrying.")
                        self._write_json(state, {"id": interaction_id, "previous_id": previous_id})
                        self._validate_duration(clip, duration * turn)
                        pending.unlink()
                    previous_id = json.loads(state.read_text(encoding="utf-8"))["id"]
                groups.append(clip)
                previous_group = clip
                previous_vertical = job["vertical"]
            outputs.append(self._combine(
                groups, root / f"{job['name']}_combined.mp4", target_seconds=job["target_seconds"],
            ))
        return outputs[:len(prompts)], outputs[-1] if video_format == "all" else None

    def _reference_frame(self, clip: Path) -> Path:
        image = clip.with_suffix(".jpg")
        if image.exists():
            if image.stat().st_size == 0:
                raise ValueError(f"Saved reference image is empty: {image}.")
            return image
        with tempfile.TemporaryDirectory(prefix="frame-", dir=clip.parent) as tmp:
            frame = Path(tmp) / "frame.jpg"
            self.assembler._run([
                self.assembler.ffmpeg, "-hide_banner", "-loglevel", "error", "-nostats", "-y",
                "-sseof", "-0.2", "-i", str(clip), "-frames:v", "1", str(frame),
            ])
            if not frame.is_file() or frame.stat().st_size == 0:
                raise ValueError(f"Could not extract a reference frame from {clip}.")
            frame.replace(image)
        return image

    def _validate_duration(self, clip: Path, expected: int) -> None:
        actual = self.assembler._media_duration(clip)
        if not expected - 0.75 <= actual <= expected + 1:
            raise ValueError(
                f"Extended video {clip} is {actual:.2f}s; expected the full {expected}s sequence. "
                "Inspect it before retrying."
            )

    @staticmethod
    def _write_json(path: Path, data: dict) -> None:
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
                temporary = Path(file.name)
                json.dump(data, file, indent=2)
                file.flush()
                os.fsync(file.fileno())
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def _combine(
        self, groups: list[Path], destination: Path, *, target_seconds: float | None = None,
    ) -> Path:
        with tempfile.TemporaryDirectory(prefix="combine-", dir=destination.parent) as tmp:
            combined = Path(tmp) / "combined.mp4"
            command = [
                self.assembler.ffmpeg, "-hide_banner", "-loglevel", "error", "-nostats", "-y",
            ]
            filters = []
            elapsed = 0.0
            for index, group in enumerate(groups):
                command.extend(["-i", str(group)])
                length = self.assembler._media_duration(group)
                end = length if target_seconds is None else min(length, max(0.0, target_seconds - elapsed))
                fade_start = max(0.0, end - 0.25)
                filters.append(
                    f"[{index}:v]settb=AVTB,setpts=PTS-STARTPTS,"
                    f"fade=t=in:st=0:d=0.25,fade=t=out:st={fade_start:.3f}:d=0.25[v{index}]"
                )
                elapsed += length
            filters.append(
                "".join(f"[v{index}]" for index in range(len(groups)))
                + f"concat=n={len(groups)}:v=1:a=0[out]"
            )
            command.extend([
                "-filter_complex", ";".join(filters), "-map", "[out]", "-an", "-c:v", "libx264",
                "-preset", "veryfast", "-movflags", "+faststart", str(combined),
            ])
            self.assembler._run(command)
            combined.replace(destination)
        return destination
