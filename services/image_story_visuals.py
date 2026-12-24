import json
import math
import tempfile
from pathlib import Path

from config.settings import Settings
from core.interfaces import AdvancedVideoAssembler, ImageGenerator
from core.models import VideoFormat
from services.atomic_file import atomic_write
from services.image_generator import GeneratedImages
from services.story_provenance import file_sha256


class ImageStoryVisuals:
    def __init__(
        self, settings: Settings, assembler: AdvancedVideoAssembler,
        generator: ImageGenerator | None = None,
    ) -> None:
        self.settings = settings
        self.assembler = assembler
        self.generator = generator

    def render(
        self, prompts: list[str], audio: list[Path], output_dir: Path,
        video_format: VideoFormat, short_index: int, max_images: int, *,
        allow_paid_images: bool, flexible_duration: bool = False,
        short_duration: int | None = None, long_duration: int | None = None,
    ) -> tuple[list[Path], Path | None]:
        if not allow_paid_images:
            raise ValueError("Image generation is billable and requires explicit consent.")
        if max_images < 1:
            raise ValueError("The maximum image count must be positive.")
        if not prompts or len(prompts) != len(audio) or not 0 <= short_index < len(prompts):
            raise ValueError("Image sequences require matching scenes, narration and a valid highlight.")
        durations, speed = self.assembler.validate_narration(
            audio, video_format, flexible_duration=flexible_duration,
            **({"short_duration": short_duration, "highlight_index": short_index}
               if short_duration is not None else {}),
            **({"long_duration": long_duration} if long_duration is not None else {}),
        )
        if len(durations) != len(prompts):
            raise ValueError("Image narration durations must match the scene count.")
        original_durations = durations[:]
        if speed is not None:
            with tempfile.TemporaryDirectory(prefix="image-story-audio-") as directory:
                adjusted = []
                for index, source in enumerate(audio):
                    path = Path(directory) / f"audio_{index + 1:03d}.wav"
                    self.assembler.adjust_narration(source, path, speed)
                    adjusted.append(self.assembler.media_duration(path))
                durations = adjusted
        if any(not math.isfinite(value) or value <= 0 for value in durations + original_durations):
            raise ValueError("Image sequences require finite positive narration durations.")
        fps = self.settings.video_fps

        def shot_frames(seconds: float) -> list[int]:
            frames = math.ceil(seconds * fps) + 1
            count = math.ceil(frames / (10 * fps))
            base, extra = divmod(frames, count)
            return [base + int(index < extra) for index in range(count)]

        scenes = [shot_frames(seconds) for seconds in durations]
        highlight = []
        if video_format == "all":
            seconds = 45.0 if short_duration is None else original_durations[short_index]
            highlight = shot_frames(seconds)
        total = sum(map(len, scenes)) + len(highlight)
        if total > max_images:
            raise ValueError(f"This run needs {total} generated images, exceeding the limit of {max_images}.")
        plan = {
            "version": 1, "fps": fps, "format": video_format, "short_index": short_index,
            "audio_sha256": [file_sha256(path) for path in audio],
            "speed": speed, "scenes": scenes, "highlight": highlight,
        }
        root = output_dir / "image_story"
        plan_path = root / "plan.json"
        if plan_path.exists():
            if json.loads(plan_path.read_text(encoding="utf-8")) != plan:
                raise ValueError("Saved image shot plan does not match this run.")
        else:
            if (root.exists() and any(root.iterdir())) or (output_dir / "scene_images").exists():
                raise ValueError("Cannot resume image shots without their saved plan.")
            root.mkdir(parents=True, exist_ok=True)
            atomic_write(plan_path, json.dumps(plan, indent=2).encode("utf-8"))
        images, short_images = GeneratedImages(self.settings, self.generator).render_sequences(
            prompts, output_dir, video_format, short_index, [len(item) for item in scenes],
            len(highlight), max_images, allow_paid_images=True,
        )
        if (len(images) != len(scenes)
                or any(len(paths) != len(frames) for paths, frames in zip(images, scenes))
                or len(short_images) != len(highlight)):
            raise ValueError("Generated images do not match the saved shot plan.")

        def montage(name: str, paths: list[Path], lengths: list[int], vertical: bool) -> Path:
            if len(paths) == 1:
                return paths[0]
            destination = root / f"assembled_{name}.mp4"
            with tempfile.TemporaryDirectory(prefix="shots-", dir=root) as directory:
                temporary = Path(directory)
                clips = []
                for index, (source, frames) in enumerate(zip(paths, lengths), 1):
                    clip = temporary / f"shot_{index:03d}.mp4"
                    self.assembler.encode_hybrid_shot(source, clip, frames, fps, vertical=vertical)
                    clips.append(clip)
                result = temporary / "assembled.mp4"
                self.assembler.concatenate_storyboard_shots(clips, result, temporary / "concat.txt")
                if not result.is_file() or self.assembler.media_duration(result) + 0.001 < sum(lengths) / fps:
                    raise ValueError(f"Image montage is too short for its shot plan: {name}.")
                result.replace(destination)
            return destination

        clips = [
            montage(f"scene_{index:03d}", paths, frames, video_format == "short")
            for index, (paths, frames) in enumerate(zip(images, scenes), 1)
        ]
        short_clip = montage("highlight", short_images, highlight, True) if highlight else None
        return clips, short_clip
