import base64
import binascii
import logging
from pathlib import Path
from typing import Any, Callable

from google import genai

from config.settings import Settings
from core.interfaces import VideoGenerator
from core.models import VideoFormat
from services.paid_request import PaidRequestGuard
from services.prompt_factory import PromptFactory
from services.video_budget import VideoBudgetExceeded, reserve_video_cost

logger = logging.getLogger(__name__)


class GeminiVideoGenerator(VideoGenerator):
    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self.model = settings.gemini_video_model
        self.duration = settings.gemini_video_duration_seconds
        self.settings = settings
        self.client = client if client is not None else genai.Client(
            api_key=settings.require_gemini_video_api_key(),
            http_options={"api_version": "v1beta"},
        )

    def generate(self, prompt: str, destination: Path, *, vertical: bool) -> Path:
        self.generate_continuation(prompt, destination, vertical=vertical)
        return destination

    def generate_from_image(self, prompt: str, image: Path, destination: Path, *, vertical: bool) -> Path:
        self.generate_continuation(
            prompt, destination, vertical=vertical, reference_image=image, _reference_prompt=prompt,
        )
        return destination

    def generate_continuation(
        self, prompt: str, destination: Path, *, vertical: bool,
        previous_interaction_id: str | None = None,
        reference_image: Path | None = None,
        character_references: list[tuple[str, Path]] | None = None,
        max_output_seconds: int | None = None,
        _reference_prompt: str | None = None,
    ) -> str:
        if not prompt.strip():
            raise ValueError("A visual prompt is required.")
        if previous_interaction_id is not None and (reference_image is not None or character_references):
            raise ValueError("A continuation cannot also start with a reference image.")
        if reference_image is not None and character_references:
            raise ValueError("A frame reference cannot also use character references.")
        if _reference_prompt is not None and reference_image is None:
            raise ValueError("A prepared reference prompt requires an image.")
        if character_references and (len(character_references) > 6 or self.model != "gemini-omni-1.2-flash"):
            raise ValueError("Character references require Gemini Omni 1.2 Flash and at most six images.")
        request_input: Any = prompt
        if reference_image is not None:
            image = reference_image.read_bytes()
            if not image:
                raise ValueError(f"Reference image is empty: {reference_image}.")
            mime_type = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}.get(
                reference_image.suffix.lower()
            )
            if mime_type is None:
                raise ValueError("Reference images must be PNG or JPEG files.")
            request_input = [
                {"type": "image", "data": base64.b64encode(image).decode("ascii"),
                 "mime_type": mime_type},
                {"type": "text", "text": (
                    _reference_prompt if _reference_prompt is not None
                    else PromptFactory.build_video_reference_prompt(prompt)
                )},
            ]
        elif character_references:
            request_input = []
            for character_id, path in character_references:
                image = path.read_bytes()
                if not image:
                    raise ValueError(f"Character reference image is empty: {path}.")
                request_input.extend([
                    {"type": "text", "text": f"Appearance reference for character {character_id}:"},
                    {"type": "image", "data": base64.b64encode(image).decode("ascii"),
                     "mime_type": "image/jpeg"},
                ])
            request_input.append({
                "type": "text",
                "text": "Use the reference images to maintain each named character's appearance. "
                        "Generate the following new scene as moving video: " + prompt,
            })
        kwargs: dict[str, Any] = {}
        if previous_interaction_id is not None:
            kwargs["previous_interaction_id"] = previous_interaction_id
        limit = self.settings.video_monthly_budget_usd
        price = self.settings.video_price_per_second_usd
        if limit is not None and price is not None:
            if previous_interaction_id is not None and max_output_seconds is None:
                raise ValueError("A budgeted extension requires its maximum cumulative output duration.")
            seconds = max_output_seconds if max_output_seconds is not None else self.duration
            if seconds < self.duration:
                raise ValueError("Budgeted output duration cannot be shorter than the requested duration.")
            reserve_video_cost(self.settings.state_dir, model=self.model, seconds=seconds, price=price, limit=limit)
        interaction = self.client.interactions.create(
            model=self.model,
            input=request_input,
            response_format={
                "type": "video", "duration": f"{self.duration}s",
                "aspect_ratio": "9:16" if vertical else "16:9",
            },
            **kwargs,
        )
        video = getattr(interaction, "output_video", None)
        data = getattr(video, "data", None)
        if not data:
            raise RuntimeError("Gemini returned no generated video.")
        try:
            content = base64.b64decode(data, validate=True)
        except (binascii.Error, ValueError) as error:
            raise RuntimeError("Gemini returned invalid video data.") from error
        if len(content) < 12 or content[4:8] != b"ftyp":
            raise RuntimeError("Gemini returned invalid MP4 content.")
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".tmp")
        try:
            temporary.write_bytes(content)
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
        interaction_id = getattr(interaction, "id", None)
        if previous_interaction_id is not None and not interaction_id:
            raise RuntimeError("Gemini returned no interaction ID for the video extension.")
        return interaction_id or ""


class VideoGeneratorFactory:
    _providers = {"gemini": GeminiVideoGenerator}

    @classmethod
    def create(cls, settings: Settings) -> VideoGenerator:
        try:
            provider = cls._providers[settings.video_provider]
        except KeyError as error:
            raise ValueError(f"Unknown video provider: {settings.video_provider}") from error
        return provider(settings)


class GeneratedVisuals:
    def __init__(self, settings: Settings, generator: VideoGenerator | None = None) -> None:
        self.settings = settings
        self.generator = generator

    @staticmethod
    def validate_limit(scene_count: int, video_format: VideoFormat, max_video_clips: int) -> None:
        if max_video_clips < 1:
            raise ValueError("The maximum video clip count must be positive.")
        clip_count = scene_count + (video_format == "all")
        if clip_count > max_video_clips:
            raise ValueError(
                f"This run needs {clip_count} generated clips, exceeding the "
                f"limit of {max_video_clips}. Resume with a larger --max-video-clips."
            )

    def render(
        self, prompts: list[str], output_dir: Path, video_format: VideoFormat,
        short_index: int, max_video_clips: int,
    ) -> tuple[list[Path], Path | None]:
        self.validate_limit(len(prompts), video_format, max_video_clips)
        if not prompts or any(not prompt.strip() for prompt in prompts):
            raise ValueError("Every scene must have a visual prompt.")
        if not 0 <= short_index < len(prompts):
            raise ValueError("Short highlight index is out of range.")
        clips = [output_dir / "visuals" / f"scene_{index:02d}.mp4"
                 for index in range(1, len(prompts) + 1)]
        short_clip = output_dir / "visuals" / "short.mp4" if video_format == "all" else None
        jobs = [(path, prompt, video_format == "short")
                for path, prompt in zip(clips, prompts)]
        if short_clip is not None:
            jobs.append((short_clip, prompts[short_index], True))
        self._render_jobs(jobs)
        return clips, short_clip

    def render_native(
        self, prompts: list[str], highlights: list[str], output_dir: Path,
        video_format: VideoFormat, max_video_clips: int,
        validate_clip: Callable[[Path], None],
    ) -> tuple[list[Path], list[Path]]:
        self.validate_limit(len(prompts) + len(highlights), "short", max_video_clips)
        if not prompts or any(not prompt.strip() for prompt in prompts + highlights):
            raise ValueError("Every native-audio clip must have a prompt.")
        clips = [output_dir / "visuals" / f"scene_{index:03d}.mp4"
                 for index in range(1, len(prompts) + 1)]
        short_clips = [output_dir / "visuals" / f"highlight_{index:03d}.mp4"
                       for index in range(1, len(highlights) + 1)]
        jobs = [(path, prompt, video_format == "short")
                for path, prompt in zip(clips, prompts)]
        jobs.extend((path, prompt, True) for path, prompt in zip(short_clips, highlights))
        self._render_jobs(jobs, validate_clip=validate_clip)
        return clips, short_clips

    def _render_jobs(
        self, jobs: list[tuple[Path, str, bool]], *,
        validate_clip: Callable[[Path], None] | None = None,
    ) -> None:
        for path, _, _ in jobs:
            PaidRequestGuard(path.with_suffix(".pending")).ensure_clear()
            if path.is_file() and path.stat().st_size == 0:
                raise ValueError(f"Saved video clip is empty: {path}. Inspect it before retrying.")
            if path.is_file() and validate_clip is not None:
                validate_clip(path)
        missing = [job for job in jobs if not job[0].is_file()]
        generator = None
        index = 0
        for path, prompt, vertical in jobs:
            if not path.is_file():
                if generator is None:
                    generator = self.generator or VideoGeneratorFactory.create(self.settings)
                index += 1
                logger.info("Generating video clip %d/%d: %s", index, len(missing), path.name)
                guard = PaidRequestGuard(path.with_suffix(".pending"))
                guard.begin()
                try:
                    generator.generate(prompt, path, vertical=vertical)
                except VideoBudgetExceeded:
                    guard.complete()
                    raise
                if not path.is_file() or path.stat().st_size == 0:
                    raise RuntimeError(f"Video provider did not save a valid clip at {path}.")
                if validate_clip is not None:
                    validate_clip(path)
                guard.complete()
