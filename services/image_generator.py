import base64
import binascii
import hashlib
import io
import json
import logging
import os
from pathlib import Path
from typing import Any

from google import genai
from PIL import Image, UnidentifiedImageError

from config.settings import Settings
from core.interfaces import ImageGenerator
from core.models import VideoFormat
from services.paid_request import PaidRequestGuard
from services.prompt_factory import PromptFactory
from services.atomic_file import atomic_write

logger = logging.getLogger(__name__)


def _validate_png(data: bytes, *, vertical: bool) -> None:
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format != "PNG":
                raise ValueError("The generated image must be PNG.")
            image.load()
            width, height = image.size
            if (vertical and width >= height) or (not vertical and height >= width):
                raise ValueError("The generated image has the wrong orientation.")
    except (OSError, UnidentifiedImageError, ValueError) as error:
        raise ValueError(f"Invalid generated scene image: {error}") from error


class GeminiSceneImageGenerator(ImageGenerator):
    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self.model = settings.gemini_scene_image_model
        if not self.model.strip():
            raise ValueError("A Gemini scene image model is required.")
        self.client = client if client is not None else genai.Client(
            api_key=settings.require_gemini_api_key(), http_options={"api_version": "v1beta"},
        )

    def generate(self, prompt: str, destination: Path, *, vertical: bool) -> Path:
        return self._generate(prompt, destination, vertical=vertical)

    def generate_from_reference(
        self, prompt: str, reference: Path, destination: Path, *, vertical: bool,
    ) -> Path:
        data = reference.read_bytes()
        _validate_png(data, vertical=vertical)
        return self._generate(prompt, destination, vertical=vertical, reference=data)

    def _generate(
        self, prompt: str, destination: Path, *, vertical: bool, reference: bytes | None = None,
    ) -> Path:
        if not prompt.strip():
            raise ValueError("A visual direction is required for image generation.")
        request_input: Any = prompt
        if reference is not None:
            request_input = [
                {"type": "image", "data": base64.b64encode(reference).decode("ascii"),
                 "mime_type": "image/png"},
                {"type": "text", "text": prompt},
            ]
        interaction = self.client.interactions.create(
            model=self.model, input=request_input,
            response_format={
                "type": "image", "aspect_ratio": "9:16" if vertical else "16:9",
                "mime_type": "image/png",
            },
        )
        data = getattr(getattr(interaction, "output_image", None), "data", None)
        if not data:
            raise RuntimeError("Gemini returned no generated scene image.")
        try:
            content = base64.b64decode(data, validate=True)
        except (binascii.Error, ValueError, TypeError) as error:
            raise RuntimeError("Gemini returned invalid scene image data.") from error
        _validate_png(content, vertical=vertical)
        destination.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(destination, content)
        return destination


class GeneratedImages:
    def __init__(self, settings: Settings, generator: ImageGenerator | None = None) -> None:
        self.settings = settings
        self.generator = generator

    def render(
        self, prompts: list[str], output_dir: Path, video_format: VideoFormat,
        short_index: int, max_image_requests: int, *, allow_paid_images: bool,
        expected_template: str | None = None, reference_first: bool = False,
    ) -> tuple[list[Path], Path | None]:
        if not allow_paid_images:
            raise ValueError("Image generation is billable and requires explicit consent.")
        if not prompts or any(not prompt.strip() for prompt in prompts):
            raise ValueError("Every scene must have a visual direction.")
        if not 0 <= short_index < len(prompts):
            raise ValueError("Short highlight index is out of range.")
        if max_image_requests < 1:
            raise ValueError("The maximum image request count must be positive.")
        root = output_dir / "scene_images"
        paths = [root / f"scene_{index:03d}.png" for index in range(1, len(prompts) + 1)]
        short = root / "highlight.png" if video_format == "all" else None
        template = PromptFactory.build_scene_image_prompt("")
        if expected_template is not None and template != expected_template:
            raise ValueError("The scene image template changed after the visual plan was saved.")
        rendered_prompts = [f"{template}\n{prompt}" for prompt in prompts]
        jobs = [(path, prompt, video_format == "short") for path, prompt in zip(paths, rendered_prompts)]
        if short is not None:
            jobs.append((short, rendered_prompts[short_index], True))
        self._render_jobs(root, jobs, template, max_image_requests, reference_first=reference_first)
        return paths, short

    def render_sequences(
        self, prompts: list[str], output_dir: Path, video_format: VideoFormat,
        short_index: int, counts: list[int], short_count: int, max_image_requests: int, *,
        allow_paid_images: bool,
    ) -> tuple[list[list[Path]], list[Path]]:
        if not allow_paid_images:
            raise ValueError("Image generation is billable and requires explicit consent.")
        if not prompts or any(not prompt.strip() for prompt in prompts):
            raise ValueError("Every scene must have a visual direction.")
        if len(counts) != len(prompts) or any(count < 1 for count in counts):
            raise ValueError("Every scene must have a positive image count.")
        if not 0 <= short_index < len(prompts):
            raise ValueError("Short highlight index is out of range.")
        if short_count < 0 or (video_format == "all") != (short_count > 0):
            raise ValueError("A separate image sequence is required only for a Short highlight.")
        if max_image_requests < 1:
            raise ValueError("The maximum image request count must be positive.")
        root = output_dir / "scene_images"
        template = PromptFactory.build_scene_image_prompt("")
        jobs: list[tuple[Path, str, bool]] = []
        sequences: list[list[Path]] = []

        def add_sequence(name: str, prompt: str, count: int, vertical: bool) -> list[Path]:
            paths = []
            views = ("wide establishing view", "closer view of a relevant subject or object",
                     "different grounded perspective")
            for index in range(count):
                path = root / f"{name}_{index + 1:03d}.png"
                direction = (
                    f"{template}\n{prompt}\n"
                    f"Image {index + 1} of {count}: use a {views[index % len(views)]}."
                )
                jobs.append((path, direction, vertical))
                paths.append(path)
            return paths

        for index, (prompt, count) in enumerate(zip(prompts, counts), 1):
            sequences.append(add_sequence(f"scene_{index:03d}", prompt, count, video_format == "short"))
        highlight = (
            add_sequence("highlight", prompts[short_index], short_count, True) if short_count else []
        )
        self._render_jobs(root, jobs, template, max_image_requests)
        return sequences, highlight

    def _render_jobs(
        self, root: Path, jobs: list[tuple[Path, str, bool]], template: str,
        max_image_requests: int, *, reference_first: bool = False,
    ) -> None:
        if len(jobs) > max_image_requests:
            raise ValueError(
                f"This run needs {len(jobs)} generated images, exceeding the "
                f"limit of {max_image_requests}."
            )
        if reference_first and self.generator is not None and (
            not callable(getattr(self.generator, "generate_from_reference", None))
            or (isinstance(self.generator, ImageGenerator)
                and type(self.generator).generate_from_reference is ImageGenerator.generate_from_reference)
        ):
            raise ValueError("City timelines require an image generator that supports references.")
        plan = {
            "version": 1, "model": self.settings.gemini_scene_image_model,
            "template": template,
            "jobs": [{"file": path.name, "prompt": prompt, "vertical": vertical}
                     for path, prompt, vertical in jobs],
        }
        if reference_first:
            plan["reference_first"] = True
        manifest = root / "plan.json"
        if manifest.exists():
            if json.loads(manifest.read_text(encoding="utf-8")) != plan:
                raise ValueError(f"Saved image plan does not match this run: {manifest}.")
        else:
            if root.exists() and any(root.iterdir()):
                raise ValueError("Cannot resume scene images without their saved plan.")
            root.mkdir(parents=True, exist_ok=True)
            try:
                with manifest.open("x", encoding="utf-8") as file:
                    json.dump(plan, file, indent=2)
                    file.flush()
                    os.fsync(file.fileno())
            except FileExistsError as error:
                raise ValueError("Another process is preparing the image plan; retry later.") from error
        for path, _, vertical in jobs:
            PaidRequestGuard(path.with_suffix(".pending")).ensure_clear()
            record = path.with_suffix(".json")
            requested = path.with_suffix(".requested")
            if requested.exists() and not path.exists():
                raise ValueError(f"A previously requested image is missing: {path}. Inspect billing before retrying.")
            if path.exists() != record.exists():
                raise ValueError(f"Incomplete saved image or image metadata: {path}.")
            if path.exists():
                data = path.read_bytes()
                _validate_png(data, vertical=vertical)
                saved = json.loads(record.read_text(encoding="utf-8"))
                if saved != {"sha256": hashlib.sha256(data).hexdigest()}:
                    raise ValueError(f"Saved image does not match its metadata: {path}.")
                if not requested.exists():
                    atomic_write(requested, b"{}")
        logger.warning(
            "Scene-image plan: %d total images, %d still to request. "
            "Image charges are not tracked by the video budget; check provider pricing.",
            len(jobs), sum(not path.exists() for path, _, _ in jobs),
        )
        for index, (path, prompt, vertical) in enumerate(jobs):
            if path.exists():
                continue
            if self.generator is None:
                self.generator = GeminiSceneImageGenerator(self.settings)
            guard = PaidRequestGuard(path.with_suffix(".pending"))
            guard.begin()
            if path.exists():
                data = path.read_bytes()
                _validate_png(data, vertical=vertical)
                record = path.with_suffix(".json")
                if not record.is_file() or json.loads(record.read_text(encoding="utf-8")) != {
                    "sha256": hashlib.sha256(data).hexdigest(),
                }:
                    raise ValueError(f"Incomplete or modified saved image: {path}.")
                guard.complete()
                continue
            PaidRequestGuard(path.with_suffix(".requested")).begin()
            if reference_first and index:
                self.generator.generate_from_reference(prompt, jobs[0][0], path, vertical=vertical)
            else:
                self.generator.generate(prompt, path, vertical=vertical)
            data = path.read_bytes()
            _validate_png(data, vertical=vertical)
            atomic_write(path.with_suffix(".json"), json.dumps({
                "sha256": hashlib.sha256(data).hexdigest(),
            }, indent=2).encode("utf-8"))
            guard.complete()
