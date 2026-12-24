import asyncio
import base64
import binascii
import fcntl
import hashlib
import io
import json
import logging
import math
import tempfile
from pathlib import Path
from typing import Literal

from google import genai
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from config.settings import Settings
from core.interfaces import AdvancedVideoAssembler
from core.models import ScriptBlueprint
from niches.food_content import FOOD_VISUAL_DIRECTION, cattle_meat_term, validate_food_blueprint
from niches.story_niche import FoodHistoryNiche, StoryNiche
from niches.story_rotation import StoryRotation
from services.audio_engine import EdgeSpeechSynthesizer
from services.paid_request import PaidRequestGuard
from services.script_generator import GeminiScriptGenerator
from services.video_assembler import FFmpegVideoAssembler
from services.video_budget import VideoBudgetExceeded
from services.video_generator import GeminiVideoGenerator

logger = logging.getLogger(__name__)


class CharacterReference(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z][a-z0-9_-]{0,63}$")
    description: str = Field(min_length=1, max_length=2000)

    @field_validator("description")
    @classmethod
    def description_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Character description cannot be blank.")
        return value


class CharacterSheet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    characters: list[CharacterReference] = Field(default_factory=list, max_length=20)

    @model_validator(mode="after")
    def unique_ids(self) -> "CharacterSheet":
        ids = [character.id for character in self.characters]
        if len(ids) != len(set(ids)):
            raise ValueError("Character IDs must be unique.")
        return self


class Shot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scene_index: int = Field(ge=0)
    start: float = Field(ge=0, allow_inf_nan=False)
    end: float = Field(gt=0, allow_inf_nan=False)
    narration: str = Field(min_length=1)
    prompt: str = Field(min_length=1, max_length=5000)
    characters: list[str] = Field(default_factory=list, max_length=4)
    media: Literal["video"] = "video"

    @field_validator("prompt", "narration")
    @classmethod
    def text_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Shot text cannot be blank.")
        return value


class StoryboardPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = 1
    niche: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    voice: str = Field(min_length=1)
    blueprint: ScriptBlueprint
    scene_durations: list[float]
    characters: CharacterSheet
    shots: list[Shot] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_timeline(self) -> "StoryboardPlan":
        if len(self.scene_durations) != len(self.blueprint.scenes):
            raise ValueError("Every scene requires a narration duration.")
        ids = {character.id for character in self.characters.characters}
        index = 0
        for scene_index, duration in enumerate(self.scene_durations):
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError("Scene durations must be finite and positive.")
            start = 0.0
            while index < len(self.shots) and self.shots[index].scene_index == scene_index:
                shot = self.shots[index]
                if abs(shot.start - start) > 0.001 or shot.end <= shot.start or shot.end > duration + 0.001:
                    raise ValueError("Shots must cover each scene in order without gaps or overlaps.")
                if len(set(shot.characters)) != len(shot.characters) or not set(shot.characters) <= ids:
                    raise ValueError("Shot references unknown or repeated character IDs.")
                start = shot.end
                index += 1
            if abs(start - duration) > 0.001:
                raise ValueError("Shots must cover the entire scene narration.")
        if index != len(self.shots):
            raise ValueError("Shots must be ordered by scene.")
        return self


def draft_story(
    niche: StoryNiche, settings: Settings, output: Path, *, category: str | None = None,
    writer: GeminiScriptGenerator | None = None,
) -> Path:
    allowed = niche.category_topic_ids(category)
    output.mkdir(parents=True, exist_ok=False)
    rotation = StoryRotation(settings.state_dir, niche.name)
    with rotation.locked():
        _, researched = niche.research_topic(rotation, allowed)
        story = researched.model_copy(update={
            "recent_titles": [entry.title for entry in rotation.history.entries[-5:]],
        })
        (output / "story_context.json").write_text(story.model_dump_json(indent=2), encoding="utf-8")
        pending = output / "script.pending"
        pending.touch(exist_ok=False)
        blueprint = (writer or GeminiScriptGenerator(settings)).generate_story(story, niche.persona, "long")
        if any(not scene.visual_notes.strip() for scene in blueprint.scenes):
            raise ValueError("Each story scene must describe its visual.")
        if niche.name == FoodHistoryNiche.name:
            validate_food_blueprint(blueprint)
        script = output / "script_blueprint.json"
        script.write_text(blueprint.model_dump_json(indent=2), encoding="utf-8")
        pending.unlink()
    return script


def create_plan(
    blueprint: ScriptBlueprint, niche: str, voice: str, sheet: CharacterSheet,
    durations: list[float], boundaries: list[list[tuple[float, float, str]]],
) -> StoryboardPlan:
    if len(durations) != len(blueprint.scenes) or len(boundaries) != len(blueprint.scenes):
        raise ValueError("Every scene needs audio and sentence timings.")
    shots = []
    for index, (scene, duration, sentences) in enumerate(zip(blueprint.scenes, durations, boundaries)):
        if not sentences:
            raise ValueError(f"Scene {index + 1} has no sentence timings.")
        starts = [0.0] + [item[0] for item in sentences[1:]]
        ends = starts[1:] + [duration]
        if any(end <= start for start, end in zip(starts, ends)):
            raise ValueError(f"Sentence timings for scene {index + 1} do not fit its audio.")
        for (start, end, (_, _, text)) in zip(starts, ends, sentences):
            shots.append(Shot(
                scene_index=index, start=start, end=end, narration=text,
                prompt=f"{scene.visual_notes or scene.title}\nVisualize this narration: {text}",
            ))
    return StoryboardPlan(niche=niche, voice=voice, blueprint=blueprint,
                          scene_durations=durations, characters=sheet, shots=shots)


def prepare(
    script: Path, sheet_path: Path, output: Path, niche: str, settings: Settings,
    *, audio_engine: EdgeSpeechSynthesizer | None = None,
    assembler: AdvancedVideoAssembler | None = None,
    existing_output: bool = False,
) -> Path:
    blueprint = ScriptBlueprint.model_validate_json(script.read_text(encoding="utf-8"))
    sheet = CharacterSheet.model_validate_json(sheet_path.read_text(encoding="utf-8"))
    if niche == FoodHistoryNiche.name:
        validate_food_blueprint(blueprint)
    engine = audio_engine or EdgeSpeechSynthesizer(settings, niche)
    renderer = assembler or FFmpegVideoAssembler(settings)
    if existing_output:
        if not output.is_dir() or any((output / name).exists() for name in (
            "audio", "storyboard.json", "storyboard_baseline.json", "storyboard_media",
            "character_references", "final_longform.mp4", "subtitles.srt",
        )):
            raise ValueError("Existing storyboard output contains planning artifacts or is not a directory.")
    else:
        output.mkdir(parents=True, exist_ok=False)
    audio, timing_files = asyncio.run(engine.synthesize_scenes_timed(blueprint.scenes, output / "audio"))
    renderer.validate_tts_timings(timing_files, audio)
    durations = [renderer.media_duration(path) for path in audio]
    boundaries = [renderer.read_tts_boundaries(path) for path in timing_files]
    plan = create_plan(blueprint, niche, engine.voice, sheet, durations, boundaries)
    path = output / "storyboard.json"
    path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    (output / "storyboard_baseline.json").write_text(json.dumps({
        "plan": plan.model_dump(mode="json"),
        "audio_hash": _audio_hash(output, len(plan.blueprint.scenes)),
    }, indent=2), encoding="utf-8")
    return path


def _fingerprint(plan_path: Path, plan: StoryboardPlan, output: Path, settings: Settings) -> str:
    digest = hashlib.sha256()
    digest.update(plan_path.read_bytes())
    digest.update(json.dumps({
        "character_reference_version": 1,
        "character_image_model": settings.gemini_character_image_model,
        "video_model": settings.gemini_video_model,
        "video_duration": settings.gemini_video_duration_seconds, "fps": settings.video_fps,
        "burn_captions": settings.burn_captions, "video_motion": settings.video_motion,
    }, sort_keys=True).encode())
    digest.update(_audio_hash(output, len(plan.blueprint.scenes)).encode())
    return digest.hexdigest()


def _audio_hash(output: Path, scene_count: int) -> str:
    digest = hashlib.sha256()
    for index in range(1, scene_count + 1):
        for name in (f"scene_{index:02d}.mp3", f"scene_{index:02d}.boundaries.jsonl"):
            digest.update((output / "audio" / name).read_bytes())
    return digest.hexdigest()


def _asset_ready(path: Path, kind: str) -> bool:
    record = path.with_suffix(f".{kind}.json")
    if path.exists() != record.exists():
        raise ValueError(f"Incomplete {kind} asset or record: {path}. Inspect before retrying.")
    if not path.exists():
        return False
    expected = json.loads(record.read_text(encoding="utf-8"))
    if expected != {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}:
        raise ValueError(f"Saved {kind} asset changed: {path}. Inspect before retrying.")
    return True


def _record_asset(path: Path, kind: str) -> None:
    path.with_suffix(f".{kind}.json").write_text(json.dumps({
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }), encoding="utf-8")


class CharacterImageGenerator:
    def __init__(self, settings: Settings, client=None):
        self.model = settings.gemini_character_image_model
        self.client = client or genai.Client(
            api_key=settings.require_gemini_api_key(),
            http_options={"api_version": "v1beta"},
        )

    def generate(self, description: str, destination: Path, *, food_history: bool) -> None:
        prompt = (
            "Create one photorealistic character appearance reference portrait. "
            "Show one individual clearly, with a neutral background and no text, captions or logos. "
            "This is an illustrative reconstruction, not an archival photograph. "
            "Character description: " + description
        )
        if food_history:
            prompt += " " + FOOD_VISUAL_DIRECTION
        interaction = self.client.interactions.create(model=self.model, input=prompt)
        data = getattr(getattr(interaction, "output_image", None), "data", None)
        if not data:
            raise RuntimeError("Image provider returned no character reference.")
        try:
            content = base64.b64decode(data, validate=True)
            with Image.open(io.BytesIO(content)) as image:
                image.load()
                image.convert("RGB").save(destination, format="JPEG")
        except (binascii.Error, ValueError, OSError, UnidentifiedImageError) as error:
            raise RuntimeError("Image provider returned an invalid character reference.") from error


class StoryboardRenderer:
    def __init__(self, settings: Settings, *, assembler=None, video_generator=None, image_generator=None):
        self.settings = settings
        self.assembler = assembler or FFmpegVideoAssembler(settings)
        self.video_generator = video_generator
        self.image_generator = image_generator

    def render(
        self, output: Path, *, max_videos: int, allow_video: bool = False,
        max_character_images: int = 0, allow_character_images: bool = False,
    ) -> dict[str, Path]:
        if max_videos < 1:
            raise ValueError("A positive video request limit is required.")
        if max_character_images < 0:
            raise ValueError("The character image request limit cannot be negative.")
        if self.settings.video_motion:
            raise ValueError("Disable VIDEO_MOTION for storyboard rendering.")
        with (output / "storyboard.lock").open("a", encoding="utf-8") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            plan_path = output / "storyboard.json"
            plan = StoryboardPlan.model_validate_json(plan_path.read_text(encoding="utf-8"))
            if plan.niche == FoodHistoryNiche.name:
                validate_food_blueprint(plan.blueprint)
                for text in [*(shot.prompt for shot in plan.shots),
                             *(item.description for item in plan.characters.characters)]:
                    term = cattle_meat_term(text)
                    if term:
                        raise ValueError(f"Food-history visual description contains excluded cattle meat term {term!r}.")
            if len(plan.shots) > max_videos:
                raise ValueError(f"Plan needs {len(plan.shots)} video requests; increase the limit explicitly.")
            if not allow_video:
                raise ValueError("Video shots require explicit paid-video permission.")
            if self.settings.video_provider != "gemini":
                raise ValueError("Storyboard video shots require the Gemini provider.")
            used_characters = {character_id for shot in plan.shots for character_id in shot.characters}
            if used_characters and not allow_character_images:
                raise ValueError("Character references require explicit paid-character-images permission.")
            if len(used_characters) > max_character_images:
                raise ValueError(
                    f"Plan needs {len(used_characters)} character images; increase the limit explicitly."
                )
            if used_characters and self.settings.gemini_video_model != "gemini-omni-1.2-flash":
                raise ValueError("Character reference shots require Gemini Omni 1.2 Flash.")
            if used_characters and not self.settings.gemini_character_image_model.strip():
                raise ValueError("A character image model is required.")
            return self._render_locked(output, plan_path, plan)

    def _render_locked(self, output: Path, plan_path: Path, plan: StoryboardPlan) -> dict[str, Path]:
        if (output / "final_longform.mp4").exists():
            raise ValueError("A finished video already exists; use a new output directory rather than overwriting it.")
        baseline = json.loads((output / "storyboard_baseline.json").read_text(encoding="utf-8"))
        original = StoryboardPlan.model_validate(baseline["plan"])
        timeline = lambda item: [(s.scene_index, s.start, s.end, s.narration) for s in item.shots]
        if (plan.blueprint != original.blueprint or plan.niche != original.niche or plan.voice != original.voice
                or plan.scene_durations != original.scene_durations or timeline(plan) != timeline(original)
                or baseline["audio_hash"] != _audio_hash(output, len(plan.blueprint.scenes))):
            raise ValueError("Narration, audio or shot timing changed; create a new plan.")
        for shot in plan.shots:
            if round(shot.end * self.settings.video_fps) <= round(shot.start * self.settings.video_fps):
                raise ValueError("A shot is shorter than one video frame; edit the storyboard before rendering.")
        fingerprint = _fingerprint(plan_path, plan, output, self.settings)
        root = output / "storyboard_media"
        root.mkdir(exist_ok=True)
        manifest = root / "manifest.json"
        if manifest.exists():
            if json.loads(manifest.read_text(encoding="utf-8")) != {"fingerprint": fingerprint}:
                raise ValueError("Storyboard, audio or model settings changed; start a new output directory.")
        else:
            if any(root.iterdir()):
                raise ValueError("Storyboard media exists without a manifest; inspect it before proceeding.")
            manifest.write_text(json.dumps({"fingerprint": fingerprint}), encoding="utf-8")
        for pending in root.glob("*.pending"):
            raise ValueError(f"A previous paid request may have been billed: {pending}. Inspect before retrying.")
        characters = {item.id: item for item in plan.characters.characters}
        used_ids = {character_id for shot in plan.shots for character_id in shot.characters}
        references = {
            character_id: root / f"character_{character_id}.jpg"
            for character_id in characters if character_id in used_ids
        }
        reference_assets = [
            (character_id, path, _asset_ready(path, "character"))
            for character_id, path in references.items()
        ]
        assets = []
        for index, shot in enumerate(plan.shots, 1):
            video = root / f"shot_{index:04d}.mp4"
            assets.append((video, _asset_ready(video, "video")))
        if any(ready for _, ready in assets) and any(not ready for _, _, ready in reference_assets):
            raise ValueError("A character reference is missing from an existing video run; inspect it before retrying.")
        for character_id, path, ready in reference_assets:
            if not ready:
                self._generate_character(path, characters[character_id].description,
                                         food_history=plan.niche == FoodHistoryNiche.name)
        clips = []
        for shot, (clip, video_ready) in zip(plan.shots, assets):
            if not video_ready:
                descriptions = "\n".join(
                    f"Character {character_id}: {characters[character_id].description}"
                    for character_id in shot.characters
                )
                prompt = (
                    "Create an illustrative cinematic video reconstruction, not archival footage. "
                    "Do not display text, captions, logos or charts. " + shot.prompt
                )
                if descriptions:
                    prompt += "\n" + descriptions
                if plan.niche == FoodHistoryNiche.name:
                    prompt += " " + FOOD_VISUAL_DIRECTION
                character_references = [(character_id, references[character_id]) for character_id in shot.characters]
                self._generate_video(clip, prompt, character_references)
            clips.append(clip)
        return self._assemble(output, plan, clips)

    def _generate_character(self, path: Path, description: str, *, food_history: bool) -> None:
        if self.image_generator is None:
            self.image_generator = CharacterImageGenerator(self.settings)
        guard = PaidRequestGuard(path.with_suffix(".character.pending"))
        guard.begin()
        self.image_generator.generate(description, path, food_history=food_history)
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"No character image returned for {path.name}; inspect before retrying.")
        _record_asset(path, "character")
        guard.complete()

    def _generate_video(
        self, path: Path, prompt: str, character_references: list[tuple[str, Path]] | None = None,
    ) -> None:
        if self.video_generator is None:
            self.video_generator = GeminiVideoGenerator(self.settings)
        guard = PaidRequestGuard(path.with_suffix(".video.pending"))
        guard.begin()
        try:
            kwargs = {"character_references": character_references} if character_references else {}
            self.video_generator.generate_continuation(prompt, path, vertical=False, **kwargs)
        except VideoBudgetExceeded:
            guard.complete()
            raise
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"No video returned for {path.name}; inspect before retrying.")
        _record_asset(path, "video")
        guard.complete()

    def _assemble(self, output: Path, plan: StoryboardPlan, visuals: list[Path]) -> dict[str, Path]:
        scene_clips = []
        with tempfile.TemporaryDirectory(prefix="storyboard-assembly-", dir=output) as temp:
            directory = Path(temp)
            for scene_index, _ in enumerate(plan.scene_durations):
                shot_clips = []
                for index, (shot, visual) in enumerate(zip(plan.shots, visuals)):
                    if shot.scene_index != scene_index:
                        continue
                    destination = directory / f"shot_{index:04d}.mp4"
                    fps = self.settings.video_fps
                    frames = round(shot.end * fps) - round(shot.start * fps)
                    self._encode_shot(visual, destination, frames / fps)
                    shot_clips.append(destination)
                concat = directory / f"scene_{scene_index:02d}.txt"
                scene = directory / f"scene_{scene_index:02d}.mp4"
                self.assembler.concatenate_storyboard_shots(shot_clips, scene, concat)
                scene_clips.append(scene)
            audio = [output / "audio" / f"scene_{index:02d}.mp3"
                     for index in range(1, len(plan.blueprint.scenes) + 1)]
            timings = [output / "audio" / f"scene_{index:02d}.boundaries.jsonl"
                       for index in range(1, len(plan.blueprint.scenes) + 1)]
            return self.assembler.assemble(
                plan.blueprint, scene_clips, audio, output, video_format="long",
                flexible_duration=True, tts_timings=timings,
            )

    def _encode_shot(self, source: Path, destination: Path, duration: float) -> None:
        self.assembler.encode_storyboard_shot(source, destination, duration, self.settings.video_fps)
