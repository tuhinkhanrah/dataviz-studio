import logging
import re
import time
from typing import Any

from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field

from config.settings import Settings
from core.interfaces import ScriptWriter
from core.models import DatasetSummary, ScriptBlueprint, ScriptScene, StoryContext, VideoFormat
from services.prompt_factory import PromptFactory


MIN_SCENES = 25
MAX_SCENES = 30
MIN_SCRIPT_WORDS = 1350
MAX_SCRIPT_WORDS = 1500

logger = logging.getLogger(__name__)

_INTERACTIONS_ONLY_VIDEO_MODELS = {"gemini-omni-1.1-flash", "gemini-omni-1.2-flash"}
_SCRIPT_MODEL_GUIDANCE = (
    "GEMINI_MODEL must be a text model supporting generateContent structured output "
    "(for example, gemini-4-hydrogen); set GEMINI_VIDEO_MODEL separately for video."
)


class ShortNarrationRewrite(BaseModel):
    narrations: list[str] = Field(min_length=1)


def _response_schema() -> dict[str, Any]:
    schema = ScriptBlueprint.model_json_schema()

    def simplify(node: dict[str, Any]) -> None:
        for key in (
            "title", "default", "minLength", "maxLength", "minimum", "maximum",
            "minItems", "maxItems", "format", "pattern",
        ):
            node.pop(key, None)
        for key in ("properties", "$defs"):
            for child in node.get(key, {}).values():
                simplify(child)
        if "items" in node:
            simplify(node["items"])
        for child in node.get("anyOf", []):
            simplify(child)

    simplify(schema)
    return schema


class GeminiScriptGenerator(ScriptWriter):
    def __init__(
        self,
        settings: Settings,
        client: Any | None = None,
    ) -> None:
        model = settings.gemini_model.strip().casefold().removeprefix("models/")
        if model in _INTERACTIONS_ONLY_VIDEO_MODELS:
            raise ValueError(f"{settings.gemini_model!r} is an Interactions-only video model. "
                             f"{_SCRIPT_MODEL_GUIDANCE}")
        self.settings = settings
        self._client = (
            client
            if client is not None
            else genai.Client(api_key=settings.require_gemini_api_key())
        )

    def generate(
        self, dataset: DatasetSummary, persona: str, video_format: VideoFormat = "all"
    ) -> ScriptBlueprint:
        return self._generate_prompt(
            PromptFactory.build_script_prompt(dataset, persona, video_format), video_format,
            short_min_words=90,
        )

    def shorten_short(self, blueprint: ScriptBlueprint, duration: float) -> ScriptBlueprint:
        prompt = PromptFactory.build_short_rewrite_prompt(blueprint, duration)
        logger.info("Requesting shorter narration for %.1f seconds of audio", duration)
        response = self._client.models.generate_content(
            model=self.settings.gemini_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema={
                    "type": "object",
                    "properties": {"narrations": {"type": "array", "items": {"type": "string"}}},
                    "required": ["narrations"],
                },
            ),
        )
        parsed = getattr(response, "parsed", None)
        if parsed is not None:
            rewrite = ShortNarrationRewrite.model_validate(parsed)
        else:
            text = getattr(response, "text", None)
            if not text:
                raise ValueError("Gemini returned an empty narration rewrite.")
            rewrite = ShortNarrationRewrite.model_validate_json(text)
        if len(rewrite.narrations) != len(blueprint.scenes):
            raise ValueError("Narration rewrite must contain one entry per scene.")
        if any(not narration.strip() for narration in rewrite.narrations):
            raise ValueError("Narration rewrite must not contain empty scenes.")
        for scene, narration in zip(blueprint.scenes, rewrite.narrations):
            original_numbers = set(re.findall(r"\d+(?:[,.]\d+)*", scene.narration))
            rewritten_numbers = set(re.findall(r"\d+(?:[,.]\d+)*", narration))
            if not rewritten_numbers <= original_numbers:
                raise ValueError("Narration rewrite introduced or changed a numeric value.")
        scenes = [
            ScriptScene.model_validate({**scene.model_dump(), "narration": narration})
            for scene, narration in zip(blueprint.scenes, rewrite.narrations)
        ]
        return ScriptBlueprint.model_validate({**blueprint.model_dump(), "scenes": scenes})

    def generate_story(
        self, story: StoryContext, persona: str, video_format: VideoFormat,
    ) -> ScriptBlueprint:
        prompt = PromptFactory.build_story_prompt(story, persona, video_format)
        return self._generate_prompt(
            prompt, video_format,
            source_based=story.length_profile == "source_based" and video_format != "short",
        )

    def _generate_prompt(
        self, prompt: str, video_format: VideoFormat, *, source_based: bool = False,
        short_min_words: int = 110,
    ) -> ScriptBlueprint:
        logger.info("Requesting script from Gemini model '%s'", self.settings.gemini_model)
        started = time.monotonic()
        try:
            response = self._client.models.generate_content(
                model=self.settings.gemini_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=_response_schema(),
                ),
            )
        except errors.ClientError as error:
            if (error.code == 400 and isinstance(error.message, str)
                    and "only supports interactions api" in error.message.casefold()):
                raise ValueError(
                    f"{self.settings.gemini_model!r} does not support the script API. "
                    f"{_SCRIPT_MODEL_GUIDANCE}"
                ) from error
            raise
        logger.info("Gemini response received in %.1f seconds", time.monotonic() - started)
        parsed = getattr(response, "parsed", None)
        if parsed is not None:
            blueprint = ScriptBlueprint.model_validate(parsed)
        else:
            text = getattr(response, "text", None)
            if not text:
                raise ValueError("Gemini returned an empty script response.")
            blueprint = ScriptBlueprint.model_validate_json(text)

        scene_count = len(blueprint.scenes)
        if source_based and any(not scene.narration.strip() for scene in blueprint.scenes):
            raise ValueError("Each source-based story scene must contain narration.")
        min_scenes, max_scenes = (5, 6) if video_format == "short" else (MIN_SCENES, MAX_SCENES)
        if not source_based and not min_scenes <= scene_count <= max_scenes:
            raise ValueError(
                f"Gemini generated {scene_count} scenes; expected "
                f"{min_scenes} to {max_scenes}."
            )
        word_count = sum(len(scene.narration.split()) for scene in blueprint.scenes)
        min_words, max_words = (
            (short_min_words, 130) if video_format == "short" else (MIN_SCRIPT_WORDS, MAX_SCRIPT_WORDS)
        )
        if not source_based and not min_words <= word_count <= max_words:
            raise ValueError(
                f"Gemini generated {word_count} spoken words; expected "
                f"{min_words} to {max_words}."
            )
        if video_format == "all" and sum(
            scene.is_short_highlight for scene in blueprint.scenes
        ) != 1:
            raise ValueError("Gemini must mark exactly one scene as the Short highlight.")
        logger.info("Script length: %d scenes, %d spoken words", scene_count, word_count)
        return blueprint
