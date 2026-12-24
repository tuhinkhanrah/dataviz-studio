import logging
import math
import re
import time
from typing import Any

from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field

from config.settings import Settings
from core.interfaces import ScriptWriter
from core.models import ChartCue, DatasetSummary, ScriptBlueprint, ScriptScene, StoryContext, VideoFormat
from core.niche_policy import behavior_for
from services.gemini_schema import response_schema
from services.prompt_factory import PromptFactory
from services.story_duration import story_word_bounds, validate_story_durations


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
_LEGACY_SUBSCRIPTION_INVITATIONS = {
    "economics": "Subscribe for more economic insights.",
    "tech_sec": "Subscribe for more company insights.",
    "science_space": "Subscribe for more space discoveries.",
    "nostalgia": "Subscribe for more memories from the past.",
    "mythology": "Subscribe for more stories of mythology.",
    "world_history": "Subscribe for more stories from history.",
    "city_history": "Subscribe for more stories of cities.",
    "city_time_machine": "Subscribe for more cities through time.",
    "engineering": "Subscribe for more engineering stories.",
    "business_history": "Subscribe for more business stories.",
    "food_history": "Subscribe for more stories about food.",
    "world_land_animals": "Subscribe for more wildlife discoveries.",
    "world_aquatic_animals": "Subscribe for more aquatic wildlife discoveries.",
    "world_trees": "Subscribe for more stories about trees.",
    "world_birds": "Subscribe for more bird discoveries.",
    "world_flowers": "Subscribe for more flower discoveries.",
    "world_insects": "Subscribe for more insect discoveries.",
}
_LEGACY_DEFAULT_SUBSCRIPTION_INVITATION = "Subscribe for more."
_SUBSCRIPTION_INVITATIONS = {
    niche: f"Like and {invitation[0].lower()}{invitation[1:]}"
    for niche, invitation in _LEGACY_SUBSCRIPTION_INVITATIONS.items()
}
_DEFAULT_SUBSCRIPTION_INVITATION = "Like and subscribe for more."
_ABBREVIATION = re.compile(
    r"\b(?:(?:[A-Za-z]\.){2,}|(?:Mr|Mrs|Ms|Dr|Prof|St|vs|etc)\.)",
    re.IGNORECASE,
)
_ENGAGEMENT = re.compile(r"\b(?:like\s+and\s+subscribe|subscribe\s+for\s+more)\b", re.IGNORECASE)
_WEEKLY_EXTREME = re.compile(
    r"\b52[\s\u2010-\u2015-]+weeks?[\s\u2010-\u2015-]+"
    r"((?:record[\s\u2010-\u2015-]+)?(?:highs?|lows?))\b", re.IGNORECASE,
)
_WEEKLY_EXTREME_TRAILING = re.compile(
    r"(\b(?:highest|lowest|high|low)\b[^.!?]{0,80}?\b(?:in|over|during)\s+"
    r"(?:the\s+)?(?:(?:last|past|previous)\s+)?)52\s+weeks?\b", re.IGNORECASE,
)
_PERCENTILE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:st|nd|rd|th)?\s+percentile\b", re.IGNORECASE)
_MONTH = re.compile(
    r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\b"
)


def _opening_question(narration: str) -> str:
    text = narration.strip()
    question_end = text.find("?")
    if question_end < 0:
        raise ValueError("The first spoken sentence must be a question.")
    question = text[:question_end + 1]
    without_abbreviations = _ABBREVIATION.sub("", question[:-1])
    if (not re.search(r"[^\W\d_]", without_abbreviations)
            or re.search(r"[.!](?=\s|$)", without_abbreviations)):
        raise ValueError("The first spoken sentence must be a question.")
    return " ".join(question.split()).casefold()


def _validate_question_answer(blueprint: ScriptBlueprint, video_format: VideoFormat) -> None:
    question = _opening_question(blueprint.scenes[0].narration)
    last = blueprint.scenes[-1].narration.strip().rstrip("\"'”’")
    answer = last.rsplit("?", 1)[-1]
    if not last or last[-1] not in ".!" or not re.search(r"\w", answer):
        raise ValueError("The final scene must end with an answer statement before the invitation.")
    if any(_ENGAGEMENT.search(scene.narration) for scene in blueprint.scenes):
        raise ValueError("The script must not include its own like-and-subscribe invitation.")
    if video_format == "all":
        if blueprint.short_scene_index != len(blueprint.scenes) - 1:
            raise ValueError("The final scene must be the standalone Short highlight.")
        if _opening_question(blueprint.scenes[-1].narration) != question:
            raise ValueError("The Short highlight must open with the same question as the long video.")


class DataWordingError(ValueError):
    """A generated script misrepresents the supplied data."""


class PercentileWordingError(DataWordingError):
    """A percentile claim cannot be validated against the anomaly."""


def validate_data_wording(dataset: DatasetSummary, blueprint: ScriptBlueprint) -> None:
    """Reject generated wording that cannot safely be interpreted as the supplied data."""
    signal = dataset.anomaly
    quarterly_fred = {
        item.key for item in dataset.series
        if item.frequency == "quarterly" and "fred.stlouisfed.org" in item.source
    }
    all_quarterly_fred = bool(dataset.series) and len(quarterly_fred) == len(dataset.series)
    texts = [("title", blueprint.title, all_quarterly_fred), ("hook", blueprint.hook, all_quarterly_fred)]
    for index, scene in enumerate(blueprint.scenes):
        quarterly = all_quarterly_fred or scene.metric_key in quarterly_fred
        texts.extend((f"scenes[{index}].{field}", getattr(scene, field), quarterly)
                     for field in ("title", "narration", "visual_notes"))
    for field, text, quarterly in texts:
        if quarterly and _MONTH.search(text):
            raise DataWordingError(f"{field}: Quarterly FRED observations must be described using quarters, not months.")
        if "percentile" not in text.casefold():
            continue
        matches = list(_PERCENTILE.finditer(text))
        if signal is None or not matches or len(matches) != len(re.findall(r"\bpercentile\b", text, re.IGNORECASE)):
            raise PercentileWordingError(f"{field}: Anomaly percentile wording must use the supplied numerical percentile.")
        for match in matches:
            number = match.group(1)
            precision = len(number.partition(".")[2])
            expected = round(signal.percentile * 100, precision)
            if not math.isclose(float(number), expected, abs_tol=1e-9):
                raise PercentileWordingError(f"{field}: Anomaly percentile does not match the supplied change magnitude percentile.")
            boundaries = list(re.finditer(r"(?<!\d)\.|\.(?!\d)|[!?\n]", text))
            start = max((item.end() for item in boundaries if item.end() <= match.start()), default=0)
            end = min((item.start() for item in boundaries if item.start() >= match.end()), default=len(text))
            context = text[start:end]
            if not re.search(r"\b(?:absolute|magnitude)\b", context, re.IGNORECASE):
                raise PercentileWordingError(f"{field}: Anomaly percentile must describe the absolute change magnitude.")


def normalize_monthly_extremes(dataset: DatasetSummary, blueprint: ScriptBlueprint) -> ScriptBlueprint:
    monthly = {series.key for series in dataset.series if series.frequency == "monthly"}
    all_monthly = bool(dataset.series) and all(series.frequency == "monthly" for series in dataset.series)

    def normalize(text: str) -> str:
        text = _WEEKLY_EXTREME.sub(lambda match: f"12-month {match.group(1)}", text)
        return _WEEKLY_EXTREME_TRAILING.sub(r"\g<1>12 months", text)

    scenes = [
        ScriptScene.model_validate({**scene.model_dump(),
            "title": normalize(scene.title),
            "narration": normalize(scene.narration),
            "visual_notes": normalize(scene.visual_notes),
        }) if all_monthly or scene.metric_key in monthly else scene
        for scene in blueprint.scenes
    ]
    return ScriptBlueprint.model_validate({**blueprint.model_dump(),
        "title": normalize(blueprint.title) if all_monthly else blueprint.title,
        "hook": normalize(blueprint.hook) if all_monthly else blueprint.hook,
        "scenes": scenes,
    })


class ShortNarrationRewrite(BaseModel):
    narrations: list[str] = Field(min_length=1)


class ChartCueSelection(BaseModel):
    cues: list[ChartCue]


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
        prompt = PromptFactory.build_script_prompt(dataset, persona, video_format)
        for attempt in range(2):
            blueprint = normalize_monthly_extremes(
                dataset, self._generate_prompt(
                    prompt, video_format, short_min_words=90, niche=dataset.niche,
                ),
            )
            try:
                validate_data_wording(dataset, blueprint)
            except DataWordingError as error:
                if attempt:
                    raise DataWordingError(
                        f"Data script wording remains invalid after one retry: {error}"
                    ) from error
                logger.warning(
                    "Data script wording failed validation: %s. Requesting one revised script "
                    "(additional text generation charges may apply).", error,
                )
                if isinstance(error, PercentileWordingError):
                    prompt = PromptFactory.build_script_prompt(
                        dataset, persona, video_format, include_anomaly_percentile=False,
                    )
                prompt += "\n\n" + PromptFactory.build_data_wording_retry(
                    str(error), omit_percentile=isinstance(error, PercentileWordingError),
                )
                continue
            return blueprint
        raise AssertionError("Unreachable data wording retry state.")

    def select_chart_cues(
        self, dataset: DatasetSummary, blueprint: ScriptBlueprint,
        sentences: list[list[str]],
    ) -> list[ChartCue]:
        scenes = []
        for index, (scene, spoken) in enumerate(zip(blueprint.scenes, sentences)):
            if scene.metric_key is None and scene.chart_view != "comparison":
                continue
            scenes.append({
                "scene_index": index, "title": scene.title, "metric_key": scene.metric_key,
                "comparison_metrics": scene.comparison_metrics,
                "chart_metrics": PromptFactory.chart_series_keys(dataset, scene),
                "visual_start": str(scene.visual_start) if scene.visual_start else None,
                "visual_end": str(scene.visual_end) if scene.visual_end else None,
                "visual_context": scene.visual_notes,
                "sentences": [{"index": i, "text": text} for i, text in enumerate(spoken)],
            })
        prompt = PromptFactory.build_chart_cue_prompt(dataset, scenes)
        response = self._client.models.generate_content(
            model=self.settings.gemini_model, contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema={
                    "type": "object", "properties": {"cues": {
                        "type": "array", "items": {"type": "object", "properties": {
                            "scene_index": {"type": "integer"},
                            "start_sentence": {"type": "integer"},
                            "end_sentence": {"type": "integer"},
                            "position": {"type": "string", "enum": ["top", "center", "bottom"]},
                        }, "required": ["scene_index", "start_sentence", "end_sentence", "position"]},
                    }}, "required": ["cues"],
                },
            ),
        )
        parsed = getattr(response, "parsed", None)
        if parsed is not None:
            return ChartCueSelection.model_validate(parsed).cues
        text = getattr(response, "text", None)
        if not text:
            raise ValueError("Gemini returned empty chart timing cues.")
        return ChartCueSelection.model_validate_json(text).cues

    def shorten_short(self, blueprint: ScriptBlueprint, duration: float) -> ScriptBlueprint:
        invitation = next(
            (text for text in (
                *_SUBSCRIPTION_INVITATIONS.values(), _DEFAULT_SUBSCRIPTION_INVITATION,
                *_LEGACY_SUBSCRIPTION_INVITATIONS.values(), _LEGACY_DEFAULT_SUBSCRIPTION_INVITATION,
            )
             if blueprint.scenes[-1].narration.endswith(text)),
            None,
        )
        prompt_blueprint = blueprint
        if invitation is not None:
            last_scene = blueprint.scenes[-1]
            narration = last_scene.narration[:-len(invitation)].rstrip()
            if not narration:
                raise ValueError("The final scene must contain narration before the subscription invitation.")
            prompt_blueprint = blueprint.model_copy(update={
                "scenes": [
                    *blueprint.scenes[:-1],
                    last_scene.model_copy(update={"narration": narration}),
                ],
            })
        prompt = PromptFactory.build_short_rewrite_prompt(prompt_blueprint, duration)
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
        rewritten = ScriptBlueprint.model_validate({**blueprint.model_dump(), "scenes": scenes})
        if invitation in (*_SUBSCRIPTION_INVITATIONS.values(), _DEFAULT_SUBSCRIPTION_INVITATION):
            _validate_question_answer(rewritten, "short")
            if _opening_question(scenes[0].narration) != _opening_question(blueprint.scenes[0].narration):
                raise ValueError("Narration rewrite must preserve the opening question.")
        if invitation is not None:
            scenes[-1] = scenes[-1].model_copy(update={
                "narration": f"{scenes[-1].narration.rstrip()} {invitation}",
            })
        return ScriptBlueprint.model_validate({**blueprint.model_dump(), "scenes": scenes})

    def generate_story(
        self, story: StoryContext, persona: str, video_format: VideoFormat,
        *, short_duration: int | None = None, long_duration: int | None = None,
        validate_by_audio: bool = False, time_lapse: bool = False,
    ) -> ScriptBlueprint:
        validate_story_durations(video_format, short_duration, long_duration)
        if validate_by_audio and video_format != "short":
            raise ValueError("Measured-audio script validation requires a Short.")
        prompt = PromptFactory.build_story_prompt(
            story, persona, video_format, short_duration=short_duration, long_duration=long_duration,
            time_lapse=time_lapse,
        )
        return self._generate_prompt(
            prompt, video_format,
            source_based=story.length_profile == "source_based" and video_format != "short" and long_duration is None,
            niche=story.niche,
            duration_target=short_duration if video_format == "short" else long_duration,
            highlight_target=short_duration if video_format == "all" else None,
            enforce_word_bounds=not validate_by_audio,
        )

    def regenerate_story_for_duration(
        self, story: StoryContext, persona: str, blueprint: ScriptBlueprint,
        measured_seconds: float, short_duration: int | None, *, time_lapse: bool = False,
    ) -> ScriptBlueprint:
        if not math.isfinite(measured_seconds) or measured_seconds <= 0:
            raise ValueError("Measured narration duration must be finite and positive.")
        target_seconds = short_duration * 0.94 if short_duration is not None else 52
        words = sum(len(scene.narration.split()) for scene in blueprint.scenes)
        target_words = max(1, round(words * target_seconds / measured_seconds))
        prompt = PromptFactory.build_story_prompt(
            story, persona, "short", short_duration=short_duration, estimated_short_words=target_words,
            time_lapse=time_lapse,
        )
        prompt += "\n\n" + PromptFactory.build_story_duration_feedback(
            words, measured_seconds, target_words, target_seconds,
        )
        logger.warning(
            "Requesting a revised Short script based on %.2f seconds of measured narration "
            "(additional text generation charges may apply).", measured_seconds,
        )
        return self._generate_prompt(
            prompt, "short", niche=story.niche, duration_target=short_duration,
            retry_duration_mismatch=False, enforce_word_bounds=False,
        )

    def _generate_prompt(
        self, prompt: str, video_format: VideoFormat, *, source_based: bool = False,
        short_min_words: int = 110, niche: str | None = None,
        duration_target: int | None = None, highlight_target: int | None = None,
        retry_duration_mismatch: bool = True, enforce_word_bounds: bool = True,
    ) -> ScriptBlueprint:
        logger.info("Requesting script from Gemini model '%s'", self.settings.gemini_model)
        started = time.monotonic()
        try:
            response = self._client.models.generate_content(
                model=self.settings.gemini_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=response_schema(ScriptBlueprint),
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
        if source_based and duration_target is None and scene_count > MAX_SCENES:
            raise ValueError(f"Source-based stories must contain at most {MAX_SCENES} scenes.")
        min_scenes, max_scenes = ((8, 12) if niche is not None and behavior_for(niche) == "city_timeline" else (5, 6)
                                  ) if video_format == "short" else (MIN_SCENES, MAX_SCENES)
        if (duration_target is None or (niche is not None and behavior_for(niche) == "city_timeline")) and not source_based and not min_scenes <= scene_count <= max_scenes:
            raise ValueError(
                f"Gemini generated {scene_count} scenes; expected "
                f"{min_scenes} to {max_scenes}."
            )
        if video_format == "all" and sum(
            scene.is_short_highlight for scene in blueprint.scenes
        ) != 1:
            raise ValueError("Gemini must mark exactly one scene as the Short highlight.")
        if niche is not None:
            _validate_question_answer(blueprint, video_format)
            invitation = _SUBSCRIPTION_INVITATIONS.get(niche, _DEFAULT_SUBSCRIPTION_INVITATION)
            scenes = [
                scene.model_copy(update={"narration": f"{scene.narration.rstrip()} {invitation}"})
                if index == scene_count - 1 else scene
                for index, scene in enumerate(blueprint.scenes)
            ]
            blueprint = blueprint.model_copy(update={"scenes": scenes})
        word_count = sum(len(scene.narration.split()) for scene in blueprint.scenes)
        min_words, max_words = story_word_bounds(duration_target) if duration_target is not None else (
            (short_min_words, 130) if video_format == "short" else (MIN_SCRIPT_WORDS, MAX_SCRIPT_WORDS)
        )
        if enforce_word_bounds and not source_based and not min_words <= word_count <= max_words:
            if video_format == "short" and duration_target is not None and retry_duration_mismatch:
                preferred_min, preferred_max = story_word_bounds(duration_target, short=True)
                logger.warning(
                    "Script has %d spoken words; expected %d to %d. "
                    "Requesting one additional script (provider charges may apply).",
                    word_count, min_words, max_words,
                )
                retry_prompt = prompt + "\n\n" + PromptFactory.build_story_word_count_feedback(
                    word_count, min_words, max_words, preferred_min, preferred_max,
                )
                return self._generate_prompt(
                    retry_prompt, video_format, source_based=source_based,
                    short_min_words=short_min_words, niche=niche,
                    duration_target=duration_target, highlight_target=highlight_target,
                    retry_duration_mismatch=False,
                )
            hint = ""
            if video_format == "short" and duration_target is not None:
                hint = (
                    " The source may not support this duration; start a new run with another "
                    "topic or a shorter target before requesting visuals."
                    if word_count < min_words else
                    " Start a new run with a script suited to the target before requesting visuals."
                )
            raise ValueError(
                f"Gemini generated {word_count} spoken words; expected "
                f"{min_words} to {max_words}.{hint}"
            )
        if highlight_target is not None:
            count = len(blueprint.scenes[-1].narration.split())
            minimum, maximum = story_word_bounds(highlight_target)
            if not minimum <= count <= maximum:
                raise ValueError(
                    f"Gemini generated {count} highlight words; expected {minimum} to {maximum}."
                )
        logger.info("Script length: %d scenes, %d spoken words", scene_count, word_count)
        return blueprint
