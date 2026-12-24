import asyncio
import json
import logging
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from config.settings import Settings
from core.interfaces import AdvancedVideoAssembler, ImageGenerator, SpeechSynthesizer, VideoAssembler, VideoGenerator
from core.models import ScriptBlueprint, StoryContext, VideoFormat
from niches.food_content import cattle_meat_source_term, validate_food_blueprint
from niches.story_niche import StoryNiche
from niches.story_rotation import StoryRotation
from services.audio_engine import EdgeSpeechSynthesizer, prepare_narration, validate_resume_voice
from services.atomic_file import atomic_write
from services.historical_timeline import HistoricalTimelineValidator, TimelineLabeler
from core.niche_policy import behavior_for, get_plugin
from services.continuous_video import ContinuousVideo, validate_max_slowdown
from services.continuity import prepare_continuity_sheet
from services.continuity_review import ContinuityReviewer
from services.visual_quality import write_visual_quality_report
from services.native_video import NativeVideo
from services.image_generator import GeneratedImages
from services.image_story_visuals import ImageStoryVisuals
from services.hybrid_visuals import HybridVisuals
from services.prompt_factory import PromptFactory
from services.script_generator import GeminiScriptGenerator
from services.story_duration import validate_story_durations
from services.story_provenance import StoryProvenance
from services.timelapse_audio import TimeLapseAudio
from services.video_assembler import FFmpegVideoAssembler, ShortNarrationDurationMismatch
from services.video_generator import GeneratedVisuals

logger = logging.getLogger(__name__)


class StoryPipeline:
    def __init__(
        self, niche: StoryNiche, settings: Settings, *,
        writer: GeminiScriptGenerator | None = None,
        generator: VideoGenerator | None = None,
        image_generator: ImageGenerator | None = None,
        audio: SpeechSynthesizer | None = None,
        assembler: VideoAssembler | None = None,
    ) -> None:
        self.niche = niche
        self.settings = settings
        self.writer = writer
        self.generator = generator
        self.image_generator = image_generator
        self.audio = audio or EdgeSpeechSynthesizer(self.settings, niche.name)
        self.assembler = assembler or FFmpegVideoAssembler(self.settings)
        self.timeline_validator = HistoricalTimelineValidator()
        self.timeline_labeler = TimelineLabeler()

    def _fit_short_narration(
        self, writer: GeminiScriptGenerator, story: StoryContext, blueprint: ScriptBlueprint,
        *, short_duration: int | None, timed: bool, visual_mode: str,
        max_images: int, max_video_clips: int, time_lapse: bool = False,
    ) -> tuple[ScriptBlueprint, dict[str, bytes]]:
        if not isinstance(self.assembler, AdvancedVideoAssembler):
            raise ValueError("Short narration fitting requires an advanced video assembler.")
        with tempfile.TemporaryDirectory(prefix="story-narration-fit-") as directory:
            for attempt in range(3):
                if any(not scene.visual_notes.strip() for scene in blueprint.scenes):
                    raise ValueError("Each story scene must describe its visual.")
                if behavior_for(self.niche.name) == "food_history":
                    validate_food_blueprint(blueprint)
                if behavior_for(self.niche.name) == "city_timeline":
                    self.timeline_validator.validate(story, blueprint)
                if visual_mode == "video":
                    GeneratedVisuals.validate_limit(len(blueprint.scenes), "short", max_video_clips)
                elif len(blueprint.scenes) > max_images:
                    raise ValueError("This run exceeds the maximum image count.")
                trial = Path(directory) / str(attempt)
                audio, timings = asyncio.run(prepare_narration(
                    self.audio, blueprint.scenes, trial, timed=timed, reuse_existing=False,
                ))
                if len(audio) != len(blueprint.scenes):
                    raise ValueError("Each script scene must have one narration file.")
                if timed:
                    if timings is None:
                        raise ValueError("Timed narration requires narration timings.")
                    self.assembler.validate_tts_timings(timings, audio)
                try:
                    self.assembler.validate_narration(
                        audio, "short",
                        **({"short_duration": short_duration, "highlight_index": blueprint.short_scene_index}
                           if short_duration is not None else {}),
                    )
                except ShortNarrationDurationMismatch:
                    if attempt == 2:
                        logger.error("Short narration still does not fit after two script revisions.")
                        raise
                    measured = sum(self.assembler.media_duration(path) for path in audio)
                    blueprint = writer.regenerate_story_for_duration(
                        story, self.niche.persona, blueprint, measured, short_duration,
                        **({"time_lapse": True} if time_lapse else {}),
                    )
                    continue
                files = {
                    f"scene_{index:02d}.mp3": path.read_bytes()
                    for index, path in enumerate(audio, 1)
                }
                files.update({
                    f"scene_{index:02d}.boundaries.jsonl": path.read_bytes()
                    for index, path in enumerate(timings or [], 1)
                })
                return blueprint, files
        raise RuntimeError("Short narration fitting did not produce a result.")

    def run(
        self, video_format: VideoFormat = "all", *, resume_dir: Path | None = None,
        max_video_clips: int = 31, category: str | None = None, native_audio: bool = False,
        continuous_video: bool = False, continuous_video_max_slowdown: float = 1.0,
        visual_mode: str = "video", allow_paid_images: bool = False, max_images: int = 31,
        allow_paid_video: bool = False,
        short_duration: int | None = None, long_duration: int | None = None,
        time_lapse: bool = False, audio_mode: str = "narration", music_file: Path | None = None,
    ) -> dict[str, Path]:
        validate_story_durations(video_format, short_duration, long_duration)
        if audio_mode not in ("narration", "music", "narration-music", "none"):
            raise ValueError("Unsupported storytelling audio mode.")
        has_narration = audio_mode in ("narration", "narration-music")
        needs_music = audio_mode in ("music", "narration-music")
        if time_lapse and short_duration is not None and short_duration < 30:
            raise ValueError("Time-lapse Shorts require a duration of at least 30 seconds.")
        if time_lapse and continuous_video_max_slowdown != 1.0:
            raise ValueError("Time-lapse currently requires continuous video slowdown of 1.0.")
        if time_lapse and (self.settings.video_motion or (
            isinstance(self.assembler, FFmpegVideoAssembler) and self.assembler.video_motion
        )):
            raise ValueError("Time-lapse requires motion effects to be disabled.")
        if (time_lapse or audio_mode != "narration") and (
            not time_lapse or not get_plugin(self.niche.name).time_lapse
            or video_format != "short" or short_duration is None or visual_mode != "video"
            or not continuous_video or native_audio or not allow_paid_video
        ):
            raise ValueError("Time-lapse requires a supported niche, a Short duration, continuous video and paid video consent.")
        timeline_question = get_plugin(self.niche.name).timeline_question if time_lapse else None
        if (music_file is not None) != needs_music:
            raise ValueError("A music file is required only for music or narration-music mode.")
        timeline_audio = TimeLapseAudio()
        music_sha256 = timeline_audio.validate_music(music_file) if music_file is not None else None
        if not has_narration and isinstance(self.assembler, FFmpegVideoAssembler) and self.assembler.burn_captions:
            raise ValueError("Time-lapse without narration requires captions disabled.")
        if behavior_for(self.niche.name) == "city_timeline" and (video_format != "short" or native_audio):
            raise ValueError("City Time Machine requires a Short with TTS narration.")
        if behavior_for(self.niche.name) == "city_timeline" and isinstance(self.assembler, FFmpegVideoAssembler):
            self.assembler.video_motion = self.settings.video_motion or visual_mode == "images"
        if (short_duration is not None or long_duration is not None) and (
            native_audio or not isinstance(self.assembler, AdvancedVideoAssembler)
        ):
            raise ValueError("Configured storytelling durations require TTS and the FFmpeg assembler.")
        if visual_mode not in ("video", "images", "hybrid"):
            raise ValueError("Unsupported storytelling visual mode.")
        if visual_mode in ("images", "hybrid") and (not allow_paid_images or native_audio or continuous_video):
            raise ValueError("Image and hybrid modes require image consent and TTS without continuous video.")
        if visual_mode == "hybrid" and (
            not allow_paid_video or not isinstance(self.assembler, AdvancedVideoAssembler)
            or self.settings.video_provider != "gemini"
        ):
            raise ValueError("Hybrid mode requires video consent, Gemini, and the FFmpeg assembler.")
        if visual_mode in ("images", "hybrid") and max_images < 1:
            raise ValueError("The maximum image count must be positive.")
        validate_max_slowdown(continuous_video_max_slowdown, continuous_video=continuous_video)
        if max_video_clips < 1:
            raise ValueError("The maximum video clip count must be positive.")
        if continuous_video and (
            native_audio or self.settings.video_provider != "gemini"
            or not 3 <= self.settings.gemini_video_duration_seconds <= 10
            or not isinstance(self.assembler, AdvancedVideoAssembler)
        ):
            raise ValueError("Continuous video requires Gemini, 3–10 second clips, FFmpeg and TTS.")
        if native_audio and (
            not isinstance(self.assembler, AdvancedVideoAssembler)
            or self.settings.video_provider != "gemini" or self.assembler.video_motion
        ):
            raise ValueError("Native audio requires the Gemini provider and FFmpeg without --motion.")
        if not native_audio and has_narration and isinstance(self.audio, EdgeSpeechSynthesizer):
            _ = self.audio.voice
        bind_provenance = visual_mode != "video" or short_duration is not None or long_duration is not None
        allowed_ids = self.niche.category_topic_ids(category)
        rotation = StoryRotation(self.settings.state_dir, self.niche.name)
        with rotation.locked():
            if resume_dir is None:
                topic, researched_story = self.niche.research_topic(rotation, allowed_ids)
                story = researched_story.model_copy(update={
                    "recent_titles": [entry.title for entry in rotation.history.entries[-5:]],
                })
                writer = self.writer or GeminiScriptGenerator(self.settings)
                fit_short = (
                    video_format == "short" and not native_audio and has_narration
                    and isinstance(writer, GeminiScriptGenerator)
                    and isinstance(self.assembler, AdvancedVideoAssembler)
                )
                blueprint = writer.generate_story(
                    story, self.niche.persona, video_format,
                    **({"short_duration": short_duration} if short_duration is not None else {}),
                    **({"long_duration": long_duration} if long_duration is not None else {}),
                    **({"validate_by_audio": True} if fit_short or not has_narration else {}),
                    **({"time_lapse": True} if time_lapse else {}),
                )
                prepared_narration: dict[str, bytes] = {}
                if fit_short:
                    timed = continuous_video or (
                        visual_mode in ("images", "hybrid")
                        and isinstance(self.audio, EdgeSpeechSynthesizer)
                    )
                    blueprint, prepared_narration = self._fit_short_narration(
                        writer, story, blueprint, short_duration=short_duration, timed=timed,
                        visual_mode=visual_mode, max_images=max_images, max_video_clips=max_video_clips,
                        time_lapse=time_lapse,
                    )
                if any(not scene.visual_notes.strip() for scene in blueprint.scenes):
                    raise ValueError("Each story scene must describe its visual.")
                if behavior_for(self.niche.name) == "food_history":
                    validate_food_blueprint(blueprint)
                if behavior_for(self.niche.name) == "city_timeline":
                    self.timeline_validator.validate(story, blueprint)
                elif time_lapse:
                    self.timeline_validator.validate(story, blueprint, require_modern=False, min_scenes=3)
                timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                output_dir = Path(self.settings.output_base_dir) / self.niche.name / timestamp
                output_dir.mkdir(parents=True, exist_ok=False)
                (output_dir / "story_context.json").write_text(
                    story.model_dump_json(indent=2), encoding="utf-8",
                )
                (output_dir / "script_blueprint.json").write_text(
                    blueprint.model_dump_json(indent=2), encoding="utf-8",
                )
                metadata = {
                    "video_format": video_format, "history_revision": len(rotation.history.entries),
                    "category": category, "audio_mode": "native" if native_audio else "tts",
                    "niche_behavior": behavior_for(self.niche.name),
                }
                if time_lapse:
                    metadata.update({"time_lapse": True, "time_lapse_audio": audio_mode,
                                     "music_sha256": music_sha256, "timeline_question": timeline_question})
                if visual_mode != "images":
                    metadata.update({
                        "video_provider": self.settings.video_provider,
                        "video_model": self.settings.gemini_video_model,
                        "video_duration": self.settings.gemini_video_duration_seconds,
                    })
                if story.story_kind != "nature":
                    metadata["visual_prompt_style"] = "photorealistic-v1"
                if not native_audio and has_narration and isinstance(self.audio, EdgeSpeechSynthesizer):
                    metadata["tts_voice"] = self.audio.voice
                if continuous_video:
                    metadata["continuous_video"] = True
                if visual_mode in ("images", "hybrid"):
                    metadata["story_visual_strategy"] = f"{visual_mode}-v1"
                    metadata["scene_image_model"] = self.settings.gemini_scene_image_model
                    if isinstance(self.audio, EdgeSpeechSynthesizer) and isinstance(self.assembler, AdvancedVideoAssembler):
                        metadata["tts_timing_mode"] = "sentence-v1"
                    if visual_mode == "hybrid":
                        metadata["image_direction_mode"] = "grounded-v1"
                if visual_mode == "images" and (
                    behavior_for(self.niche.name) == "city_timeline" or isinstance(self.assembler, AdvancedVideoAssembler)
                ):
                    metadata["image_shot_plan"] = (
                        "city-timeline-v1" if behavior_for(self.niche.name) == "city_timeline" else "paced-v1"
                    )
                if short_duration is not None:
                    metadata["target_short_seconds"] = short_duration
                if long_duration is not None:
                    metadata["target_long_seconds"] = long_duration
                if bind_provenance:
                    metadata["story_input_sha256"] = StoryProvenance.inputs(output_dir)
                (output_dir / "run_metadata.json").write_text(
                    json.dumps(metadata, indent=2), encoding="utf-8",
                )
                if prepared_narration:
                    audio_dir = output_dir / "audio"
                    audio_dir.mkdir()
                    for name, data in prepared_narration.items():
                        atomic_write(audio_dir / name, data)
                logger.info("Saved story run to %s; resume here if interrupted", output_dir)
            else:
                output_dir = resume_dir
                story = StoryContext.model_validate_json(
                    (output_dir / "story_context.json").read_text(encoding="utf-8")
                )
                if behavior_for(self.niche.name) == "food_history" and cattle_meat_source_term(story.title, story.source_text):
                    raise ValueError("Saved food-history research mentions excluded cattle meat in its introduction.")
                blueprint = ScriptBlueprint.model_validate_json(
                    (output_dir / "script_blueprint.json").read_text(encoding="utf-8")
                )
                metadata_path = output_dir / "run_metadata.json"
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                if "short_visual_mode" in metadata:
                    raise ValueError("Short visual-mode runs cannot be resumed automatically; inspect them before retrying.")
                if story.niche != self.niche.name or metadata.get("video_format") != video_format:
                    raise ValueError("Saved story niche or format does not match the requested run.")
                if "niche_behavior" in metadata and metadata["niche_behavior"] != behavior_for(self.niche.name):
                    raise ValueError("Saved story behavior does not match the configured niche.")
                if story.story_kind != self.niche.story_kind:
                    raise ValueError("Saved story type does not match the requested niche.")
                if metadata.get("category") != category:
                    raise ValueError("Saved story category does not match the requested run.")
                if metadata.get("audio_mode", "tts") != ("native" if native_audio else "tts"):
                    raise ValueError("Saved story audio mode does not match the requested run.")
                if metadata.get("continuous_video", False) != continuous_video:
                    raise ValueError("Saved story continuity mode does not match the requested run.")
                if metadata.get("time_lapse", False) != time_lapse:
                    raise ValueError("Saved time-lapse mode does not match the requested run.")
                if time_lapse and (metadata.get("time_lapse_audio") != audio_mode
                                   or metadata.get("music_sha256") != music_sha256):
                    raise ValueError("Saved time-lapse audio or music does not match the requested run.")
                if time_lapse and "timeline_question" in metadata and metadata["timeline_question"] != timeline_question:
                    raise ValueError("Saved time-lapse question does not match the configured niche.")
                if (metadata.get("target_short_seconds") != short_duration
                        or metadata.get("target_long_seconds") != long_duration):
                    raise ValueError("Saved storytelling duration targets do not match the requested run.")
                if bind_provenance and metadata.get("story_input_sha256") != StoryProvenance.inputs(output_dir):
                    raise ValueError("Saved storytelling script or source does not match this run.")
                if metadata.get("story_visual_strategy") != (
                    f"{visual_mode}-v1" if visual_mode in ("images", "hybrid") else None
                ):
                    raise ValueError("Saved storytelling visual mode does not match the requested run.")
                if visual_mode in ("images", "hybrid") and metadata.get("scene_image_model") != self.settings.gemini_scene_image_model:
                    raise ValueError("Saved scene image model does not match the requested run.")
                if visual_mode != "images" and (native_audio or continuous_video or story.story_kind == "nature"
                    or "video_provider" in metadata) and (
                    metadata.get("video_provider") != self.settings.video_provider
                    or metadata.get("video_model") != self.settings.gemini_video_model
                    or metadata.get("video_duration") != self.settings.gemini_video_duration_seconds
                ):
                    raise ValueError("Saved story video provider settings do not match the requested run.")
                if metadata.get("history_revision") != len(rotation.history.entries):
                    raise ValueError("Story history changed since this run; start a new run.")
                topic = next((item for item in rotation.available(self.niche.topics())
                              if item.id == story.topic_id
                              and (allowed_ids is None or item.id in allowed_ids)), None)
                if topic is None:
                    raise ValueError("Saved story topic is no longer available.")
                if not native_audio and has_narration:
                    validate_resume_voice(
                        self.audio, metadata, metadata_path, output_dir, len(blueprint.scenes),
                        may_synthesize=True, timed=continuous_video or metadata.get("tts_timing_mode") == "sentence-v1",
                    )

            if any(not scene.visual_notes.strip() for scene in blueprint.scenes):
                raise ValueError("Each story scene must describe its visual.")
            if behavior_for(self.niche.name) == "food_history":
                validate_food_blueprint(blueprint)
            city_labels = (self.timeline_validator.validate(story, blueprint)
                           if behavior_for(self.niche.name) == "city_timeline" else
                           self.timeline_validator.validate(story, blueprint, require_modern=False, min_scenes=3)
                           if time_lapse else None)
            prompt_style = metadata.get("visual_prompt_style")
            if story.story_kind != "nature" and prompt_style is None:
                logger.warning("Resuming a legacy story with its original visual prompts.")
                visuals = [scene.visual_notes for scene in blueprint.scenes]
            else:
                if story.story_kind != "nature" and prompt_style != "photorealistic-v1":
                    raise ValueError("Unknown saved story visual prompt style.")
                visuals = [PromptFactory.build_story_visual_prompt(story, scene)
                           for scene in blueprint.scenes]
                if city_labels is not None and visual_mode != "images":
                    visuals = [f"{prompt}\nDate to depict: {label}."
                               for prompt, label in zip(visuals, city_labels)]
                prompts_path = output_dir / "visual_prompts.json"
                if prompts_path.exists():
                    if json.loads(prompts_path.read_text(encoding="utf-8")) != visuals:
                        raise ValueError("Saved story visual prompts do not match this run.")
                else:
                    if (output_dir / "visuals").exists():
                        raise ValueError("Cannot resume story video without its saved visual prompts.")
                    prompts_path.write_text(json.dumps(visuals, indent=2), encoding="utf-8")
            flexible_duration = story.length_profile == "source_based"
            if native_audio:
                if not isinstance(self.assembler, AdvancedVideoAssembler):
                    raise ValueError("Native audio requires the FFmpeg assembler.")
                outputs = NativeVideo(self.settings, self.assembler, self.generator).run(
                    blueprint, visuals,
                    output_dir, video_format, max_video_clips, flexible_duration=flexible_duration,
                )
                rotation.record(topic, blueprint.title)
                return outputs
            if visual_mode == "video":
                GeneratedVisuals.validate_limit(len(blueprint.scenes), video_format, max_video_clips)
            elif len(blueprint.scenes) + (video_format == "all") > max_images:
                raise ValueError("This run exceeds the maximum image count.")
            if continuous_video:
                ContinuityReviewer.check_source_review(output_dir)
                if self.settings.continuity_ai_qa:
                    ContinuityReviewer(self.settings).review_facts(story, blueprint, output_dir)
            if continuous_video:
                if not isinstance(self.assembler, AdvancedVideoAssembler):
                    raise ValueError("Continuous video requires the FFmpeg assembler.")
            if metadata.get("tts_timing_mode") not in (None, "sentence-v1"):
                raise ValueError("Unknown saved narration timing mode.")
            if metadata.get("image_shot_plan") not in (None, "paced-v1", "city-timeline-v1"):
                raise ValueError("Unknown saved image shot plan.")
            if (metadata.get("image_shot_plan") == "city-timeline-v1") != (
                behavior_for(self.niche.name) == "city_timeline" and visual_mode == "images"
            ):
                raise ValueError("Saved image shot plan does not match the city timeline.")
            if metadata.get("image_direction_mode") not in (None, "grounded-v1"):
                raise ValueError("Unknown saved image direction mode.")
            timed_narration = has_narration and (
                continuous_video or metadata.get("tts_timing_mode") == "sentence-v1"
            )
            if not has_narration:
                assert short_duration is not None
                silent_duration = short_duration - (len(blueprint.scenes) + 1) / self.settings.video_fps
                if silent_duration < short_duration * 0.9:
                    raise ValueError("Time-lapse frame rate is too low for the requested scenes and duration.")
                audio_files = timeline_audio.silent_scene_audio(
                    output_dir / "audio", len(blueprint.scenes), silent_duration,
                )
                tts_timings = None
            else:
                audio_files, tts_timings = asyncio.run(prepare_narration(
                    self.audio, blueprint.scenes, output_dir, timed=timed_narration, reuse_existing=True,
                ))
            if bind_provenance:
                StoryProvenance.bind_narration(output_dir, audio_files, tts_timings)
            if timed_narration:
                if not isinstance(self.assembler, AdvancedVideoAssembler):
                    raise ValueError("Timed narration requires the FFmpeg assembler.")
                if tts_timings is None:
                    raise ValueError("Timed narration requires narration timings.")
                self.assembler.validate_tts_timings(tts_timings, audio_files)
            if isinstance(self.assembler, AdvancedVideoAssembler):
                self.assembler.validate_narration(
                    audio_files, video_format, flexible_duration=flexible_duration,
                    **({"short_duration": short_duration, "highlight_index": blueprint.short_scene_index}
                       if short_duration is not None else {}),
                    **({"long_duration": long_duration} if long_duration is not None else {}),
                )
            if continuous_video:
                if not isinstance(self.assembler, AdvancedVideoAssembler):
                    raise ValueError("Continuous video requires the FFmpeg assembler.")
                sheet = None if time_lapse else prepare_continuity_sheet(self.settings, blueprint, output_dir)
                directions = ([f"{prompt}\nPreserve the fixed viewpoint described in the first scene: "
                               f"{blueprint.scenes[0].visual_notes}" for prompt in visuals]
                              if time_lapse else sheet.visual_prompts(visuals))
                clips, short_clip = ContinuousVideo(
                    self.settings, self.assembler, self.generator, continuous_video_max_slowdown,
                ).render(
                    directions, audio_files, output_dir, video_format,
                    blueprint.short_scene_index, max_video_clips, flexible_duration=flexible_duration,
                    **({"reference_modes": [scene.reference_mode for scene in sheet.scenes]} if sheet else {}),
                    narration_timings=tts_timings,
                    **({"time_lapse": True} if time_lapse else {}),
                    **({"short_duration": short_duration} if short_duration is not None else {}),
                    **({"long_duration": long_duration} if long_duration is not None else {}),
                )
            elif visual_mode == "images":
                if city_labels is not None:
                    anchor = blueprint.scenes[0].visual_notes
                    reference_instructions = PromptFactory._render("city_time_machine_image")
                    directions = [
                        PromptFactory.build_story_image_direction(story, scene)
                        + "\nDate to depict: " + scene.title
                        + "\nFixed viewpoint description: " + anchor
                        + ("\n" + reference_instructions if index else "")
                        for index, scene in enumerate(blueprint.scenes)
                    ]
                    images, short_clip = GeneratedImages(self.settings, self.image_generator).render(
                        directions, output_dir, video_format, blueprint.short_scene_index, max_images,
                        allow_paid_images=allow_paid_images, reference_first=True,
                    )
                    clips = self.timeline_labeler.label_images(images, city_labels, output_dir / "city_timeline")
                elif metadata.get("image_shot_plan") == "paced-v1":
                    if not isinstance(self.assembler, AdvancedVideoAssembler):
                        raise ValueError("Paced image shots require the FFmpeg assembler.")
                    directions = [PromptFactory.build_story_image_direction(story, scene)
                                  for scene in blueprint.scenes]
                    clips, short_clip = ImageStoryVisuals(self.settings, self.assembler, self.image_generator).render(
                        directions, audio_files, output_dir, video_format, blueprint.short_scene_index, max_images,
                        allow_paid_images=allow_paid_images, flexible_duration=flexible_duration,
                        short_duration=short_duration, long_duration=long_duration,
                    )
                else:
                    clips, short_clip = GeneratedImages(self.settings, self.image_generator).render(
                        visuals, output_dir, video_format, blueprint.short_scene_index, max_images,
                        allow_paid_images=allow_paid_images,
                    )
            elif visual_mode == "hybrid":
                assert isinstance(self.assembler, AdvancedVideoAssembler)
                clips, short_clip = HybridVisuals(
                    self.settings, self.assembler, image_generator=self.image_generator,
                    video_generator=self.generator,
                ).render(
                    visuals, audio_files, output_dir, video_format, blueprint.short_scene_index,
                    max_images, max_video_clips, allow_paid_images=allow_paid_images,
                    allow_paid_video=allow_paid_video, flexible_duration=flexible_duration,
                    short_duration=short_duration, long_duration=long_duration,
                    **({"image_prompts": [
                        PromptFactory.build_story_image_direction(story, scene)
                        + (f"\nDate to depict: {scene.title}." if city_labels is not None else "")
                        for scene in blueprint.scenes
                    ]}
                       if metadata.get("image_direction_mode") == "grounded-v1" else {}),
                )
            else:
                clips, short_clip = GeneratedVisuals(self.settings, self.generator).render(
                    visuals, output_dir, video_format,
                    blueprint.short_scene_index, max_video_clips,
                )
            if city_labels is not None and visual_mode != "images":
                clips = self.timeline_labeler.label_videos(
                    clips, city_labels, output_dir / "city_timeline",
                    **({"reveal_title": story.title} if time_lapse else {}),
                    **({"persistent_question": timeline_question} if timeline_question is not None else {}),
                )
            outputs = self.assembler.assemble(
                blueprint, clips, audio_files, output_dir,
                video_format=video_format, short_image=short_clip,
                flexible_duration=flexible_duration,
                **({"tts_timings": tts_timings} if tts_timings is not None else {}),
                **({"smooth_transitions": True}
                   if not time_lapse and (continuous_video or city_labels is not None) else {}),
                **({"color_grade": True} if continuous_video else {}),
                **({"continuous_video_max_slowdown": continuous_video_max_slowdown}
                   if continuous_video else {}),
                **({"short_duration": short_duration} if short_duration is not None else {}),
                **({"long_duration": long_duration} if long_duration is not None else {}),
                **({"include_subtitles": False} if not has_narration else {}),
            )
            if music_file is not None:
                assert music_sha256 is not None
                video = outputs["short"]
                timeline_audio.mix_music(video, music_file, music_sha256, self.assembler.media_duration(video))
            if continuous_video:
                outputs["visual_quality"] = write_visual_quality_report(self.assembler, outputs, output_dir)
            rotation.record(topic, blueprint.title)
            return outputs
