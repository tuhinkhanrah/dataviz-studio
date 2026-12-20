import asyncio
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from config.settings import Settings
from core.interfaces import SpeechSynthesizer, VideoAssembler, VideoGenerator
from core.models import ScriptBlueprint, StoryContext, VideoFormat
from niches.story_niche import StoryNiche
from niches.story_rotation import StoryRotation
from services.audio_engine import EdgeSpeechSynthesizer, prepare_timed_narration, validate_resume_voice
from services.continuous_video import ContinuousVideo
from services.native_video import NativeVideo
from services.prompt_factory import PromptFactory
from services.script_generator import GeminiScriptGenerator
from services.video_assembler import FFmpegVideoAssembler
from services.video_generator import GeneratedVisuals

logger = logging.getLogger(__name__)


class StoryPipeline:
    def __init__(
        self, niche: StoryNiche, settings: Settings, *,
        writer: GeminiScriptGenerator | None = None,
        generator: VideoGenerator | None = None,
        audio: SpeechSynthesizer | None = None,
        assembler: VideoAssembler | None = None,
    ) -> None:
        self.niche = niche
        self.settings = settings
        self.writer = writer
        self.generator = generator
        self.audio = audio or EdgeSpeechSynthesizer(settings, niche.name)
        self.assembler = assembler or FFmpegVideoAssembler(settings)

    def run(
        self, video_format: VideoFormat = "all", *, resume_dir: Path | None = None,
        max_video_clips: int = 31, category: str | None = None, native_audio: bool = False,
        continuous_video: bool = False,
    ) -> dict[str, Path]:
        if max_video_clips < 1:
            raise ValueError("The maximum video clip count must be positive.")
        if continuous_video and (
            native_audio or self.settings.video_provider != "gemini"
            or not 3 <= self.settings.gemini_video_duration_seconds <= 10
            or not isinstance(self.assembler, FFmpegVideoAssembler)
        ):
            raise ValueError("Continuous video requires Gemini, 3–10 second clips, FFmpeg and TTS.")
        if native_audio and (
            not isinstance(self.assembler, FFmpegVideoAssembler)
            or self.settings.video_provider != "gemini" or self.assembler.video_motion
        ):
            raise ValueError("Native audio requires the Gemini provider and FFmpeg without --motion.")
        if not native_audio and isinstance(self.audio, EdgeSpeechSynthesizer):
            _ = self.audio.voice
        allowed_ids = self.niche.category_topic_ids(category)
        rotation = StoryRotation(self.settings.state_dir, self.niche.name)
        with rotation.locked():
            if resume_dir is None:
                topic, researched_story = self.niche.research_topic(rotation, allowed_ids)
                story = researched_story.model_copy(update={
                    "recent_titles": [entry.title for entry in rotation.history.entries[-5:]],
                })
                writer = self.writer or GeminiScriptGenerator(self.settings)
                blueprint = writer.generate_story(story, self.niche.persona, video_format)
                if any(not scene.visual_notes.strip() for scene in blueprint.scenes):
                    raise ValueError("Each story scene must describe its visual.")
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
                }
                if story.story_kind != "nature":
                    metadata["visual_prompt_style"] = "photorealistic-v1"
                if not native_audio and isinstance(self.audio, EdgeSpeechSynthesizer):
                    metadata["tts_voice"] = self.audio.voice
                if continuous_video:
                    metadata["continuous_video"] = True
                if native_audio or continuous_video or story.story_kind == "nature":
                    metadata.update({
                        "video_provider": self.settings.video_provider,
                        "video_model": self.settings.gemini_video_model,
                        "video_duration": self.settings.gemini_video_duration_seconds,
                    })
                (output_dir / "run_metadata.json").write_text(
                    json.dumps(metadata, indent=2), encoding="utf-8",
                )
                logger.info("Saved story run to %s; resume here if interrupted", output_dir)
            else:
                output_dir = resume_dir
                story = StoryContext.model_validate_json(
                    (output_dir / "story_context.json").read_text(encoding="utf-8")
                )
                blueprint = ScriptBlueprint.model_validate_json(
                    (output_dir / "script_blueprint.json").read_text(encoding="utf-8")
                )
                metadata_path = output_dir / "run_metadata.json"
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                if story.niche != self.niche.name or metadata.get("video_format") != video_format:
                    raise ValueError("Saved story niche or format does not match the requested run.")
                if story.story_kind != self.niche.story_kind:
                    raise ValueError("Saved story type does not match the requested niche.")
                if metadata.get("category") != category:
                    raise ValueError("Saved story category does not match the requested run.")
                if metadata.get("audio_mode", "tts") != ("native" if native_audio else "tts"):
                    raise ValueError("Saved story audio mode does not match the requested run.")
                if metadata.get("continuous_video", False) != continuous_video:
                    raise ValueError("Saved story continuity mode does not match the requested run.")
                if (native_audio or continuous_video or story.story_kind == "nature") and (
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
                if not native_audio:
                    validate_resume_voice(
                        self.audio, metadata, metadata_path, output_dir, len(blueprint.scenes),
                        may_synthesize=True, timed=continuous_video,
                    )

            if any(not scene.visual_notes.strip() for scene in blueprint.scenes):
                raise ValueError("Each story scene must describe its visual.")
            prompt_style = metadata.get("visual_prompt_style")
            if story.story_kind != "nature" and prompt_style is None:
                logger.warning("Resuming a legacy story with its original visual prompts.")
                visuals = [scene.visual_notes for scene in blueprint.scenes]
            else:
                if story.story_kind != "nature" and prompt_style != "photorealistic-v1":
                    raise ValueError("Unknown saved story visual prompt style.")
                visuals = [PromptFactory.build_story_visual_prompt(story, scene)
                           for scene in blueprint.scenes]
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
                if not isinstance(self.assembler, FFmpegVideoAssembler):
                    raise ValueError("Native audio requires the FFmpeg assembler.")
                outputs = NativeVideo(self.settings, self.assembler, self.generator).run(
                    blueprint, visuals,
                    output_dir, video_format, max_video_clips, flexible_duration=flexible_duration,
                )
                rotation.record(topic, blueprint.title)
                return outputs
            GeneratedVisuals.validate_limit(len(blueprint.scenes), video_format, max_video_clips)
            audio_dir = output_dir / "audio"
            audio_files = [audio_dir / f"scene_{index:02d}.mp3"
                           for index in range(1, len(blueprint.scenes) + 1)]
            tts_timings = None
            if continuous_video:
                if not isinstance(self.assembler, FFmpegVideoAssembler):
                    raise ValueError("Continuous video requires the FFmpeg assembler.")
                audio_files, tts_timings = asyncio.run(
                    prepare_timed_narration(self.audio, blueprint.scenes, output_dir)
                )
                self.assembler.validate_tts_timings(tts_timings, audio_files)
            elif not all(path.is_file() for path in audio_files):
                audio_files = asyncio.run(self.audio.synthesize_scenes(blueprint.scenes, audio_dir))
            if isinstance(self.assembler, FFmpegVideoAssembler):
                self.assembler.validate_narration(
                    audio_files, video_format, flexible_duration=flexible_duration,
                )
            if continuous_video:
                if not isinstance(self.assembler, FFmpegVideoAssembler):
                    raise ValueError("Continuous video requires the FFmpeg assembler.")
                clips, short_clip = ContinuousVideo(self.settings, self.assembler, self.generator).render(
                    visuals, audio_files, output_dir, video_format,
                    blueprint.short_scene_index, max_video_clips,
                )
            else:
                clips, short_clip = GeneratedVisuals(self.settings, self.generator).render(
                    visuals, output_dir, video_format,
                    blueprint.short_scene_index, max_video_clips,
                )
            outputs = self.assembler.assemble(
                blueprint, clips, audio_files, output_dir,
                video_format=video_format, short_image=short_clip,
                flexible_duration=flexible_duration,
                **({"tts_timings": tts_timings} if continuous_video else {}),
            )
            rotation.record(topic, blueprint.title)
            return outputs
