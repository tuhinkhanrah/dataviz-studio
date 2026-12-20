import asyncio
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

from config.settings import Settings
from core.interfaces import (
    ChartRenderer,
    Niche,
    ScriptWriter,
    SpeechSynthesizer,
    VideoAssembler,
    VideoGenerator,
)
from core.models import DatasetSummary, ScriptBlueprint, VideoFormat
from niches.topic_rotation import TopicRotationManager
from services.audio_engine import EdgeSpeechSynthesizer, prepare_timed_narration, validate_resume_voice
from services.chart_renderer import MatplotlibChartRenderer
from services.continuous_video import ContinuousVideo
from services.native_video import NativeVideo
from services.prompt_factory import PromptFactory
from services.script_generator import GeminiScriptGenerator
from services.video_assembler import FFmpegVideoAssembler, ShortNarrationTooLong
from services.video_generator import GeneratedVisuals

logger = logging.getLogger(__name__)


class VideoPipeline:
    def __init__(
        self,
        niche: Niche,
        settings: Settings,
        *,
        script_writer: ScriptWriter | None = None,
        chart_renderer: ChartRenderer | None = None,
        audio_engine: SpeechSynthesizer | None = None,
        video_assembler: VideoAssembler | None = None,
        video_generator: VideoGenerator | None = None,
    ) -> None:
        self.niche = niche
        self.settings = settings
        self.script_writer = script_writer
        self.chart_renderer = chart_renderer or MatplotlibChartRenderer()
        self.audio_engine = audio_engine or EdgeSpeechSynthesizer(settings, niche.name)
        self.video_assembler = video_assembler or FFmpegVideoAssembler(settings)
        self.video_generator = video_generator

    def run(
        self, video_format: VideoFormat = "all", *, resume_dir: Path | None = None,
        ai_video: bool = False, max_video_clips: int = 31, native_audio: bool = False,
        continuous_video: bool = False,
    ) -> dict[str, Path]:
        if continuous_video and (
            not ai_video or native_audio or self.settings.video_provider != "gemini"
            or not 3 <= self.settings.gemini_video_duration_seconds <= 10
            or not isinstance(self.video_assembler, FFmpegVideoAssembler)
        ):
            raise ValueError("Continuous video requires Gemini AI video, 3–10 second clips, FFmpeg and TTS.")
        if native_audio and not ai_video:
            raise ValueError("Native audio requires AI video; pass --ai-video.")
        if native_audio and (
            not isinstance(self.video_assembler, FFmpegVideoAssembler)
            or self.settings.video_provider != "gemini"
            or self.video_assembler.video_motion
        ):
            raise ValueError("Native audio requires the Gemini provider and FFmpeg without --motion.")
        if ai_video and max_video_clips < 1:
            raise ValueError("The maximum video clip count must be positive.")
        if not native_audio and isinstance(self.audio_engine, EdgeSpeechSynthesizer):
            _ = self.audio_engine.voice
        rotation = TopicRotationManager(self.settings.state_dir, self.niche.name)
        with rotation.locked():
            if resume_dir is not None:
                return self._resume_assembly(
                    video_format, rotation, resume_dir, ai_video, max_video_clips, native_audio,
                    continuous_video,
                )
            return self._run_selected(
                video_format, rotation, ai_video, max_video_clips, native_audio, continuous_video,
            )

    def _run_selected(
        self, video_format: VideoFormat, rotation: TopicRotationManager,
        ai_video: bool, max_video_clips: int, native_audio: bool, continuous_video: bool,
    ) -> dict[str, Path]:
        started = time.monotonic()
        logger.info(
            "Starting video pipeline for niche '%s' (format: %s)",
            self.niche.name,
            video_format,
        )
        logger.info("Fetching and summarizing source data")
        topic, dataset, fingerprints = rotation.select(self.niche)
        logger.info(
            "Source data ready: %d series, %d observations",
            len(dataset.series),
            sum(len(series.observations) for series in dataset.series),
        )
        logger.info("Generating script")
        writer = self.script_writer or GeminiScriptGenerator(self.settings)
        blueprint = writer.generate(dataset, self.niche.persona, video_format)
        self._validate_metric_references(dataset, blueprint)
        logger.info("Script validated: %d scenes", len(blueprint.scenes))

        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output_dir = Path(self.settings.output_base_dir) / self.niche.name / timestamp
        output_dir.mkdir(parents=True, exist_ok=False)
        logger.info("Saving dataset and script to %s", output_dir)
        (output_dir / "dataset_summary.json").write_text(
            dataset.model_dump_json(indent=2),
            encoding="utf-8",
        )
        (output_dir / "script_blueprint.json").write_text(
            blueprint.model_dump_json(indent=2),
            encoding="utf-8",
        )
        metadata: dict[str, str | int] = {
            "video_format": video_format, "visual_mode": "ai_video" if ai_video else "charts",
            "audio_mode": "native" if native_audio else "tts",
        }
        if not native_audio and isinstance(self.audio_engine, EdgeSpeechSynthesizer):
            metadata["tts_voice"] = self.audio_engine.voice
        if ai_video:
            metadata["video_provider"] = self.settings.video_provider
            if self.settings.video_provider == "gemini":
                metadata["video_model"] = self.settings.gemini_video_model
                metadata["video_duration"] = self.settings.gemini_video_duration_seconds
        if continuous_video:
            metadata["continuous_video"] = True
        (output_dir / "run_metadata.json").write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )
        logger.info("Saved run to %s; resume here if interrupted", output_dir)
        if native_audio:
            outputs = self._generate_native(dataset, blueprint, output_dir, video_format, max_video_clips)
            rotation.record(topic, dataset, fingerprints, blueprint.title)
            logger.info("Recorded completed topic in %s", rotation.history_path)
            return outputs
        if ai_video:
            GeneratedVisuals.validate_limit(len(blueprint.scenes), video_format, max_video_clips)

        original_dir = output_dir
        tts_timings = None
        for attempt in range(3):
            logger.info("Synthesizing narration for %d scenes", len(blueprint.scenes))
            if continuous_video:
                if not isinstance(self.video_assembler, FFmpegVideoAssembler):
                    raise ValueError("Continuous video requires the FFmpeg assembler.")
                audio_files, tts_timings = asyncio.run(
                    prepare_timed_narration(self.audio_engine, blueprint.scenes, output_dir)
                )
                self.video_assembler.validate_tts_timings(tts_timings, audio_files)
            else:
                audio_files = asyncio.run(
                    self.audio_engine.synthesize_scenes(blueprint.scenes, output_dir / "audio")
                )
            if not (
                video_format == "short"
                and isinstance(writer, GeminiScriptGenerator)
                and isinstance(self.video_assembler, FFmpegVideoAssembler)
            ):
                break
            try:
                self.video_assembler.validate_narration(audio_files, video_format)
            except ShortNarrationTooLong as error:
                if attempt == 2:
                    raise ValueError(
                        f"Short narration remains too long after two rewrites: {error}"
                    ) from error
                logger.warning(
                    "Short narration is %.1f seconds; rewriting before rendering (attempt %d/2)",
                    error.duration, attempt + 1,
                )
                blueprint = writer.shorten_short(blueprint, error.duration)
                self._validate_metric_references(dataset, blueprint)
                output_dir = original_dir / f"rewrite_{attempt + 1:02d}"
                output_dir.mkdir(parents=True, exist_ok=False)
                (output_dir / "dataset_summary.json").write_text(
                    dataset.model_dump_json(indent=2), encoding="utf-8",
                )
                (output_dir / "script_blueprint.json").write_text(
                    blueprint.model_dump_json(indent=2), encoding="utf-8",
                )
                (output_dir / "run_metadata.json").write_text(
                    json.dumps(metadata, indent=2), encoding="utf-8",
                )
                logger.info("Saved rewritten run to %s", output_dir)
                continue
            break
        logger.info("Narration ready: %d audio files", len(audio_files))
        if ai_video:
            images, short_image = self._generate_visuals(
                dataset, blueprint, audio_files, output_dir, video_format, max_video_clips,
                continuous_video=continuous_video,
            )
        else:
            chart_dir = output_dir / "charts"
            logger.info("Rendering charts for %d scenes", len(blueprint.scenes))
            images = []
            for index, scene in enumerate(blueprint.scenes):
                logger.info("Rendering chart %d/%d", index + 1, len(blueprint.scenes))
                images.append(
                    self.chart_renderer.render(
                        dataset,
                        scene,
                        chart_dir / f"scene_{index + 1:02d}.png",
                        vertical=video_format == "short",
                    )
                )
            short_image = None
            if video_format == "all":
                logger.info(
                    "Rendering vertical chart for Short from scene %d",
                    blueprint.short_scene_index + 1,
                )
                short_image = self.chart_renderer.render(
                    dataset,
                    blueprint.scenes[blueprint.short_scene_index],
                    chart_dir / "short.png",
                    vertical=True,
                )
        logger.info("Assembling %s format and subtitles", video_format)
        outputs = self.video_assembler.assemble(
            blueprint,
            images,
            audio_files,
            output_dir,
            video_format=video_format,
            short_image=short_image,
            **({"tts_timings": tts_timings} if continuous_video else {}),
        )
        rotation.record(topic, dataset, fingerprints, blueprint.title)
        logger.info("Recorded completed topic in %s", rotation.history_path)
        logger.info(
            "Video pipeline completed in %.1f seconds", time.monotonic() - started
        )
        return outputs

    def _resume_assembly(
        self, video_format: VideoFormat, rotation: TopicRotationManager, output_dir: Path,
        ai_video: bool, max_video_clips: int, native_audio: bool, continuous_video: bool,
    ) -> dict[str, Path]:
        logger.info("Resuming %s assembly from %s", video_format, output_dir)
        dataset = DatasetSummary.model_validate_json(
            (output_dir / "dataset_summary.json").read_text(encoding="utf-8")
        )
        blueprint = ScriptBlueprint.model_validate_json(
            (output_dir / "script_blueprint.json").read_text(encoding="utf-8")
        )
        metadata_path = output_dir / "run_metadata.json"
        metadata = {}
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if not isinstance(metadata, dict) or metadata.get("video_format") != video_format:
                raise ValueError("Resume format does not match the saved run format.")
            if metadata.get("visual_mode", "charts") != ("ai_video" if ai_video else "charts"):
                raise ValueError("Resume visual mode does not match the saved run.")
            if metadata.get("audio_mode", "tts") != ("native" if native_audio else "tts"):
                raise ValueError("Resume audio mode does not match the saved run.")
            if metadata.get("continuous_video", False) != continuous_video:
                raise ValueError("Resume continuity mode does not match the saved run.")
            if ai_video and (
                metadata.get("video_provider") != self.settings.video_provider
                or (self.settings.video_provider == "gemini" and (
                    metadata.get("video_model") != self.settings.gemini_video_model
                    or metadata.get("video_duration") != self.settings.gemini_video_duration_seconds
                ))
            ):
                raise ValueError("Resume video provider settings do not match the saved run.")
        elif video_format != "all":
            raise ValueError(
                "This older run has no saved format metadata; only an 'all' run "
                "with its vertical highlight chart can be resumed."
            )
        elif ai_video:
            raise ValueError("Cannot resume AI video without saved visual mode metadata.")
        if dataset.niche != self.niche.name:
            raise ValueError("Saved dataset does not match the selected niche.")
        self._validate_metric_references(dataset, blueprint)
        images = [
            output_dir / "charts" / f"scene_{index:02d}.png"
            for index in range(1, len(blueprint.scenes) + 1)
        ]
        audio_files = [
            output_dir / "audio" / f"scene_{index:02d}.mp3"
            for index in range(1, len(blueprint.scenes) + 1)
        ]
        short_image = output_dir / "charts" / "short.png" if video_format == "all" else None
        required = [] if ai_video else images + audio_files + (
            [short_image] if short_image is not None else []
        )
        missing = [path for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Cannot resume: missing saved media file {missing[0]}.")

        if not native_audio:
            validate_resume_voice(
                self.audio_engine, metadata, metadata_path, output_dir, len(blueprint.scenes),
                may_synthesize=ai_video, timed=continuous_video,
            )

        if dataset.topic_id is None:
            raise ValueError("Cannot resume: the saved dataset has no topic ID.")
        topic, current_dataset, fingerprints = rotation.select(self.niche, topic_id=dataset.topic_id)
        if (
            dataset.topic_id != topic.id
            or rotation.fingerprints(topic, dataset) != fingerprints
            or dataset.recent_titles != current_dataset.recent_titles
            or dataset.chart_style != current_dataset.chart_style
            or dataset.palette_index != current_dataset.palette_index
        ):
            raise ValueError(
                "Cannot resume: the selected topic, source data, or rotation history "
                "has changed since this run. Start a new run instead."
            )
        if native_audio:
            outputs = self._generate_native(dataset, blueprint, output_dir, video_format, max_video_clips)
            rotation.record(topic, dataset, fingerprints, blueprint.title)
            logger.info("Recorded completed topic in %s", rotation.history_path)
            return outputs
        tts_timings = None
        if ai_video:
            GeneratedVisuals.validate_limit(len(blueprint.scenes), video_format, max_video_clips)
            if continuous_video:
                if not isinstance(self.video_assembler, FFmpegVideoAssembler):
                    raise ValueError("Continuous video requires the FFmpeg assembler.")
                audio_files, tts_timings = asyncio.run(
                    prepare_timed_narration(self.audio_engine, blueprint.scenes, output_dir)
                )
                self.video_assembler.validate_tts_timings(tts_timings, audio_files)
            elif not all(path.is_file() for path in audio_files):
                logger.info("Regenerating narration for incomplete AI video run")
                audio_files = asyncio.run(
                    self.audio_engine.synthesize_scenes(blueprint.scenes, output_dir / "audio")
                )
            images, short_image = self._generate_visuals(
                dataset, blueprint, audio_files, output_dir, video_format, max_video_clips,
                continuous_video=continuous_video,
            )
        outputs = self.video_assembler.assemble(
            blueprint, images, audio_files, output_dir,
            video_format=video_format, short_image=short_image,
            **({"tts_timings": tts_timings} if continuous_video else {}),
        )
        rotation.record(topic, dataset, fingerprints, blueprint.title)
        logger.info("Recorded completed topic in %s", rotation.history_path)
        return outputs

    def _generate_native(
        self, dataset: DatasetSummary, blueprint: ScriptBlueprint, output_dir: Path,
        video_format: VideoFormat, max_video_clips: int,
    ) -> dict[str, Path]:
        if not isinstance(self.video_assembler, FFmpegVideoAssembler):
            raise ValueError("Native audio requires the FFmpeg assembler.")
        visuals = [PromptFactory.build_data_visual_prompt(dataset, scene)
                   for scene in blueprint.scenes]
        return NativeVideo(self.settings, self.video_assembler, self.video_generator).run(
            blueprint, visuals, output_dir, video_format, max_video_clips,
        )

    def _generate_visuals(
        self, dataset: DatasetSummary, blueprint: ScriptBlueprint,
        audio_files: list[Path], output_dir: Path, video_format: VideoFormat,
        max_video_clips: int, *, continuous_video: bool = False,
    ) -> tuple[list[Path], Path | None]:
        GeneratedVisuals.validate_limit(len(blueprint.scenes), video_format, max_video_clips)
        if isinstance(self.video_assembler, FFmpegVideoAssembler):
            self.video_assembler.validate_narration(audio_files, video_format)
        prompts_path = output_dir / "visual_prompts.json"
        if prompts_path.exists():
            prompts = json.loads(prompts_path.read_text(encoding="utf-8"))
            if (
                not isinstance(prompts, list) or len(prompts) != len(blueprint.scenes)
                or any(not isinstance(prompt, str) or not prompt.strip() for prompt in prompts)
            ):
                raise ValueError(f"Invalid saved visual prompts: {prompts_path}")
        else:
            if (output_dir / "visuals").exists():
                logger.warning(
                    "This older run has no saved visual prompts; review existing clips "
                    "against the current prompt template before publishing."
                )
            prompts = [PromptFactory.build_data_visual_prompt(dataset, scene)
                       for scene in blueprint.scenes]
            prompts_path.write_text(json.dumps(prompts, indent=2), encoding="utf-8")
        if continuous_video:
            if not isinstance(self.video_assembler, FFmpegVideoAssembler):
                raise ValueError("Continuous video requires the FFmpeg assembler.")
            return ContinuousVideo(self.settings, self.video_assembler, self.video_generator).render(
                prompts, audio_files, output_dir, video_format, blueprint.short_scene_index, max_video_clips,
            )
        return GeneratedVisuals(self.settings, self.video_generator).render(
            prompts, output_dir, video_format, blueprint.short_scene_index, max_video_clips,
        )

    @staticmethod
    def _validate_metric_references(
        dataset: DatasetSummary,
        blueprint: ScriptBlueprint,
    ) -> None:
        if not dataset.series:
            raise ValueError("The dataset has no series to render.")
        valid_keys = {series.key for series in dataset.series}
        invalid_keys = {
            scene.metric_key
            for scene in blueprint.scenes
            if scene.metric_key is not None and scene.metric_key not in valid_keys
        }
        invalid_keys.update(
            key for scene in blueprint.scenes for key in scene.comparison_metrics
            if key not in valid_keys
        )
        if invalid_keys:
            invalid_list = ", ".join(sorted(invalid_keys))
            raise ValueError(f"Script references unknown metric keys: {invalid_list}")
        for scene in blueprint.scenes:
            if scene.chart_view == "comparison":
                keys = scene.comparison_metrics or [item.key for item in dataset.series[:4]]
                if len(keys) < 2:
                    raise ValueError("A comparison scene requires at least two series.")
            else:
                keys = [scene.metric_key or dataset.series[0].key]
            for key in keys:
                series = next(item for item in dataset.series if item.key == key)
                if not any(
                    (scene.visual_start is None or obs.observed_at >= scene.visual_start)
                    and (scene.visual_end is None or obs.observed_at <= scene.visual_end)
                    for obs in series.observations
                ):
                    raise ValueError(f"Scene '{scene.title}' has no observations for {key} in its visual range.")
