import asyncio
import hashlib
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from config.settings import Settings
from core.interfaces import (
    AdvancedVideoAssembler,
    ChartRenderer,
    ImageGenerator,
    Niche,
    ScriptWriter,
    SpeechSynthesizer,
    VideoAssembler,
    VideoGenerator,
)
from core.models import ChartCue, ChartMode, DatasetSummary, ScriptBlueprint, VideoFormat
from core.niche_policy import DATA_NICHES, PLUGINS
from niches.topic_rotation import TopicRotationManager
from services.audio_engine import EdgeSpeechSynthesizer, prepare_narration, validate_resume_voice
from services.chart_renderer import MatplotlibChartRenderer
from services.continuous_video import ContinuousVideo, validate_max_slowdown
from services.continuity import prepare_continuity_sheet
from services.continuity_review import ContinuityReviewer
from services.visual_quality import write_visual_quality_report
from services.native_video import NativeVideo
from services.image_generator import GeneratedImages
from services.hybrid_visuals import HybridVisuals
from services.prompt_factory import PromptFactory
from services.script_generator import GeminiScriptGenerator, normalize_monthly_extremes, validate_data_wording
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
        image_generator: ImageGenerator | None = None,
    ) -> None:
        self.niche = niche
        self.settings = settings
        self.script_writer = script_writer
        self.chart_renderer = chart_renderer or MatplotlibChartRenderer()
        self.audio_engine = audio_engine or EdgeSpeechSynthesizer(settings, niche.name)
        self.video_assembler = video_assembler or FFmpegVideoAssembler(settings)
        self.video_generator = video_generator
        self.image_generator = image_generator

    def run(
        self, video_format: VideoFormat = "all", *, resume_dir: Path | None = None,
        ai_video: bool = True, max_video_clips: int = 31, native_audio: bool = False,
        continuous_video: bool = False, chart_mode: ChartMode | None = None,
        continuous_video_max_slowdown: float = 1.0,
        visual_mode: Literal["video", "images", "hybrid"] = "video",
        allow_paid_images: bool = False, max_images: int = 31, allow_paid_video: bool = False,
    ) -> dict[str, Path]:
        validate_max_slowdown(continuous_video_max_slowdown, continuous_video=continuous_video)
        if not ai_video and visual_mode == "video":
            raise ValueError("All videos require AI-generated video; chart-only runs are no longer supported.")
        if visual_mode not in ("video", "images", "hybrid"):
            raise ValueError("Unknown data visual mode.")
        if visual_mode in ("images", "hybrid"):
            if self.niche.name not in DATA_NICHES:
                raise ValueError("Image and hybrid modes require a supported data niche.")
            if not allow_paid_images:
                raise ValueError("Image generation requires explicit paid image consent.")
            if max_images < 1:
                raise ValueError("The maximum image request count must be positive.")
            if native_audio or continuous_video or chart_mode == "ai-generated":
                raise ValueError("Data image and hybrid modes require TTS and data-backed charts, without continuous video.")
        if visual_mode == "hybrid" and (
            not allow_paid_video or not isinstance(self.video_assembler, AdvancedVideoAssembler)
            or self.settings.video_provider != "gemini"
        ):
            raise ValueError("Data hybrid mode requires paid video consent, Gemini, and the FFmpeg assembler.")
        if chart_mode not in (None, "ai-generated", "timed-overlay"):
            raise ValueError("Unknown chart mode.")
        if chart_mode is not None and self.niche.name not in DATA_NICHES:
            raise ValueError("Chart modes are supported only for data niches.")
        mode = chart_mode
        if mode and (
            self.niche.name not in DATA_NICHES
            or native_audio or continuous_video
            or not isinstance(self.video_assembler, AdvancedVideoAssembler)
        ):
            raise ValueError(
                "Chart modes require a data niche with FFmpeg and TTS, "
                "without native audio or continuous video."
            )
        if continuous_video and (
            native_audio or self.settings.video_provider != "gemini"
            or not 3 <= self.settings.gemini_video_duration_seconds <= 10
            or not isinstance(self.video_assembler, AdvancedVideoAssembler)
        ):
            raise ValueError("Continuous video requires Gemini AI video, 3–10 second clips, FFmpeg and TTS.")
        if native_audio and (
            not isinstance(self.video_assembler, AdvancedVideoAssembler)
            or self.settings.video_provider != "gemini"
            or self.video_assembler.video_motion
        ):
            raise ValueError("Native audio requires the Gemini provider and FFmpeg without --motion.")
        if max_video_clips < 1:
            raise ValueError("The maximum video clip count must be positive.")
        if not native_audio and isinstance(self.audio_engine, EdgeSpeechSynthesizer):
            _ = self.audio_engine.voice
        rotation = TopicRotationManager(self.settings.state_dir, self.niche.name)
        with rotation.locked():
            if resume_dir is not None:
                return self._resume_assembly(
                    video_format, rotation, resume_dir, max_video_clips, native_audio,
                    continuous_video, mode, continuous_video_max_slowdown,
                    visual_mode, allow_paid_images, max_images, allow_paid_video,
                )
            return self._run_selected(
                video_format, rotation, max_video_clips, native_audio, continuous_video,
                mode, continuous_video_max_slowdown, visual_mode, allow_paid_images, max_images, allow_paid_video,
            )

    def _run_selected(
        self, video_format: VideoFormat, rotation: TopicRotationManager,
        max_video_clips: int, native_audio: bool, continuous_video: bool,
        mode: ChartMode | None, continuous_video_max_slowdown: float,
        visual_mode: Literal["video", "images", "hybrid"], allow_paid_images: bool,
        max_images: int, allow_paid_video: bool,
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
        blueprint = normalize_monthly_extremes(dataset, writer.generate(dataset, self.niche.persona, video_format))
        self._validate_metric_references(dataset, blueprint)
        validate_data_wording(dataset, blueprint)
        if mode or visual_mode in ("images", "hybrid"):
            self._validate_chart_selection(blueprint)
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
            "video_format": video_format,
            "audio_mode": "native" if native_audio else "tts",
        }
        if self.niche.name in PLUGINS:
            metadata["niche_adapter"] = PLUGINS[self.niche.name].adapter
        if visual_mode in ("images", "hybrid"):
            metadata["visual_mode"] = visual_mode
        else:
            metadata["ai_video_only"] = True
        if not native_audio and isinstance(self.audio_engine, EdgeSpeechSynthesizer):
            metadata["tts_voice"] = self.audio_engine.voice
        if visual_mode in ("video", "hybrid"):
            metadata["video_provider"] = self.settings.video_provider
            if self.settings.video_provider == "gemini":
                metadata["video_model"] = self.settings.gemini_video_model
                metadata["video_duration"] = self.settings.gemini_video_duration_seconds
        if continuous_video:
            metadata["continuous_video"] = True
        if mode:
            metadata["chart_mode"] = mode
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
        if visual_mode == "video":
            GeneratedVisuals.validate_limit(len(blueprint.scenes), video_format, max_video_clips)
        else:
            self._validate_image_limit(len(blueprint.scenes), video_format, max_images)

        original_dir = output_dir
        tts_timings = None
        for attempt in range(3):
            logger.info("Synthesizing narration for %d scenes", len(blueprint.scenes))
            if continuous_video or mode == "timed-overlay":
                if not isinstance(self.video_assembler, AdvancedVideoAssembler):
                    raise ValueError("Continuous video requires the FFmpeg assembler.")
            audio_files, tts_timings = asyncio.run(prepare_narration(
                self.audio_engine, blueprint.scenes, output_dir,
                timed=continuous_video or mode == "timed-overlay", reuse_existing=False,
            ))
            if continuous_video or mode == "timed-overlay":
                assert isinstance(self.video_assembler, AdvancedVideoAssembler)
                if tts_timings is None:
                    raise ValueError("Timed video requires narration timings.")
                self.video_assembler.validate_tts_timings(tts_timings, audio_files)
            if not (
                video_format == "short"
                and isinstance(writer, GeminiScriptGenerator)
                and isinstance(self.video_assembler, AdvancedVideoAssembler)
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
                blueprint = normalize_monthly_extremes(dataset, writer.shorten_short(blueprint, error.duration))
                self._validate_metric_references(dataset, blueprint)
                validate_data_wording(dataset, blueprint)
                if mode or visual_mode in ("images", "hybrid"):
                    self._validate_chart_selection(blueprint)
                if visual_mode in ("images", "hybrid"):
                    self._validate_image_limit(len(blueprint.scenes), video_format, max_images)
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
        outputs = self._render_and_assemble(
            dataset, blueprint, audio_files, output_dir, video_format, max_video_clips,
            continuous_video, mode, continuous_video_max_slowdown, tts_timings, writer,
            visual_mode, allow_paid_images, max_images, allow_paid_video,
        )
        rotation.record(topic, dataset, fingerprints, blueprint.title)
        logger.info("Recorded completed topic in %s", rotation.history_path)
        logger.info(
            "Video pipeline completed in %.1f seconds", time.monotonic() - started
        )
        return outputs

    def _resume_assembly(
        self, video_format: VideoFormat, rotation: TopicRotationManager, output_dir: Path,
        max_video_clips: int, native_audio: bool, continuous_video: bool,
        mode: ChartMode | None, continuous_video_max_slowdown: float,
        visual_mode: Literal["video", "images", "hybrid"], allow_paid_images: bool,
        max_images: int, allow_paid_video: bool,
    ) -> dict[str, Path]:
        logger.info("Resuming %s assembly from %s", video_format, output_dir)
        dataset = DatasetSummary.model_validate_json(
            (output_dir / "dataset_summary.json").read_text(encoding="utf-8")
        )
        blueprint = ScriptBlueprint.model_validate_json(
            (output_dir / "script_blueprint.json").read_text(encoding="utf-8")
        )
        metadata_path = output_dir / "run_metadata.json"
        if not metadata_path.exists():
            raise ValueError("Cannot resume without saved run metadata.")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if isinstance(metadata, dict) and "short_mixed_video_clips" in metadata:
            raise ValueError("Mixed Short runs cannot be resumed automatically; inspect them before retrying.")
        if not isinstance(metadata, dict) or metadata.get("video_format") != video_format:
            raise ValueError("Resume format does not match the saved run format.")
        if "niche_adapter" in metadata and (
            self.niche.name not in PLUGINS or metadata["niche_adapter"] != PLUGINS[self.niche.name].adapter
        ):
            raise ValueError("Saved data adapter does not match the configured niche.")
        if visual_mode in ("images", "hybrid"):
            if metadata.get("visual_mode") != visual_mode or metadata.get("ai_video_only") is True:
                raise ValueError("Resume visual mode does not match the saved run.")
        elif ("visual_mode" in metadata and metadata["visual_mode"] != "ai_video") or (
            "ai_video_only" in metadata and metadata["ai_video_only"] is not True
        ) or ("visual_mode" not in metadata and metadata.get("ai_video_only") is not True):
            raise ValueError("Saved run is not an AI-video-only run.")
        if metadata.get("audio_mode", "tts") != ("native" if native_audio else "tts"):
            raise ValueError("Resume audio mode does not match the saved run.")
        if metadata.get("continuous_video", False) != continuous_video:
            raise ValueError("Resume continuity mode does not match the saved run.")
        legacy_split = metadata.get("hybrid_charts", False)
        if not isinstance(legacy_split, bool) or (legacy_split and metadata.get("chart_mode") is not None):
            raise ValueError("Saved chart mode metadata is invalid.")
        saved_mode = "split" if legacy_split else metadata.get("chart_mode")
        if saved_mode != mode:
            raise ValueError("Resume chart mode does not match the saved run.")
        if visual_mode in ("video", "hybrid") and (
            metadata.get("video_provider") != self.settings.video_provider
            or (self.settings.video_provider == "gemini" and (
                metadata.get("video_model") != self.settings.gemini_video_model
                or metadata.get("video_duration") != self.settings.gemini_video_duration_seconds
            ))
        ):
            raise ValueError("Resume video provider settings do not match the saved run.")
        if dataset.niche != self.niche.name:
            raise ValueError("Saved dataset does not match the selected niche.")
        self._validate_metric_references(dataset, blueprint)
        validate_data_wording(dataset, blueprint)
        if mode or visual_mode in ("images", "hybrid"):
            self._validate_chart_selection(blueprint)
        if not native_audio:
            validate_resume_voice(
                self.audio_engine, metadata, metadata_path, output_dir, len(blueprint.scenes),
                may_synthesize=True, timed=continuous_video or mode == "timed-overlay",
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
        if visual_mode == "video":
            GeneratedVisuals.validate_limit(len(blueprint.scenes), video_format, max_video_clips)
        else:
            self._validate_image_limit(len(blueprint.scenes), video_format, max_images)
        if continuous_video or mode == "timed-overlay":
            if not isinstance(self.video_assembler, AdvancedVideoAssembler):
                raise ValueError("Continuous video requires the FFmpeg assembler.")
        if visual_mode in ("images", "hybrid") and (output_dir / "scene_images").exists() and any(
            not (output_dir / "audio" / f"scene_{index:02d}.mp3").is_file()
            for index in range(1, len(blueprint.scenes) + 1)
        ):
            raise ValueError("Cannot resume paid images with missing narration files.")
        audio_files, tts_timings = asyncio.run(prepare_narration(
            self.audio_engine, blueprint.scenes, output_dir,
            timed=continuous_video or mode == "timed-overlay", reuse_existing=True,
        ))
        if continuous_video or mode == "timed-overlay":
            assert isinstance(self.video_assembler, AdvancedVideoAssembler)
            if tts_timings is None:
                raise ValueError("Timed video requires narration timings.")
            self.video_assembler.validate_tts_timings(tts_timings, audio_files)
        outputs = self._render_and_assemble(
            dataset, blueprint, audio_files, output_dir, video_format, max_video_clips,
            continuous_video, mode, continuous_video_max_slowdown, tts_timings, self.script_writer,
            visual_mode, allow_paid_images, max_images, allow_paid_video,
        )
        rotation.record(topic, dataset, fingerprints, blueprint.title)
        logger.info("Recorded completed topic in %s", rotation.history_path)
        return outputs

    def _render_and_assemble(
        self, dataset: DatasetSummary, blueprint: ScriptBlueprint, audio_files: list[Path],
        output_dir: Path, video_format: VideoFormat, max_video_clips: int,
        continuous_video: bool, mode: ChartMode | None, continuous_video_max_slowdown: float,
        tts_timings: list[Path] | None, writer: ScriptWriter | None,
        visual_mode: Literal["video", "images", "hybrid"] = "video",
        allow_paid_images: bool = False, max_images: int = 31, allow_paid_video: bool = False,
    ) -> dict[str, Path]:
        if continuous_video:
            ContinuityReviewer.check_source_review(output_dir)
            if self.settings.continuity_ai_qa:
                ContinuityReviewer(self.settings).review_facts(dataset, blueprint, output_dir)
        overlays = None
        timed_charts = None
        if mode == "timed-overlay":
            if tts_timings is None:
                raise ValueError("Timed chart overlays require narration timings.")
            timed_charts = self._prepare_chart_intervals(
                dataset, blueprint, tts_timings, audio_files, output_dir, writer,
            )
            overlays = self._render_chart_overlays(
                dataset, blueprint, output_dir, video_format, compact=True,
            )
        elif visual_mode == "images":
            overlays = self._render_chart_overlays(dataset, blueprint, output_dir, video_format)
        elif visual_mode == "hybrid":
            if not isinstance(self.video_assembler, AdvancedVideoAssembler):
                raise ValueError("Hybrid charts require the FFmpeg assembler.")
            durations, _ = self.video_assembler.validate_narration(audio_files, video_format)
            overlays = self._render_chart_overlays(dataset, blueprint, output_dir, video_format, compact=True)
            timed_charts = (
                [(0.0, duration) if chart is not None else None
                 for chart, duration in zip(overlays[0], durations)],
                ["bottom" if chart is not None else None for chart in overlays[0]],
            )
        if visual_mode == "images":
            if isinstance(self.video_assembler, AdvancedVideoAssembler):
                self.video_assembler.validate_narration(audio_files, video_format)
            prompts = [json.dumps({
                "topic": dataset.title, "scene": scene.title,
                "visual_context": scene.visual_notes or scene.title,
            }, ensure_ascii=True) for scene in blueprint.scenes]
            images, short_image = GeneratedImages(self.settings, self.image_generator).render(
                prompts, output_dir, video_format, blueprint.short_scene_index, max_images,
                allow_paid_images=allow_paid_images,
            )
        elif visual_mode == "hybrid":
            assert isinstance(self.video_assembler, AdvancedVideoAssembler)
            prompts = [PromptFactory.build_data_visual_prompt(dataset, scene) for scene in blueprint.scenes]
            image_prompts = [json.dumps({
                "topic": dataset.title, "scene": scene.title,
                "visual_context": scene.visual_notes or scene.title,
            }, ensure_ascii=True) for scene in blueprint.scenes]
            images, short_image = HybridVisuals(
                self.settings, self.video_assembler, image_generator=self.image_generator,
                video_generator=self.video_generator,
            ).render(
                prompts, audio_files, output_dir, video_format, blueprint.short_scene_index,
                max_images, max_video_clips, allow_paid_images=allow_paid_images,
                allow_paid_video=allow_paid_video, image_prompts=image_prompts,
            )
        else:
            images, short_image = self._generate_visuals(
                dataset, blueprint, audio_files, output_dir, video_format, max_video_clips,
                continuous_video=continuous_video,
                continuous_video_max_slowdown=continuous_video_max_slowdown,
                tts_timings=tts_timings,
                chart_mode=mode,
                chart_positions=timed_charts[1] if timed_charts else None,
            )
        logger.info("Assembling %s format and subtitles", video_format)
        outputs = self.video_assembler.assemble(
            blueprint, images, audio_files, output_dir,
            video_format=video_format, short_image=short_image,
            **({"tts_timings": tts_timings} if tts_timings is not None else {}),
            **({"smooth_transitions": True} if continuous_video else {}),
            **({"color_grade": True} if continuous_video else {}),
            **({"continuous_video_max_slowdown": continuous_video_max_slowdown}
               if continuous_video else {}),
            **({"chart_overlays": overlays[0], "short_chart": overlays[1]} if overlays else {}),
            **({"chart_intervals": timed_charts[0], "chart_positions": timed_charts[1]}
               if timed_charts is not None else {}),
        )
        if continuous_video:
            outputs["visual_quality"] = write_visual_quality_report(self.video_assembler, outputs, output_dir)
        return outputs

    @staticmethod
    def _validate_image_limit(scene_count: int, video_format: VideoFormat, max_images: int) -> None:
        count = scene_count + (video_format == "all")
        if count > max_images:
            raise ValueError(f"This run needs {count} generated images, exceeding the limit of {max_images}.")

    @staticmethod
    def _validate_chart_selection(blueprint: ScriptBlueprint) -> None:
        if not any(scene.metric_key is not None or scene.chart_view == "comparison"
                   for scene in blueprint.scenes):
            raise ValueError("The selected chart mode requires at least one scene with a selected data metric.")

    def _prepare_chart_intervals(
        self, dataset: DatasetSummary, blueprint: ScriptBlueprint, timings: list[Path],
        audio_files: list[Path], output_dir: Path, writer: ScriptWriter | None,
    ) -> tuple[list[tuple[float, float] | None], list[str | None]]:
        if (not isinstance(self.video_assembler, AdvancedVideoAssembler)
                or len(timings) != len(blueprint.scenes) or len(audio_files) != len(timings)):
            raise ValueError("Timed chart overlays require timing metadata for every scene.")
        boundaries = [self.video_assembler.read_tts_boundaries(path) for path in timings]
        digest = hashlib.sha256()
        digest.update(blueprint.model_dump_json().encode("utf-8"))
        for path in [*timings, *audio_files]:
            data = path.read_bytes()
            digest.update(len(data).to_bytes(8, "big"))
            digest.update(data)
        fingerprint = digest.hexdigest()
        path = output_dir / "chart_cues.json"
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(saved, dict) or saved.get("input_sha256") != fingerprint:
                raise ValueError("Saved chart cues do not match the script or narration; start a new run.")
            raw_cues = saved.get("cues")
            if not isinstance(raw_cues, list):
                raise ValueError("Saved chart cues are invalid.")
            cues = [ChartCue.model_validate(item) for item in raw_cues]
        else:
            sentences = [[text for _, _, text in scene] for scene in boundaries]
            writer = writer or GeminiScriptGenerator(self.settings)
            cues = [ChartCue.model_validate(cue) for cue in writer.select_chart_cues(dataset, blueprint, sentences)]
        selected = {
            index for index, scene in enumerate(blueprint.scenes)
            if scene.metric_key is not None or scene.chart_view == "comparison"
        }
        if len(cues) != len(selected) or {cue.scene_index for cue in cues} != selected:
            raise ValueError("Chart timing cues must include every selected chart exactly once.")
        intervals: list[tuple[float, float] | None] = [None] * len(boundaries)
        positions: list[str | None] = [None] * len(boundaries)
        for cue in cues:
            scene = boundaries[cue.scene_index]
            if cue.start_sentence > cue.end_sentence or cue.end_sentence >= len(scene):
                raise ValueError("Chart timing cue references an invalid sentence range.")
            start = scene[cue.start_sentence][0]
            end_start, duration, _ = scene[cue.end_sentence]
            end = end_start + duration
            if end <= start:
                raise ValueError("Chart timing cue has an invalid duration.")
            intervals[cue.scene_index] = (start, end)
            positions[cue.scene_index] = cue.position
        if not path.exists():
            path.write_text(json.dumps({
                "input_sha256": fingerprint,
                "cues": [cue.model_dump() for cue in cues],
            }, indent=2), encoding="utf-8")
        return intervals, positions

    def _render_chart_overlays(
        self, dataset: DatasetSummary, blueprint: ScriptBlueprint,
        output_dir: Path, video_format: VideoFormat, *, compact: bool = False,
    ) -> tuple[list[Path | None], Path | None]:
        chart_dir = output_dir / "hybrid_charts"
        charts = [
            self.chart_renderer.render(
                dataset, scene, chart_dir / f"scene_{index + 1:02d}.png",
                vertical=video_format == "short",
                **({"compact": True} if compact else {}),
            ) if scene.metric_key is not None or scene.chart_view == "comparison" else None
            for index, scene in enumerate(blueprint.scenes)
        ]
        short_chart = None
        if video_format == "all" and charts[blueprint.short_scene_index] is not None:
            short_chart = self.chart_renderer.render(
                dataset, blueprint.scenes[blueprint.short_scene_index],
                chart_dir / "short.png", vertical=True,
                **({"compact": True} if compact else {}),
            )
        return charts, short_chart

    def _generate_native(
        self, dataset: DatasetSummary, blueprint: ScriptBlueprint, output_dir: Path,
        video_format: VideoFormat, max_video_clips: int,
    ) -> dict[str, Path]:
        if not isinstance(self.video_assembler, AdvancedVideoAssembler):
            raise ValueError("Native audio requires the FFmpeg assembler.")
        visuals = [PromptFactory.build_data_visual_prompt(dataset, scene)
                   for scene in blueprint.scenes]
        return NativeVideo(self.settings, self.video_assembler, self.video_generator).run(
            blueprint, visuals, output_dir, video_format, max_video_clips,
        )

    def _generate_visuals(
        self, dataset: DatasetSummary, blueprint: ScriptBlueprint,
        audio_files: list[Path], output_dir: Path, video_format: VideoFormat,
        max_video_clips: int, *, continuous_video: bool = False, chart_mode: str | None = None,
        chart_positions: list[str | None] | None = None,
        continuous_video_max_slowdown: float = 1.0,
        tts_timings: list[Path] | None = None,
    ) -> tuple[list[Path], Path | None]:
        GeneratedVisuals.validate_limit(len(blueprint.scenes), video_format, max_video_clips)
        if isinstance(self.video_assembler, AdvancedVideoAssembler):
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
            builder = (PromptFactory.build_data_chart_visual_prompt
                       if chart_mode == "ai-generated" else PromptFactory.build_data_visual_prompt)
            prompts = [builder(dataset, scene) for scene in blueprint.scenes]
            if chart_positions is not None:
                prompts = [
                    PromptFactory.add_chart_overlay_direction(prompt, position)
                    if position is not None else prompt
                    for prompt, position in zip(prompts, chart_positions)
                ]
            prompts_path.write_text(json.dumps(prompts, indent=2), encoding="utf-8")
        if continuous_video:
            if not isinstance(self.video_assembler, AdvancedVideoAssembler):
                raise ValueError("Continuous video requires the FFmpeg assembler.")
            if tts_timings is None:
                raise ValueError("Continuous video requires narration timings.")
            sheet = prepare_continuity_sheet(self.settings, blueprint, output_dir)
            return ContinuousVideo(
                self.settings, self.video_assembler, self.video_generator, continuous_video_max_slowdown,
            ).render(
                sheet.visual_prompts(prompts), audio_files, output_dir, video_format,
                blueprint.short_scene_index, max_video_clips,
                reference_modes=[scene.reference_mode for scene in sheet.scenes],
                narration_timings=tts_timings,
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
            elif scene.metric_key is None:
                continue
            else:
                keys = [scene.metric_key]
            for key in keys:
                series = next(item for item in dataset.series if item.key == key)
                if not any(
                    (scene.visual_start is None or obs.observed_at >= scene.visual_start)
                    and (scene.visual_end is None or obs.observed_at <= scene.visual_end)
                    for obs in series.observations
                ):
                    raise ValueError(f"Scene '{scene.title}' has no observations for {key} in its visual range.")
