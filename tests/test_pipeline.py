import logging
import json
from datetime import date
from pathlib import Path

import pytest

from config.settings import Settings
from core.interfaces import Niche, ScriptWriter
from core.models import (
    DatasetSummary,
    MetricSeries,
    Observation,
    ScriptBlueprint,
    ScriptScene,
    Topic,
    VideoFormat,
)
from pipeline.orchestrator import VideoPipeline
from services.script_generator import GeminiScriptGenerator
from services.video_assembler import FFmpegVideoAssembler


class FixtureNiche(Niche):
    name = "fixture"
    persona = "A careful data analyst."

    def topics(self) -> list[Topic]:
        return [Topic(id="test", title="Fixture data", angle="test", datasets=("test_metric",))]

    def fetch_dataset(self, topic: Topic | None = None) -> DatasetSummary:
        series = MetricSeries(
            key="test_metric",
            label="Test metric",
            unit="index",
            frequency="quarterly",
            source="fixture",
            observations=[
                Observation(observed_at=date(2025, 3, 31), value=10),
                Observation(observed_at=date(2025, 6, 30), value=12),
            ],
        )
        return DatasetSummary(
            niche=self.name,
            title="Fixture data",
            source="fixture",
            series=[series],
            metrics=[],
        )


class FixtureScriptWriter(ScriptWriter):
    def generate(
        self, dataset: DatasetSummary, persona: str, video_format: VideoFormat = "all"
    ) -> ScriptBlueprint:
        self.video_format = video_format
        return ScriptBlueprint(
            title="Test video",
            hook="A test hook.",
            scenes=[
                ScriptScene(
                    title="The metric",
                    narration="The metric changed over time.",
                    metric_key="test_metric",
                    impact_score=8,
                    is_short_highlight=True,
                )
            ],
        )


class FixtureAudioEngine:
    async def synthesize_scenes(
        self,
        scenes: list[ScriptScene],
        destination: Path,
    ) -> list[Path]:
        destination.mkdir(parents=True)
        paths = [destination / "scene_01.mp3"]
        paths[0].write_bytes(b"fixture audio")
        return paths


class FixtureChartRenderer:
    def __init__(self) -> None:
        self.vertical_flags: list[bool] = []
        self.compact_flags: list[bool] = []

    def render(
        self,
        dataset: DatasetSummary,
        scene: ScriptScene,
        destination: Path,
        *,
        vertical: bool = False,
        compact: bool = False,
    ) -> Path:
        self.vertical_flags.append(vertical)
        self.compact_flags.append(compact)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"fixture chart")
        return destination


class FixtureVideoAssembler:
    def assemble(
        self,
        blueprint: ScriptBlueprint,
        images: list[Path],
        audio_files: list[Path],
        output_dir: Path,
        video_format: VideoFormat = "all",
        short_image: Path | None = None,
    ) -> dict[str, Path]:
        self.video_format = video_format
        assert images and audio_files
        if video_format == "all":
            assert short_image is not None and short_image.is_file()
        return {
            "short" if video_format == "short" else "video": output_dir
            / ("final_short.mp4" if video_format == "short" else "final_longform.mp4")
        }


def test_pipeline_writes_dataset_script_and_media_inputs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    pipeline = VideoPipeline(
        FixtureNiche(),
        Settings(_env_file=None, output_base_dir=tmp_path, state_dir=tmp_path / "state"),
        script_writer=FixtureScriptWriter(),
        chart_renderer=FixtureChartRenderer(),
        audio_engine=FixtureAudioEngine(),
        video_assembler=FixtureVideoAssembler(),
    )

    with caplog.at_level(logging.INFO):
        output = pipeline.run()

    video_path = output["video"]
    output_dir = video_path.parent
    assert (output_dir / "dataset_summary.json").is_file()
    assert (output_dir / "script_blueprint.json").is_file()
    assert (output_dir / "audio" / "scene_01.mp3").is_file()
    assert (output_dir / "charts" / "scene_01.png").is_file()
    assert (tmp_path / "state" / "fixture_history.json").is_file()
    messages = [record.getMessage() for record in caplog.records]
    for message in (
        "Starting video pipeline for niche 'fixture' (format: all)",
        "Fetching and summarizing source data",
        "Source data ready: 1 series, 2 observations",
        "Generating script",
        "Synthesizing narration for 1 scenes",
        "Rendering chart 1/1",
        "Rendering vertical chart for Short from scene 1",
        "Assembling all format and subtitles",
    ):
        assert message in messages
    assert any(message.startswith("Video pipeline completed in ") for message in messages)
    assert "The metric changed over time." not in caplog.text


@pytest.mark.parametrize(
    ("video_format", "flags", "output_key"),
    [
        ("all", [False, True], "video"),
        ("long", [False], "video"),
        ("short", [True], "short"),
    ],
)
def test_pipeline_renders_only_requested_format(
    tmp_path: Path, video_format: VideoFormat, flags: list[bool], output_key: str
) -> None:
    writer = FixtureScriptWriter()
    renderer = FixtureChartRenderer()
    assembler = FixtureVideoAssembler()
    pipeline = VideoPipeline(
        FixtureNiche(),
        Settings(_env_file=None, output_base_dir=tmp_path, state_dir=tmp_path / "state"),
        script_writer=writer,
        chart_renderer=renderer,
        audio_engine=FixtureAudioEngine(),
        video_assembler=assembler,
    )

    outputs = pipeline.run(video_format)

    assert writer.video_format == video_format
    assert assembler.video_format == video_format
    assert renderer.vertical_flags == flags
    assert list(outputs) == [output_key]


def test_pipeline_failure_does_not_record_topic(tmp_path: Path) -> None:
    class FailedAssembler(FixtureVideoAssembler):
        def assemble(self, *args, **kwargs):
            raise RuntimeError("Encoding failed")

    pipeline = VideoPipeline(
        FixtureNiche(),
        Settings(_env_file=None, output_base_dir=tmp_path, state_dir=tmp_path / "state"),
        script_writer=FixtureScriptWriter(),
        chart_renderer=FixtureChartRenderer(),
        audio_engine=FixtureAudioEngine(),
        video_assembler=FailedAssembler(),
    )

    with pytest.raises(RuntimeError, match="Encoding failed"):
        pipeline.run()

    assert not (tmp_path / "state" / "fixture_history.json").exists()


def test_invalid_voice_config_fails_before_research_or_script_generation(tmp_path):
    class UnexpectedNiche(FixtureNiche):
        def fetch_dataset(self, topic=None):
            raise AssertionError("Research must not start")

    pipeline = VideoPipeline(
        UnexpectedNiche(),
        Settings(_env_file=None, state_dir=tmp_path / "state", voice_config_file=tmp_path / "missing.yaml"),
        script_writer=FixtureScriptWriter(), video_assembler=FixtureVideoAssembler(),
    )
    with pytest.raises(ValueError, match="Invalid voice configuration"):
        pipeline.run()
    assert not (tmp_path / "state").exists()


@pytest.mark.parametrize("outcome", ["initial", "rewrite", "exhaust"])
def test_short_rewrites_overlong_narration_before_rendering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str,
) -> None:
    settings = Settings(_env_file=None, output_base_dir=tmp_path, state_dir=tmp_path / "state")
    writer = GeminiScriptGenerator(settings, client=object())
    fixture = FixtureScriptWriter()
    monkeypatch.setattr(writer, "generate", fixture.generate)
    calls = []

    def shorten(blueprint, duration):
        calls.append(duration)
        scene = blueprint.scenes[0].model_copy(update={"narration": f"Shorter {len(calls)}"})
        return blueprint.model_copy(update={"scenes": [scene]})

    monkeypatch.setattr(writer, "shorten_short", shorten)
    monkeypatch.setattr("services.video_assembler.shutil.which", lambda name: name)
    assembler = FFmpegVideoAssembler(settings)
    monkeypatch.setattr(
        assembler, "_media_duration",
        lambda path: 52.0 if outcome == "initial" or (
            outcome == "rewrite" and "rewrite_01" in str(path)
        ) else 72.6,
    )
    assembled = []

    def assemble(blueprint, images, audio_files, output_dir, **kwargs):
        assembled.append((blueprint, audio_files))
        return {"short": output_dir / "final_short.mp4"}

    monkeypatch.setattr(assembler, "assemble", assemble)
    renderer = FixtureChartRenderer()
    pipeline = VideoPipeline(
        FixtureNiche(), settings, script_writer=writer, chart_renderer=renderer,
        audio_engine=FixtureAudioEngine(), video_assembler=assembler,
    )
    if outcome == "initial":
        pipeline.run("short")
        assert not calls
        assert assembled[0][0].scenes[0].narration == "The metric changed over time."
        assert renderer.vertical_flags == [True]
    elif outcome == "rewrite":
        output = pipeline.run("short")
        assert calls == [72.6]
        assert output["short"].parent.name == "rewrite_01"
        assert assembled[0][0].scenes[0].narration == "Shorter 1"
        assert assembled[0][1][0].parent.parent == output["short"].parent
        assert renderer.vertical_flags == [True]
        assert (settings.state_dir / "fixture_history.json").is_file()
    else:
        with pytest.raises(ValueError, match="after two rewrites"):
            pipeline.run("short")
        assert calls == [72.6, 72.6]
        assert not renderer.vertical_flags and not assembled
        assert not (settings.state_dir / "fixture_history.json").exists()


def test_resume_reuses_saved_media_and_records_only_on_success(tmp_path: Path) -> None:
    class FailedAssembler(FixtureVideoAssembler):
        def assemble(self, *args, **kwargs):
            raise RuntimeError("Encoding failed")

    class UnexpectedWriter(FixtureScriptWriter):
        def generate(self, *args, **kwargs):
            raise AssertionError("Resume must not regenerate the script")

    class UnexpectedAudio(FixtureAudioEngine):
        async def synthesize_scenes(self, *args, **kwargs):
            raise AssertionError("Resume must not regenerate audio")

    pipeline = VideoPipeline(
        FixtureNiche(),
        Settings(_env_file=None, output_base_dir=tmp_path, state_dir=tmp_path / "state"),
        script_writer=FixtureScriptWriter(),
        chart_renderer=FixtureChartRenderer(),
        audio_engine=FixtureAudioEngine(),
        video_assembler=FailedAssembler(),
    )
    with pytest.raises(RuntimeError, match="Encoding failed"):
        pipeline.run()
    output_dir = next((tmp_path / "fixture").iterdir())
    (output_dir / "run_metadata.json").unlink()
    pipeline.script_writer = UnexpectedWriter()
    pipeline.audio_engine = UnexpectedAudio()
    pipeline.video_assembler = FixtureVideoAssembler()

    outputs = pipeline.run(resume_dir=output_dir)

    assert outputs["video"].parent == output_dir
    assert (tmp_path / "state" / "fixture_history.json").is_file()
    with pytest.raises(RuntimeError, match="No fresh"):
        pipeline.run(resume_dir=output_dir)


def test_data_pipeline_saves_niche_voice_and_rejects_changed_resume(tmp_path, monkeypatch):
    class FailedAssembler(FixtureVideoAssembler):
        def assemble(self, *args, **kwargs):
            raise RuntimeError("interrupted")

    calls = []

    async def synthesize(engine, scenes, destination):
        calls.append(engine.voice)
        destination.mkdir(parents=True, exist_ok=True)
        audio = destination / "scene_01.mp3"
        audio.write_bytes(b"audio")
        return [audio]

    monkeypatch.setattr("services.audio_engine.EdgeSpeechSynthesizer.synthesize_scenes", synthesize)
    config = tmp_path / "voices.yaml"
    config.write_text("voices:\n  fixture: en-US-JennyNeural\n", encoding="utf-8")
    settings = Settings(
        _env_file=None, output_base_dir=tmp_path / "out", state_dir=tmp_path / "state",
        voice_config_file=config,
    )

    def pipeline(assembler):
        return VideoPipeline(
            FixtureNiche(), settings, script_writer=FixtureScriptWriter(),
            chart_renderer=FixtureChartRenderer(), video_assembler=assembler,
        )

    with pytest.raises(RuntimeError, match="interrupted"):
        pipeline(FailedAssembler()).run()
    run_dir = next((settings.output_base_dir / "fixture").iterdir())
    assert json.loads((run_dir / "run_metadata.json").read_text())["tts_voice"] == "en-US-JennyNeural"
    assert calls == ["en-US-JennyNeural"]
    config.write_text("voices:\n  fixture: en-US-BrianNeural\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Resume TTS voice"):
        pipeline(FixtureVideoAssembler()).run(resume_dir=run_dir)
    config.write_text("voices:\n  fixture: en-US-JennyNeural\n", encoding="utf-8")
    pipeline(FixtureVideoAssembler()).run(resume_dir=run_dir)
    assert calls == ["en-US-JennyNeural"]


def test_resume_rejects_mismatched_format_and_changed_data(tmp_path: Path) -> None:
    class FailedAssembler(FixtureVideoAssembler):
        def assemble(self, *args, **kwargs):
            raise RuntimeError("Encoding failed")

    pipeline = VideoPipeline(
        FixtureNiche(),
        Settings(_env_file=None, output_base_dir=tmp_path, state_dir=tmp_path / "state"),
        script_writer=FixtureScriptWriter(),
        chart_renderer=FixtureChartRenderer(),
        audio_engine=FixtureAudioEngine(),
        video_assembler=FailedAssembler(),
    )
    with pytest.raises(RuntimeError, match="Encoding failed"):
        pipeline.run()
    output_dir = next((tmp_path / "fixture").iterdir())

    with pytest.raises(ValueError, match="format does not match"):
        pipeline.run("long", resume_dir=output_dir)

    dataset_path = output_dir / "dataset_summary.json"
    dataset = DatasetSummary.model_validate_json(dataset_path.read_text())
    dataset.series[0].observations[-1] = Observation(observed_at=date(2025, 6, 30), value=99)
    dataset_path.write_text(dataset.model_dump_json())
    with pytest.raises(ValueError, match="source data.*changed"):
        pipeline.run(resume_dir=output_dir)


def test_resume_selects_saved_topic_without_reranking_other_sources(tmp_path: Path) -> None:
    class ExpandedNiche(FixtureNiche):
        expanded = False

        def __init__(self) -> None:
            self.checked: list[str] = []

        def topics(self) -> list[Topic]:
            other = Topic(id="other", title="Other", angle="other", datasets=("test_metric",))
            return ([other] if self.expanded else []) + super().topics()

        def fetch_dataset(self, topic: Topic | None = None) -> DatasetSummary:
            assert topic is not None
            self.checked.append(topic.id)
            return super().fetch_dataset(topic)

    class FailedAssembler(FixtureVideoAssembler):
        def assemble(self, *args, **kwargs):
            raise RuntimeError("Encoding failed")

    niche = ExpandedNiche()
    pipeline = VideoPipeline(
        niche,
        Settings(_env_file=None, output_base_dir=tmp_path, state_dir=tmp_path / "state"),
        script_writer=FixtureScriptWriter(), chart_renderer=FixtureChartRenderer(),
        audio_engine=FixtureAudioEngine(), video_assembler=FailedAssembler(),
    )
    with pytest.raises(RuntimeError, match="Encoding failed"):
        pipeline.run()
    output_dir = next((tmp_path / "fixture").iterdir())
    niche.expanded = True
    niche.checked.clear()
    pipeline.video_assembler = FixtureVideoAssembler()

    pipeline.run(resume_dir=output_dir)

    assert niche.checked == ["test"]


def test_visual_ranges_and_comparison_references_are_validated() -> None:
    dataset = FixtureNiche().fetch_dataset()
    blueprint = ScriptBlueprint(
        title="Video", hook="Hook",
        scenes=[ScriptScene(title="Scene", narration="Details", metric_key="test_metric",
                            visual_start=date(2020, 1, 1), visual_end=date(2020, 12, 31))],
    )
    with pytest.raises(ValueError, match="no observations"):
        VideoPipeline._validate_metric_references(dataset, blueprint)
    blueprint.scenes[0] = ScriptScene(
        title="Compare", narration="Details", chart_view="comparison",
        comparison_metrics=["test_metric", "missing"],
    )
    with pytest.raises(ValueError, match="missing"):
        VideoPipeline._validate_metric_references(dataset, blueprint)


@pytest.mark.parametrize(
    ("video_format", "expected"),
    [
        ("long", [("scene_01.mp4", False)]),
        ("short", [("scene_01.mp4", True)]),
        ("all", [("scene_01.mp4", False), ("short.mp4", True)]),
    ],
)
def test_data_pipeline_uses_generic_video_provider_for_requested_formats(
    tmp_path: Path, video_format: VideoFormat, expected: list[tuple[str, bool]],
) -> None:
    class Generator:
        def __init__(self):
            self.calls = []

        def generate(self, prompt, destination, *, vertical):
            self.calls.append((destination.name, vertical))
            assert "Fixture data" in prompt
            assert "photorealistic" in prompt
            assert "not a factual chart" in prompt
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"fixture video")
            return destination

    generator = Generator()
    renderer = FixtureChartRenderer()
    pipeline = VideoPipeline(
        FixtureNiche(),
        Settings(_env_file=None, output_base_dir=tmp_path, state_dir=tmp_path / "state"),
        script_writer=FixtureScriptWriter(), chart_renderer=renderer,
        audio_engine=FixtureAudioEngine(), video_assembler=FixtureVideoAssembler(),
        video_generator=generator,
    )
    outputs = pipeline.run(video_format, ai_video=True)
    assert generator.calls == expected
    assert renderer.vertical_flags == []
    output_dir = next(iter(outputs.values())).parent
    metadata = json.loads((output_dir / "run_metadata.json").read_text())
    assert metadata["visual_mode"] == "ai_video"
    assert metadata["video_provider"] == "gemini"


@pytest.mark.parametrize("video_format", ["short", "long", "all"])
@pytest.mark.parametrize("legacy_metadata", [False, True])
def test_split_video_renders_relevant_charts_and_resumes_without_new_clips(tmp_path, video_format, legacy_metadata):
    class EconomicsFixture(FixtureNiche):
        name = "economics"

    class Writer:
        def generate(self, dataset, persona, video_format):
            return ScriptBlueprint(
                title="Video", hook="Hook", scenes=[
                    ScriptScene(title="Context", narration="Context."),
                    ScriptScene(title="Data", narration="Data.", metric_key="test_metric",
                                is_short_highlight=True),
                    ScriptScene(title="Conclusion", narration="Conclusion."),
                ],
            )

    class Audio:
        async def synthesize_scenes(self, scenes, destination):
            destination.mkdir(parents=True, exist_ok=True)
            paths = [destination / f"scene_{index:02d}.mp3" for index in range(1, len(scenes) + 1)]
            for path in paths:
                path.write_bytes(b"audio")
            return paths

    class Assembler(FFmpegVideoAssembler):
        def __init__(self):
            self.calls = []
            self.fail = True

        def validate_narration(self, *args, **kwargs):
            return [10.0] * 3, None

        def assemble(self, blueprint, images, audio_files, output_dir, **kwargs):
            self.calls.append(kwargs)
            if self.fail:
                self.fail = False
                raise RuntimeError("interrupted assembly")
            return {"video": output_dir / "video.mp4"}

    class Generator:
        def __init__(self):
            self.calls = []

        def generate(self, prompt, destination, *, vertical):
            self.calls.append((destination.name, vertical))
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"video")
            return destination

    renderer = FixtureChartRenderer()
    assembler = Assembler()
    generator = Generator()
    pipeline = VideoPipeline(
        EconomicsFixture(),
        Settings(_env_file=None, output_base_dir=tmp_path, state_dir=tmp_path / "state"),
        script_writer=Writer(), chart_renderer=renderer, audio_engine=Audio(),
        video_assembler=assembler, video_generator=generator,
    )
    with pytest.raises(RuntimeError, match="interrupted assembly"):
        pipeline.run(video_format, ai_video=True, chart_mode="split", max_video_clips=4)
    output_dir = next((tmp_path / "economics").iterdir())
    metadata_path = output_dir / "run_metadata.json"
    metadata = json.loads(metadata_path.read_text())
    assert metadata["chart_mode"] == "split" and "hybrid_charts" not in metadata
    if legacy_metadata:
        del metadata["chart_mode"]
        metadata["hybrid_charts"] = True
        metadata_path.write_text(json.dumps(metadata))
    charts = assembler.calls[0]["chart_overlays"]
    assert charts[0] is None and charts[1].is_file() and charts[2] is None
    assert renderer.vertical_flags == ([True] if video_format == "short" else
                                       [False, True] if video_format == "all" else [False])
    assert not any(renderer.compact_flags)
    assert (assembler.calls[0]["short_chart"] is not None) == (video_format == "all")
    original_calls = list(generator.calls)
    with pytest.raises(ValueError, match="chart mode"):
        pipeline.run(video_format, ai_video=True, resume_dir=output_dir)

    pipeline.run(video_format, ai_video=True, chart_mode="split", resume_dir=output_dir)

    assert generator.calls == original_calls
    assert assembler.calls[-1]["chart_overlays"][1].is_file()


def test_split_charts_reject_missing_metric_before_paid_generation(tmp_path):
    class EconomicsFixture(FixtureNiche):
        name = "economics"

    class Writer:
        def generate(self, dataset, persona, video_format):
            return ScriptBlueprint(
                title="Video", hook="Hook",
                scenes=[ScriptScene(title="Context", narration="Context only.")],
            )

    class Assembler(FFmpegVideoAssembler):
        def __init__(self):
            pass

    class Generator:
        def generate(self, *args, **kwargs):
            raise AssertionError("Paid video generation must not start")

    pipeline = VideoPipeline(
        EconomicsFixture(),
        Settings(_env_file=None, output_base_dir=tmp_path, state_dir=tmp_path / "state"),
        script_writer=Writer(), audio_engine=FixtureAudioEngine(),
        video_assembler=Assembler(), video_generator=Generator(),
    )
    with pytest.raises(ValueError, match="at least one scene"):
        pipeline.run("short", ai_video=True, chart_mode="split")


def test_timed_overlay_uses_compact_charts_for_long_video_and_highlight(tmp_path):
    renderer = FixtureChartRenderer()
    niche = FixtureNiche()
    pipeline = VideoPipeline(
        niche, Settings(_env_file=None), chart_renderer=renderer,
        audio_engine=FixtureAudioEngine(), video_assembler=FixtureVideoAssembler(),
    )
    blueprint = ScriptBlueprint(title="Video", hook="Hook", scenes=[
        ScriptScene(title="Context", narration="Context."),
        ScriptScene(title="Data", narration="Data.", metric_key="test_metric", is_short_highlight=True),
    ])
    charts, highlight = pipeline._render_chart_overlays(
        niche.fetch_dataset(), blueprint, tmp_path, "all", compact=True,
    )
    assert charts[0] is None and charts[1].is_file() and highlight.is_file()
    assert renderer.vertical_flags == [False, True]
    assert renderer.compact_flags == [True, True]


@pytest.mark.parametrize("mode", ["ai-generated", "timed-overlay"])
def test_new_chart_modes_generate_and_resume_without_rebuying_clips(tmp_path, mode):
    class EconomicsFixture(FixtureNiche):
        name = "economics"

    class Writer:
        cue_calls = 0

        def generate(self, dataset, persona, video_format):
            return ScriptBlueprint(title="Video", hook="Hook", scenes=[
                ScriptScene(title="Data", narration="Introduction. It rose. Goodbye.",
                            metric_key="test_metric", is_short_highlight=True),
            ])

        def select_chart_cues(self, dataset, blueprint, sentences):
            self.cue_calls += 1
            assert sentences == [["Introduction.", "It rose.", "Goodbye."]]
            return [{"scene_index": 0, "start_sentence": 1, "end_sentence": 1, "position": "top"}]

    class Audio:
        async def synthesize_scenes(self, scenes, destination):
            destination.mkdir(parents=True, exist_ok=True)
            path = destination / "scene_01.mp3"
            path.write_bytes(b"audio")
            return [path]

        async def synthesize_scenes_timed(self, scenes, destination):
            audio = await self.synthesize_scenes(scenes, destination)
            timing = destination / "scene_01.boundaries.jsonl"
            timing.write_text("\n".join(json.dumps({
                "type": "SentenceBoundary", "offset": index * 10_000_000,
                "duration": 8_000_000, "text": text,
            }) for index, text in enumerate(["Introduction.", "It rose.", "Goodbye."])))
            return audio, [timing]

    class Assembler(FFmpegVideoAssembler):
        def __init__(self):
            self.calls = []
            self.fail = True

        def _media_duration(self, path):
            return 3

        def validate_narration(self, *args, **kwargs):
            return [3.0], None

        def assemble(self, blueprint, images, audio_files, output_dir, **kwargs):
            self.calls.append(kwargs)
            if self.fail:
                self.fail = False
                raise RuntimeError("interrupted assembly")
            return {"short": output_dir / "short.mp4"}

    class Generator:
        def __init__(self):
            self.prompts = []

        def generate(self, prompt, destination, *, vertical):
            self.prompts.append(prompt)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"video")
            return destination

    writer, assembler, generator, renderer = Writer(), Assembler(), Generator(), FixtureChartRenderer()
    pipeline = VideoPipeline(
        EconomicsFixture(),
        Settings(_env_file=None, output_base_dir=tmp_path, state_dir=tmp_path / "state"),
        script_writer=writer, chart_renderer=renderer, audio_engine=Audio(),
        video_assembler=assembler, video_generator=generator,
    )
    with pytest.raises(RuntimeError, match="interrupted assembly"):
        pipeline.run("short", ai_video=True, chart_mode=mode)
    output_dir = next((tmp_path / "economics").iterdir())
    assert json.loads((output_dir / "run_metadata.json").read_text())["chart_mode"] == mode
    if mode == "ai-generated":
        assert '"value": 10.0' in generator.prompts[0]
        assert "readable chart" in generator.prompts[0]
        assert "chart_intervals" not in assembler.calls[0]
    else:
        assert assembler.calls[0]["chart_intervals"] == [(1.0, 1.8)]
        assert assembler.calls[0]["chart_positions"] == ["top"]
        assert generator.prompts[0].endswith(
            " Leave the top of the frame visually uncluttered for a chart overlay."
        )
        assert writer.cue_calls == 1
        assert renderer.compact_flags == [True]
    with pytest.raises(ValueError, match="chart mode"):
        pipeline.run("short", ai_video=True, resume_dir=output_dir)
    pipeline.run("short", ai_video=True, chart_mode=mode, resume_dir=output_dir)
    assert len(generator.prompts) == 1
    assert writer.cue_calls == (1 if mode == "timed-overlay" else 0)


def test_timed_chart_cues_reject_invalid_or_stale_boundaries(tmp_path):
    assembler = FFmpegVideoAssembler(Settings(_env_file=None))
    pipeline = VideoPipeline(
        FixtureNiche(), Settings(_env_file=None), script_writer=FixtureScriptWriter(),
        video_assembler=assembler,
    )
    dataset = FixtureNiche().fetch_dataset()
    blueprint = FixtureScriptWriter().generate(dataset, "persona")
    timing = tmp_path / "timing.jsonl"
    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"audio")
    timing.write_text(json.dumps({
        "type": "SentenceBoundary", "offset": 0, "duration": 10_000_000, "text": "Data.",
    }))

    class Writer:
        def __init__(self, end):
            self.end = end

        def select_chart_cues(self, *args):
            return [{"scene_index": 0, "start_sentence": 0, "end_sentence": self.end, "position": "center"}]

    with pytest.raises(ValueError, match="sentence range"):
        pipeline._prepare_chart_intervals(dataset, blueprint, [timing], [audio], tmp_path, Writer(2))
    pipeline._prepare_chart_intervals(dataset, blueprint, [timing], [audio], tmp_path, Writer(0))
    original_timing = timing.read_text()
    timing.write_text(original_timing + "\n")
    with pytest.raises(ValueError, match="do not match"):
        pipeline._prepare_chart_intervals(dataset, blueprint, [timing], [audio], tmp_path, Writer(0))
    timing.write_text(original_timing)
    audio.write_bytes(b"different audio")
    with pytest.raises(ValueError, match="do not match"):
        pipeline._prepare_chart_intervals(dataset, blueprint, [timing], [audio], tmp_path, Writer(0))


def test_invalid_timed_cues_stop_before_paid_video(tmp_path):
    class EconomicsFixture(FixtureNiche):
        name = "economics"

    class Writer(FixtureScriptWriter):
        def select_chart_cues(self, *args):
            return [{"scene_index": 0, "start_sentence": 0, "end_sentence": 5, "position": "top"}]

    class Audio:
        async def synthesize_scenes_timed(self, scenes, destination):
            destination.mkdir(parents=True, exist_ok=True)
            audio = destination / "scene_01.mp3"
            audio.write_bytes(b"audio")
            timing = destination / "scene_01.boundaries.jsonl"
            timing.write_text(json.dumps({
                "type": "SentenceBoundary", "offset": 0, "duration": 10_000_000, "text": "Data.",
            }))
            return [audio], [timing]

    class Assembler(FFmpegVideoAssembler):
        def __init__(self):
            pass

        def _media_duration(self, path):
            return 3

    class Generator:
        def generate(self, *args, **kwargs):
            raise AssertionError("Paid video generation must not start")

    pipeline = VideoPipeline(
        EconomicsFixture(),
        Settings(_env_file=None, output_base_dir=tmp_path, state_dir=tmp_path / "state"),
        script_writer=Writer(), audio_engine=Audio(), video_assembler=Assembler(), video_generator=Generator(),
    )
    with pytest.raises(ValueError, match="sentence range"):
        pipeline.run("short", ai_video=True, chart_mode="timed-overlay")


def test_data_ai_video_limit_and_resume_reuses_completed_clips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Generator:
        def __init__(self):
            self.calls = []
            self.fail = True

        def generate(self, prompt, destination, *, vertical):
            self.calls.append(destination.name)
            if destination.name == "short.mp4" and self.fail:
                self.fail = False
                raise RuntimeError("video request interrupted")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"fixture video")
            return destination

    generator = Generator()
    settings = Settings(_env_file=None, output_base_dir=tmp_path, state_dir=tmp_path / "state")
    pipeline = VideoPipeline(
        FixtureNiche(), settings, script_writer=FixtureScriptWriter(),
        chart_renderer=FixtureChartRenderer(), audio_engine=FixtureAudioEngine(),
        video_assembler=FixtureVideoAssembler(), video_generator=generator,
    )
    with pytest.raises(ValueError, match="exceeding the limit"):
        pipeline.run(ai_video=True, max_video_clips=1)
    output_dir = next((tmp_path / "fixture").iterdir())
    assert generator.calls == []
    assert not (tmp_path / "state" / "fixture_history.json").exists()
    with pytest.raises(RuntimeError, match="interrupted"):
        pipeline.run(ai_video=True, resume_dir=output_dir)
    assert generator.calls == ["scene_01.mp4", "short.mp4"]
    assert not (tmp_path / "state" / "fixture_history.json").exists()
    def unexpected_prompt(*args):
        raise AssertionError("Saved prompts must be reused")

    monkeypatch.setattr(
        "pipeline.orchestrator.PromptFactory.build_data_visual_prompt", unexpected_prompt,
    )
    with pytest.raises(ValueError, match="visual mode"):
        pipeline.run(resume_dir=output_dir)
    settings.gemini_video_model = "another-model"
    with pytest.raises(ValueError, match="provider settings"):
        pipeline.run(ai_video=True, resume_dir=output_dir)
    settings.gemini_video_model = "gemini-omni-1.2-flash"
    pipeline.run(ai_video=True, resume_dir=output_dir)
    assert generator.calls == ["scene_01.mp4", "short.mp4", "short.mp4"]
    assert (tmp_path / "state" / "fixture_history.json").is_file()


def test_data_continuous_mode_resumes_with_matching_timed_narration(tmp_path, monkeypatch):
    class TimedAudio:
        async def synthesize_scenes_timed(self, scenes, destination):
            destination.mkdir(parents=True, exist_ok=True)
            audio, timing = destination / "scene_01.mp3", destination / "scene_01.boundaries.jsonl"
            audio.write_bytes(b"audio")
            timing.write_text(json.dumps({
                "type": "SentenceBoundary", "offset": 0, "duration": 10_000_000, "text": "Words.",
            }), encoding="utf-8")
            return [audio], [timing]

    calls = []
    class Renderer:
        def __init__(self, *args):
            pass

        def render(self, prompts, audio, output_dir, video_format, short_index, max_clips):
            calls.append(prompts)
            if len(calls) == 1:
                raise RuntimeError("interrupted")
            return [output_dir / "visual.mp4"], None

    monkeypatch.setattr("pipeline.orchestrator.ContinuousVideo", Renderer)
    monkeypatch.setattr("services.video_assembler.shutil.which", lambda name: name)
    settings = Settings(_env_file=None, output_base_dir=tmp_path, state_dir=tmp_path / "state")
    assembler = FFmpegVideoAssembler(settings)
    monkeypatch.setattr(assembler, "_media_duration", lambda path: 50)
    received = []
    def assemble(*args, **kwargs):
        received.append(kwargs)
        return {"short": args[3] / "final_short.mp4"}
    monkeypatch.setattr(assembler, "assemble", assemble)
    pipeline = VideoPipeline(
        FixtureNiche(), settings, script_writer=FixtureScriptWriter(),
        audio_engine=TimedAudio(), video_assembler=assembler,
    )
    with pytest.raises(RuntimeError, match="interrupted"):
        pipeline.run("short", ai_video=True, continuous_video=True)
    output_dir = next((tmp_path / "fixture").iterdir())
    with pytest.raises(ValueError, match="continuity mode"):
        pipeline.run("short", ai_video=True, resume_dir=output_dir)
    pipeline.run("short", ai_video=True, continuous_video=True, resume_dir=output_dir)
    assert received[0]["tts_timings"] == [output_dir / "audio" / "scene_01.boundaries.jsonl"]
    assert len(calls) == 2


def test_continuous_mode_rejects_unsupported_duration_before_script_generation(tmp_path, monkeypatch):
    monkeypatch.setattr("services.video_assembler.shutil.which", lambda name: name)
    settings = Settings(
        _env_file=None, state_dir=tmp_path / "state", gemini_video_duration_seconds=15,
    )
    pipeline = VideoPipeline(
        FixtureNiche(), settings, script_writer=FixtureScriptWriter(),
        audio_engine=FixtureAudioEngine(), video_assembler=FFmpegVideoAssembler(settings),
    )
    with pytest.raises(ValueError, match="3–10 second clips"):
        pipeline.run("long", ai_video=True, continuous_video=True)
    assert not settings.state_dir.exists()


def test_data_ai_video_rejects_uncorrectable_narration_before_paid_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Generator:
        def generate(self, prompt, destination, *, vertical):
            raise AssertionError("Paid video generation must not be called")

    monkeypatch.setattr("services.video_assembler.shutil.which", lambda name: name)
    settings = Settings(_env_file=None, output_base_dir=tmp_path, state_dir=tmp_path / "state")
    assembler = FFmpegVideoAssembler(settings)
    monkeypatch.setattr(assembler, "_media_duration", lambda path: 69.0)
    pipeline = VideoPipeline(
        FixtureNiche(), settings, script_writer=FixtureScriptWriter(),
        audio_engine=FixtureAudioEngine(), video_assembler=assembler, video_generator=Generator(),
    )

    with pytest.raises(ValueError, match="above 1.25x"):
        pipeline.run("short", ai_video=True)

    assert not (tmp_path / "state" / "fixture_history.json").exists()


def test_data_ai_video_resumes_previously_rejected_short(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Generator:
        def __init__(self):
            self.calls = []

        def generate(self, prompt, destination, *, vertical):
            self.calls.append(destination.name)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"fixture video")
            return destination

    monkeypatch.setattr("services.video_assembler.shutil.which", lambda name: name)
    settings = Settings(_env_file=None, output_base_dir=tmp_path, state_dir=tmp_path / "state")
    assembler = FFmpegVideoAssembler(settings)
    monkeypatch.setattr(
        assembler, "_media_duration", lambda path: 64.9 if path.suffix == ".mp3" else 55.0,
    )
    commands = []
    monkeypatch.setattr(assembler, "_run", lambda command: commands.append(command))
    monkeypatch.setattr(assembler, "_create_scene_clip", lambda *args, **kwargs: None)
    validate = assembler.validate_narration

    def previous_validation(*args, **kwargs):
        raise ValueError("Short narration is 64.9 seconds")

    monkeypatch.setattr(assembler, "validate_narration", previous_validation)
    generator = Generator()
    pipeline = VideoPipeline(
        FixtureNiche(), settings, script_writer=FixtureScriptWriter(),
        audio_engine=FixtureAudioEngine(), video_assembler=assembler, video_generator=generator,
    )
    with pytest.raises(ValueError, match="64.9 seconds"):
        pipeline.run("short", ai_video=True)
    assert not generator.calls
    output_dir = next((tmp_path / "fixture").iterdir())
    monkeypatch.setattr(assembler, "validate_narration", validate)

    outputs = pipeline.run("short", ai_video=True, resume_dir=output_dir)

    assert outputs["short"] == output_dir / "final_short.mp4"
    assert generator.calls == ["scene_01.mp4"]
    assert commands[0][commands[0].index("-af") + 1] == f"atempo={64.9 / 55:.8f}"
    assert (tmp_path / "state" / "fixture_history.json").is_file()


def test_native_audio_does_not_require_voice_configuration(tmp_path, monkeypatch):
    monkeypatch.setattr("services.video_assembler.shutil.which", lambda name: name)
    settings = Settings(
        _env_file=None, output_base_dir=tmp_path / "out", state_dir=tmp_path / "state",
        voice_config_file=tmp_path / "missing.yaml",
    )
    pipeline = VideoPipeline(
        FixtureNiche(), settings, script_writer=FixtureScriptWriter(),
        video_assembler=FFmpegVideoAssembler(settings),
    )
    monkeypatch.setattr(
        pipeline, "_generate_native",
        lambda dataset, blueprint, output_dir, video_format, max_video_clips: {
            "short": output_dir / "final_short.mp4",
        },
    )
    output = pipeline.run("short", ai_video=True, native_audio=True)
    metadata = json.loads((output["short"].parent / "run_metadata.json").read_text())
    assert metadata["audio_mode"] == "native" and "tts_voice" not in metadata


def test_data_native_audio_skips_tts_and_uses_narration_in_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("services.video_assembler.shutil.which", lambda name: name)
    settings = Settings(_env_file=None, output_base_dir=tmp_path, state_dir=tmp_path / "state")
    assembler = FFmpegVideoAssembler(settings)
    monkeypatch.setattr(assembler, "validate_native_clip", lambda path: None)
    monkeypatch.setattr(
        assembler, "assemble_native",
        lambda *args, **kwargs: {"short": args[4] / "final_short.mp4"},
    )
    prompts = []

    class Generator:
        def __init__(self):
            self.failed = False

        def generate(self, prompt, destination, *, vertical):
            prompts.append(prompt)
            if len(prompts) == 2 and not self.failed:
                self.failed = True
                raise RuntimeError("interrupted native request")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"clip")
            return destination

    class Audio:
        async def synthesize_scenes(self, *args, **kwargs):
            raise AssertionError("Native audio must not use TTS")

    class Writer:
        def generate(self, dataset, persona, video_format):
            return ScriptBlueprint(
                title="Video", hook="Hook", scenes=[ScriptScene(
                    title="Scene", metric_key="test_metric",
                    narration="The metric changed over time. " + " ".join(["Details"] * 105),
                )],
            )

    pipeline = VideoPipeline(
        FixtureNiche(), settings, script_writer=Writer(),
        audio_engine=Audio(), video_assembler=assembler, video_generator=Generator(),
    )
    with pytest.raises(ValueError, match="requires AI video"):
        pipeline.run("short", native_audio=True)
    with pytest.raises(RuntimeError, match="interrupted native request"):
        pipeline.run("short", ai_video=True, native_audio=True)
    output_dir = next((tmp_path / "fixture").iterdir())
    with pytest.raises(ValueError, match="audio mode"):
        pipeline.run("short", ai_video=True, resume_dir=output_dir)
    outputs = pipeline.run("short", ai_video=True, native_audio=True, resume_dir=output_dir)
    output_dir = outputs["short"].parent
    metadata = json.loads((output_dir / "run_metadata.json").read_text())
    assert metadata["audio_mode"] == "native"
    assert "The metric changed over time." in prompts[0]
    assert "Fixture data" in prompts[0]
    assert not (output_dir / "audio").exists()
    assert len(prompts) == 6


def test_data_ai_video_cli_requires_paid_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    import main
    import sys

    monkeypatch.setattr(main, "Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr(main.NicheFactory, "create", lambda name, settings: FixtureNiche())
    monkeypatch.setattr(sys, "argv", ["main.py", "economics", "--ai-video"])
    with pytest.raises(ValueError, match="--allow-paid-video"):
        main.main()

    calls = []

    class Pipeline:
        def __init__(self, niche, settings):
            pass

        def run(self, **kwargs):
            calls.append(kwargs)
            return {}

    monkeypatch.setattr(main, "VideoPipeline", Pipeline)
    monkeypatch.setattr(sys, "argv", [
        "main.py", "economics", "--format", "short", "--ai-video",
        "--allow-paid-video", "--max-video-clips", "6",
    ])
    assert main.main() == 0
    assert calls[0]["ai_video"] is True
    assert calls[0]["max_video_clips"] == 6


def test_removed_hybrid_cli_flag_is_rejected(monkeypatch):
    import main
    import sys

    monkeypatch.setattr(sys, "argv", ["main.py", "economics", "--hybrid-charts"])
    with pytest.raises(SystemExit):
        main.main()


@pytest.mark.parametrize("mode", ["chart-only", "split", "ai-generated", "timed-overlay"])
def test_chart_mode_cli_forwards_selection(monkeypatch, mode):
    import main
    import sys

    calls = []

    class Pipeline:
        def __init__(self, niche, settings):
            pass

        def run(self, **kwargs):
            calls.append(kwargs)
            return {}

    monkeypatch.setattr(main, "Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr(main.NicheFactory, "create", lambda name, settings: FixtureNiche())
    monkeypatch.setattr(main, "VideoPipeline", Pipeline)
    options = [] if mode == "chart-only" else ["--ai-video", "--allow-paid-video"]
    monkeypatch.setattr(sys, "argv", ["main.py", "economics", "--chart-mode", mode, *options])
    assert main.main() == 0
    assert calls[0]["chart_mode"] == mode


@pytest.mark.parametrize("arguments", [
    ["--chart-mode", "timed-overlay"],
    ["--chart-mode", "ai-generated", "--ai-video"],
    ["--chart-mode", "chart-only", "--ai-video", "--allow-paid-video"],
    ["--chart-mode", "timed-overlay", "--ai-video", "--native-audio", "--allow-paid-video"],
    ["--chart-mode", "ai-generated", "--ai-video", "--continuous-video", "--allow-paid-video"],
])
def test_chart_mode_cli_rejects_invalid_combinations(monkeypatch, arguments):
    import main
    import sys

    monkeypatch.setattr(main, "Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr(main.NicheFactory, "create", lambda name, settings: FixtureNiche())
    monkeypatch.setattr(sys, "argv", ["main.py", "economics", *arguments])
    with pytest.raises(ValueError):
        main.main()
