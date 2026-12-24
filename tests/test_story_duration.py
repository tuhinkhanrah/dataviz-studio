import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
from pydantic import ValidationError

from services import scheduler as schedule
from config.settings import Settings
from core.models import ScriptBlueprint, ScriptScene, StoryContext
from niches.factory import NicheFactory
from pipeline.story_pipeline import StoryPipeline
from services.prompt_factory import PromptFactory
from services.continuous_video import ContinuousVideo
from services.script_generator import GeminiScriptGenerator
from services.story_duration import story_word_bounds, validate_story_durations
from services.video_assembler import FFmpegVideoAssembler
from services.audio_engine import EdgeSpeechSynthesizer
from services.story_provenance import StoryProvenance


def test_duration_validation_and_word_budget():
    assert story_word_bounds(60) == (108, 162)
    assert story_word_bounds(60, short=True) == (116, 127)
    validate_story_durations("all", 60, 120)
    for kind, short, long in [
        ("short", 61, None), ("short", 0, None), ("short", 60, 120),
        ("long", None, 119), ("long", 60, 120), ("all", True, 180),
    ]:
        with pytest.raises(ValueError):
            validate_story_durations(kind, short, long)


@pytest.mark.parametrize(("filler_words", "total_words"), [(109, 120), (128, 139)])
def test_short_word_budget_includes_invitation(filler_words, total_words):
    story = StoryContext(
        niche="world_history", topic_id="test", title="Example",
        source_url="https://example.org", source_text="Reference",
    )
    prompt = PromptFactory.build_story_prompt(story, "Narrator", "short", short_duration=60)
    assert "116 to 127 spoken words" in prompt
    payload = {
        "title": "Story", "hook": "Question",
        "scenes": [{
            "title": "Scene",
            "narration": "What happened? " + "word " * filler_words + "Answer.",
        }],
    }
    models = SimpleNamespace(generate_content=lambda **kwargs: SimpleNamespace(parsed=payload))
    generator = GeminiScriptGenerator(Settings(_env_file=None), SimpleNamespace(models=models))
    result = generator.generate_story(story, "Narrator", "short", short_duration=60)
    assert len(result.scenes[0].narration.split()) == total_words


@pytest.mark.parametrize("initial_words", [65, 160])
def test_duration_short_retries_word_count_once_with_source_constraints(initial_words, caplog):
    story = StoryContext(
        niche="world_history", topic_id="test", title="Example",
        source_url="https://example.org", source_text="Reference facts.",
    )
    prompts = []

    def generate_content(**kwargs):
        prompts.append(kwargs["contents"])
        count = initial_words if len(prompts) == 1 else 109
        return SimpleNamespace(parsed={
            "title": "Story", "hook": "Question",
            "scenes": [{"title": "Scene", "narration": "What happened? " + "word " * count + "Answer."}],
        })

    generator = GeminiScriptGenerator(
        Settings(_env_file=None), SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)),
    )
    result = generator.generate_story(story, "Narrator", "short", short_duration=60)
    assert len(prompts) == 2
    assert "Reference facts." in prompts[1]
    assert "116 to 127 words including that invitation" in prompts[1]
    assert "do not invent facts or add repetition" in prompts[1]
    assert "provider charges may apply" in caplog.text
    assert len(result.scenes[0].narration.split()) == 120
    assert result.scenes[0].narration.count("Like and subscribe") == 1


def test_duration_short_stops_after_retry_if_source_still_insufficient():
    story = StoryContext(
        niche="world_history", topic_id="test", title="Example",
        source_url="https://example.org", source_text="Limited reference.",
    )
    calls = []

    def generate_content(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(parsed={
            "title": "Story", "hook": "Question",
            "scenes": [{"title": "Scene", "narration": "What happened? " + "word " * 65 + "Answer."}],
        })

    generator = GeminiScriptGenerator(
        Settings(_env_file=None), SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)),
    )
    with pytest.raises(ValueError, match="source may not support this duration"):
        generator.generate_story(story, "Narrator", "short", short_duration=60)
    assert len(calls) == 2


def test_insufficient_short_script_stops_pipeline_before_images(tmp_path, monkeypatch):
    settings = Settings(_env_file=None, state_dir=tmp_path / "state", output_base_dir=tmp_path / "out")
    niche = NicheFactory.create("world_history", settings)
    niche.fetch_story = lambda topic: StoryContext(
        niche=niche.name, topic_id=topic.id, title=topic.title,
        source_url="https://example.org", source_text="Limited reference.",
    )
    calls = []

    def generate_content(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(parsed={
            "title": "Story", "hook": "Question",
            "scenes": [{"title": "Scene", "narration": "What happened? " + "word " * 65 + "Answer.",
                        "visual_notes": "A bird."}],
        })

    writer = GeminiScriptGenerator(settings, SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)))
    audio_calls = []

    class Audio:
        async def synthesize_scenes(self, scenes, destination):
            audio_calls.append(True)
            destination.mkdir(parents=True)
            path = destination / "scene_01.mp3"
            path.write_bytes(b"audio")
            return [path]

    assembler = FFmpegVideoAssembler(settings)
    monkeypatch.setattr(assembler, "_media_duration", lambda path: 30.0)
    pipeline = StoryPipeline(
        niche, settings, writer=writer, audio=Audio(), image_generator=SimpleNamespace(),
        assembler=assembler,
    )
    with pytest.raises(ValueError, match="Short narration"):
        pipeline.run("short", visual_mode="images", allow_paid_images=True, short_duration=60)
    assert len(calls) == len(audio_calls) == 3
    assert not settings.output_base_dir.exists()


def test_measured_short_does_not_reject_by_word_count_alone():
    story = StoryContext(
        niche="world_history", topic_id="test", title="Example",
        source_url="https://example.org", source_text="Reference facts.",
    )
    calls = []

    def generate_content(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(parsed={
            "title": "Story", "hook": "Question",
            "scenes": [{"title": "Scene", "narration": "What happened? " + "word " * 65 + "Answer."}],
        })

    writer = GeminiScriptGenerator(
        Settings(_env_file=None), SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)),
    )
    result = writer.generate_story(
        story, "Narrator", "short", short_duration=60, validate_by_audio=True,
    )
    assert len(result.scenes[0].narration.split()) < 108
    assert len(calls) == 1


@pytest.mark.parametrize("short_duration", [None, 60])
@pytest.mark.parametrize("succeeds", [True, False])
def test_short_fits_measured_tts_before_paid_visuals(tmp_path, monkeypatch, short_duration, succeeds):
    settings = Settings(_env_file=None, state_dir=tmp_path / "state", output_base_dir=tmp_path / "out")
    niche = NicheFactory.create("world_history", settings)
    niche.fetch_story = lambda topic: StoryContext(
        niche=niche.name, topic_id=topic.id, title=topic.title,
        source_url="https://example.org", source_text="Reference facts.",
    )
    prompts = []

    def generate_content(**kwargs):
        prompts.append(kwargs["contents"])
        filler = 100 if len(prompts) == 1 else 140
        scenes = [
            {"title": f"Scene {i}", "visual_notes": "A bird",
             "narration": ("What happened? " + "word " * filler + "Context."
                           if i == 0 else "Answer.")}
            for i in range(5)
        ]
        return SimpleNamespace(parsed={"title": "Story", "hook": "Question", "scenes": scenes})

    writer = GeminiScriptGenerator(
        settings, SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)),
    )

    class Audio(EdgeSpeechSynthesizer):
        def __init__(self):
            super().__init__(settings, niche.name)
            self.calls = 0

        @property
        def voice(self):
            return "en-US-EmmaNeural"

        async def synthesize_scenes_timed(self, scenes, destination):
            self.calls += 1
            destination.mkdir(parents=True)
            total = 55.0 if succeeds and self.calls > 1 else 43.92
            audio, timings = [], []
            for i in range(1, len(scenes) + 1):
                sound = destination / f"scene_{i:02d}.mp3"
                timing = destination / f"scene_{i:02d}.boundaries.jsonl"
                sound.write_text(str(total / len(scenes)))
                timing.write_text(f"timing-{self.calls}-{i}")
                audio.append(sound)
                timings.append(timing)
            return audio, timings

    audio = Audio()
    assembler = FFmpegVideoAssembler(settings)
    monkeypatch.setattr(assembler, "_media_duration", lambda path: float(path.read_text()))
    monkeypatch.setattr(assembler, "validate_tts_timings", lambda *args: None)
    visual_calls = []

    def render(self, prompts, files, output_dir, *args, **kwargs):
        visual_calls.append((prompts, files))
        assert audio.calls == 2
        return [output_dir / f"image_{i}.mp4" for i in range(len(files))], None

    monkeypatch.setattr("pipeline.story_pipeline.ImageStoryVisuals.render", render)
    monkeypatch.setattr(assembler, "assemble", lambda blueprint, clips, files, output_dir, **kwargs: {
        "short": output_dir / "final_short.mp4",
    })
    pipeline = StoryPipeline(niche, settings, writer=writer, audio=audio, assembler=assembler)
    kwargs = {"short_duration": short_duration} if short_duration is not None else {}
    if not succeeds:
        with pytest.raises(ValueError, match="Short narration"):
            pipeline.run("short", visual_mode="images", allow_paid_images=True, **kwargs)
        assert len(prompts) == audio.calls == 3
        assert not visual_calls and not settings.output_base_dir.exists()
        return
    output = pipeline.run("short", visual_mode="images", allow_paid_images=True, **kwargs)
    run = output["short"].parent
    assert len(prompts) == audio.calls == 2 and len(visual_calls) == 1
    assert "43.92 seconds" in prompts[1] and "Reference facts." in prompts[1]
    assert f"to reach approximately {56.4 if short_duration else 52.0:.1f} seconds" in prompts[1]
    assert "do not invent facts or add repetition" in prompts[1]
    assert "116 to 127 spoken words" not in prompts[1]
    assert "110 to 130 spoken words" not in prompts[1]
    if short_duration is None:
        assert "Create 5 to 6 scenes" in prompts[1]
    saved = ScriptBlueprint.model_validate_json((run / "script_blueprint.json").read_text())
    assert len(saved.scenes[0].narration.split()) > 140
    assert (run / "audio/scene_01.boundaries.jsonl").read_text() == "timing-2-1"
    metadata = json.loads((run / "run_metadata.json").read_text())
    assert metadata["story_input_sha256"] == StoryProvenance.inputs(run)
    StoryProvenance.bind_narration(
        run, [run / f"audio/scene_{i:02d}.mp3" for i in range(1, 6)],
        [run / f"audio/scene_{i:02d}.boundaries.jsonl" for i in range(1, 6)],
    )


def test_short_fitting_does_not_retry_other_narration_errors(tmp_path, monkeypatch):
    settings = Settings(_env_file=None, state_dir=tmp_path / "state")
    niche = NicheFactory.create("world_history", settings)
    story = StoryContext(
        niche=niche.name, topic_id="test", title="Example",
        source_url="https://example.org", source_text="Reference facts.",
    )
    blueprint = ScriptBlueprint(title="Story", hook="Hook", scenes=[
        ScriptScene(title="Scene", narration="Words.", visual_notes="Visual."),
    ])
    calls = []

    class Audio:
        async def synthesize_scenes(self, scenes, destination):
            destination.mkdir(parents=True)
            path = destination / "scene_01.mp3"
            path.write_bytes(b"audio")
            return [path]

    assembler = FFmpegVideoAssembler(settings)

    def fail(*args, **kwargs):
        raise ValueError("Invalid media")

    monkeypatch.setattr(assembler, "validate_narration", fail)
    writer = GeminiScriptGenerator(settings, SimpleNamespace(models=None))
    monkeypatch.setattr(writer, "regenerate_story_for_duration", lambda *args: calls.append(args))
    pipeline = StoryPipeline(niche, settings, writer=writer, audio=Audio(), assembler=assembler)
    with pytest.raises(ValueError, match="Invalid media"):
        pipeline._fit_short_narration(
            writer, story, blueprint, short_duration=60, timed=False,
            visual_mode="images", max_images=1, max_video_clips=1,
        )
    assert not calls


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
def test_short_fitting_measures_real_audio_before_revising(tmp_path, monkeypatch):
    settings = Settings(_env_file=None, state_dir=tmp_path / "state")
    niche = NicheFactory.create("world_history", settings)
    story = StoryContext(
        niche=niche.name, topic_id="test", title="Example",
        source_url="https://example.org", source_text="Reference facts.",
    )
    blueprint = ScriptBlueprint(title="Story", hook="Hook", scenes=[
        ScriptScene(title="Scene", narration="Initial.", visual_notes="Visual."),
    ])
    revised = blueprint.model_copy(update={
        "scenes": [blueprint.scenes[0].model_copy(update={"narration": "Revised."})],
    })
    measured = []

    class Audio:
        async def synthesize_scenes(self, scenes, destination):
            destination.mkdir(parents=True)
            path = destination / "scene_01.mp3"
            duration = 43.92 if scenes[0].narration == "Initial." else 55
            subprocess.run([
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                f"sine=frequency=440:duration={duration}", "-y", str(path),
            ], check=True)
            return [path]

    writer = GeminiScriptGenerator(settings, SimpleNamespace(models=None))

    def regenerate(story, persona, previous, seconds, target):
        measured.append(seconds)
        assert previous == blueprint and target == 60
        return revised

    monkeypatch.setattr(writer, "regenerate_story_for_duration", regenerate)
    pipeline = StoryPipeline(niche, settings, writer=writer, audio=Audio())
    fitted, audio = pipeline._fit_short_narration(
        writer, story, blueprint, short_duration=60, timed=False,
        visual_mode="images", max_images=1, max_video_clips=1,
    )
    assert fitted == revised and measured[0] == pytest.approx(43.92, abs=0.1)
    saved = tmp_path / "saved.mp3"
    saved.write_bytes(audio["scene_01.mp3"])
    assert pipeline.assembler.media_duration(saved) == pytest.approx(55, abs=0.1)


def test_duration_driven_script_and_highlight_use_independent_targets():
    story = StoryContext(
        niche="world_history", topic_id="test", title="Example",
        source_url="https://example.org", source_text="Reference",
    )
    prompt = PromptFactory.build_story_prompt(story, "Narrator", "all", short_duration=60, long_duration=180)
    assert "180 seconds" in prompt and "60 seconds" in prompt
    assert "116 to 127 spoken words" in prompt
    assert "do not invent facts" in prompt.lower()
    payload = {
        "title": "Story", "hook": "Question",
        "scenes": [
            {"title": "Long", "narration": "What happened? " + "word " * 270 + "Context."},
            {"title": "Short", "narration": "What happened? " + "word " * 110 + "Answer.",
             "is_short_highlight": True},
        ],
    }
    models = SimpleNamespace(generate_content=lambda **kwargs: SimpleNamespace(parsed=payload))
    result = GeminiScriptGenerator(Settings(_env_file=None), SimpleNamespace(models=models)).generate_story(
        story, "Narrator", "all", short_duration=60, long_duration=180,
    )
    assert result.short_scene_index == 1
    assert result.scenes[-1].narration.endswith("Like and subscribe for more stories from history.")


def test_duration_driven_script_allows_more_than_30_scenes():
    story = StoryContext(
        niche="world_history", topic_id="test", title="Example",
        source_url="https://example.org", source_text="Reference",
    )
    scenes = [
        {"title": f"Scene {i}", "narration": ("What happened? " if i == 0 else "") + "word " * 11 + "Answer."}
        for i in range(32)
    ]
    payload = {"title": "Story", "hook": "Hook", "scenes": scenes}
    models = SimpleNamespace(generate_content=lambda **kwargs: SimpleNamespace(parsed=payload))
    result = GeminiScriptGenerator(Settings(_env_file=None), SimpleNamespace(models=models)).generate_story(
        story, "Narrator", "long", long_duration=180,
    )
    assert len(result.scenes) == 32


def test_duration_narration_rejects_mismatches_outside_allowed_speed(monkeypatch):
    assembler = FFmpegVideoAssembler(Settings(_env_file=None))
    monkeypatch.setattr(assembler, "_media_duration", lambda path: float(path.name))
    assert assembler.validate_narration([Path("55")], "short", short_duration=60) == ([55.0], None)
    assert assembler.validate_narration(
        [Path("125"), Path("55")], "all", short_duration=60, long_duration=180, highlight_index=1,
    ) == ([125.0, 55.0], None)
    with pytest.raises(ValueError, match="outside the allowed"):
        assembler.validate_narration([Path("75")], "short", short_duration=60)
    with pytest.raises(ValueError, match="outside the allowed"):
        assembler.validate_narration([Path("40")], "short", short_duration=60)
    with pytest.raises(ValueError, match="Long-form narration"):
        assembler.validate_narration([Path("100")], "long", long_duration=180)
    with pytest.raises(ValueError, match="Short narration"):
        assembler.validate_narration(
            [Path("150"), Path("30")], "all", short_duration=60, long_duration=180, highlight_index=1,
        )


def test_short_narration_rejects_adjustment_that_still_does_not_fit(tmp_path, monkeypatch):
    assembler = FFmpegVideoAssembler(Settings(_env_file=None))
    monkeypatch.setattr(assembler, "_media_duration", lambda path: 52.15 if path.name == "input" else 61.0)
    monkeypatch.setattr(assembler, "_adjust_narration", lambda *args: None)
    with pytest.raises(ValueError, match="61.00 seconds"):
        assembler.validate_narration([tmp_path / "input"], "short", short_duration=60)


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
@pytest.mark.parametrize("seconds", [49.03, 52.15, 64.9, 68.3])
def test_short_narration_is_adjusted_and_measured_before_visuals(tmp_path, seconds):
    assembler = FFmpegVideoAssembler(Settings(_env_file=None, video_fps=30))
    audio = []
    for index in range(3):
        path = tmp_path / f"audio{index}.wav"
        subprocess.run([
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
            f"sine=frequency=440:duration={seconds / 3}", "-y", str(path),
        ], check=True)
        audio.append(path)
    original, speed = assembler.validate_narration(audio, "short", short_duration=60)
    assert sum(original) == pytest.approx(seconds, abs=0.01)
    assert speed is not None and 0.9 <= speed <= 1.15
    adjusted = []
    for index, path in enumerate(audio):
        output = tmp_path / f"adjusted{index}.wav"
        assembler.adjust_narration(path, output, speed)
        adjusted.append(assembler.media_duration(output))
    assert 54 <= sum(adjusted) <= 59.9


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
def test_configured_all_format_renders_both_durations_without_truncating_speech(tmp_path, monkeypatch):
    assembler = FFmpegVideoAssembler(Settings(_env_file=None, video_fps=3))
    blueprint = ScriptBlueprint(title="Story", hook="Hook", scenes=[
        ScriptScene(title="Long", narration="Long scene."),
        ScriptScene(title="Short", narration="Short scene.", is_short_highlight=True),
    ])
    image = tmp_path / "image.png"
    Image.new("RGB", (96, 96), "red").save(image)
    audio = []
    for index, seconds in enumerate((65, 55)):
        path = tmp_path / f"audio{index}.wav"
        subprocess.run([
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
            "-y", str(path),
        ], check=True)
        audio.append(path)
    create = assembler._create_scene_clip

    def small_scene(*args, **kwargs):
        kwargs.update(width=96, height=96)
        return create(*args, **kwargs)

    monkeypatch.setattr(assembler, "_create_scene_clip", small_scene)
    result = assembler.assemble(
        blueprint, [image, image], audio, tmp_path, video_format="all", short_image=image,
        short_duration=60, long_duration=120,
    )
    assert 120 <= assembler.media_duration(result["video"]) <= 121
    assert 55 <= assembler.media_duration(result["short"]) <= 56


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
def test_story_stops_before_visual_requests_and_checks_duration_on_resume(tmp_path, monkeypatch):
    settings = Settings(_env_file=None, output_base_dir=tmp_path / "out", state_dir=tmp_path / "state")
    niche = NicheFactory.create("world_history", settings)
    niche.fetch_story = lambda topic: StoryContext(
        niche=niche.name, topic_id=topic.id, title=topic.title,
        source_url="https://example.org", source_text="Reference",
    )
    blueprint = ScriptBlueprint(title="Story", hook="Hook", scenes=[
        ScriptScene(title="Scene", narration="A story.", visual_notes="A historical town."),
    ])

    class Audio:
        async def synthesize_scenes(self, scenes, destination):
            destination.mkdir(parents=True, exist_ok=True)
            path = destination / "scene_01.mp3"
            path.write_bytes(b"audio")
            return [path]

    class Images:
        def generate(self, *args, **kwargs):
            raise AssertionError("Visual generation must not start.")

    assembler = FFmpegVideoAssembler(settings)
    monkeypatch.setattr(assembler, "_media_duration", lambda path: 20.0)
    writer = SimpleNamespace(generate_story=lambda *args, **kwargs: blueprint)
    pipeline = StoryPipeline(niche, settings, writer=writer, image_generator=Images(),
                             audio=Audio(), assembler=assembler)
    with pytest.raises(ValueError, match="Short narration"):
        pipeline.run("short", visual_mode="images", allow_paid_images=True, short_duration=60)
    run = next((tmp_path / "out" / niche.name).iterdir())
    assert not (run / "scene_images").exists()
    with pytest.raises(ValueError, match="duration targets"):
        pipeline.run("short", resume_dir=run, visual_mode="images", allow_paid_images=True, short_duration=55)


def test_image_story_uses_sentence_timing_and_reuses_it_on_resume(tmp_path, monkeypatch):
    settings = Settings(_env_file=None, output_base_dir=tmp_path / "out", state_dir=tmp_path / "state")
    niche = NicheFactory.create("world_history", settings)
    niche.fetch_story = lambda topic: StoryContext(
        niche=niche.name, topic_id=topic.id, title=topic.title,
        source_url="https://example.org", source_text="Reference",
    )
    blueprint = ScriptBlueprint(title="Story", hook="Hook", scenes=[
        ScriptScene(title="Scene", narration="A story.", visual_notes="A historical town."),
    ])

    class TimedAudio:
        voice = "fixture"
        calls = 0

        async def synthesize_scenes_timed(self, scenes, destination):
            self.calls += 1
            destination.mkdir(parents=True, exist_ok=True)
            audio = destination / "scene_01.mp3"
            timing = destination / "scene_01.boundaries.jsonl"
            audio.write_bytes(b"audio")
            timing.write_text('{"type":"SentenceBoundary","offset":0,"duration":10000000,"text":"A story."}\n')
            return [audio], [timing]

    class Images:
        def render(self, prompts, audio, output_dir, *args, **kwargs):
            return [output_dir / "scene.png"], None

    assembler = FFmpegVideoAssembler(settings)
    monkeypatch.setattr(assembler, "_media_duration", lambda path: 55.0)
    captured = []

    def assemble(blueprint, clips, audio, output_dir, **kwargs):
        captured.append(kwargs["tts_timings"])
        if len(captured) == 1:
            raise RuntimeError("fixture assembly failure")
        return {"short": output_dir / "final_short.mp4"}

    monkeypatch.setattr(assembler, "assemble", assemble)
    monkeypatch.setattr("pipeline.story_pipeline.EdgeSpeechSynthesizer", TimedAudio)
    monkeypatch.setattr("pipeline.story_pipeline.ImageStoryVisuals", lambda *args: Images())
    audio = TimedAudio()
    pipeline = StoryPipeline(
        niche, settings, writer=SimpleNamespace(generate_story=lambda *args, **kwargs: blueprint),
        audio=audio, assembler=assembler,
    )
    with pytest.raises(RuntimeError, match="fixture assembly failure"):
        pipeline.run("short", visual_mode="images", allow_paid_images=True, short_duration=60)
    run = next((tmp_path / "out" / niche.name).iterdir())
    pipeline.run("short", resume_dir=run, visual_mode="images", allow_paid_images=True, short_duration=60)
    assert audio.calls == 1
    assert captured == [[run / "audio" / "scene_01.boundaries.jsonl"]] * 2


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
def test_short_resume_reuses_failed_narration_and_renders_with_adjusted_speed(tmp_path, monkeypatch):
    settings = Settings(
        _env_file=None, output_base_dir=tmp_path / "out", state_dir=tmp_path / "state",
        video_fps=3, video_motion=True,
    )
    niche = NicheFactory.create("world_history", settings)
    niche.fetch_story = lambda topic: StoryContext(
        niche=niche.name, topic_id=topic.id, title=topic.title,
        source_url="https://example.org", source_text="Reference",
    )
    blueprint = ScriptBlueprint(title="Story", hook="Hook", scenes=[
        ScriptScene(title=f"Scene {index}", narration="A story.", visual_notes="A historical town.")
        for index in range(3)
    ])
    original_audio = tmp_path / "source.mp3"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
        "sine=frequency=440:duration=17.38", "-y", str(original_audio),
    ], check=True)

    class Audio:
        calls = 0

        async def synthesize_scenes(self, scenes, destination):
            self.calls += 1
            destination.mkdir(parents=True, exist_ok=True)
            paths = [destination / f"scene_{index:02}.mp3" for index in range(1, len(scenes) + 1)]
            for path in paths:
                shutil.copyfile(original_audio, path)
            return paths

    class Images:
        calls = 0

        def generate(self, prompt, destination, *, vertical):
            self.calls += 1
            assert vertical
            Image.new("RGB", (9, 16), "red").save(destination, "PNG")
            return destination

    audio = Audio()
    images = Images()
    assembler = FFmpegVideoAssembler(settings)
    original_validate = assembler.validate_narration
    original_scene = assembler._create_scene_clip

    def small_scene(*args, **kwargs):
        kwargs.update(width=96, height=170)
        return original_scene(*args, **kwargs)

    def previous_validation(*args, **kwargs):
        raise ValueError("Previous duration failure")

    monkeypatch.setattr(assembler, "_create_scene_clip", small_scene)
    monkeypatch.setattr(assembler, "validate_narration", previous_validation)
    pipeline = StoryPipeline(
        niche, settings, writer=SimpleNamespace(generate_story=lambda *args, **kwargs: blueprint),
        image_generator=images, audio=audio, assembler=assembler,
    )
    with pytest.raises(ValueError, match="Previous duration failure"):
        pipeline.run("short", visual_mode="images", allow_paid_images=True, short_duration=60)
    run = next((tmp_path / "out" / niche.name).iterdir())
    assert images.calls == 0

    monkeypatch.setattr(assembler, "validate_narration", original_validate)
    output = pipeline.run(
        "short", resume_dir=run, visual_mode="images", allow_paid_images=True, short_duration=60,
    )
    assert audio.calls == 1 and images.calls == 6
    assert 54 <= assembler.media_duration(output["short"]) <= 60


def test_scheduled_story_durations_validate_and_affect_job_hash():
    base = {
        "id": "story", "niche": "world_history", "enabled": True, "days": ["mon"],
        "time": "12:00", "motion": False, "allow_paid_video": True,
    }
    old = schedule.ScheduleJob.model_validate(base)
    custom = schedule.ScheduleJob.model_validate({**base, "duration_seconds": 60})
    assert schedule._config_hash(old) != schedule._config_hash(custom)
    with pytest.raises(ValidationError):
        schedule.ScheduleJob.model_validate({**base, "duration_seconds": 61})
    with pytest.raises(ValidationError):
        schedule.ScheduleJob.model_validate({**base, "format": "long", "duration_seconds": 119})
    with pytest.raises(ValidationError):
        schedule.ScheduleJob.model_validate({**base, "niche": "economics", "duration_seconds": 60})


def test_continuous_planning_uses_configured_highlight_duration(tmp_path, monkeypatch):
    class Assembler:
        def validate_narration(self, audio, video_format, **kwargs):
            assert kwargs["short_duration"] == 60 and kwargs["long_duration"] == 180
            return [125.0, 55.0], None

    class Planned(Exception):
        pass

    def inspect_plan(jobs, *args, **kwargs):
        assert jobs[-1] == ("highlight", "second", 55.0, True)
        raise Planned()

    monkeypatch.setattr(ContinuousVideo, "_plan_jobs", staticmethod(inspect_plan))
    with pytest.raises(Planned):
        ContinuousVideo(Settings(_env_file=None), Assembler(), None).render(
            ["first", "second"], [tmp_path / "one", tmp_path / "two"], tmp_path,
            "all", 1, 50, short_duration=60, long_duration=180,
        )
