import math
import json
import shutil
import struct
import subprocess
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from cli import generate
from config.settings import Settings
from core.models import ScriptBlueprint, ScriptScene, StoryContext
from core.niche_policy import PLUGINS
from niches.factory import NicheFactory
from pipeline.story_pipeline import StoryPipeline
from services.historical_timeline import HistoricalTimelineValidator
from services.continuous_video import ContinuousVideo
from services.prompt_factory import PromptFactory
from services.timelapse_audio import TimeLapseAudio
from services.video_assembler import FFmpegVideoAssembler
from services.video_generator import GeminiVideoGenerator


def test_time_lapse_requires_sourced_chronological_years_without_inventing_modern_port():
    niche = NicheFactory.create("port_time_machine", Settings(_env_file=None))
    story = StoryContext(
        niche=niche.name, topic_id="port", title="Port",
        source_url="https://example.test", source_text="Founded 44 BCE; grew 100 CE and declined 1200 CE.",
    )
    blueprint = ScriptBlueprint(title="Guess", hook="Where?", scenes=[
        ScriptScene(title=date, narration="A clue.", visual_notes="A fixed view.")
        for date in ("44 BCE", "100 CE", "1200 CE")
    ])
    validator = HistoricalTimelineValidator()
    assert validator.validate(story, blueprint, require_modern=False, min_scenes=3) == [
        "44 BCE", "100 CE", "1200 CE",
    ]
    with pytest.raises(ValueError):
        validator.validate(story, blueprint)
    with pytest.raises(ValueError):
        validator.validate(
            story, blueprint.model_copy(update={"scenes": list(reversed(blueprint.scenes))}),
            require_modern=False, min_scenes=3,
        )
    prompt = PromptFactory.build_story_prompt(story, niche.persona, "short", time_lapse=True)
    assert "single fixed camera position" in prompt
    assert "broad elevated oblique view" in prompt
    assert "harbor or waterfront" in prompt
    assert "one source-supported location consistently" in prompt
    assert "do not imply that it still operates" in prompt
    assert "Do not portray a living culture as extinct" in prompt
    assert "do not identify it in the title, hook, or narration until the final scene" in prompt


def test_civilization_time_lapse_prompt_keeps_one_location_in_view():
    niche = NicheFactory.create("civilizations_through_time", Settings(_env_file=None))
    story = StoryContext(
        niche=niche.name, topic_id="civilization", title="Civilization",
        source_url="https://example.test", source_text="A settlement changed in 100 BCE, 100 CE and 500 CE.",
    )
    prompt = PromptFactory.build_story_prompt(story, niche.persona, "short", time_lapse=True)
    assert "For a civilization, depict one source-supported location consistently" in prompt
    assert "do not imply that one site represents the entire civilization" in prompt


def test_silent_scene_audio_is_deterministic_and_bound_to_duration(tmp_path):
    audio = TimeLapseAudio()
    files = audio.silent_scene_audio(tmp_path, 8, 59.7)
    with wave.open(str(files[0]), "rb") as stream:
        assert stream.getnchannels() == 1
        assert stream.readframes(1) == b"\0\0"
    assert sum(wave.open(str(path), "rb").getnframes() for path in files) == round(59.7 * 24000)
    assert audio.silent_scene_audio(tmp_path, 8, 59.7) == files
    with pytest.raises(ValueError, match="does not match"):
        audio.silent_scene_audio(tmp_path, 8, 58)


def test_silent_scene_audio_supports_custom_sample_rate(tmp_path):
    class CustomTimeLapseAudio(TimeLapseAudio):
        sample_rate = 8000

    files = CustomTimeLapseAudio().silent_scene_audio(tmp_path, 2, 1)
    with wave.open(str(files[0]), "rb") as stream:
        assert stream.getframerate() == 8000
        assert stream.getnframes() == 4000


def test_time_lapse_uses_one_extension_chain_and_resumes(tmp_path, monkeypatch):
    class Assembler:
        def validate_narration(self, audio, video_format, **kwargs):
            return [20.0, 20.0, 19.5], None

        def media_duration(self, path):
            return float(path.read_text())

        def combine_smoothly(self, clips, destination):
            destination.write_text(str(sum(float(path.read_text()) for path in clips)))

        def split_timeline_video(self, video, durations, output_dir):
            output_dir.mkdir(parents=True, exist_ok=True)
            result = []
            for index, value in enumerate(durations):
                path = output_dir / f"{index}.mp4"
                path.write_text(str(value))
                result.append(path)
            return result

    class Generator(GeminiVideoGenerator):
        def __init__(self):
            self.calls = []

        def generate_continuation(self, prompt, destination, **kwargs):
            self.calls.append((prompt, kwargs))
            previous = kwargs["previous_interaction_id"]
            turn = int(previous.rsplit("-", 1)[1]) + 1 if previous else 1
            destination.write_text(str(turn * 10))
            return f"group-{turn}"

    provider = Generator()
    renderer = ContinuousVideo(Settings(_env_file=None), Assembler(), provider)
    reference = tmp_path / "frame.jpg"
    reference.write_bytes(b"generated frame")
    monkeypatch.setattr(renderer, "_reference_frame", lambda *args: reference)
    prompts = ["Ancient", "Medieval", "Modern"]
    audio = [tmp_path / str(index) for index in range(3)]
    clips, _ = renderer.render(prompts, audio, tmp_path, "short", 0, 7, time_lapse=True)
    assert len(clips) == 3
    assert len(provider.calls) == 7
    assert provider.calls[1][1]["previous_interaction_id"] == "group-1"
    assert provider.calls[3][1]["reference_image"] == reference
    assert "Ancient" in provider.calls[0][0]
    assert "Medieval" in provider.calls[2][0]
    assert "Modern" in provider.calls[-1][0]
    renderer.render(prompts, audio, tmp_path, "short", 0, 7, time_lapse=True)
    assert len(provider.calls) == 7
    with pytest.raises(ValueError, match="does not match"):
        renderer.render(["Changed", *prompts[1:]], audio, tmp_path, "short", 0, 7, time_lapse=True)


@pytest.mark.parametrize("mode", ["music", "narration-music", "none"])
def test_cli_routes_time_lapse_audio_without_paid_requests(mode, monkeypatch, tmp_path):
    pipeline = MagicMock()
    pipeline.run.return_value = {}
    monkeypatch.setattr(generate, "Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr(generate, "StoryPipeline", lambda *args: pipeline)
    monkeypatch.setattr("sys.argv", [
        "cli.generate", "port_time_machine", "--format", "short", "--short-duration", "60",
        "--continuous-video", "--time-lapse", "--allow-paid-video",
        "--audio-mode", mode,
    ] + (["--music-file", str(tmp_path / "music.wav")] if mode != "none" else []))
    assert generate.main() == 0
    assert pipeline.run.call_args.kwargs["audio_mode"] == mode
    assert pipeline.run.call_args.kwargs["time_lapse"] is True
    assert pipeline.run.call_args.kwargs["allow_paid_video"] is True


def test_silent_time_lapse_rejects_burned_narration_captions(monkeypatch):
    monkeypatch.setattr(generate, "Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr("sys.argv", [
        "cli.generate", "port_time_machine", "--format", "short", "--short-duration", "60",
        "--continuous-video", "--time-lapse", "--allow-paid-video",
        "--audio-mode", "none", "--burn-captions",
    ])
    with pytest.raises(ValueError, match="without narration"):
        generate.main()


@pytest.mark.parametrize("changes", [
    {"allow_paid_video": False},
    {"continuous_video": False},
    {"short_duration": 29},
    {"continuous_video_max_slowdown": 1.1},
    {"visual_mode": "images"},
    {"native_audio": True},
    {"audio_mode": "music"},
    {"audio_mode": "none", "music_file": Path("unexpected.wav")},
    {"audio_mode": "none", "time_lapse": False},
    {"music_file": Path("unexpected.wav")},
])
def test_invalid_time_lapse_options_fail_before_research(tmp_path, monkeypatch, changes):
    settings = Settings(_env_file=None, state_dir=tmp_path)
    niche = NicheFactory.create("port_time_machine", settings)
    research = MagicMock()
    monkeypatch.setattr(niche, "research_topic", research)
    pipeline = StoryPipeline(niche, settings, writer=MagicMock(), audio=MagicMock(), assembler=MagicMock())
    options = dict(short_duration=60, continuous_video=True, time_lapse=True, allow_paid_video=True)
    options.update(changes)
    with pytest.raises(ValueError):
        pipeline.run("short", **options)
    research.assert_not_called()


def test_time_lapse_rejects_motion_before_research(tmp_path, monkeypatch):
    settings = Settings(_env_file=None, state_dir=tmp_path, video_motion=True)
    niche = NicheFactory.create("port_time_machine", settings)
    research = MagicMock()
    monkeypatch.setattr(niche, "research_topic", research)
    pipeline = StoryPipeline(niche, settings, writer=MagicMock(), audio=MagicMock(), assembler=MagicMock())
    with pytest.raises(ValueError, match="motion effects"):
        pipeline.run("short", short_duration=60, continuous_video=True, time_lapse=True, allow_paid_video=True)
    research.assert_not_called()


@pytest.mark.skipif(not shutil.which("ffprobe"), reason="ffprobe required")
def test_invalid_music_surfaces_probe_error(tmp_path):
    music = tmp_path / "invalid.wav"
    music.write_text("not audio")
    with pytest.raises(ValueError, match="Could not inspect music file"):
        TimeLapseAudio().validate_music(music)


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
def test_music_only_sixty_second_offline_prototype(tmp_path):
    music = tmp_path / "music.wav"
    with wave.open(str(music), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(8000)
        stream.writeframes(b"".join(
            struct.pack("<h", round(8000 * math.sin(2 * math.pi * 440 * i / 8000)))
            for i in range(8000)
        ))
    video = tmp_path / "prototype.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=blue:s=160x90:r=1:d=60",
        "-f", "lavfi", "-i", "anullsrc=r=8000:cl=mono", "-t", "60",
        "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", str(video),
    ], check=True, capture_output=True)
    audio = TimeLapseAudio()
    digest = audio.validate_music(music)
    audio.mix_music(video, music, digest, 60)
    result = subprocess.run([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=nw=1:nk=1", str(video),
    ], check=True, capture_output=True, text=True)
    assert float(result.stdout) == pytest.approx(60, abs=0.15)
    samples = subprocess.run([
        "ffmpeg", "-v", "error", "-ss", "20", "-t", "1", "-i", str(video),
        "-vn", "-f", "s16le", "-ac", "1", "-ar", "8000", "-",
    ], check=True, capture_output=True).stdout
    assert max(abs(value[0]) for value in struct.iter_unpack("<h", samples)) > 100
    with pytest.raises(ValueError, match="changed"):
        audio.mix_music(video, music, "0" * 64, 60)


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
@pytest.mark.parametrize(("mode", "niche_name"), [
    ("music", "port_time_machine"),
    ("narration", "port_time_machine"),
    ("narration-music", "port_time_machine"),
    ("none", "port_time_machine"),
    ("none", "city_time_machine"),
    ("none", "civilizations_through_time"),
])
def test_timeline_end_to_end_with_offline_visuals(tmp_path, monkeypatch, mode, niche_name):
    settings = Settings(
        _env_file=None, state_dir=tmp_path / "state", output_base_dir=tmp_path / "output",
        video_fps=5, gemini_video_duration_seconds=10,
    )
    niche = NicheFactory.create(niche_name, settings)
    if mode == "none" and niche_name == "port_time_machine":
        monkeypatch.setitem(
            PLUGINS, niche_name, PLUGINS[niche_name].model_copy(update={"timeline_question": "Which harbor?"}),
        )
    topic = (next(item for item in niche.topics() if item.id == "mumbai")
             if niche_name == "port_time_machine" else niche.topics()[0])
    story = StoryContext(
        niche=niche.name, topic_id=topic.id, title=topic.title,
        source_url="https://example.test", source_text="The port changed in 1900, 1950 and 2000.",
    )
    monkeypatch.setattr(niche, "research_topic", lambda *args: (topic, story))
    years = (["1900 CE"] * 3 + ["1950 CE"] * 3 + ["2000 CE"] * 2
             if niche_name == "city_time_machine" else ["1900 CE", "1950 CE", "2000 CE"])
    blueprint = ScriptBlueprint(title="Guess the location", hook="Which location?", scenes=[
        ScriptScene(title=year, narration="A clue.", visual_notes="The same waterfront.")
        for year in years
    ])
    writer = SimpleNamespace(generate_story=lambda *args, **kwargs: blueprint)

    class Generator(GeminiVideoGenerator):
        def __init__(self):
            self.calls = []

        def generate_continuation(self, prompt, destination, **kwargs):
            self.calls.append(kwargs)
            previous = kwargs["previous_interaction_id"]
            turn = int(previous.rsplit("-", 1)[1]) + 1 if previous else 1
            subprocess.run([
                "ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                f"testsrc2=s=160x280:r=5:d={turn * 10}",
                "-an", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                str(destination),
            ], check=True, capture_output=True)
            return f"turn-{turn}"

    music = tmp_path / "music.wav"
    with wave.open(str(music), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(8000)
        stream.writeframes(b"".join(
            struct.pack("<h", round(8000 * math.sin(2 * math.pi * 440 * i / 8000)))
            for i in range(8000)
        ))
    assembler = FFmpegVideoAssembler(settings)
    create_scene = assembler._create_scene_clip

    def small_scene(*args, **kwargs):
        kwargs.update(width=160, height=280)
        return create_scene(*args, **kwargs)

    monkeypatch.setattr(assembler, "_create_scene_clip", small_scene)

    class Audio:
        def __init__(self):
            self.calls = 0

        async def synthesize_scenes_timed(self, scenes, destination):
            self.calls += 1
            destination.mkdir(parents=True, exist_ok=True)
            files, timings = [], []
            for index, scene in enumerate(scenes, 1):
                path = destination / f"scene_{index:02d}.mp3"
                with wave.open(str(path), "wb") as stream:
                    stream.setnchannels(1)
                    stream.setsampwidth(2)
                    stream.setframerate(24000)
                    stream.writeframes(b"".join(
                        struct.pack("<h", round(6000 * math.sin(2 * math.pi * 220 * i / 24000)))
                        for i in range(19 * 24000)
                    ))
                timing = destination / f"scene_{index:02d}.boundaries.jsonl"
                timing.write_text(json.dumps({
                    "type": "SentenceBoundary", "offset": 0, "duration": 10000000, "text": scene.narration,
                }) + "\n")
                files.append(path)
                timings.append(timing)
            return files, timings

    audio = Audio()
    generator = Generator()
    pipeline = StoryPipeline(niche, settings, writer=writer, generator=generator, audio=audio, assembler=assembler)
    label_videos = MagicMock(wraps=pipeline.timeline_labeler.label_videos)
    monkeypatch.setattr(pipeline.timeline_labeler, "label_videos", label_videos)
    result = pipeline.run(
        "short", short_duration=60, continuous_video=True, time_lapse=True,
        audio_mode=mode, music_file=music if mode in ("music", "narration-music") else None,
        allow_paid_video=True, max_video_clips=10,
    )
    assert 54 <= assembler.media_duration(result["short"]) <= 60.2
    assert ("subtitles" in result) == (mode in ("narration", "narration-music"))
    assert result["visual_quality"].is_file()
    assert len(generator.calls) >= 6
    assert any(call["previous_interaction_id"] for call in generator.calls)
    assert audio.calls == (1 if mode in ("narration", "narration-music") else 0)
    metadata = json.loads((result["short"].parent / "run_metadata.json").read_text())
    assert metadata["time_lapse_audio"] == mode
    expected_question = ("Guess the city" if niche_name == "city_time_machine" else
                         "Guess the civilization" if niche_name == "civilizations_through_time" else
                         "Which harbor?" if mode == "none" else "Guess the port")
    assert metadata["timeline_question"] == expected_question
    assert label_videos.call_args.kwargs["persistent_question"] == expected_question
    probe = subprocess.run([
        "ffprobe", "-v", "error", "-show_entries", "stream=codec_type,start_time,duration",
        "-of", "json", str(result["short"]),
    ], check=True, capture_output=True, text=True)
    streams = {stream["codec_type"]: stream for stream in json.loads(probe.stdout)["streams"]}
    assert {"audio", "video"} <= streams.keys()
    assert abs(float(streams["audio"]["start_time"]) - float(streams["video"]["start_time"])) < 0.1
    assert abs(float(streams["audio"]["duration"]) - float(streams["video"]["duration"])) < 0.3
    samples = subprocess.run([
        "ffmpeg", "-v", "error", "-ss", "3", "-t", "1", "-i", str(result["short"]),
        "-vn", "-f", "s16le", "-ac", "1", "-ar", "8000", "-",
    ], check=True, capture_output=True).stdout
    values = [value[0] for value in struct.iter_unpack("<h", samples)]

    def level(frequency):
        return abs(sum(value * math.sin(2 * math.pi * frequency * i / 8000)
                       for i, value in enumerate(values))) / len(values)

    assert (level(220) > 200) == (mode in ("narration", "narration-music"))
    assert (level(440) > 200) == (mode in ("music", "narration-music"))
    if mode == "none":
        assert max(abs(value) for value in values) == 0
        previous_calls = len(generator.calls)
        with pytest.raises(ValueError, match="audio or music does not match"):
            pipeline.run(
                "short", short_duration=60, continuous_video=True, time_lapse=True,
                audio_mode="narration", allow_paid_video=True, max_video_clips=10,
                resume_dir=result["short"].parent,
            )
        assert len(generator.calls) == previous_calls
        assert audio.calls == 0
        monkeypatch.setitem(
            PLUGINS, niche_name, PLUGINS[niche_name].model_copy(update={"timeline_question": "Changed question"}),
        )
        with pytest.raises(ValueError, match="question does not match"):
            pipeline.run(
                "short", short_duration=60, continuous_video=True, time_lapse=True,
                audio_mode="none", allow_paid_video=True, max_video_clips=10,
                resume_dir=result["short"].parent,
            )
        assert len(generator.calls) == previous_calls
    if mode in ("music", "narration-music"):
        music.write_bytes(music.read_bytes() + b"\0\0")
        previous_calls = len(generator.calls)
        with pytest.raises(ValueError, match="audio or music does not match"):
            pipeline.run(
                "short", short_duration=60, continuous_video=True, time_lapse=True,
                audio_mode=mode, music_file=music, allow_paid_video=True, max_video_clips=10,
                resume_dir=result["short"].parent,
            )
        assert len(generator.calls) == previous_calls
