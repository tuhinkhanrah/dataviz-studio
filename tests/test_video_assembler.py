import json
import logging
import os
import shutil
import subprocess
import tempfile
import wave
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib import image as mpl_image
from PIL import Image

from config.settings import Settings
from core.models import DatasetSummary, MetricSeries, Observation, ScriptBlueprint, ScriptScene
from services.chart_renderer import MatplotlibChartRenderer
from services.video_assembler import FFmpegVideoAssembler


def use_relative_temporary_directories(monkeypatch):
    @contextmanager
    def relative_directory(*args, **kwargs):
        with tempfile.TemporaryDirectory(*args, **kwargs) as directory:
            yield os.path.relpath(directory)

    monkeypatch.setattr(
        "services.video_assembler.tempfile",
        SimpleNamespace(TemporaryDirectory=relative_directory),
    )


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
def test_smooth_video_joins_preserve_scene_timing_and_narration(tmp_path):
    assembler = FFmpegVideoAssembler(Settings(_env_file=None, video_fps=10))
    clips = []
    for index, (color, frequency) in enumerate((("red", 440), ("blue", 660), ("red", 880))):
        clip = tmp_path / f"scene_{index}.mp4"
        subprocess.run([
            assembler.ffmpeg, "-v", "error", "-y",
            "-f", "lavfi", "-i", f"color={color}:s=64x64:r=10:d=1",
            "-f", "lavfi", "-i", f"sine=frequency={frequency}:sample_rate=8000:duration=1",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-t", "1", str(clip),
        ], check=True)
        clips.append(clip)
    concat = tmp_path / "clips.txt"
    concat.write_text("".join(f"file '{path}'\n" for path in clips))
    output = tmp_path / "joined.mp4"
    assembler._combine_smoothly(clips, output, audio_concat=concat)
    assert assembler._media_duration(output) == pytest.approx(3, abs=0.15)
    probe = subprocess.run([
        assembler.ffprobe, "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=pix_fmt", "-of", "csv=p=0", str(output),
    ], check=True, capture_output=True, text=True)
    assert probe.stdout.strip() == "yuv420p"

    raw_video = subprocess.run([
        assembler.ffmpeg, "-v", "error", "-i", str(output), "-map", "0:v:0",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ], check=True, capture_output=True).stdout
    frames = np.frombuffer(raw_video, dtype=np.uint8).reshape(-1, 64, 64, 3)[:, 32, 32, :]
    assert len(frames) == 30
    assert np.all(frames[:, 0].astype(int) + frames[:, 2].astype(int) > 180)
    assert any(frame[0] > 40 and frame[2] > 40 for frame in frames[7:10])
    assert any(frame[0] > 40 and frame[2] > 40 for frame in frames[17:20])

    raw_audio = subprocess.run([
        assembler.ffmpeg, "-v", "error", "-i", str(output), "-map", "0:a:0",
        "-ac", "1", "-ar", "8000", "-f", "s16le", "-",
    ], check=True, capture_output=True).stdout
    samples = np.frombuffer(raw_audio, dtype="<i2")
    assert len(samples) >= 2.9 * 8000
    for index, expected in enumerate((440, 660, 880)):
        window = samples[int((index + 0.3) * 8000):int((index + 0.7) * 8000)]
        peak = np.argmax(np.abs(np.fft.rfft(window)))
        assert peak * 8000 / len(window) == pytest.approx(expected, abs=5)


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
def test_color_grading_changes_picture_without_changing_scene_duration(tmp_path):
    assembler = FFmpegVideoAssembler(Settings(_env_file=None, video_fps=10))
    image = tmp_path / "image.png"
    audio = tmp_path / "audio.wav"
    Image.new("RGB", (64, 64), (30, 80, 120)).save(image)
    subprocess.run([
        assembler.ffmpeg, "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
        str(audio),
    ], check=True)
    pixels = []
    for graded in (False, True):
        output = tmp_path / f"{graded}.mp4"
        assembler._create_scene_clip(image, audio, output, width=64, height=64,
                                     max_duration=1.0, color_grade=graded)
        assert assembler.media_duration(output) == pytest.approx(1.0, abs=0.1)
        frame = subprocess.run([
            assembler.ffmpeg, "-v", "error", "-i", str(output), "-frames:v", "1",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ], check=True, capture_output=True).stdout
        pixels.append(np.frombuffer(frame, dtype=np.uint8).reshape(64, 64, 3)[32, 32].astype(int))
    assert np.max(np.abs(pixels[1] - pixels[0])) >= 2


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
def test_chart_overlay_on_still_image_shows_chart_then_illustration(tmp_path):
    assembler = FFmpegVideoAssembler(Settings(_env_file=None, video_fps=10))
    still, chart, audio, output = (tmp_path / name for name in (
        "still.png", "chart.png", "audio.wav", "output.mp4",
    ))
    Image.new("RGB", (90, 160), "blue").save(still)
    Image.new("RGB", (90, 160), "red").save(chart)
    subprocess.run([
        assembler.ffmpeg, "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
        str(audio),
    ], check=True)
    assembler._create_scene_clip(still, audio, output, width=90, height=160,
                                 max_duration=2, chart_overlay=chart)
    assert assembler.media_duration(output) == pytest.approx(2, abs=0.1)
    frames = subprocess.run([
        assembler.ffmpeg, "-v", "error", "-i", str(output), "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ], check=True, capture_output=True).stdout
    pixels = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 160, 90, 3)[:, 80, 45, :]
    assert pixels[2, 0] > 200 and pixels[2, 2] < 30
    assert pixels[17, 2] > 200 and pixels[17, 0] < 30


def test_tts_subtitles_use_spoken_sentence_timings_and_speed(tmp_path, monkeypatch):
    monkeypatch.setattr("services.video_assembler.shutil.which", lambda name: name)
    assembler = FFmpegVideoAssembler(Settings(_env_file=None))
    timing = tmp_path / "timing.jsonl"
    timing.write_text("\n".join(json.dumps(item) for item in [
        {"type": "SentenceBoundary", "offset": 10_000_000, "duration": 20_000_000,
         "text": "four percent"},
        {"type": "SentenceBoundary", "offset": 40_000_000, "duration": 20_000_000,
         "text": "Another sentence"},
    ]), encoding="utf-8")
    destination = tmp_path / "subtitles.srt"
    assembler._write_tts_subtitles([timing], [4], destination, speed=2, max_characters=42)
    text = destination.read_text(encoding="utf-8")
    assert "00:00:00,500 --> 00:00:01,500\nfour percent" in text
    assert "00:00:02,000 --> 00:00:03,000\nAnother sentence" in text
    monkeypatch.setattr(assembler, "_media_duration", lambda path: 3)
    with pytest.raises(ValueError, match="exceeds the audio duration"):
        assembler.validate_tts_timings([timing], [tmp_path / "audio.mp3"])


@pytest.mark.parametrize(("speed", "boundary"), [(1.0, "00:00:04,488"), (2.0, "00:00:02,244")])
def test_tts_subtitles_trim_overlapping_sentences_without_losing_text(tmp_path, monkeypatch, speed, boundary):
    monkeypatch.setattr("services.video_assembler.shutil.which", lambda name: name)
    assembler = FFmpegVideoAssembler(Settings(_env_file=None))
    timing = tmp_path / "timing.jsonl"
    timing.write_text("\n".join(json.dumps(item) for item in [
        {"type": "SentenceBoundary", "offset": 1_000_000, "duration": 44_375_000,
         "text": "How do you identify American blue-eyed-grass among ordinary blades?"},
        {"type": "SentenceBoundary", "offset": 44_875_000, "duration": 51_750_000,
         "text": "Sisyrinchium montanum is a grass-like perennial native to northern North America."},
    ]), encoding="utf-8")
    destination = tmp_path / "subtitles.srt"
    assembler._write_tts_subtitles([timing], [10], destination, speed=speed, max_characters=42)
    blocks = [block.splitlines() for block in destination.read_text().strip().split("\n\n")]
    times = [block[1].split(" --> ") for block in blocks]
    assert all(start < end for start, end in times)
    assert all(left[1] <= right[0] for left, right in zip(times, times[1:]))
    assert times[1][1] == times[2][0] == boundary
    assert " ".join(block[2] for block in blocks) == (
        "How do you identify American blue-eyed-grass among ordinary blades? "
        "Sisyrinchium montanum is a grass-like perennial native to northern North America."
    )


@pytest.mark.parametrize(("offset", "duration"), [(0, 10_000_000), (1_000, 1_000)])
def test_tts_subtitles_reject_impossible_overlaps(tmp_path, monkeypatch, offset, duration):
    monkeypatch.setattr("services.video_assembler.shutil.which", lambda name: name)
    assembler = FFmpegVideoAssembler(Settings(_env_file=None))
    timing = tmp_path / "timing.jsonl"
    timing.write_text("\n".join(json.dumps(item) for item in [
        {"type": "SentenceBoundary", "offset": 0, "duration": 10_000_000, "text": "First"},
        {"type": "SentenceBoundary", "offset": offset, "duration": duration, "text": "Second"},
    ]), encoding="utf-8")
    with pytest.raises(ValueError, match="without overlap|too short"):
        assembler._write_tts_subtitles([timing], [2], tmp_path / "subtitles.srt",
                                       speed=1, max_characters=42)
    assert not (tmp_path / "subtitles.srt").exists()


def test_subtitles_do_not_leave_a_tiny_final_date_fragment(tmp_path, monkeypatch):
    monkeypatch.setattr("services.video_assembler.shutil.which", lambda name: name)
    assembler = FFmpegVideoAssembler(Settings(_env_file=None))
    scene = ScriptScene(
        title="Diesel",
        narration=("That ranks at the 90th percentile across 60 prior weekly changes, "
                   "extending a drop from 6.352 dollars per gallon on October 26."),
    )
    destination = tmp_path / "captions.srt"
    assembler._write_subtitles([scene], [10.8], destination, max_characters=42)
    blocks = destination.read_text().strip().split("\n\n")
    assert all(len(block.splitlines()[2]) >= 20 for block in blocks)
    assert "00:00:10,800" in blocks[-1]


def test_video_assembly_logs_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr("services.video_assembler.shutil.which", lambda name: name)
    assembler = FFmpegVideoAssembler(Settings(_env_file=None))
    monkeypatch.setattr(assembler, "_validate_av_timeline", lambda video: None)
    monkeypatch.setattr(
        assembler,
        "_media_duration",
        lambda path: 45.0 if path.name == "final_short.mp4" else 500.0,
    )
    monkeypatch.setattr(assembler, "_create_scene_clip", lambda *args, **kwargs: None)
    monkeypatch.setattr(assembler, "_run", lambda *args, **kwargs: None)
    blueprint = ScriptBlueprint(
        title="Video",
        hook="Hook",
        scenes=[ScriptScene(title="Scene", narration="A private narration.")],
    )

    with caplog.at_level(logging.INFO):
        assembler.assemble(
            blueprint,
            [tmp_path / "chart.png"],
            [tmp_path / "audio.mp3"],
            tmp_path / "output",
            short_image=tmp_path / "short.png",
        )

    for message in (
        "Measuring durations for 1 audio files",
        "Writing subtitles (500.0 seconds of video)",
        "Encoding landscape scene 1/1",
        "Combining 1 scene clips",
        "Encoding vertical Short from scene 1",
        "Video assembly complete",
    ):
        assert message in caplog.text
    assert "A private narration." not in caplog.text


def test_assembly_applies_slowdown_setting_only_to_continuous_video(tmp_path, monkeypatch):
    monkeypatch.setattr("services.video_assembler.shutil.which", lambda name: name)
    assembler = FFmpegVideoAssembler(Settings(_env_file=None))
    monkeypatch.setattr(assembler, "_validate_av_timeline", lambda video: None)
    monkeypatch.setattr(assembler, "_media_duration", lambda path: 45 if path.name == "final_short.mp4" else 500)
    monkeypatch.setattr(assembler, "_run", lambda *args, **kwargs: None)
    calls = []
    monkeypatch.setattr(assembler, "_create_scene_clip", lambda *args, **kwargs: calls.append(kwargs))
    blueprint = ScriptBlueprint(
        title="Video", hook="Hook", scenes=[ScriptScene(title="Scene", narration="Spoken words.")],
    )
    args = (blueprint, [tmp_path / "source.mp4"], [tmp_path / "audio.mp3"], tmp_path / "output")
    assembler.assemble(
        *args, short_image=tmp_path / "short.mp4", smooth_transitions=True,
        continuous_video_max_slowdown=1.25,
    )
    assert [call["max_slowdown"] for call in calls] == [1.25, 1.25]
    calls.clear()
    assembler.assemble(*args, short_image=tmp_path / "short.mp4")
    assert all("max_slowdown" not in call for call in calls)


@pytest.mark.parametrize(
    ("video_format", "dimensions", "expected_keys"),
    [
        ("all", [(1920, 1080), (1080, 1920)], {"video", "short", "subtitles", "short_subtitles"}),
        ("long", [(1920, 1080)], {"video", "subtitles"}),
        ("short", [(1080, 1920)], {"short", "subtitles"}),
    ],
)
def test_assembler_renders_only_requested_outputs(
    tmp_path, monkeypatch, video_format, dimensions, expected_keys
) -> None:
    monkeypatch.setattr("services.video_assembler.shutil.which", lambda name: name)
    assembler = FFmpegVideoAssembler(Settings(_env_file=None))
    monkeypatch.setattr(assembler, "_validate_av_timeline", lambda video: None)
    duration = 50.0 if video_format == "short" else 500.0
    monkeypatch.setattr(
        assembler,
        "_media_duration",
        lambda path: (
            45.0 if video_format == "all" and path.name == "final_short.mp4" else duration
        ),
    )
    rendered = []
    monkeypatch.setattr(
        assembler,
        "_create_scene_clip",
        lambda *args, **kwargs: rendered.append((kwargs["width"], kwargs["height"])),
    )
    commands = []
    monkeypatch.setattr(assembler, "_run", lambda command: commands.append(command))
    blueprint = ScriptBlueprint(
        title="Video",
        hook="Hook",
        scenes=[ScriptScene(title="Scene", narration="Narration.", is_short_highlight=True)],
    )
    output = assembler.assemble(
        blueprint,
        [tmp_path / "chart.png"],
        [tmp_path / "audio.mp3"],
        tmp_path / "output",
        video_format=video_format,
        short_image=tmp_path / "highlight.png" if video_format == "all" else None,
    )

    assert set(output) == expected_keys
    assert rendered == dimensions
    if "video" in output:
        assert output["video"].name == "final_longform.mp4"
    if "short" in output:
        assert output["short"].name == "final_short.mp4"
    if video_format == "short":
        assert "-t" not in commands[0]


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
    reason="FFmpeg is required for chart overlay integration",
)
@pytest.mark.parametrize(("width", "height"), [(160, 90), (90, 160)])
@pytest.mark.parametrize("motion", [False, True])
def test_chart_overlay_shows_data_then_returns_to_video(tmp_path, width, height, motion):
    assembler = FFmpegVideoAssembler(Settings(_env_file=None, video_fps=10, video_motion=motion))
    video = tmp_path / "source.mp4"
    audio = tmp_path / "audio.wav"
    chart = tmp_path / "chart.png"
    output = tmp_path / "out.mp4"
    subprocess.run(
        [assembler.ffmpeg, "-v", "error", "-f", "lavfi", "-i",
         f"color=blue:s={width}x{height}:r=10:d=2", "-c:v", "libx264", str(video)],
        check=True,
    )
    subprocess.run(
        [assembler.ffmpeg, "-v", "error", "-f", "lavfi", "-i",
         "sine=frequency=440:duration=2", "-c:a", "pcm_s16le", str(audio)],
        check=True,
    )
    image = np.zeros((height, width, 3))
    image[:, :, 0] = 1
    mpl_image.imsave(chart, image)

    assembler._create_scene_clip(
        video, audio, output, width=width, height=height, max_duration=2,
        chart_overlay=chart,
    )

    def center_frame(at):
        frame = subprocess.run(
            [assembler.ffmpeg, "-v", "error", "-ss", str(at), "-i", str(output),
             "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            check=True, capture_output=True,
        ).stdout
        pixels = np.frombuffer(frame, dtype=np.uint8).reshape(height, width, 3)
        return pixels[height // 2, width // 2]

    assert center_frame(0.3)[0] > 200
    assert center_frame(1.6)[2] > 200
    assert 1.9 <= assembler._media_duration(output) <= 2.1
    streams = subprocess.run(
        [assembler.ffprobe, "-v", "error", "-show_entries", "stream=codec_type",
         "-of", "json", str(output)],
        check=True, capture_output=True, text=True,
    )
    assert {item["codec_type"] for item in json.loads(streams.stdout)["streams"]} == {"audio", "video"}


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
    reason="FFmpeg is required for chart overlay integration",
)
@pytest.mark.parametrize(("width", "height"), [(160, 90), (90, 160)])
def test_timed_chart_overlays_video_only_during_selected_interval(tmp_path, width, height):
    assembler = FFmpegVideoAssembler(Settings(_env_file=None, video_fps=10))
    video, audio, chart, output = (tmp_path / name for name in (
        "source.mp4", "audio.wav", "chart.png", "out.mp4",
    ))
    subprocess.run(
        [assembler.ffmpeg, "-v", "error", "-f", "lavfi", "-i",
         f"color=blue:s={width}x{height}:r=10:d=2", "-c:v", "libx264", str(video)],
        check=True,
    )
    subprocess.run(
        [assembler.ffmpeg, "-v", "error", "-f", "lavfi", "-i",
         "sine=frequency=440:duration=2", "-c:a", "pcm_s16le", str(audio)],
        check=True,
    )
    image = np.zeros((65, 120, 3))
    image[:, :, 0] = 1
    mpl_image.imsave(chart, image)
    assembler._create_scene_clip(
        video, audio, output, width=width, height=height, max_duration=2,
        chart_overlay=chart, chart_interval=(0.6, 1.3), chart_position="top",
    )

    def frame(at):
        data = subprocess.run(
            [assembler.ffmpeg, "-v", "error", "-ss", str(at), "-i", str(output),
             "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            check=True, capture_output=True,
        ).stdout
        return np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)

    assert frame(0.3)[height // 4, width // 2, 2] > 200
    during = frame(0.9)
    assert during[height // 4, width // 2, 0] > 200
    assert during[height - 3, 3, 2] > 200
    red = (during[:, :, 0] > 180) & (during[:, :, 2] < 70)
    ys, xs = np.where(red)
    assert len(ys) > 0
    assert xs.max() - xs.min() + 1 <= width * 0.9 + 1
    assert ys.max() - ys.min() + 1 <= height * (0.32 if height > width else 0.49) + 1
    assert frame(1.6)[height // 4, width // 2, 2] > 200
    pcm = subprocess.run(
        [assembler.ffmpeg, "-v", "error", "-i", str(output), "-vn", "-ac", "1",
         "-ar", "8000", "-f", "f32le", "-"], check=True, capture_output=True,
    ).stdout
    samples = np.frombuffer(pcm, dtype=np.float32)
    for start, end in [(0.2, 0.4), (0.8, 1.0), (1.5, 1.7)]:
        assert np.mean(np.abs(samples[int(start * 8000):int(end * 8000)])) > 0.01
    streams = subprocess.run(
        [assembler.ffprobe, "-v", "error", "-show_entries", "stream=codec_type",
         "-of", "json", str(output)], check=True, capture_output=True, text=True,
    )
    assert {item["codec_type"] for item in json.loads(streams.stdout)["streams"]} == {"audio", "video"}


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
    reason="FFmpeg is required for chart overlay integration",
)
@pytest.mark.parametrize(("width", "height"), [(320, 180), (180, 320)])
def test_timed_compact_chart_preserves_video_through_background(tmp_path, width, height):
    assembler = FFmpegVideoAssembler(Settings(_env_file=None, video_fps=10))
    video, audio, chart, output = (tmp_path / name for name in (
        "source.mp4", "audio.wav", "chart.png", "out.mp4",
    ))
    subprocess.run(
        [assembler.ffmpeg, "-v", "error", "-f", "lavfi", "-i",
         f"color=blue:s={width}x{height}:r=10:d=2", "-c:v", "libx264", str(video)],
        check=True,
    )
    subprocess.run(
        [assembler.ffmpeg, "-v", "error", "-f", "lavfi", "-i",
         "sine=frequency=440:duration=2", "-c:a", "pcm_s16le", str(audio)],
        check=True,
    )
    series = MetricSeries(
        key="rate", label="Rate", unit="%", frequency="annual", source="fixture",
        observations=[Observation(observed_at=date(2024, 1, 1), value=3),
                      Observation(observed_at=date(2025, 1, 1), value=4)],
    )
    dataset = DatasetSummary(niche="economics", title="Rates", source="fixture", series=[series], metrics=[])
    scene = ScriptScene(title="Rates", narration="Rates rose.", metric_key="rate")
    MatplotlibChartRenderer().render(dataset, scene, chart, compact=True)
    assembler._create_scene_clip(
        video, audio, output, width=width, height=height, max_duration=2,
        chart_overlay=chart, chart_interval=(0.6, 1.3), chart_position="top",
    )

    chart_height, chart_width = mpl_image.imread(chart).shape[:2]
    scale = min(int(width * 0.9) / chart_width,
                int(height * (0.38 if height > width else 0.48)) / chart_height)
    x = int((width - chart_width * scale) / 2) + 6
    y = int(height * 0.06) + 6

    def pixel(at):
        data = subprocess.run(
            [assembler.ffmpeg, "-v", "error", "-ss", str(at), "-i", str(output),
             "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            check=True, capture_output=True,
        ).stdout
        return np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)[y, x]

    assert pixel(0.3)[2] > 200
    assert 50 < pixel(0.9)[2] < 160
    assert pixel(1.6)[2] > 200


@pytest.mark.parametrize("video_format", ["short", "all"])
def test_timed_chart_adjusts_for_narration_speed(tmp_path, monkeypatch, video_format):
    assembler = FFmpegVideoAssembler(Settings(_env_file=None))
    monkeypatch.setattr(assembler, "_validate_av_timeline", lambda video: None)
    timing = tmp_path / "timing.jsonl"
    timing.write_text(json.dumps({
        "type": "SentenceBoundary", "offset": 100_000_000,
        "duration": 100_000_000, "text": "Data.",
    }))
    chart = tmp_path / "chart.png"
    chart.write_bytes(b"chart")
    renders = []
    monkeypatch.setattr(assembler, "_run", lambda *args, **kwargs: None)
    monkeypatch.setattr(assembler, "_create_scene_clip", lambda *args, **kwargs: renders.append(kwargs))
    monkeypatch.setattr(assembler, "_media_duration", lambda path: (
        45 if path.name == "final_short.mp4" and video_format == "all"
        else 55 if path.name in {"final_short.mp4", "audio_001.wav"} else 60
    ))
    blueprint = ScriptBlueprint(
        title="Video", hook="Hook", scenes=[ScriptScene(title="Data", narration="Data.")],
    )
    assembler.assemble(
        blueprint, [tmp_path / "video.mp4"], [tmp_path / "audio.mp3"], tmp_path / "out",
        video_format=video_format, short_image=tmp_path / "short.mp4" if video_format == "all" else None,
        flexible_duration=video_format == "all", tts_timings=[timing], chart_overlays=[chart],
        short_chart=chart if video_format == "all" else None,
        chart_intervals=[(10, 20)], chart_positions=["top"],
    )
    speed = 60 / 55 if video_format == "short" else 60 / 45
    assert renders[-1]["chart_interval"] == pytest.approx((10 / speed, 20 / speed))


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
    reason="FFmpeg is required for chart overlay integration",
)
@pytest.mark.parametrize("timed", [False, True])
def test_chart_overlay_renders_at_short_resolution(tmp_path, timed):
    assembler = FFmpegVideoAssembler(Settings(_env_file=None, video_fps=3))
    video, audio, chart, output = (tmp_path / name for name in (
        "source.mp4", "audio.wav", "chart.png", "out.mp4",
    ))
    subprocess.run(
        [assembler.ffmpeg, "-v", "error", "-f", "lavfi", "-i",
         "color=blue:s=90x160:r=3:d=1", "-c:v", "libx264", str(video)],
        check=True,
    )
    subprocess.run(
        [assembler.ffmpeg, "-v", "error", "-f", "lavfi", "-i",
         "sine=frequency=440:duration=1", "-c:a", "pcm_s16le", str(audio)],
        check=True,
    )
    mpl_image.imsave(chart, np.ones((160, 90, 3)))

    assembler._create_scene_clip(
        video, audio, output, width=1080, height=1920, max_duration=1,
        chart_overlay=chart,
        **({"chart_interval": (0.1, 0.8), "chart_position": "center"} if timed else {}),
    )

    result = subprocess.run(
        [assembler.ffprobe, "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "json", str(output)],
        check=True, capture_output=True, text=True,
    )
    assert json.loads(result.stdout)["streams"] == [{"width": 1080, "height": 1920}]


@pytest.mark.parametrize(
    ("duration", "message"),
    [(44.9, "at least 45 seconds"), (68.76, "above 1.25x")],
)
def test_short_narration_outside_range_is_rejected_without_truncating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, duration: float, message: str
) -> None:
    monkeypatch.setattr("services.video_assembler.shutil.which", lambda name: name)
    assembler = FFmpegVideoAssembler(Settings(_env_file=None))
    monkeypatch.setattr(assembler, "_media_duration", lambda path: duration)
    blueprint = ScriptBlueprint(
        title="Video", hook="Hook", scenes=[ScriptScene(title="Scene", narration="Words.")]
    )

    with pytest.raises(ValueError, match=message):
        assembler.assemble(
            blueprint, [tmp_path / "chart.png"], [tmp_path / "audio.mp3"],
            tmp_path / "output", video_format="short",
        )


@pytest.mark.parametrize(
    ("duration", "speed"),
    [(45.0, None), (56.99, None), (57.0, 57 / 55), (64.9, 64.9 / 55), (68.75, 1.25)],
)
def test_short_narration_speed_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, duration: float, speed: float | None
) -> None:
    monkeypatch.setattr("services.video_assembler.shutil.which", lambda name: name)
    assembler = FFmpegVideoAssembler(Settings(_env_file=None))
    monkeypatch.setattr(assembler, "_media_duration", lambda path: duration)

    durations, adjustment = assembler.validate_narration([tmp_path / "audio.mp3"], "short")

    assert durations == [duration]
    if speed is None:
        assert adjustment is None
    else:
        assert adjustment == pytest.approx(speed)


def test_overlong_short_speeds_each_scene_and_times_subtitles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("services.video_assembler.shutil.which", lambda name: name)
    assembler = FFmpegVideoAssembler(Settings(_env_file=None))
    monkeypatch.setattr(assembler, "_validate_av_timeline", lambda video: None)
    monkeypatch.setattr(
        assembler, "_media_duration",
        lambda path: (
            55.0 if path.name == "final_short.mp4"
            else 11.0 if path.suffix == ".wav" or path.suffix == ".mp4"
            else 12.98
        ),
    )
    commands = []
    clips = []
    monkeypatch.setattr(assembler, "_run", lambda command: commands.append(command))
    monkeypatch.setattr(
        assembler, "_create_scene_clip", lambda *args, **kwargs: clips.append((args, kwargs)),
    )
    blueprint = ScriptBlueprint(
        title="Video", hook="Hook",
        scenes=[ScriptScene(title=f"Scene {i}", narration=f"Scene {i}.") for i in range(5)],
    )

    outputs = assembler.assemble(
        blueprint, [tmp_path / f"chart{i}.png" for i in range(5)],
        [tmp_path / f"audio{i}.mp3" for i in range(5)],
        tmp_path / "output", video_format="short",
    )

    assert len(clips) == 5
    assert all(clip[0][1].suffix == ".wav" for clip in clips)
    assert all(clip[1]["max_duration"] == pytest.approx(11 + 1 / 30) for clip in clips)
    assert len(commands) == 6
    assert all(command[command.index("-af") + 1] == f"atempo={64.9 / 55:.8f}"
               for command in commands[:5])
    assert "-t" not in commands[-1]
    assert "00:00:55,000" in outputs["subtitles"].read_text()


@pytest.mark.parametrize(
    ("audio_start", "audio_duration", "message"),
    [(0.2, 10.0, "start times"), (0.0, 9.0, "durations")],
)
def test_native_clip_rejects_unsynchronized_streams(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    audio_start: float, audio_duration: float, message: str,
) -> None:
    monkeypatch.setattr("services.video_assembler.shutil.which", lambda name: name)
    assembler = FFmpegVideoAssembler(Settings(_env_file=None))
    streams = [
        {"codec_type": "video", "start_time": "0", "duration": "10"},
        {"codec_type": "audio", "start_time": str(audio_start), "duration": str(audio_duration)},
    ]
    monkeypatch.setattr(
        assembler, "_run", lambda *args, **kwargs: SimpleNamespace(stdout=json.dumps({"streams": streams})),
    )
    with pytest.raises(ValueError, match=message):
        assembler.validate_native_clip(tmp_path / "clip.mp4")


@pytest.mark.parametrize("duration", [120.0, 900.0])
def test_source_based_story_duration_is_not_forced_into_standard_window(
    tmp_path, monkeypatch, duration,
) -> None:
    monkeypatch.setattr("services.video_assembler.shutil.which", lambda name: name)
    assembler = FFmpegVideoAssembler(Settings(_env_file=None))
    monkeypatch.setattr(assembler, "_media_duration", lambda path: duration)
    audio = [tmp_path / "audio.mp3"]
    assert assembler.validate_narration(audio, "long", flexible_duration=True) == ([duration], None)
    with pytest.raises(ValueError, match="Long-form narration"):
        assembler.validate_narration(audio, "long")
    with pytest.raises(ValueError, match="Short narration"):
        assembler.validate_narration(audio, "short", flexible_duration=True)


def test_source_based_story_assembly_accepts_shorter_render(tmp_path, monkeypatch):
    monkeypatch.setattr("services.video_assembler.shutil.which", lambda name: name)
    assembler = FFmpegVideoAssembler(Settings(_env_file=None))
    monkeypatch.setattr(assembler, "_validate_av_timeline", lambda video: None)
    monkeypatch.setattr(assembler, "_media_duration", lambda path: 120.0)
    monkeypatch.setattr(assembler, "_create_scene_clip", lambda *args, **kwargs: None)
    monkeypatch.setattr(assembler, "_run", lambda *args, **kwargs: None)
    blueprint = ScriptBlueprint(
        title="Video", hook="Hook", scenes=[ScriptScene(title="Scene", narration="Words.")],
    )
    outputs = assembler.assemble(
        blueprint, [tmp_path / "chart.png"], [tmp_path / "audio.mp3"],
        tmp_path / "output", video_format="long", flexible_duration=True,
    )
    assert "video" in outputs


def test_all_uses_marked_highlight_even_if_another_scene_scores_higher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("services.video_assembler.shutil.which", lambda name: name)
    assembler = FFmpegVideoAssembler(Settings(_env_file=None))
    monkeypatch.setattr(assembler, "_validate_av_timeline", lambda video: None)
    monkeypatch.setattr(
        assembler,
        "_media_duration",
        lambda path: (
            45.0 if path.name == "final_short.mp4"
            else 500.0 if path.name == "final_longform.mp4"
            else 250.0
        ),
    )
    clips = []
    monkeypatch.setattr(
        assembler,
        "_create_scene_clip",
        lambda image, audio, destination, **kwargs: clips.append((audio, kwargs)),
    )
    monkeypatch.setattr(assembler, "_run", lambda command: None)
    blueprint = ScriptBlueprint(
        title="Video",
        hook="Hook",
        scenes=[
            ScriptScene(title="First", narration="First.", impact_score=10),
            ScriptScene(
                title="Highlight", narration="Highlighted.", impact_score=1,
                is_short_highlight=True,
            ),
        ],
    )
    audio = [tmp_path / "first.mp3", tmp_path / "highlight.mp3"]

    outputs = assembler.assemble(
        blueprint, [tmp_path / "first.png", tmp_path / "second.png"], audio,
        tmp_path / "output", short_image=tmp_path / "short.png",
    )

    assert clips[-1][0] == audio[1]
    assert clips[-1][1]["max_duration"] == 45.0
    assert clips[-1][1]["audio_speed"] == pytest.approx(250 / 45)
    assert "Highlighted." in outputs["short_subtitles"].read_text()
    assert "First." not in outputs["short_subtitles"].read_text()


def test_missing_caption_filter_fails_at_assembler_preflight(monkeypatch) -> None:
    monkeypatch.setattr("services.video_assembler.shutil.which", lambda name: name)
    monkeypatch.setattr(
        FFmpegVideoAssembler, "_run",
        lambda *args, **kwargs: SimpleNamespace(stdout=" ... scale V->V Scale the input video\n"),
    )
    with pytest.raises(RuntimeError, match="libass subtitles filter"):
        FFmpegVideoAssembler(Settings(_env_file=None, burn_captions=True))


def test_caption_burning_uses_matching_subtitles_for_both_outputs(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("services.video_assembler.shutil.which", lambda name: name)
    assembler = FFmpegVideoAssembler(Settings(_env_file=None, burn_captions=True))
    monkeypatch.setattr(
        assembler, "_media_duration",
        lambda path: 45.0 if path.name == "final_short.mp4" else 500.0,
    )
    monkeypatch.setattr(assembler, "_create_scene_clip", lambda *args, **kwargs: None)
    monkeypatch.setattr(assembler, "_run", lambda *args, **kwargs: None)
    burns = []
    checked = []
    monkeypatch.setattr(assembler, "_validate_av_timeline", lambda video: checked.append((video.name, len(burns))))
    monkeypatch.setattr(
        assembler, "_burn_subtitles",
        lambda video, subtitles, *, vertical: burns.append((video.name, subtitles.name, vertical)),
    )
    blueprint = ScriptBlueprint(
        title="Video", hook="Hook", scenes=[ScriptScene(title="Scene", narration="Words.")],
    )
    assembler.assemble(
        blueprint, [tmp_path / "chart.png"], [tmp_path / "audio.mp3"],
        tmp_path / "output", short_image=tmp_path / "short.png",
    )
    assert burns == [
        ("final_longform.mp4", "subtitles.srt", False),
        ("final_short.mp4", "short_subtitles.srt", True),
    ]
    assert checked == [("final_longform.mp4", 1), ("final_short.mp4", 2)]


def test_long_narration_outside_duration_range_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("services.video_assembler.shutil.which", lambda name: name)
    assembler = FFmpegVideoAssembler(Settings(_env_file=None))
    monkeypatch.setattr(assembler, "_media_duration", lambda path: 479.0)
    blueprint = ScriptBlueprint(
        title="Video", hook="Hook", scenes=[ScriptScene(title="Scene", narration="Words.")]
    )

    with pytest.raises(ValueError, match="480 to 600 seconds"):
        assembler.assemble(
            blueprint, [tmp_path / "chart.png"], [tmp_path / "audio.mp3"],
            tmp_path / "output", video_format="long",
        )


def test_short_rendered_duration_is_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("services.video_assembler.shutil.which", lambda name: name)
    assembler = FFmpegVideoAssembler(Settings(_env_file=None))
    monkeypatch.setattr(
        assembler,
        "_media_duration",
        lambda path: 58.0 if path.name == "final_short.mp4" else 50.0,
    )
    monkeypatch.setattr(assembler, "_create_scene_clip", lambda *args, **kwargs: None)
    monkeypatch.setattr(assembler, "_run", lambda command: None)
    blueprint = ScriptBlueprint(
        title="Video", hook="Hook", scenes=[ScriptScene(title="Scene", narration="Words.")]
    )

    with pytest.raises(ValueError, match="under 58 seconds"):
        assembler.assemble(
            blueprint, [tmp_path / "chart.png"], [tmp_path / "audio.mp3"],
            tmp_path / "output", video_format="short",
        )


def test_highlight_time_adjustment_preserves_full_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("services.video_assembler.shutil.which", lambda name: name)
    assembler = FFmpegVideoAssembler(Settings(_env_file=None))
    commands = []
    monkeypatch.setattr(assembler, "_run", lambda command: commands.append(command))

    assembler._create_scene_clip(
        tmp_path / "chart.png", tmp_path / "audio.mp3", tmp_path / "short.mp4",
        width=1080, height=1920, max_duration=45.0, audio_speed=10 / 45,
    )

    command = commands[0]
    assert command[command.index("-af") + 1] == (
        "atempo=0.5,atempo=0.5,atempo=0.88888889,apad"
    )
    assert command[command.index("-t") + 1] == "45.0"


def test_slightly_long_narration_is_sped_up_with_matching_subtitles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("services.video_assembler.shutil.which", lambda name: name)
    assembler = FFmpegVideoAssembler(Settings(_env_file=None))
    monkeypatch.setattr(assembler, "_validate_av_timeline", lambda video: None)
    monkeypatch.setattr(
        assembler, "_media_duration",
        lambda path: (
            591.0 if path.name == "final_longform.mp4"
            else 590.0 if path.suffix == ".wav" or path.name == "scene_001.mp4"
            else 637.0
        ),
    )
    clips = []
    commands = []
    monkeypatch.setattr(
        assembler, "_create_scene_clip",
        lambda *args, **kwargs: clips.append(kwargs),
    )
    monkeypatch.setattr(assembler, "_run", lambda command: commands.append(command))
    blueprint = ScriptBlueprint(
        title="Video", hook="Hook", scenes=[ScriptScene(title="Scene", narration="Words.")]
    )

    outputs = assembler.assemble(
        blueprint, [tmp_path / "chart.png"], [tmp_path / "audio.mp3"],
        tmp_path / "output", video_format="long",
    )

    assert commands[0][commands[0].index("-af") + 1] == f"atempo={637 / 590:.8f}"
    assert clips[0]["max_duration"] == pytest.approx(590 + 1 / 30)
    assert "00:09:50,000" in outputs["subtitles"].read_text()


def test_long_narration_requiring_extreme_speedup_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("services.video_assembler.shutil.which", lambda name: name)
    assembler = FFmpegVideoAssembler(Settings(_env_file=None))
    monkeypatch.setattr(assembler, "_media_duration", lambda path: 700.0)
    blueprint = ScriptBlueprint(
        title="Video", hook="Hook", scenes=[ScriptScene(title="Scene", narration="Words.")]
    )

    with pytest.raises(ValueError, match="above 1.15x"):
        assembler.assemble(
            blueprint, [tmp_path / "chart.png"], [tmp_path / "audio.mp3"],
            tmp_path / "output", video_format="long",
        )


def test_long_speed_adjustment_does_not_pad_audio_indefinitely(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("services.video_assembler.shutil.which", lambda name: name)
    assembler = FFmpegVideoAssembler(Settings(_env_file=None))
    commands = []
    monkeypatch.setattr(assembler, "_run", lambda command: commands.append(command))

    assembler._create_scene_clip(
        tmp_path / "chart.png", tmp_path / "audio.mp3", tmp_path / "scene.mp4",
        width=1920, height=1080, audio_speed=1.08,
    )

    command = commands[0]
    assert command[command.index("-af") + 1] == "atempo=1.08000000"


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
    reason="FFmpeg is required for the Short integration test",
)
@pytest.mark.parametrize("visual_kind", ["chart", "video", "mixed"])
@pytest.mark.parametrize("relative_output", [False, True])
def test_real_overlong_short_preserves_end_of_narration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, visual_kind: str, relative_output: bool,
) -> None:
    assembler = FFmpegVideoAssembler(Settings(_env_file=None, video_fps=10))
    sample_rate = 8000
    times = np.arange(round(12.98 * sample_rate)) / sample_rate
    frequencies = np.where(times < 11.98, 440.0, 880.0)
    samples = (12000 * np.sin(2 * np.pi * frequencies * times)).astype("<i2")
    audio_files = []
    for index in range(5):
        audio = tmp_path / f"audio{index}.wav"
        with wave.open(str(audio), "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(sample_rate)
            output.writeframes(samples.tobytes())
        audio_files.append(audio)

    image = tmp_path / "image.png"
    mpl_image.imsave(image, np.zeros((16, 16, 3)))
    visual = image
    if visual_kind in ("video", "mixed"):
        visual = tmp_path / "generated.mp4"
        subprocess.run(
            [assembler.ffmpeg, "-v", "error", "-loop", "1", "-i", str(image),
             "-t", "1", "-pix_fmt", "yuv420p", str(visual)],
            check=True,
        )
    create_scene = assembler._create_scene_clip

    def small_scene(image, audio, destination, **kwargs):
        kwargs.update(width=90, height=160)
        create_scene(image, audio, destination, **kwargs)

    monkeypatch.setattr(assembler, "_create_scene_clip", small_scene)
    blueprint = ScriptBlueprint(
        title="Video", hook="Hook",
        scenes=[ScriptScene(title=f"Scene {i}", narration=f"Scene {i}.") for i in range(5)],
    )
    output_dir = tmp_path / "output"
    if relative_output:
        monkeypatch.chdir(tmp_path)
        output_dir = Path("relative output's") / "output"
        use_relative_temporary_directories(monkeypatch)
    visuals = [image, visual, image, visual, image] if visual_kind == "mixed" else [visual] * 5
    outputs = assembler.assemble(blueprint, visuals, audio_files, output_dir, video_format="short")

    assert 45 <= assembler._media_duration(outputs["short"]) < 58
    assert outputs["subtitles"].is_file()
    dimensions = subprocess.run(
        [assembler.ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height", "-of", "csv=p=0", str(outputs["short"])],
        check=True, capture_output=True, text=True,
    )
    assert dimensions.stdout.strip() == "90,160"
    decoded = subprocess.run(
        [assembler.ffmpeg, "-v", "error", "-sseof", "-0.7", "-i", str(outputs["short"]),
         "-map", "0:a:0", "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "-"],
        check=True, capture_output=True,
    )
    tail = np.frombuffer(decoded.stdout, dtype="<f4")
    spectrum = np.abs(np.fft.rfft(tail))
    assert np.fft.rfftfreq(len(tail), 1 / sample_rate)[np.argmax(spectrum)] == pytest.approx(
        880, abs=10,
    )


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
    reason="FFmpeg is required for the native-audio integration test",
)
@pytest.mark.parametrize("video_format", ["short", "all"])
@pytest.mark.parametrize("relative_output", [False, True])
def test_real_native_video_preserves_audio_and_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, video_format: str, relative_output: bool,
) -> None:
    assembler = FFmpegVideoAssembler(Settings(_env_file=None, video_fps=10))
    audio = tmp_path / "source.wav"
    sample_rate = 8000
    times = np.arange(10 * sample_rate) / sample_rate
    frequencies = np.where(times < 9, 440.0, 880.0)
    samples = (12000 * np.sin(2 * np.pi * frequencies * times)).astype("<i2")
    with wave.open(str(audio), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(samples.tobytes())
    source = tmp_path / "source.mp4"
    subprocess.run(
        [assembler.ffmpeg, "-v", "error", "-f", "lavfi", "-i",
         "color=black:s=90x160:r=10:d=10", "-i", str(audio),
         "-c:v", "libx264", "-c:a", "aac", str(source)],
        check=True,
    )
    alternate = tmp_path / "alternate.mp4"
    subprocess.run(
        [assembler.ffmpeg, "-v", "error", "-i", str(source), "-c:v", "copy",
         "-c:a", "aac", "-ar", "11025", "-ac", "2", str(alternate)],
        check=True,
    )
    assembler.validate_native_clip(source)
    assembler.validate_native_clip(alternate)
    real_run = assembler._run

    def small_run(command, **kwargs):
        command = [arg.replace("1080:1920", "90:160").replace("1920:1080", "160:90")
                   for arg in command]
        return real_run(command, **kwargs)

    monkeypatch.setattr(assembler, "_run", small_run)
    count = 6 if video_format == "short" else 1
    scenes = [ScriptScene(title=f"Scene {i}", narration=f"Words {i}.") for i in range(count)]
    inputs = [source if index % 2 == 0 else alternate for index in range(count)]
    output_dir = tmp_path / "output"
    if relative_output:
        monkeypatch.chdir(tmp_path)
        output_dir = Path("relative output's") / "output"
        use_relative_temporary_directories(monkeypatch)
    outputs = assembler.assemble_native(
        scenes, inputs, scenes[:1], [source] if video_format == "all" else [],
        output_dir, video_format, flexible_duration=video_format == "all",
    )
    short = outputs["short"]
    duration = assembler._media_duration(short)
    if video_format == "all":
        assert 44.9 <= duration <= 45.1
    else:
        assert 45 <= duration < 58
    result = subprocess.run(
        [assembler.ffprobe, "-v", "error", "-show_entries",
         "stream=codec_type,duration,sample_rate,channels",
         "-of", "json", str(short)],
        check=True, capture_output=True, text=True,
    )
    streams = {stream["codec_type"]: stream for stream in json.loads(result.stdout)["streams"]}
    assert abs(float(streams["video"]["duration"]) - float(streams["audio"]["duration"])) < 0.3
    assert streams["audio"]["sample_rate"] == "48000"
    assert streams["audio"]["channels"] == 2
    decoded = subprocess.run(
        [assembler.ffmpeg, "-v", "error", "-sseof", "-0.7", "-i", str(short),
         "-map", "0:a:0", "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "-"],
        check=True, capture_output=True,
    )
    tail = np.frombuffer(decoded.stdout, dtype="<f4")
    spectrum = np.abs(np.fft.rfft(tail))
    assert np.fft.rfftfreq(len(tail), 1 / sample_rate)[np.argmax(spectrum)] == pytest.approx(
        880, abs=10,
    )


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
    reason="FFmpeg is required for the scene-duration integration test",
)
@pytest.mark.parametrize("change", ["color", "resolution"])
def test_motion_preserves_frames_across_hybrid_format_changes(tmp_path, change):
    assembler = FFmpegVideoAssembler(Settings(_env_file=None, video_fps=10, video_motion=True))
    clips = []
    for index, color in enumerate(("red", "blue", "green")):
        clip = tmp_path / f"shot-{index}.mp4"
        size = 160 if change == "resolution" and index == 1 else 80
        command = [
            assembler.ffmpeg, "-v", "error", "-f", "lavfi", "-i",
            f"color={color}:s={size}x{size}:r=10:d=1", "-c:v", "libx264", "-bf", "0",
            "-pix_fmt", "yuv420p",
        ]
        if change == "color" and index == 1:
            command.extend(["-color_range", "tv", "-colorspace", "smpte170m",
                            "-color_primaries", "bt709", "-color_trc", "iec61966-2-1"])
        subprocess.run([*command, str(clip)], check=True)
        clips.append(clip)
    manifest = tmp_path / "concat.txt"
    manifest.write_text("".join(f"file '{path}'\n" for path in clips), encoding="utf-8")
    montage = tmp_path / "montage.mp4"
    subprocess.run([
        assembler.ffmpeg, "-v", "error", "-f", "concat", "-safe", "0",
        "-i", str(manifest), "-c", "copy", str(montage),
    ], check=True)
    audio = tmp_path / "audio.wav"
    subprocess.run([
        assembler.ffmpeg, "-v", "error", "-f", "lavfi", "-i",
        "sine=frequency=440:duration=3", str(audio),
    ], check=True)
    output = tmp_path / "out.mp4"
    assembler._create_scene_clip(montage, audio, output, width=80, height=80, max_duration=3)
    streams = subprocess.run([
        assembler.ffprobe, "-v", "error", "-show_entries", "stream=codec_type,duration,nb_frames",
        "-of", "json", str(output),
    ], check=True, capture_output=True, text=True)
    data = {stream["codec_type"]: stream for stream in json.loads(streams.stdout)["streams"]}
    assert float(data["video"]["duration"]) == pytest.approx(3, abs=0.15)
    assert int(data["video"]["nb_frames"]) >= 29
    assembler._validate_av_timeline(output)
    frame = subprocess.run([
        assembler.ffmpeg, "-v", "error", "-ss", "2.7", "-i", str(output),
        "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ], check=True, capture_output=True).stdout
    assert np.frombuffer(frame, dtype=np.uint8).reshape(80, 80, 3)[40, 40, 1] > 80


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
    reason="FFmpeg is required for the timeline integration test",
)
@pytest.mark.parametrize(("filter_name", "error"), [
    ("trim=end=2", "do not cover the narration"),
    (r"select=not(between(t\,1\,1.8))", "timestamps contain a gap"),
])
def test_timeline_validation_rejects_missing_frames(tmp_path, filter_name, error):
    assembler = FFmpegVideoAssembler(Settings(_env_file=None, video_fps=10))
    video = tmp_path / "incomplete.mp4"
    subprocess.run([
        assembler.ffmpeg, "-v", "error",
        "-f", "lavfi", "-i", "color=red:s=80x80:r=10:d=3",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
        "-vf", filter_name, "-fps_mode", "vfr", "-c:v", "libx264", "-bf", "0",
        "-c:a", "aac", str(video),
    ], check=True)
    with pytest.raises(ValueError, match=error):
        assembler._validate_av_timeline(video)


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
    reason="FFmpeg is required for the scene-duration integration test",
)
@pytest.mark.parametrize("motion", [False, True])
@pytest.mark.parametrize("source_has_long_audio", [False, True])
@pytest.mark.parametrize(("duration", "sample_time"), [(0.8, 0.6), (2.0, 1.2)])
def test_video_scene_does_not_repeat_when_narration_is_longer(
    tmp_path: Path, motion: bool, source_has_long_audio: bool, duration: float, sample_time: float,
) -> None:
    assembler = FFmpegVideoAssembler(Settings(_env_file=None, video_fps=10, video_motion=motion))
    video, audio, output = (tmp_path / name for name in ("source.mp4", "audio.wav", "out.mp4"))
    command = [
        assembler.ffmpeg, "-v", "error", "-f", "lavfi", "-i",
        "color=red:s=80x80:r=5:d=1,drawbox=color=blue:t=fill:enable='gte(t,0.5)'",
    ]
    if source_has_long_audio:
        command.extend(["-f", "lavfi", "-i", "sine=frequency=300:duration=3"])
    command.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p"])
    if source_has_long_audio:
        command.extend(["-c:a", "aac"])
    subprocess.run([*command, str(video)], check=True)
    subprocess.run(
        [assembler.ffmpeg, "-v", "error", "-f", "lavfi", "-i",
         f"sine=frequency=440:duration={duration}", "-c:a", "pcm_s16le", str(audio)],
        check=True,
    )

    assembler._create_scene_clip(
        video, audio, output, width=80, height=80, max_duration=duration,
    )

    def center_frame(at: float) -> np.ndarray:
        frame = subprocess.run(
            [assembler.ffmpeg, "-v", "error", "-ss", str(at), "-i", str(output),
             "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            check=True, capture_output=True,
        ).stdout
        return np.frombuffer(frame, dtype=np.uint8).reshape(80, 80, 3)[40, 40]

    assert center_frame(0.2)[0] > 200
    assert center_frame(sample_time)[2] > 200
    assert center_frame(duration - 0.2)[2] > 200
    assert assembler._media_duration(output) == pytest.approx(duration, abs=0.15)
    streams = subprocess.run(
        [assembler.ffprobe, "-v", "error", "-show_entries", "stream=codec_type,duration",
         "-of", "json", str(output)],
        check=True, capture_output=True, text=True,
    )
    durations = {stream["codec_type"]: float(stream["duration"])
                 for stream in json.loads(streams.stdout)["streams"]}
    assert durations["audio"] == pytest.approx(duration, abs=0.1)
    assert durations["video"] == pytest.approx(duration, abs=0.2)


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
def test_continuous_slowdown_limit_controls_real_video_timing(tmp_path, caplog):
    assembler = FFmpegVideoAssembler(Settings(_env_file=None, video_fps=10))
    video, audio = tmp_path / "source.mp4", tmp_path / "audio.wav"
    subprocess.run([
        assembler.ffmpeg, "-v", "error", "-f", "lavfi", "-i",
        "color=red:s=80x80:r=10:d=2,drawbox=color=blue:t=fill:enable='gte(t,1)'",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video),
    ], check=True)
    subprocess.run([
        assembler.ffmpeg, "-v", "error", "-f", "lavfi", "-i",
        "sine=frequency=440:duration=2.5", str(audio),
    ], check=True)
    for limit, channel in ((1.0, 2), (1.5, 0)):
        output = tmp_path / f"output-{limit}.mp4"
        assembler._create_scene_clip(
            video, audio, output, width=80, height=80, max_duration=2.5, max_slowdown=limit,
        )
        frame = subprocess.run([
            assembler.ffmpeg, "-v", "error", "-ss", "1.1", "-i", str(output),
            "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ], check=True, capture_output=True).stdout
        pixel = np.frombuffer(frame, dtype=np.uint8).reshape(80, 80, 3)[40, 40]
        assert pixel[channel] > 200
        assert assembler._media_duration(output) == pytest.approx(2.5, abs=0.15)
    assert "last frame will be held" in caplog.text


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
    reason="FFmpeg is required for the scene-duration integration test",
)
def test_video_scene_without_max_duration_preserves_adjusted_audio(tmp_path: Path) -> None:
    assembler = FFmpegVideoAssembler(Settings(_env_file=None, video_fps=10))
    video, audio, adjusted, output = (
        tmp_path / name for name in ("source.mp4", "audio.wav", "adjusted.wav", "out.mp4")
    )
    subprocess.run(
        [assembler.ffmpeg, "-v", "error", "-f", "lavfi", "-i",
         "color=blue:s=80x80:r=5:d=1", "-c:v", "libx264", str(video)],
        check=True,
    )
    subprocess.run(
        [assembler.ffmpeg, "-v", "error", "-f", "lavfi", "-i",
         "sine=frequency=440:duration=1.5", "-c:a", "pcm_s16le", str(audio)],
        check=True,
    )
    subprocess.run(
        [assembler.ffmpeg, "-v", "error", "-i", str(audio), "-af", "atempo=0.8", str(adjusted)],
        check=True,
    )

    assembler._create_scene_clip(video, audio, output, width=80, height=80, audio_speed=0.8)

    streams = subprocess.run(
        [assembler.ffprobe, "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=duration", "-of", "csv=p=0", str(output)],
        check=True, capture_output=True, text=True,
    )
    assert float(streams.stdout.strip()) == pytest.approx(
        assembler._media_duration(adjusted), abs=0.04,
    )


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
    reason="FFmpeg is required for the scene-duration integration test",
)
def test_real_scene_clip_preserves_audio_without_extra_video_tail(tmp_path: Path) -> None:
    assembler = FFmpegVideoAssembler(Settings(_env_file=None, video_fps=10))
    audio = tmp_path / "audio.wav"
    image = tmp_path / "image.png"
    clip = tmp_path / "clip.mp4"
    subprocess.run(
        [assembler.ffmpeg, "-v", "error", "-f", "lavfi", "-i",
         "sine=frequency=440:duration=1.25", "-c:a", "pcm_s16le", str(audio)],
        check=True,
    )
    mpl_image.imsave(image, np.zeros((8, 8, 3)))
    audio_duration = assembler._media_duration(audio)

    assembler._create_scene_clip(
        image, audio, clip, width=160, height=90,
        max_duration=audio_duration + 1 / assembler.fps,
    )

    result = subprocess.run(
        [assembler.ffprobe, "-v", "error", "-show_entries",
         "stream=codec_type,duration", "-of", "json", str(clip)],
        check=True, capture_output=True, text=True,
    )
    streams = {stream["codec_type"]: float(stream["duration"])
               for stream in json.loads(result.stdout)["streams"]}
    assert streams["audio"] == pytest.approx(audio_duration, abs=0.1)
    assert streams["video"] == pytest.approx(audio_duration, abs=0.2)


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
    reason="FFmpeg is required for the motion and caption integration test",
)
@pytest.mark.parametrize("width,height", [(180, 320), (360, 640), (1080, 1920)])
def test_vertical_burned_captions_leave_bottom_clearance(tmp_path, width, height):
    filters = subprocess.run(
        ["ffmpeg", "-hide_banner", "-filters"], check=True, capture_output=True, text=True,
    )
    if " subtitles " not in filters.stdout:
        pytest.skip("FFmpeg was built without the subtitles filter")
    assembler = FFmpegVideoAssembler(Settings(_env_file=None))
    video = tmp_path / "short.mp4"
    captions = tmp_path / "subtitles.srt"
    captions.write_text("1\n00:00:00,000 --> 00:00:01,000\nCaption test\n", encoding="utf-8")
    subprocess.run([
        assembler.ffmpeg, "-v", "error", "-f", "lavfi", "-i",
        f"color=black:s={width}x{height}:r=1:d=1",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video),
    ], check=True)
    assembler._burn_subtitles(video, captions, vertical=True)
    frame = subprocess.run([
        assembler.ffmpeg, "-v", "error", "-i", str(video), "-frames:v", "1",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ], check=True, capture_output=True).stdout
    pixels = np.frombuffer(frame, dtype=np.uint8).reshape(height, width, 3)
    rows = np.flatnonzero(np.any(pixels > 32, axis=(1, 2)))
    assert len(rows) > 0
    assert height - 1 - rows[-1] >= height * 0.14


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
    reason="FFmpeg is required for the motion and caption integration test",
)
def test_real_motion_and_burned_subtitles_preserve_audio(tmp_path: Path) -> None:
    filters = subprocess.run(
        ["ffmpeg", "-hide_banner", "-filters"], check=True, capture_output=True, text=True,
    )
    if " subtitles " not in filters.stdout:
        pytest.skip("FFmpeg was built without the subtitles filter")
    directory = tmp_path / "spaces ' and : punctuation"
    directory.mkdir()
    assembler = FFmpegVideoAssembler(Settings(_env_file=None, video_fps=10, video_motion=True))
    audio, image, clip, captions = (directory / name for name in
                                    ("audio.wav", "image.png", "clip.mp4", "captions.srt"))
    subprocess.run(
        [assembler.ffmpeg, "-v", "error", "-f", "lavfi", "-i",
         "sine=frequency=440:duration=1.5", "-c:a", "pcm_s16le", str(audio)],
        check=True,
    )
    grid = np.zeros((180, 320, 3))
    grid[::10, :, :] = 1
    grid[:, ::10, :] = 1
    mpl_image.imsave(image, grid)
    assembler._create_scene_clip(image, audio, clip, width=320, height=180, max_duration=1.6)

    def frame(at: float) -> bytes:
        return subprocess.run(
            [assembler.ffmpeg, "-v", "error", "-ss", str(at), "-i", str(clip),
             "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            check=True, capture_output=True,
        ).stdout

    first, last = frame(0.1), frame(1.2)
    assert first and last and first != last
    duration = assembler._media_duration(clip)
    captions.write_text("1\n00:00:00,000 --> 00:00:01,300\nCaption test\n", encoding="utf-8")
    assembler._burn_subtitles(clip, captions, vertical=False)
    assert frame(0.1) != first
    assert assembler._media_duration(clip) == pytest.approx(duration, abs=0.15)
    streams = subprocess.run(
        [assembler.ffprobe, "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=codec_name", "-of", "csv=p=0", str(clip)],
        check=True, capture_output=True, text=True,
    )
    assert streams.stdout.strip() == "aac"
