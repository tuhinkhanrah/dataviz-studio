import base64
import io
import json
import shutil
import subprocess
from types import SimpleNamespace

import httpx2
import pytest
from google import genai
from google.genai import types
from PIL import Image

from config.settings import Settings
from core.models import ScriptBlueprint, ScriptScene
from services.image_generator import GeminiSceneImageGenerator, GeneratedImages
from services.image_story_visuals import ImageStoryVisuals
from services.prompt_factory import PromptFactory
from services.story_provenance import StoryProvenance
from services.video_assembler import FFmpegVideoAssembler


def image_bytes(vertical=False):
    buffer = io.BytesIO()
    Image.new("RGB", (9, 16) if vertical else (16, 9), "red").save(buffer, "PNG")
    return buffer.getvalue()


def test_gemini_scene_image_request_uses_real_sdk_and_mock_transport(tmp_path):
    requests = []

    def handle(request):
        requests.append((request.url.path, json.loads(request.content)))
        return httpx2.Response(200, json={
            "id": "test", "object": "interaction", "status": "completed",
            "model": "gemini-3.1-flash-image",
            "steps": [{"type": "model_output", "content": [{
                "type": "image", "mime_type": "image/png",
                "data": base64.b64encode(image_bytes(True)).decode(),
            }]}],
        })

    client = genai.Client(
        api_key="fixture",
        http_options=types.HttpOptions(
            api_version="v1beta", client_args={"transport": httpx2.MockTransport(handle)},
        ),
    )
    generator = GeminiSceneImageGenerator(Settings(_env_file=None), client)
    path = generator.generate("A forest", tmp_path / "forest.png", vertical=True)
    assert path.read_bytes() == image_bytes(True)
    assert requests[0][0] == "/v1beta/interactions"
    assert requests[0][1]["model"] == "gemini-3.1-flash-image"
    assert requests[0][1]["response_format"] == {
        "type": "image", "mime_type": "image/png", "aspect_ratio": "9:16",
    }


@pytest.mark.parametrize("data", [None, "not base64!", base64.b64encode(b"not png").decode()])
def test_gemini_scene_image_rejects_invalid_results(tmp_path, data):
    client = SimpleNamespace(interactions=SimpleNamespace(
        create=lambda **kwargs: SimpleNamespace(output_image=SimpleNamespace(data=data)),
    ))
    with pytest.raises((ValueError, RuntimeError)):
        GeminiSceneImageGenerator(Settings(_env_file=None), client).generate(
            "Scene", tmp_path / "scene.png", vertical=False,
        )
    assert not (tmp_path / "scene.png").exists()


def test_gemini_scene_image_rejects_wrong_orientation(tmp_path):
    client = SimpleNamespace(interactions=SimpleNamespace(create=lambda **kwargs: SimpleNamespace(
        output_image=SimpleNamespace(data=base64.b64encode(image_bytes()).decode()),
    )))
    with pytest.raises(ValueError, match="wrong orientation"):
        GeminiSceneImageGenerator(Settings(_env_file=None), client).generate(
            "Scene", tmp_path / "scene.png", vertical=True,
        )


class FixtureImages:
    def __init__(self):
        self.calls = []

    def generate(self, prompt, destination, *, vertical):
        self.calls.append((prompt, vertical))
        destination.write_bytes(image_bytes(vertical))
        return destination


def test_image_sequence_avoids_writing_bearing_objects_even_when_requested(tmp_path):
    generator = FixtureImages()
    GeneratedImages(Settings(_env_file=None), generator).render_sequences(
        ["A king reads an inscribed manuscript"], tmp_path, "short", 0, [1], 0, 1,
        allow_paid_images=True,
    )
    prompt, vertical = generator.calls[0]
    assert vertical
    assert "A king reads an inscribed manuscript" in prompt
    assert "Avoid manuscripts, documents, signs, inscriptions" in prompt
    assert "even if the direction mentions them" in prompt


def test_image_plan_is_saved_and_assets_are_safely_resumed(tmp_path):
    generator = FixtureImages()
    images = GeneratedImages(Settings(_env_file=None), generator)
    scenes, short = images.render(["one", "two"], tmp_path, "all", 1, 3, allow_paid_images=True)
    assert [(prompt.rsplit("\n", 1)[-1], vertical) for prompt, vertical in generator.calls] == [
        ("one", False), ("two", False), ("two", True),
    ]
    assert all(path.is_file() for path in [*scenes, short])
    assert images.render(["one", "two"], tmp_path, "all", 1, 3, allow_paid_images=True) == (scenes, short)
    assert len(generator.calls) == 3
    with pytest.raises(ValueError, match="does not match"):
        images.render(["one", "different"], tmp_path, "all", 1, 3, allow_paid_images=True)
    with pytest.raises(ValueError, match="exceeding"):
        images.render(["one", "two"], tmp_path, "all", 1, 2, allow_paid_images=True)
    scenes[0].write_bytes(image_bytes(True))
    with pytest.raises(ValueError, match="wrong orientation"):
        images.render(["one", "two"], tmp_path, "all", 1, 3, allow_paid_images=True)


def test_image_requests_use_the_template_snapshot_saved_in_the_plan(tmp_path, monkeypatch):
    monkeypatch.setattr(PromptFactory, "build_scene_image_prompt", lambda _: "original template")

    class ChangingImages(FixtureImages):
        def generate(self, prompt, destination, *, vertical):
            super().generate(prompt, destination, vertical=vertical)
            monkeypatch.setattr(PromptFactory, "build_scene_image_prompt", lambda _: "changed template")
            return destination

    generator = ChangingImages()
    images = GeneratedImages(Settings(_env_file=None), generator)
    images.render(["one", "two"], tmp_path, "long", 0, 2, allow_paid_images=True)
    assert [prompt for prompt, _ in generator.calls] == ["original template\none", "original template\ntwo"]
    with pytest.raises(ValueError, match="does not match"):
        images.render(["one", "two"], tmp_path, "long", 0, 2, allow_paid_images=True)


def test_image_request_failure_leaves_marker_and_cannot_retry(tmp_path):
    class FailedImages:
        def generate(self, *args, **kwargs):
            raise RuntimeError("Unknown request outcome")

    images = GeneratedImages(Settings(_env_file=None), FailedImages())
    with pytest.raises(RuntimeError, match="Unknown request outcome"):
        images.render(["one"], tmp_path, "short", 0, 1, allow_paid_images=True)
    images.generator = FixtureImages()
    with pytest.raises(ValueError, match="may have been billed"):
        images.render(["one"], tmp_path, "short", 0, 1, allow_paid_images=True)
    assert images.generator.calls == []


def test_image_plan_rejects_orphaned_or_modified_assets(tmp_path):
    images = GeneratedImages(Settings(_env_file=None), FixtureImages())
    paths, _ = images.render(["one"], tmp_path, "long", 0, 1, allow_paid_images=True)
    record = paths[0].with_suffix(".json")
    record.write_text('{"sha256": "wrong"}')
    with pytest.raises(ValueError, match="does not match"):
        images.render(["one"], tmp_path, "long", 0, 1, allow_paid_images=True)
    record.unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        images.render(["one"], tmp_path, "long", 0, 1, allow_paid_images=True)


def test_missing_completed_image_cannot_trigger_another_paid_request(tmp_path):
    generator = FixtureImages()
    images = GeneratedImages(Settings(_env_file=None), generator)
    paths, _ = images.render(["one"], tmp_path, "long", 0, 1, allow_paid_images=True)
    paths[0].unlink()
    paths[0].with_suffix(".json").unlink()
    with pytest.raises(ValueError, match="previously requested image is missing"):
        images.render(["one"], tmp_path, "long", 0, 1, allow_paid_images=True)
    assert len(generator.calls) == 1


def test_images_require_consent_before_saving_or_generating(tmp_path):
    generator = FixtureImages()
    with pytest.raises(ValueError, match="explicit consent"):
        GeneratedImages(Settings(_env_file=None), generator).render(
            ["one"], tmp_path, "short", 0, 1, allow_paid_images=False,
        )
    assert not list(tmp_path.iterdir())
    assert not generator.calls


def test_image_sequences_are_bounded_and_resume_without_new_requests(tmp_path):
    class Assembler:
        def __init__(self):
            self.durations = {}
            self.frames = []

        def validate_narration(self, audio, video_format, **kwargs):
            return [18.5, 16.5, 21.8], None

        def encode_hybrid_shot(self, source, destination, frames, fps, *, vertical):
            self.frames.append((frames, vertical))
            destination.write_bytes(b"shot")
            self.durations[destination] = frames / fps

        def concatenate_storyboard_shots(self, clips, destination, manifest):
            destination.write_bytes(b"montage")
            self.durations[destination] = sum(self.durations[path] for path in clips)

        def media_duration(self, path):
            return self.durations[path]

    audio = [tmp_path / f"audio{index}.mp3" for index in range(3)]
    for path in audio:
        path.write_bytes(b"audio")
    generator = FixtureImages()
    assembler = Assembler()
    visuals = ImageStoryVisuals(Settings(_env_file=None, video_fps=30), assembler, generator)
    with pytest.raises(ValueError, match="needs 7 generated images"):
        visuals.render(["one", "two", "three"], audio, tmp_path, "short", 0, 5, allow_paid_images=True)
    assert not generator.calls and not (tmp_path / "image_story").exists()
    result, highlight = visuals.render(
        ["one", "two", "three"], audio, tmp_path, "short", 0, 7, allow_paid_images=True,
    )
    assert len(result) == 3 and highlight is None
    assert len(generator.calls) == 7 and all(vertical for _, vertical in generator.calls)
    assert all(1 <= frames <= 300 and vertical for frames, vertical in assembler.frames)
    assert "wide establishing view" in generator.calls[0][0]
    assert "closer view" in generator.calls[1][0]
    visuals.render(["one", "two", "three"], audio, tmp_path, "short", 0, 7, allow_paid_images=True)
    assert len(generator.calls) == 7
    audio[0].write_bytes(b"changed")
    with pytest.raises(ValueError, match="shot plan does not match"):
        visuals.render(["one", "two", "three"], audio, tmp_path, "short", 0, 7, allow_paid_images=True)
    assert len(generator.calls) == 7


def test_sequence_image_requests_preserve_paid_request_markers(tmp_path):
    generator = FixtureImages()
    images = GeneratedImages(Settings(_env_file=None), generator)
    scenes, highlight = images.render_sequences(
        ["one", "two"], tmp_path, "all", 1, [2, 1], 2, 5, allow_paid_images=True,
    )
    assert [len(paths) for paths in scenes] == [2, 1]
    assert len(highlight) == 2 and len(generator.calls) == 5
    assert [vertical for _, vertical in generator.calls] == [False, False, False, True, True]
    scenes[0][0].unlink()
    scenes[0][0].with_suffix(".json").unlink()
    with pytest.raises(ValueError, match="previously requested image is missing"):
        images.render_sequences(["one", "two"], tmp_path, "all", 1, [2, 1], 2, 5, allow_paid_images=True)
    assert len(generator.calls) == 5


def test_image_shot_plan_cannot_recreate_missing_narration_provenance(tmp_path):
    (tmp_path / "script_blueprint.json").write_text("{}")
    (tmp_path / "story_context.json").write_text("{}")
    (tmp_path / "image_story").mkdir()
    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"audio")
    with pytest.raises(ValueError, match="without saved narration provenance"):
        StoryProvenance.bind_narration(tmp_path, [audio], None)
    assert not (tmp_path / "narration_provenance.json").exists()


def test_image_story_all_counts_and_plans_the_separate_highlight(tmp_path):
    class Assembler:
        def __init__(self):
            self.durations = {}

        def validate_narration(self, audio, video_format, **kwargs):
            return [96.0, 55.0], None

        def encode_hybrid_shot(self, source, destination, frames, fps, *, vertical):
            destination.write_bytes(b"shot")
            self.durations[destination] = frames / fps

        def concatenate_storyboard_shots(self, clips, destination, manifest):
            destination.write_bytes(b"montage")
            self.durations[destination] = sum(self.durations[path] for path in clips)

        def media_duration(self, path):
            return self.durations[path]

    audio = [tmp_path / "long.mp3", tmp_path / "highlight.mp3"]
    for path in audio:
        path.write_bytes(b"audio")
    generator = FixtureImages()
    visuals = ImageStoryVisuals(Settings(_env_file=None, video_fps=1), Assembler(), generator)
    with pytest.raises(ValueError, match="needs 21 generated images"):
        visuals.render(["one", "two"], audio, tmp_path, "all", 1, 20, allow_paid_images=True)
    assert not generator.calls
    clips, short = visuals.render(["one", "two"], audio, tmp_path, "all", 1, 21, allow_paid_images=True)
    assert len(clips) == 2 and short is not None
    assert [vertical for _, vertical in generator.calls] == [False] * 16 + [True] * 5


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
def test_generated_image_encodes_with_motion_and_audio(tmp_path):
    images = GeneratedImages(Settings(_env_file=None), FixtureImages())
    paths, _ = images.render(["one"], tmp_path, "short", 0, 1, allow_paid_images=True)
    audio = tmp_path / "audio.wav"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
        "-y", str(audio),
    ], check=True)
    assembler = FFmpegVideoAssembler(Settings(_env_file=None, video_fps=10, video_motion=True))
    video = tmp_path / "scene.mp4"
    assembler._create_scene_clip(paths[0], audio, video, width=90, height=160, max_duration=1)
    assert 0.9 <= assembler.media_duration(video) <= 1.1
    streams = subprocess.run([
        "ffprobe", "-v", "error", "-show_entries", "stream=codec_type",
        "-of", "csv=p=0", str(video),
    ], check=True, capture_output=True, text=True).stdout.splitlines()
    assert "audio" in streams and "video" in streams


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
def test_paced_image_montage_renders_distinct_shots_and_visible_timed_captions(tmp_path, monkeypatch):
    class AlternatingImages:
        def __init__(self):
            self.calls = 0

        def generate(self, prompt, destination, *, vertical):
            assert vertical
            color = ("red", "blue")[self.calls]
            self.calls += 1
            Image.new("RGB", (9, 16), color).save(destination, "PNG")
            return destination

    settings = Settings(_env_file=None, video_fps=2, burn_captions=True)
    assembler = FFmpegVideoAssembler(settings)

    def small_shot(source, destination, frames, fps, *, vertical):
        subprocess.run([
            "ffmpeg", "-v", "error", "-loop", "1", "-framerate", str(fps), "-i", str(source),
            "-vf", "scale=48:84,format=yuv420p", "-an", "-frames:v", str(frames),
            "-c:v", "libx264", "-bf", "0", "-r", str(fps), "-y", str(destination),
        ], check=True)

    original_scene = assembler._create_scene_clip

    def small_scene(*args, **kwargs):
        kwargs.update(width=192, height=336)
        return original_scene(*args, **kwargs)

    monkeypatch.setattr(assembler, "encode_hybrid_shot", small_shot)
    monkeypatch.setattr(assembler, "_create_scene_clip", small_scene)
    audio = tmp_path / "audio.wav"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=19",
        "-y", str(audio),
    ], check=True)
    generator = AlternatingImages()
    clips, short = ImageStoryVisuals(settings, assembler, generator).render(
        ["A historical scene"], [audio], tmp_path, "short", 0, 2,
        allow_paid_images=True, short_duration=20,
    )
    assert generator.calls == 2 and short is None
    timing = tmp_path / "timing.jsonl"
    timing.write_text('{"type":"SentenceBoundary","offset":5000000,"duration":20000000,"text":"A story."}\n')
    blueprint = ScriptBlueprint(
        title="Story", hook="Hook", scenes=[ScriptScene(title="Scene", narration="A story.")],
    )
    result = assembler.assemble(
        blueprint, clips, [audio], tmp_path, video_format="short",
        short_duration=20, tts_timings=[timing],
    )
    assert 18 <= assembler.media_duration(result["short"]) <= 20
    assert "00:00:00,500 --> 00:00:02,500" in result["subtitles"].read_text()

    def frame(seconds):
        output = tmp_path / f"frame{seconds}.png"
        subprocess.run([
            "ffmpeg", "-v", "error", "-ss", str(seconds), "-i", str(result["short"]),
            "-frames:v", "1", "-y", str(output),
        ], check=True)
        with Image.open(output) as image:
            return image.convert("RGB")

    first, second = frame(1), frame(12)
    red = first.getpixel((96, 100))
    blue = second.getpixel((96, 100))
    assert red[0] > red[2] + 100 and blue[2] > blue[0] + 100
    raw = subprocess.run([
        "ffmpeg", "-v", "error", "-i", str(result["short"]),
        "-vf", "crop=2:2:96:160,scale=1:1", "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
    ], check=True, capture_output=True).stdout
    assert raw and len(raw) % 3 == 0
    pixels = [raw[index:index + 3] for index in range(0, len(raw), 3)]
    assert sum(pixel[0] > pixel[2] + 100 for pixel in pixels) <= 20
    assert sum(pixel[2] > pixel[0] + 100 for pixel in pixels) <= 20
    colors = first.getcolors(first.width * first.height)
    assert colors is not None
    assert any(r > 220 and g > 220 and b > 220 for _, (r, g, b) in colors)
