import json
import shutil
import subprocess
from types import SimpleNamespace

import pytest
from PIL import Image

from config.settings import Settings
from core.models import ScriptBlueprint, ScriptScene, StoryContext
from niches.factory import NicheFactory
from pipeline.story_pipeline import StoryPipeline
from services.hybrid_visuals import HybridVisuals
from services.video_assembler import FFmpegVideoAssembler
from services.video_budget import VideoBudgetExceeded


class FixtureAssembler:
    def __init__(self, durations):
        self.durations = durations

    def validate_narration(self, audio, video_format, **kwargs):
        return [self.durations[path] for path in audio], None

    def media_duration(self, path):
        return self.durations[path]

    def encode_hybrid_shot(self, source, destination, frames, fps, *, vertical):
        destination.write_bytes(b"encoded")
        self.durations[destination] = frames / fps

    def concatenate_storyboard_shots(self, clips, destination, manifest):
        destination.write_bytes(b"combined")
        self.durations[destination] = sum(self.durations[path] for path in clips)


class FixtureImages:
    def __init__(self):
        self.calls = []

    def generate(self, prompt, destination, *, vertical):
        self.calls.append((prompt, vertical))
        Image.new("RGB", (9, 16) if vertical else (16, 9), "red").save(destination, "PNG")
        return destination


class FixtureVideo:
    def __init__(self, durations, *, failure=None):
        self.durations = durations
        self.calls = []
        self.failure = failure

    def generate_from_image(self, prompt, image, destination, *, vertical):
        self.calls.append((prompt, image, vertical))
        if self.failure:
            raise self.failure
        destination.write_bytes(b"video")
        self.durations[destination] = 10.0
        return destination


@pytest.mark.parametrize(("frames", "clip_frames", "requests"), [
    ([591, 464, 607], 300, 1),
    ([30] * 10, 30, 2),
    ([2, 11, 51, 9, 22], 30, 1),
    ([5], 30, 0),
    ([225], 30, 1),
    ([1001, 702, 300], 30, 13),
])
def test_hybrid_plans_use_whole_clips_with_bounded_request_count(frames, clip_frames, requests):
    plans = HybridVisuals.plan(frames, clip_frames)
    assert [sum(count for count, _ in shots) for shots in plans] == frames
    assert all(count > 0 and (not video or count == clip_frames)
               for shots in plans for count, video in shots)
    assert sum(video for shots in plans for _, video in shots) == requests


def test_hybrid_rejects_invalid_lengths():
    with pytest.raises(ValueError, match="positive scene and clip lengths"):
        HybridVisuals.plan([0], 30)


def hybrid_fixture(tmp_path, *, failure=None):
    audio = [tmp_path / "one.mp3", tmp_path / "two.mp3"]
    for path in audio:
        path.write_bytes(b"audio")
    durations = {audio[0]: 30.0, audio[1]: 25.0}
    assembler = FixtureAssembler(durations)
    images = FixtureImages()
    video = FixtureVideo(durations, failure=failure)
    settings = Settings(_env_file=None, video_fps=10, gemini_video_duration_seconds=10)
    return HybridVisuals(settings, assembler, image_generator=images, video_generator=video), audio, images, video


def test_hybrid_saves_plan_and_reuses_all_paid_assets(tmp_path):
    hybrid, audio, images, video = hybrid_fixture(tmp_path)
    args = (["one", "two"], audio, tmp_path, "all", 1, 3, 10)
    clips, short = hybrid.render(*args, allow_paid_images=True, allow_paid_video=True)
    assert len(clips) == 2 and short.is_file()
    plan = json.loads((tmp_path / "hybrid_visuals" / "plan.json").read_text())
    assert plan["version"] == 3 and len(plan["jobs"]) == 3
    assert plan["jobs"][0]["shots"][0]["video"]
    assert plan["jobs"][-1]["shots"][0]["video"]
    assert len(images.calls) == 3 and video.calls
    assert all(image.suffix == ".png" for _, image, _ in video.calls)
    assert all("one" in prompt or "two" in prompt for prompt, _, _ in video.calls)
    previous = len(video.calls)
    assert hybrid.render(*args, allow_paid_images=True, allow_paid_video=True) == (clips, short)
    assert len(video.calls) == previous and len(images.calls) == 3
    audio[0].write_bytes(b"changed")
    with pytest.raises(ValueError, match="hybrid plan does not match"):
        hybrid.render(*args, allow_paid_images=True, allow_paid_video=True)
    assert len(video.calls) == previous


def test_legacy_hybrid_plan_resumes_without_new_paid_requests(tmp_path, monkeypatch):
    hybrid, audio, images, video = hybrid_fixture(tmp_path)
    args = (["one", "two"], audio, tmp_path, "short", 0, 2, 10)
    with monkeypatch.context() as legacy:
        legacy.setattr(HybridVisuals, "_opening_plan", staticmethod(
            lambda frames, length, fps: HybridVisuals._legacy_plan(frames, length)
        ))
        hybrid.render(*args, allow_paid_images=True, allow_paid_video=True)
    path = tmp_path / "hybrid_visuals" / "plan.json"
    saved = json.loads(path.read_text())
    saved["version"] = 1
    path.write_text(json.dumps(saved))
    before = (len(images.calls), len(video.calls))
    hybrid.render(*args, allow_paid_images=True, allow_paid_video=True)
    assert (len(images.calls), len(video.calls)) == before
    assert json.loads(path.read_text()) == saved


def test_version_two_hybrid_plan_resumes_without_replanning(tmp_path, monkeypatch):
    hybrid, audio, images, video = hybrid_fixture(tmp_path)
    args = (["one", "two"], audio, tmp_path, "short", 0, 2, 10)
    with monkeypatch.context() as legacy:
        legacy.setattr(HybridVisuals, "_opening_plan", staticmethod(
            lambda frames, length, fps: HybridVisuals.plan(frames, length)
        ))
        hybrid.render(*args, allow_paid_images=True, allow_paid_video=True)
    path = tmp_path / "hybrid_visuals" / "plan.json"
    saved = json.loads(path.read_text())
    saved["version"] = 2
    path.write_text(json.dumps(saved))
    before = len(images.calls), len(video.calls)
    hybrid.render(*args, allow_paid_images=True, allow_paid_video=True)
    assert (len(images.calls), len(video.calls)) == before
    assert json.loads(path.read_text()) == saved


@pytest.mark.parametrize("saved", [{"version": 4}, {"version": True}, {"version": None}, []])
def test_invalid_saved_hybrid_plan_fails_before_paid_requests(tmp_path, saved):
    hybrid, audio, images, video = hybrid_fixture(tmp_path)
    root = tmp_path / "hybrid_visuals"
    root.mkdir()
    path = root / "plan.json"
    original = json.dumps(saved)
    path.write_text(original)
    with pytest.raises(ValueError, match="saved hybrid plan"):
        hybrid.render(["one", "two"], audio, tmp_path, "short", 0, 2, 10,
                      allow_paid_images=True, allow_paid_video=True)
    assert not images.calls and not video.calls
    assert path.read_text() == original


def test_short_hybrid_scenes_use_shorter_full_opening_video(tmp_path, caplog):
    hybrid, audio, images, video = hybrid_fixture(tmp_path)
    for path in audio:
        hybrid.assembler.durations[path] = 4
    hybrid.render(["one", "two"], audio, tmp_path, "short", 0, 2, 1,
                  allow_paid_images=True, allow_paid_video=True)
    assert len(images.calls) == 2
    assert len(video.calls) == 1
    plan = json.loads((tmp_path / "hybrid_visuals" / "plan.json").read_text())
    assert plan["video_seconds"] == 4
    assert plan["jobs"][0]["shots"][0] == {"frames": 40, "video": True}
    assert "Using 4-second hybrid clips" in caplog.text


def test_hybrid_shorter_request_is_passed_to_video_provider(tmp_path, monkeypatch):
    hybrid, audio, images, video = hybrid_fixture(tmp_path)
    hybrid.assembler.durations[audio[0]] = 5
    requested = []
    hybrid.video_generator = None

    def create(settings):
        requested.append(settings.gemini_video_duration_seconds)
        return video

    monkeypatch.setattr("services.hybrid_visuals.VideoGeneratorFactory.create", create)
    hybrid.render(["one", "two"], audio, tmp_path, "short", 0, 2, 10,
                  allow_paid_images=True, allow_paid_video=True)
    assert requested == [5]
    assert hybrid.settings.gemini_video_duration_seconds == 10


def test_hybrid_short_highlight_also_starts_with_full_video(tmp_path):
    hybrid, audio, images, video = hybrid_fixture(tmp_path)
    hybrid.assembler.durations[audio[0]] = 4
    hybrid.assembler.durations[audio[1]] = 15
    hybrid.render(["one", "two"], audio, tmp_path, "all", 0, 3, 10,
                  allow_paid_images=True, allow_paid_video=True, short_duration=60)
    assert len(images.calls) == 3 and len(video.calls) == 2
    plan = json.loads((tmp_path / "hybrid_visuals" / "plan.json").read_text())
    assert plan["video_seconds"] == 4
    assert plan["jobs"][-1]["shots"][0]["video"]


def test_hybrid_short_main_scenes_and_highlight_start_with_video(tmp_path):
    hybrid, audio, images, video = hybrid_fixture(tmp_path)
    for path in audio:
        hybrid.assembler.durations[path] = 4
    hybrid.render(["one", "two"], audio, tmp_path, "all", 0, 3, 10,
                  allow_paid_images=True, allow_paid_video=True)
    assert len(images.calls) == 3 and len(video.calls) == 3
    plan = json.loads((tmp_path / "hybrid_visuals" / "plan.json").read_text())
    assert plan["jobs"][0]["shots"][0]["video"] and plan["jobs"][-1]["shots"][0]["video"]


def test_hybrid_starts_video_in_second_scene_if_first_is_too_short(tmp_path):
    hybrid, audio, images, video = hybrid_fixture(tmp_path)
    hybrid.assembler.durations[audio[0]] = 1.5
    hybrid.assembler.durations[audio[1]] = 8
    hybrid.render(["one", "two"], audio, tmp_path, "short", 0, 2, 10,
                  allow_paid_images=True, allow_paid_video=True)
    plan = json.loads((tmp_path / "hybrid_visuals" / "plan.json").read_text())
    assert not plan["jobs"][0]["shots"][0]["video"]
    assert plan["jobs"][1]["shots"][0]["video"] and plan["video_seconds"] == 8
    assert len(video.calls) == 1


def test_hybrid_rejects_impossible_opening_before_paid_requests(tmp_path):
    hybrid, audio, images, video = hybrid_fixture(tmp_path)
    hybrid.assembler.durations[audio[0]] = 1.5
    hybrid.assembler.durations[audio[1]] = 1.0
    with pytest.raises(ValueError, match="first 3 seconds"):
        hybrid.render(["one", "two"], audio, tmp_path, "short", 0, 2, 10,
                      allow_paid_images=True, allow_paid_video=True)
    assert not images.calls and not video.calls


def test_hybrid_uses_grounded_image_directions_without_changing_video_prompts(tmp_path):
    hybrid, audio, images, video = hybrid_fixture(tmp_path)
    args = (["video one", "video two"], audio, tmp_path, "short", 0, 2, 10)
    hybrid.render(*args, allow_paid_images=True, allow_paid_video=True, image_prompts=["India one", "India two"])
    assert [prompt.rsplit("\n", 1)[-1] for prompt, _ in images.calls] == ["India one", "India two"]
    assert all("video one" in prompt or "video two" in prompt for prompt, _, _ in video.calls)
    with pytest.raises(ValueError, match="hybrid plan does not match"):
        hybrid.render(*args, allow_paid_images=True, allow_paid_video=True, image_prompts=["changed", "India two"])
    assert len(images.calls) == 2


def test_hybrid_preflights_consent_and_request_limits_before_images(tmp_path):
    hybrid, audio, images, video = hybrid_fixture(tmp_path)
    hybrid.assembler.durations[audio[0]] = 80.0
    args = (["one", "two"], audio, tmp_path, "short", 0, 2)
    with pytest.raises(ValueError, match="consent"):
        hybrid.render(*args, 10, allow_paid_images=True, allow_paid_video=False)
    with pytest.raises(ValueError, match="exceeding"):
        hybrid.render(*args, 1, allow_paid_images=True, allow_paid_video=True)
    assert not images.calls and not video.calls
    assert not (tmp_path / "scene_images").exists()


def test_hybrid_uncertain_video_request_fails_closed(tmp_path):
    hybrid, audio, images, video = hybrid_fixture(tmp_path, failure=RuntimeError("uncertain"))
    args = (["one", "two"], audio, tmp_path, "short", 0, 2, 10)
    with pytest.raises(RuntimeError, match="uncertain"):
        hybrid.render(*args, allow_paid_images=True, allow_paid_video=True)
    assert list((tmp_path / "hybrid_visuals").glob("*.pending"))
    video.failure = None
    with pytest.raises(ValueError, match="may have been billed"):
        hybrid.render(*args, allow_paid_images=True, allow_paid_video=True)
    assert len(video.calls) == 1 and len(images.calls) == 2


def test_hybrid_missing_assets_do_not_cause_paid_regeneration(tmp_path):
    hybrid, audio, images, video = hybrid_fixture(tmp_path)
    args = (["one", "two"], audio, tmp_path, "short", 0, 2, 10)
    hybrid.render(*args, allow_paid_images=True, allow_paid_video=True)
    videos = list((tmp_path / "hybrid_visuals").glob("scene_???_???.mp4"))
    assert videos
    video_count = len(video.calls)
    image_count = len(images.calls)
    videos[0].unlink()
    videos[0].with_suffix(".json").unlink()
    with pytest.raises(ValueError, match="previously requested hybrid video is missing"):
        hybrid.render(*args, allow_paid_images=True, allow_paid_video=True)
    assert len(video.calls) == video_count and len(images.calls) == image_count


def test_hybrid_missing_reference_stops_before_new_image_requests(tmp_path):
    hybrid, audio, images, video = hybrid_fixture(tmp_path)
    args = (["one", "two"], audio, tmp_path, "short", 0, 2, 10)
    hybrid.render(*args, allow_paid_images=True, allow_paid_video=True)
    reference = video.calls[0][1]
    reference.unlink()
    reference.with_suffix(".json").unlink()
    with pytest.raises(ValueError, match="reference image is missing"):
        hybrid.render(*args, allow_paid_images=True, allow_paid_video=True)
    assert len(images.calls) == 2


def test_hybrid_video_budget_rejection_does_not_leave_pending_request(tmp_path):
    hybrid, audio, images, video = hybrid_fixture(tmp_path, failure=VideoBudgetExceeded("limit"))
    args = (["one", "two"], audio, tmp_path, "short", 0, 2, 10)
    with pytest.raises(VideoBudgetExceeded):
        hybrid.render(*args, allow_paid_images=True, allow_paid_video=True)
    assert not list((tmp_path / "hybrid_visuals").glob("*.pending"))
    video.failure = None
    hybrid.render(*args, allow_paid_images=True, allow_paid_video=True)
    assert len(images.calls) == 2


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
def test_story_pipeline_routes_hybrid_and_duration_settings(tmp_path, monkeypatch):
    settings = Settings(_env_file=None, output_base_dir=tmp_path / "out", state_dir=tmp_path / "state")
    niche = NicheFactory.create("world_history", settings)
    niche.fetch_story = lambda topic: StoryContext(
        niche=niche.name, topic_id=topic.id, title=topic.title,
        source_url="https://example.org", source_text="Reference",
    )
    blueprint = ScriptBlueprint(title="Story", hook="Hook", scenes=[
        ScriptScene(title="Scene", narration="A story.", visual_notes="A historical town."),
    ])
    calls = {}

    class Audio:
        async def synthesize_scenes(self, scenes, destination):
            destination.mkdir(parents=True, exist_ok=True)
            path = destination / "scene_01.mp3"
            path.write_bytes(b"audio")
            return [path]

    class Renderer:
        def render(self, *args, **kwargs):
            calls["render"] = (args, kwargs)
            return [tmp_path / "scene.mp4"], None

    def writer(*args, **kwargs):
        calls["writer"] = kwargs
        return blueprint

    assembler = FFmpegVideoAssembler(settings)
    monkeypatch.setattr(assembler, "_media_duration", lambda path: 55.0)
    monkeypatch.setattr(assembler, "assemble", lambda *args, **kwargs: {"short": tmp_path / "final.mp4"})
    monkeypatch.setattr("pipeline.story_pipeline.HybridVisuals", lambda *args, **kwargs: Renderer())
    pipeline = StoryPipeline(niche, settings, writer=SimpleNamespace(generate_story=writer),
                             audio=Audio(), assembler=assembler)
    with pytest.raises(ValueError, match="video consent"):
        pipeline.run("short", visual_mode="hybrid", allow_paid_images=True, short_duration=60)
    output = pipeline.run(
        "short", visual_mode="hybrid", allow_paid_images=True, allow_paid_video=True,
        max_images=3, max_video_clips=4, short_duration=60,
    )
    assert output["short"] == tmp_path / "final.mp4"
    assert calls["writer"] == {"short_duration": 60}
    assert calls["render"][1]["short_duration"] == 60
    assert calls["render"][1]["allow_paid_images"] and calls["render"][1]["allow_paid_video"]
    run = next((tmp_path / "out" / niche.name).iterdir())
    metadata = json.loads((run / "run_metadata.json").read_text())
    assert metadata["story_visual_strategy"] == "hybrid-v1" and metadata["target_short_seconds"] == 60


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
def test_hybrid_montage_encodes_generated_images_and_video_with_ffmpeg(tmp_path):
    settings = Settings(_env_file=None, video_fps=2, gemini_video_duration_seconds=3)
    assembler = FFmpegVideoAssembler(settings)
    audio = []
    for index in range(2):
        path = tmp_path / f"audio{index}.wav"
        subprocess.run([
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=4",
            "-y", str(path),
        ], check=True)
        audio.append(path)
    sample = tmp_path / "sample.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=blue:s=96x54:r=2:d=3",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-y", str(sample),
    ], check=True)

    class Video:
        def generate_from_image(self, prompt, image, destination, *, vertical):
            shutil.copyfile(sample, destination)
            return destination

    hybrid = HybridVisuals(settings, assembler, image_generator=FixtureImages(), video_generator=Video())
    clips, _ = hybrid.render(
        ["one", "two"], audio, tmp_path, "long", 0, 2, 5,
        allow_paid_images=True, allow_paid_video=True, flexible_duration=True,
    )
    assert len(clips) == 2
    assert all(4 <= assembler.media_duration(path) <= 5 for path in clips)
    jobs = json.loads((tmp_path / "hybrid_visuals" / "plan.json").read_text())["jobs"]
    for index, (path, job) in enumerate(zip(clips, jobs)):
        decoded = subprocess.run([
            "ffmpeg", "-v", "error", "-i", str(path), "-vf", "scale=1:1",
            "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ], check=True, capture_output=True).stdout
        actual = [decoded[i + 2] > decoded[i] for i in range(0, len(decoded), 3)]
        expected = [shot["video"] for shot in job["shots"] for _ in range(shot["frames"])]
        assert actual == expected
        if index == 0:
            assert all(actual[:6])


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
def test_hybrid_story_pipeline_renders_both_configured_outputs_offline(tmp_path, monkeypatch):
    settings = Settings(
        _env_file=None, output_base_dir=tmp_path / "out", state_dir=tmp_path / "state", video_fps=1,
    )
    niche = NicheFactory.create("world_history", settings)
    niche.fetch_story = lambda topic: StoryContext(
        niche=niche.name, topic_id=topic.id, title=topic.title,
        source_url="https://example.org", source_text="Reference",
    )
    blueprint = ScriptBlueprint(title="Story", hook="Hook", scenes=[
        ScriptScene(title="Long", narration="Long scene.", visual_notes="Historical landscape."),
        ScriptScene(title="Short", narration="Short scene.", visual_notes="Historical town.",
                    is_short_highlight=True),
    ])
    sample = tmp_path / "source.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=blue:s=96x54:r=1:d=10",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-y", str(sample),
    ], check=True)
    images = FixtureImages()
    video_calls = []

    class Video:
        def generate_from_image(self, prompt, image, destination, *, vertical):
            video_calls.append((image, vertical))
            shutil.copyfile(sample, destination)
            return destination

    class Audio:
        async def synthesize_scenes(self, scenes, destination):
            destination.mkdir(parents=True, exist_ok=True)
            result = []
            for index, seconds in enumerate((65, 55), 1):
                path = destination / f"scene_{index:02d}.mp3"
                subprocess.run([
                    "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    f"sine=frequency=440:duration={seconds}", "-f", "wav", "-y", str(path),
                ], check=True)
                result.append(path)
            return result

    assembler = FFmpegVideoAssembler(settings)
    create = assembler._create_scene_clip

    def small_scene(*args, **kwargs):
        kwargs.update(width=96, height=96)
        return create(*args, **kwargs)

    monkeypatch.setattr(assembler, "_create_scene_clip", small_scene)
    pipeline = StoryPipeline(
        niche, settings, writer=SimpleNamespace(generate_story=lambda *args, **kwargs: blueprint),
        generator=Video(), image_generator=images, audio=Audio(), assembler=assembler,
    )
    outputs = pipeline.run(
        "all", visual_mode="hybrid", allow_paid_images=True, allow_paid_video=True,
        short_duration=60, long_duration=120, max_images=3, max_video_clips=12,
    )
    assert 120 <= assembler.media_duration(outputs["video"]) <= 123
    assert 55 <= assembler.media_duration(outputs["short"]) <= 57
    assert outputs["subtitles"].is_file() and outputs["short_subtitles"].is_file()
    assert len(images.calls) == 3 and video_calls
    assert any(vertical for _, vertical in video_calls)
    for path in (outputs["video"], outputs["short"]):
        frame = subprocess.run([
            "ffmpeg", "-v", "error", "-i", str(path), "-frames:v", "1",
            "-vf", "scale=1:1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ], check=True, capture_output=True).stdout
        assert len(frame) == 3 and frame[2] > frame[0]
