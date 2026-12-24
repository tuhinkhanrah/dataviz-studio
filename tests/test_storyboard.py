import base64
import io
import json
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest
import httpx2
from google import genai
from google.genai import types
from PIL import Image
from pydantic import ValidationError

from config.settings import Settings
from core.models import ScriptBlueprint, ScriptScene, StoryContext, Topic
from niches.factory import NicheFactory
from pipeline.automated_storyboard import AutomatedStoryboardPipeline, plan_characters
from services.storyboard import CharacterImageGenerator, CharacterSheet, StoryboardPlan, StoryboardRenderer, draft_story, prepare
from services.output_cleanup import _run_parts
from services.video_assembler import FFmpegVideoAssembler
from services.video_budget import VideoBudgetExceeded
from cli import storyboard as storyboard_cli
from services.run_metadata import run_metadata as _run_metadata


class FixtureAudio:
    voice = "test-voice"

    async def synthesize_scenes_timed(self, scenes, destination):
        destination.mkdir()
        audio, timings = destination / "scene_01.mp3", destination / "scene_01.boundaries.jsonl"
        audio.write_bytes(b"fixture-audio")
        timings.write_text("fixture timings")
        return [audio], [timings]


class FixtureAssembler:
    @staticmethod
    def validate_tts_timings(timings, audio):
        assert timings and audio

    @staticmethod
    def media_duration(path):
        return 3.0

    @staticmethod
    def read_tts_boundaries(path):
        return [(0.1, 1.0, "A story begins."), (1.5, 1.0, "The story continues.")]


def _prepare(tmp_path):
    blueprint = ScriptBlueprint(title="Story", hook="A story", scenes=[
        ScriptScene(title="Beginning", narration="A story begins. The story continues.",
                    visual_notes="A reconstructed historical town."),
    ])
    script = tmp_path / "script.json"
    script.write_text(blueprint.model_dump_json())
    sheet = tmp_path / "characters.json"
    sheet.write_text(json.dumps({"characters": [{
        "id": "person", "description": "A person with a red coat.",
    }]}))
    output = tmp_path / "run"
    prepare(script, sheet, output, "world_history", Settings(_env_file=None),
            audio_engine=FixtureAudio(), assembler=FixtureAssembler())
    return output


def test_draft_researches_without_recording_rotation_and_preserves_pending_failures(tmp_path):
    settings = Settings(_env_file=None, state_dir=tmp_path / "state")
    niche = NicheFactory.create("world_history", settings)
    topic = Topic(id="test", title="Example", angle="test", datasets=("test",))
    story = StoryContext(niche=niche.name, topic_id=topic.id, title=topic.title,
                         source_url="https://example.org", source_text="Reference")
    niche.research_topic = lambda rotation, allowed: (topic, story)
    blueprint = ScriptBlueprint(title="Title", hook="Hook", scenes=[
        ScriptScene(title="Scene", narration="A story.", visual_notes="A scene."),
    ])
    calls = []

    def generate(researched, persona, video_format):
        calls.append((researched, persona, video_format))
        return blueprint

    output = tmp_path / "draft"
    script = draft_story(niche, settings, output, writer=SimpleNamespace(generate_story=generate))
    assert ScriptBlueprint.model_validate_json(script.read_text()) == blueprint
    assert calls[0][2] == "long"
    assert (output / "story_context.json").is_file()
    assert not (output / "script.pending").exists()
    assert not (settings.state_dir / "world_history_story_history.json").exists()
    with pytest.raises(FileExistsError):
        draft_story(niche, settings, output, writer=SimpleNamespace(generate_story=generate))
    assert len(calls) == 1

    def fail(*args):
        raise RuntimeError("request outcome unknown")

    failed = tmp_path / "failed"
    with pytest.raises(RuntimeError, match="unknown"):
        draft_story(niche, settings, failed, writer=SimpleNamespace(generate_story=fail))
    assert (failed / "script.pending").is_file()


@pytest.mark.parametrize(("command", "message"), [
    (["draft", "--niche", "world_history", "--output", "draft"], "allow-paid-text"),
    (["render", "--output", "run", "--max-video-clips", "10"], "allow-paid-video"),
])
def test_cli_requires_paid_consent_before_starting_work(command, message, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["cli.storyboard", *command])
    monkeypatch.setattr(storyboard_cli, "Settings", lambda **kwargs: Settings(_env_file=None))
    with pytest.raises(ValueError, match=message):
        storyboard_cli.main()


def test_plan_covers_narration_and_rejects_timing_gaps(tmp_path):
    output = _prepare(tmp_path)
    plan = StoryboardPlan.model_validate_json((output / "storyboard.json").read_text())
    assert [(s.start, s.end, s.media) for s in plan.shots] == [
        (0.0, 1.5, "video"), (1.5, 3.0, "video"),
    ]
    assert plan.characters.characters[0].description == "A person with a red coat."
    data = plan.model_dump(mode="json")
    data["shots"][1]["start"] = 1.6
    with pytest.raises(ValidationError, match="without gaps or overlaps"):
        StoryboardPlan.model_validate(data)
    data = plan.model_dump(mode="json")
    data["shots"][0]["characters"] = ["unknown"]
    with pytest.raises(ValidationError, match="unknown"):
        StoryboardPlan.model_validate(data)
    with pytest.raises(ValidationError):
        CharacterSheet.model_validate({"characters": [{
            "id": "person", "description": "A person", "image": "reference.png",
        }]})


def test_food_history_draft_rejects_excluded_script(tmp_path):
    settings = Settings(_env_file=None, state_dir=tmp_path / "state")
    niche = NicheFactory.create("food_history", settings)
    topic = niche.topics()[0]
    story = StoryContext(niche=niche.name, topic_id=topic.id, title=topic.title,
                         source_url="https://example.org", source_text="Reference")
    niche.research_topic = lambda rotation, allowed: (topic, story)
    blueprint = ScriptBlueprint(title="Story", hook="Hook", scenes=[
        ScriptScene(title="Scene", narration="A story about beef.", visual_notes="A meal."),
    ])
    with pytest.raises(ValueError, match="excluded cattle meat term"):
        draft_story(niche, settings, tmp_path / "draft",
                    writer=SimpleNamespace(generate_story=lambda *args: blueprint))
    assert not (tmp_path / "draft" / "script_blueprint.json").exists()


def test_storyboard_reuses_character_references_for_all_relevant_video_shots(tmp_path, monkeypatch):
    output = _prepare(tmp_path)
    path = output / "storyboard.json"
    data = json.loads(path.read_text())
    data["characters"]["characters"].extend([
        {"id": "second", "description": "A person with a blue coat."},
        {"id": "unused", "description": "A person with a green coat."},
    ])
    data["shots"][0]["characters"] = ["person", "second"]
    data["shots"][1]["characters"] = ["person"]
    path.write_text(json.dumps(data))
    calls, images = [], []

    class Images:
        def generate(self, description, destination, *, food_history):
            images.append((description, food_history))
            destination.write_bytes(description.encode())

    class Video:
        def generate_continuation(self, prompt, destination, *, vertical, character_references):
            calls.append((prompt, vertical, [(name, path.read_bytes()) for name, path in character_references]))
            destination.write_bytes(b"video")

    renderer = StoryboardRenderer(Settings(_env_file=None), assembler=FixtureAssembler(),
                                  video_generator=Video(), image_generator=Images())
    monkeypatch.setattr(renderer, "_assemble", lambda output, plan, clips: {"video": clips[-1]})
    with pytest.raises(ValueError, match="increase the limit"):
        renderer.render(output, max_videos=1, allow_video=True, max_character_images=2, allow_character_images=True)
    with pytest.raises(ValueError, match="paid-video"):
        renderer.render(output, max_videos=2)
    with pytest.raises(ValueError, match="paid-character-images"):
        renderer.render(output, max_videos=2, allow_video=True, max_character_images=2)
    with pytest.raises(ValueError, match="2 character images"):
        renderer.render(output, max_videos=2, allow_video=True, max_character_images=1, allow_character_images=True)
    assert not calls and not images
    options = dict(max_videos=2, allow_video=True, max_character_images=2, allow_character_images=True)
    result = renderer.render(output, **options)
    assert result["video"].is_file()
    assert len(images) == 2 and all(not food for _, food in images)
    assert len(calls) == 2 and all(not vertical and "red coat" in prompt for prompt, vertical, _ in calls)
    assert [name for name, _ in calls[0][2]] == ["person", "second"]
    assert [name for name, _ in calls[1][2]] == ["person"]
    assert calls[0][2][0][1] == calls[1][2][0][1]
    renderer.render(output, **options)
    assert len(calls) == 2 and len(images) == 2
    data["shots"][0]["prompt"] = "Changed after generation."
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="changed"):
        renderer.render(output, **options)


def test_character_reference_uses_real_sdk_and_saves_valid_jpeg(tmp_path):
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), "red").save(buffer, format="PNG")
    requests = []

    def handle(request):
        requests.append(json.loads(request.content))
        return httpx2.Response(200, json={
            "id": "image", "object": "interaction", "status": "completed",
            "model": "gemini-3.1-flash-image",
            "steps": [{"type": "model_output", "content": [{
                "type": "image", "mime_type": "image/png",
                "data": base64.b64encode(buffer.getvalue()).decode(),
            }]}],
        })

    client = genai.Client(api_key="fixture", http_options=types.HttpOptions(
        api_version="v1beta", client_args={"transport": httpx2.MockTransport(handle)},
    ))
    destination = tmp_path / "character.jpg"
    CharacterImageGenerator(Settings(_env_file=None), client).generate(
        "A person in a red coat", destination, food_history=True,
    )
    with Image.open(destination) as image:
        assert image.format == "JPEG" and image.size == (4, 4)
    assert requests[0]["model"] == "gemini-3.1-flash-image"
    assert "red coat" in json.dumps(requests[0])
    assert "Do not depict beef" in json.dumps(requests[0])


@pytest.mark.parametrize("data", [None, "not-base64!", base64.b64encode(b"not an image").decode()])
def test_character_reference_rejects_missing_or_invalid_image(tmp_path, data):
    client = SimpleNamespace(interactions=SimpleNamespace(create=lambda **kwargs: SimpleNamespace(
        output_image=SimpleNamespace(data=data),
    )))
    with pytest.raises(RuntimeError, match="character reference"):
        CharacterImageGenerator(Settings(_env_file=None), client).generate(
            "A character", tmp_path / "character.jpg", food_history=False,
        )


def test_storyboard_pending_and_asset_integrity_prevent_duplicate_charges(tmp_path, monkeypatch):
    output = _prepare(tmp_path)
    calls = []

    class Video:
        def generate_continuation(self, prompt, destination, *, vertical):
            calls.append(destination)
            destination.write_bytes(b"video")

    renderer = StoryboardRenderer(Settings(_env_file=None), assembler=FixtureAssembler(), video_generator=Video())
    monkeypatch.setattr(renderer, "_assemble", lambda *args: {})
    renderer.render(output, max_videos=2, allow_video=True)
    media = output / "storyboard_media"
    (media / "shot_0001.mp4").unlink()
    (media / "shot_0001.video.json").unlink()
    (media / "shot_0002.mp4").write_bytes(b"modified")
    with pytest.raises(ValueError, match="Saved video asset changed"):
        renderer.render(output, max_videos=2, allow_video=True)
    assert len(calls) == 2
    (media / "shot_0002.video.json").unlink()
    with pytest.raises(ValueError, match="Incomplete video asset or record"):
        renderer.render(output, max_videos=2, allow_video=True)
    assert len(calls) == 2


def test_character_reference_integrity_and_uncertain_requests_fail_closed(tmp_path, monkeypatch):
    output = _prepare(tmp_path)
    path = output / "storyboard.json"
    data = json.loads(path.read_text())
    data["shots"][0]["characters"] = ["person"]
    path.write_text(json.dumps(data))
    calls = []

    class Images:
        def generate(self, description, destination, *, food_history):
            calls.append("image")
            destination.write_bytes(b"reference")

    class Video:
        def generate_continuation(self, prompt, destination, *, vertical, **kwargs):
            calls.append("video")
            destination.write_bytes(b"video")

    renderer = StoryboardRenderer(Settings(_env_file=None), assembler=FixtureAssembler(),
                                  video_generator=Video(), image_generator=Images())
    monkeypatch.setattr(renderer, "_assemble", lambda *args: {})
    options = dict(max_videos=2, allow_video=True, max_character_images=1, allow_character_images=True)
    renderer.render(output, **options)
    reference = output / "storyboard_media" / "character_person.jpg"
    reference.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Saved character asset changed"):
        renderer.render(output, **options)
    reference.unlink()
    (reference.parent / "character_person.character.json").unlink()
    with pytest.raises(ValueError, match="character reference is missing"):
        renderer.render(output, **options)
    assert calls == ["image", "video", "video"]

    other = tmp_path / "uncertain"
    other.mkdir()
    pending_output = _prepare(other)
    plan_path = pending_output / "storyboard.json"
    plan = json.loads(plan_path.read_text())
    plan["shots"][0]["characters"] = ["person"]
    plan_path.write_text(json.dumps(plan))

    def fail(*args, **kwargs):
        raise OSError("uncertain image request")

    renderer.image_generator = SimpleNamespace(generate=fail)
    with pytest.raises(OSError, match="uncertain image request"):
        renderer.render(pending_output, **options)
    with pytest.raises(ValueError, match="may have been billed"):
        renderer.render(pending_output, **options)


def test_character_reference_rejects_unsupported_video_model_before_any_paid_request(tmp_path):
    output = _prepare(tmp_path)
    path = output / "storyboard.json"
    data = json.loads(path.read_text())
    data["shots"][0]["characters"] = ["person"]
    path.write_text(json.dumps(data))
    generator = SimpleNamespace(generate=lambda *args, **kwargs: pytest.fail("unexpected image request"))
    renderer = StoryboardRenderer(Settings(_env_file=None, gemini_video_model="unsupported"),
                                  assembler=FixtureAssembler(), image_generator=generator)
    with pytest.raises(ValueError, match="Gemini Omni"):
        renderer.render(output, max_videos=2, allow_video=True,
                        max_character_images=1, allow_character_images=True)
    assert not (output / "storyboard_media").exists()


def test_storyboard_uncertain_request_and_budget_rejection(tmp_path):
    output = _prepare(tmp_path)

    def fail(*args, **kwargs):
        raise OSError("uncertain request")

    renderer = StoryboardRenderer(Settings(_env_file=None), assembler=FixtureAssembler(),
                                  video_generator=SimpleNamespace(generate_continuation=fail))
    with pytest.raises(OSError, match="uncertain request"):
        renderer.render(output, max_videos=2, allow_video=True)
    with pytest.raises(ValueError, match="may have been billed"):
        renderer.render(output, max_videos=2, allow_video=True)

    def reject(*args, **kwargs):
        raise VideoBudgetExceeded("budget reached")

    renderer.video_generator = SimpleNamespace(generate_continuation=reject)
    with pytest.raises(VideoBudgetExceeded):
        renderer._generate_video(tmp_path / "other.mp4", "A scene")
    assert not (tmp_path / "other.video.pending").exists()


def test_storyboard_checks_saved_audio_and_food_visuals_before_generation(tmp_path):
    output = _prepare(tmp_path)
    renderer = StoryboardRenderer(Settings(_env_file=None), assembler=FixtureAssembler())
    (output / "audio" / "scene_01.mp3").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Narration, audio or shot timing changed"):
        renderer.render(output, max_videos=2, allow_video=True)
    (output / "audio" / "scene_01.mp3").write_bytes(b"fixture-audio")
    path = output / "storyboard.json"
    data = json.loads(path.read_text())
    data["niche"] = "food_history"
    data["shots"][0]["prompt"] = "A plate of beef."
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="excluded cattle meat"):
        renderer.render(output, max_videos=2, allow_video=True)
    assert not (output / "storyboard_media").exists()


def test_food_storyboard_passes_cattle_meat_exclusion_to_video_model(tmp_path, monkeypatch):
    output = _prepare(tmp_path)
    path = output / "storyboard.json"
    data = json.loads(path.read_text())
    data["niche"] = "food_history"
    data["shots"][0]["prompt"] = "Milk beside a living cow."
    path.write_text(json.dumps(data))
    baseline_path = output / "storyboard_baseline.json"
    baseline = json.loads(baseline_path.read_text())
    baseline["plan"]["niche"] = "food_history"
    baseline_path.write_text(json.dumps(baseline))
    prompts = []

    class Video:
        def generate_continuation(self, prompt, destination, *, vertical):
            prompts.append(prompt)
            destination.write_bytes(b"video")

    renderer = StoryboardRenderer(Settings(_env_file=None), assembler=FixtureAssembler(), video_generator=Video())
    monkeypatch.setattr(renderer, "_assemble", lambda *args: {})
    renderer.render(output, max_videos=2, allow_video=True)
    assert len(prompts) == 2
    assert all("Do not depict beef, veal, ox meat" in prompt for prompt in prompts)
    assert "Milk beside a living cow." in prompts[0]


@pytest.mark.parametrize("max_clips", [1, 2])
def test_automated_storyboard_uses_only_videos_and_preflights_limit(tmp_path, max_clips):
    settings = Settings(_env_file=None, state_dir=tmp_path / "state", output_base_dir=tmp_path / "out")
    niche = NicheFactory.create("world_history", settings)
    topic = Topic(id="test", title="Example", angle="test", datasets=("test",))
    story = StoryContext(niche=niche.name, topic_id=topic.id, title=topic.title,
                         source_url="https://example.org", source_text="Reference")
    niche.research_topic = lambda rotation, allowed: (topic, story)
    blueprint = ScriptBlueprint(title="Story", hook="Hook", scenes=[
        ScriptScene(title="Beginning", narration="A story begins. The story continues.",
                    visual_notes="A historical town."),
    ])
    client = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **kwargs: SimpleNamespace(
        parsed={"characters": [{"id": "person", "description": "A red coat", "scene_indices": [0]}]},
    )))
    calls = []

    class Renderer:
        def render(self, output, **kwargs):
            plan = StoryboardPlan.model_validate_json((output / "storyboard.json").read_text())
            assert [shot.media for shot in plan.shots] == ["video", "video"]
            assert [shot.characters for shot in plan.shots] == [["person"], ["person"]]
            assert plan.characters.characters[0].description == "A red coat"
            assert kwargs == {"max_videos": 2, "allow_video": True,
                              "max_character_images": 1, "allow_character_images": True}
            calls.append(True)
            return {"video": output / "final_longform.mp4"}

    pipeline = AutomatedStoryboardPipeline(
        niche, settings, writer=SimpleNamespace(generate_story=lambda *args: blueprint), client=client,
        audio=FixtureAudio(), assembler=FixtureAssembler(), renderer=Renderer(),
    )
    with pytest.raises(ValueError, match="paid-character-images"):
        pipeline.run(max_video_clips=max_clips)
    if max_clips == 1:
        with pytest.raises(ValueError, match="exceeds max_video_clips"):
            pipeline.run(max_video_clips=1, max_character_images=1, allow_character_images=True)
        assert not calls
        assert not (settings.state_dir / "world_history_story_history.json").exists()
    else:
        outputs = pipeline.run(max_video_clips=2, max_character_images=1, allow_character_images=True)
        assert calls == [True]
        assert (outputs["video"].parent / "story_context.json").is_file()
        assert json.loads((settings.state_dir / "world_history_story_history.json").read_text())["entries"][0]["topic_id"] == "test"


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
def test_storyboard_shot_does_not_repeat_short_source(tmp_path):
    settings = Settings(_env_file=None, video_fps=5)
    renderer = StoryboardRenderer(settings)
    source, output = tmp_path / "source.mp4", tmp_path / "shot.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
        "color=red:s=160x90:r=5:d=1,drawbox=color=blue:t=fill:enable='gte(t,0.5)'",
        "-c:v", "libx264", str(source),
    ], check=True)

    renderer._encode_shot(source, output, 2.0)

    frame = subprocess.run([
        "ffmpeg", "-v", "error", "-ss", "1.2", "-i", str(output),
        "-vf", "scale=2:2", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ], check=True, capture_output=True).stdout
    assert frame[2] > 200
    assert renderer.assembler._media_duration(output) == pytest.approx(2.0, abs=0.2)


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
def test_automated_storyboard_renders_video_clips_end_to_end(tmp_path):
    settings = Settings(_env_file=None, state_dir=tmp_path / "state", output_base_dir=tmp_path / "out", video_fps=6)
    niche = NicheFactory.create("world_history", settings)
    topic = Topic(id="test", title="Example", angle="test", datasets=("test",))
    story = StoryContext(niche=niche.name, topic_id=topic.id, title=topic.title,
                         source_url="https://example.org", source_text="Reference")
    niche.research_topic = lambda rotation, allowed: (topic, story)
    blueprint = ScriptBlueprint(title="Story", hook="Hook", scenes=[
        ScriptScene(title="Beginning", narration="A story begins. The story continues.",
                    visual_notes="A historical town."),
    ])
    client = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **kwargs: SimpleNamespace(
        parsed={"characters": [{"id": "person", "description": "A red coat", "scene_indices": [0]}]},
    )))
    sample = tmp_path / "sample.mp4"
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
        "color=c=blue:s=160x90:r=6:d=1", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-y", str(sample),
    ], check=True)
    requests, images = [], []

    class Images:
        def generate(self, description, destination, *, food_history):
            images.append(description)
            destination.write_bytes(b"reference")

    class Video:
        def generate_continuation(self, prompt, destination, *, vertical, character_references):
            requests.append((prompt, character_references))
            shutil.copyfile(sample, destination)

    class TimedAudio:
        voice = "fixture"

        async def synthesize_scenes_timed(self, scenes, destination):
            destination.mkdir()
            audio, timing = destination / "scene_01.mp3", destination / "scene_01.boundaries.jsonl"
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                            "sine=frequency=440:duration=2", "-y", str(audio)], check=True)
            timing.write_text("\n".join(json.dumps(item) for item in [
                {"type": "SentenceBoundary", "offset": 0, "duration": 8_000_000, "text": "A story begins."},
                {"type": "SentenceBoundary", "offset": 10_000_000, "duration": 8_000_000, "text": "The story continues."},
            ]))
            return [audio], [timing]

    assembler = FFmpegVideoAssembler(settings)
    renderer = StoryboardRenderer(settings, assembler=assembler, video_generator=Video(), image_generator=Images())
    pipeline = AutomatedStoryboardPipeline(
        niche, settings, writer=SimpleNamespace(generate_story=lambda *args: blueprint),
        client=client, audio=TimedAudio(), assembler=assembler, renderer=renderer,
    )
    outputs = pipeline.run(max_video_clips=2, max_character_images=1, allow_character_images=True)
    assert outputs["video"].is_file()
    assert _run_metadata(outputs["video"].parent, niche.name)[0] == "Story"
    assert len(_run_parts(settings.output_base_dir, SimpleNamespace(
        video_path=str(outputs["video"].resolve()), niche=niche.name,
    ))) == 3
    assert "A story begins." in outputs["subtitles"].read_text()
    assert len(requests) == 2 and all("red coat" in prompt for prompt, _ in requests)
    assert images == ["A red coat"]
    assert all(refs[0][0] == "person" and refs[0][1].is_file() for _, refs in requests)


def test_character_planner_uses_real_sdk_and_checks_scene_indices():
    blueprint = ScriptBlueprint(title="Story", hook="Hook", scenes=[
        ScriptScene(title="Scene", narration="A person returns.", visual_notes="A town."),
    ])
    requests = []

    def handle(request):
        requests.append(json.loads(request.content))
        return httpx2.Response(200, json={"candidates": [{
            "content": {"role": "model", "parts": [{"text": json.dumps({"characters": [{
                "id": "person", "description": "A blue coat", "scene_indices": [0],
            }]})}]}, "finishReason": "STOP",
        }]})

    client = genai.Client(api_key="fixture", http_options=types.HttpOptions(
        client_args={"transport": httpx2.MockTransport(handle)},
    ))
    roster = plan_characters(blueprint, Settings(_env_file=None), client)
    assert roster.characters[0].scene_indices == [0]
    assert "A person returns." in json.dumps(requests[0])
    schema = requests[0]["generationConfig"]["responseSchema"]
    assert "additional_properties" not in schema
    assert "additional_properties" not in schema["properties"]["characters"]["items"]
    bad = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **kwargs: SimpleNamespace(
        parsed={"characters": [{"id": "person", "description": "A blue coat", "scene_indices": [1]}]})))
    with pytest.raises(ValueError, match="scene indices"):
        plan_characters(blueprint, Settings(_env_file=None), bad)

