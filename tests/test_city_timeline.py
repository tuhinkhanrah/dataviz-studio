import base64
import io
import json
import shutil
import subprocess
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx2
import pytest
from google import genai
from google.genai import types
from PIL import Image
from pydantic import ValidationError

from config.schedule import ScheduleJob
from config.settings import Settings
from core.models import ScriptBlueprint, ScriptScene, StoryContext
from niches.factory import NicheFactory
from pipeline.story_pipeline import StoryPipeline
from services.historical_timeline import HistoricalTimelineValidator, TimelineLabeler
from services.image_generator import GeminiSceneImageGenerator, GeneratedImages
from services.prompt_factory import PromptFactory
from services.video_assembler import FFmpegVideoAssembler


def blueprint(dates):
    return ScriptBlueprint(title="A city", hook="Which city?", scenes=[
        ScriptScene(title=date, narration="A city.", visual_notes="A fixed view") for date in dates
    ])


def story():
    return StoryContext(
        niche="city_time_machine", topic_id="city", title="City",
        source_url="https://example.org", source_text="Founded 44 BCE; grew 100 CE and 1900 CE.",
    )


DATES = ["44 BCE", "44 BCE", "100 CE", "100 CE", "100 CE", "1900 CE", "1900 CE", "1900 CE"]


def png():
    data = io.BytesIO()
    Image.new("RGB", (180, 320), "red").save(data, format="PNG")
    return data.getvalue()


def test_timeline_requires_sourced_chronological_dates():
    validator = HistoricalTimelineValidator()
    assert validator.validate(story(), blueprint(DATES)) == DATES
    for dates in (DATES[:7], DATES + DATES[:5], DATES[::-1],
                  DATES[:-1] + ["2000 CE"], ["44 CE"] * 8,
                  ["44 BCE"] * 4 + ["100 CE"] * 4):
        with pytest.raises(ValueError):
            validator.validate(story(), blueprint(dates))


def test_labels_are_rendered_on_copies(tmp_path):
    original = tmp_path / "source.png"
    original.write_bytes(png())
    labeled = TimelineLabeler().label_images([original], ["44 BCE"], tmp_path / "labels")[0]
    assert original.read_bytes() == png()
    assert labeled.read_bytes() != original.read_bytes()
    with Image.open(labeled) as image:
        assert image.size == (180, 320)


def test_timeline_labeler_can_customize_question(tmp_path, monkeypatch):
    text = []

    def run(command, **kwargs):
        filters = command[command.index("-vf") + 1]
        text_path = filters.split("textfile='", 1)[1].split("'", 1)[0]
        text.append(Path(text_path).read_text(encoding="utf-8"))
        Path(command[-1]).write_bytes(b"video")

    monkeypatch.setattr("services.historical_timeline.shutil.which", lambda _: "ffmpeg")
    monkeypatch.setattr("services.historical_timeline.subprocess.run", run)
    TimelineLabeler().label_videos(
        [tmp_path / "first.mp4", tmp_path / "last.mp4"],
        ["100 CE", "1900 CE"], tmp_path / "labels",
        reveal_title="Port", persistent_question="Guess the port",
    )
    assert text == ["Guess the port", "Port"]


def test_persistent_city_question_is_below_year_until_final_reveal(tmp_path, monkeypatch):
    seen = []

    def run(command, **kwargs):
        filters = command[command.index("-vf") + 1]
        text_path = filters.split("textfile='", 1)[1].split("'", 1)[0]
        seen.append((filters, Path(text_path).read_text(encoding="utf-8")))
        Path(command[-1]).write_bytes(b"video")

    monkeypatch.setattr("services.historical_timeline.shutil.which", lambda _: "ffmpeg")
    monkeypatch.setattr("services.historical_timeline.subprocess.run", run)
    labels = ["44 BCE", "100 CE", "1900 CE"]
    labeler = TimelineLabeler()
    labeler.label_videos(
        [tmp_path / f"{index}.mp4" for index in range(3)], labels, tmp_path / "labels",
        reveal_title="Rome", persistent_question="Guess the city",
    )
    assert [text for _, text in seen] == ["Guess the city", "Guess the city", "Rome"]
    for (filters, _), label in zip(seen, labels):
        assert f"text='{label}'" in filters
        assert "y=h*0.05:" in filters
        assert "y=h*0.05+w/19+22:" in filters
    with pytest.raises(ValueError, match="requires text and a final reveal"):
        labeler.label_videos([], [], tmp_path / "labels", persistent_question="Guess the city")


def test_timeline_without_question_only_reveals_answer_at_end(tmp_path, monkeypatch):
    seen = []

    def run(command, **kwargs):
        filters = command[command.index("-vf") + 1]
        text = None
        if "textfile='" in filters:
            path = filters.split("textfile='", 1)[1].split("'", 1)[0]
            text = Path(path).read_text(encoding="utf-8")
        seen.append(text)
        Path(command[-1]).write_bytes(b"video")

    monkeypatch.setattr("services.historical_timeline.shutil.which", lambda _: "ffmpeg")
    monkeypatch.setattr("services.historical_timeline.subprocess.run", run)
    TimelineLabeler().label_videos(
        [tmp_path / "first.mp4", tmp_path / "last.mp4"],
        ["100 CE", "1900 CE"], tmp_path / "labels", reveal_title="Port",
    )
    assert seen == [None, "Port"]


def test_gemini_reference_request_uses_image_input(tmp_path):
    requests = []

    def handle(request):
        requests.append(json.loads(request.content))
        return httpx2.Response(200, json={
            "id": "test", "object": "interaction", "status": "completed",
            "model": "gemini-3.1-flash-image",
            "steps": [{"type": "model_output", "content": [{
                "type": "image", "mime_type": "image/png",
                "data": base64.b64encode(png()).decode(),
            }]}],
        })

    client = genai.Client(api_key="fixture", http_options=types.HttpOptions(
        api_version="v1beta", client_args={"transport": httpx2.MockTransport(handle)},
    ))
    reference = tmp_path / "reference.png"
    reference.write_bytes(png())
    GeminiSceneImageGenerator(Settings(_env_file=None), client).generate_from_reference(
        "Later city", reference, tmp_path / "later.png", vertical=True,
    )
    content = requests[0]["input"][0]["content"]
    assert content[0]["data"] == base64.b64encode(png()).decode()
    assert content[1]["text"] == "Later city"


def test_reference_images_resume_and_fail_closed(tmp_path):
    class Images:
        def __init__(self):
            self.calls = []

        def generate(self, prompt, destination, *, vertical):
            self.calls.append(("first", None))
            destination.write_bytes(png())

        def generate_from_reference(self, prompt, reference, destination, *, vertical):
            self.calls.append(("reference", reference.read_bytes()))
            destination.write_bytes(png())

    generator = Images()
    images = GeneratedImages(Settings(_env_file=None), generator)
    paths, _ = images.render(["one", "two"], tmp_path, "short", 0, 2,
                             allow_paid_images=True, reference_first=True)
    assert generator.calls == [("first", None), ("reference", png())]
    images.render(["one", "two"], tmp_path, "short", 0, 2,
                  allow_paid_images=True, reference_first=True)
    assert len(generator.calls) == 2
    paths[1].unlink()
    paths[1].with_suffix(".json").unlink()
    with pytest.raises(ValueError, match="previously requested"):
        images.render(["one", "two"], tmp_path, "short", 0, 2,
                      allow_paid_images=True, reference_first=True)
    assert len(generator.calls) == 2


def test_reference_failure_is_not_retried(tmp_path):
    class Images:
        def generate(self, prompt, destination, *, vertical):
            destination.write_bytes(png())

        def generate_from_reference(self, prompt, reference, destination, *, vertical):
            raise RuntimeError("unknown outcome")

    images = GeneratedImages(Settings(_env_file=None), Images())
    with pytest.raises(RuntimeError, match="unknown outcome"):
        images.render(["one", "two"], tmp_path, "short", 0, 2,
                      allow_paid_images=True, reference_first=True)
    with pytest.raises(ValueError, match="may have been billed"):
        images.render(["one", "two"], tmp_path, "short", 0, 2,
                      allow_paid_images=True, reference_first=True)


def test_city_schedule_supports_all_visual_modes():
    args = dict(id="city", niche="city_time_machine", days=["mon"], time="12:00")
    with pytest.raises(ValidationError, match="City Time Machine"):
        ScheduleJob(**args, format="long", visual_mode="images")
    for mode in ("video", "images", "hybrid"):
        assert ScheduleJob(**args, visual_mode=mode, motion=False).visual_mode == mode


def test_city_catalog_includes_new_cities_and_supports_region_filters():
    niche = NicheFactory.create("city_time_machine", Settings(_env_file=None))
    topics = {topic.id: topic.title for topic in niche.topics()}
    assert {name: topics[name] for name in ("kolkata", "varanasi", "chennai")} == {
        "kolkata": "Kolkata", "varanasi": "Varanasi", "chennai": "Chennai",
    }
    assert {"delhi", "mumbai", "kolkata", "varanasi", "chennai"} <= niche.category_topic_ids("india")
    for region, city in (
        ("africa", "timbuktu"), ("asia", "samarkand"), ("europe", "florence"),
        ("north_america", "new_orleans"), ("south_america", "quito"), ("oceania", "hobart"),
    ):
        assert city in niche.category_topic_ids(region)


def test_added_capitals_are_available_in_their_regions():
    niche = NicheFactory.create("city_time_machine", Settings(_env_file=None))
    for region, cities in (
        ("europe", {"moscow", "reykjavik", "zagreb"}),
        ("africa", {"abuja", "kinshasa", "luanda", "harare", "lusaka"}),
        ("asia", {"ankara", "doha", "kuwait_city", "manama"}),
        ("north_america", {"ottawa", "san_jose", "san_salvador"}),
        ("south_america", {"brasilia"}),
    ):
        assert cities <= niche.category_topic_ids(region)


def test_ruined_cities_are_filterable_and_pass_site_guidance_to_prompt(monkeypatch):
    niche = NicheFactory.create("city_time_machine", Settings(_env_file=None))
    assert {
        "pompeii", "babylon", "mohenjo_daro", "hampi",
        "great_zimbabwe", "teotihuacan", "chan_chan",
    } <= niche.category_topic_ids("ruined_cities")
    assert {"dholavira", "lothal", "hampi"} <= niche.category_topic_ids("india")
    topic = next(item for item in niche.topics() if item.id == "pompeii")
    monkeypatch.setattr(niche, "_fetch_reference", lambda _: (
        "Pompeii", "Pompeii was buried in 79 CE; the archaeological site was excavated in 1900.",
    ))

    story = niche.fetch_story(topic)
    prompt = PromptFactory.build_story_prompt(story, niche.persona, "short")
    assert "later surviving ruins" in story.guidance
    assert story.guidance in prompt
    assert "elevated, oblique viewpoint" in prompt
    assert "within the portrait frame" in prompt


def test_city_time_lapse_image_prompt_preserves_portrait_safe_elevated_view():
    prompt = " ".join(PromptFactory._render("city_time_machine_image").split())
    assert "same elevated oblique camera" in prompt
    assert "vertical portrait frame" in prompt
    assert "straight-down aerial view" in prompt


def test_city_pipeline_reuses_images_after_interruption(tmp_path):
    settings = Settings(_env_file=None, state_dir=tmp_path / "state", output_base_dir=tmp_path / "out")
    niche = NicheFactory.create("city_time_machine", settings)
    niche.fetch_story = lambda topic: story().model_copy(update={"topic_id": topic.id})
    calls = []

    class Images:
        def generate(self, prompt, destination, *, vertical):
            calls.append(("first", prompt))
            destination.write_bytes(png())

        def generate_from_reference(self, prompt, reference, destination, *, vertical):
            assert reference.read_bytes() == png()
            calls.append(("reference", prompt))
            destination.write_bytes(png())

    class Audio:
        async def synthesize_scenes(self, scenes, destination):
            destination.mkdir(parents=True, exist_ok=True)
            paths = [destination / f"scene_{index:02d}.mp3" for index in range(1, len(scenes) + 1)]
            for path in paths:
                path.write_bytes(b"audio")
            return paths

    class Assembler:
        def __init__(self):
            self.interrupt = True

        def assemble(self, plan, clips, audio, output_dir, **kwargs):
            assert len(clips) == 8 and all(path.parent.name == "city_timeline" for path in clips)
            assert kwargs["smooth_transitions"]
            if self.interrupt:
                self.interrupt = False
                raise RuntimeError("interrupted")
            return {"short": output_dir / "final_short.mp4"}

    assembler = Assembler()
    pipeline = StoryPipeline(
        niche, settings, writer=SimpleNamespace(generate_story=lambda *args: blueprint(DATES)),
        image_generator=Images(), audio=Audio(), assembler=assembler,
    )
    with pytest.raises(RuntimeError, match="interrupted"):
        pipeline.run("short", visual_mode="images", allow_paid_images=True, max_images=8)
    run = next((tmp_path / "out" / "city_time_machine").iterdir())
    assert len(calls) == 8 and calls[0][0] == "first"
    assert all(call[0] == "reference" for call in calls[1:])
    assert "Date to depict: 44 BCE" in calls[0][1]
    metadata_file = run / "run_metadata.json"
    saved_metadata = json.loads(metadata_file.read_text())
    metadata_file.write_text(json.dumps({**saved_metadata, "niche_behavior": "standard"}))
    with pytest.raises(ValueError, match="Saved story behavior"):
        pipeline.run("short", resume_dir=run, visual_mode="images", allow_paid_images=True, max_images=8)
    metadata_file.write_text(json.dumps(saved_metadata))
    pipeline.run("short", resume_dir=run, visual_mode="images", allow_paid_images=True, max_images=8)
    assert len(calls) == 8


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
def test_labeled_timeline_renders_with_motion_and_crossfades(tmp_path):
    class SmallAssembler(FFmpegVideoAssembler):
        def _create_scene_clip(self, image, audio, destination, *, width, height, **kwargs):
            super()._create_scene_clip(image, audio, destination, width=108, height=192, **kwargs)

    assembler = SmallAssembler(Settings(_env_file=None, video_fps=10, video_motion=True))
    sources = []
    audio = []
    for index in range(8):
        image = tmp_path / f"source{index}.png"
        image.write_bytes(png())
        sources.append(image)
        sound = tmp_path / f"audio{index}.wav"
        with wave.open(str(sound), "wb") as file:
            file.setparams((1, 2, 8000, 7200, "NONE", "not compressed"))
            file.writeframes(b"\0\0" * 7200)
        audio.append(sound)
    labeled = TimelineLabeler().label_images(sources, DATES, tmp_path / "labels")
    outputs = assembler.assemble(
        blueprint(DATES), labeled, audio, tmp_path / "output",
        video_format="short", short_duration=8, smooth_transitions=True,
    )
    assert outputs["short"].is_file()
    assert assembler.media_duration(outputs["short"]) == pytest.approx(7.2, abs=0.15)


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
def test_video_date_label_renders_without_changing_original(tmp_path):
    source = tmp_path / "source.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=red:s=180x320:r=10:d=1",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source),
    ], check=True)
    original = source.read_bytes()
    result = TimelineLabeler().label_videos([source], ["44 BCE"], tmp_path / "labeled")[0]
    assert result.is_file() and source.read_bytes() == original
    assembler = FFmpegVideoAssembler(Settings(_env_file=None, video_fps=10))
    assert assembler.media_duration(result) == pytest.approx(1, abs=0.1)


@pytest.mark.parametrize("mode", ["video", "hybrid"])
def test_city_video_and_hybrid_use_dated_clips(tmp_path, monkeypatch, mode):
    settings = Settings(_env_file=None, state_dir=tmp_path / "state", output_base_dir=tmp_path / "out")
    niche = NicheFactory.create("city_time_machine", settings)
    niche.fetch_story = lambda topic: story().model_copy(update={"topic_id": topic.id})
    assembler = MagicMock(spec=FFmpegVideoAssembler)
    assembler.assemble.return_value = {"short": tmp_path / "short.mp4"}
    generated = []

    class Visuals:
        def __init__(self, *args, **kwargs):
            pass

        @staticmethod
        def validate_limit(*args):
            pass

        def render(self, prompts, *args, **kwargs):
            assert all(f"Date to depict: {date}" in prompt for prompt, date in zip(prompts, DATES))
            if mode == "hybrid":
                assert all(f"Date to depict: {date}" in prompt
                           for prompt, date in zip(kwargs["image_prompts"], DATES))
            generated.append(mode)
            return [tmp_path / f"clip{i}.mp4" for i in range(8)], None

    class Audio:
        async def synthesize_scenes(self, scenes, destination):
            destination.mkdir(parents=True, exist_ok=True)
            paths = [destination / f"scene_{index:02d}.mp3" for index in range(1, len(scenes) + 1)]
            for path in paths:
                path.write_bytes(b"audio")
            return paths

    monkeypatch.setattr("pipeline.story_pipeline.GeneratedVisuals", Visuals)
    monkeypatch.setattr("pipeline.story_pipeline.HybridVisuals", Visuals)
    def label(clips, labels, output_dir):
        assert labels == DATES and len(clips) == 8
        return clips
    pipeline = StoryPipeline(niche, settings, writer=SimpleNamespace(generate_story=lambda *a: blueprint(DATES)),
                             audio=Audio(), assembler=assembler)
    monkeypatch.setattr(pipeline.timeline_labeler, "label_videos", label)
    pipeline.run("short", visual_mode=mode, allow_paid_images=True, allow_paid_video=True, max_images=8)
    assert generated == [mode]
    assert assembler.assemble.call_args.kwargs["smooth_transitions"]
