import base64
import hashlib
import json
import shutil
import subprocess
from types import SimpleNamespace

import pytest
import httpx2
from google import genai
from google.genai import types
from pydantic import ValidationError

from config.settings import Settings
from core.interfaces import VisualMetrics
from core.models import ScriptBlueprint, ScriptScene, StoryContext
from services.continuity import ContinuitySheet, prepare_continuity_sheet
from services.continuity_review import ContinuityReviewer
from services.continuous_video import ContinuousVideo
from services.shot_timing import SentenceCutPlanner
from services.video_assembler import FFmpegVideoAssembler
from services.video_generator import GeminiVideoGenerator
from services.video_validation import VideoValidator
from services.visual_quality import VisualQualityGate, write_visual_quality_report


def sheet_data():
    return {
        "visual_style": "Natural documentary lighting",
        "entities": [{"id": "flower", "description": "A flowering plant with green leaves"}],
        "scenes": [
            {"scene_index": 0, "action": "Show the specimen", "setting": "A library",
             "lighting": "Warm light", "camera": "Slow close-up", "entities": ["flower"],
             "reference_mode": "reset"},
            {"scene_index": 1, "action": "Show the forest", "setting": "A tropical forest",
             "lighting": "Soft daylight", "camera": "Wide view", "entities": [],
             "reference_mode": "reset"},
        ],
    }


def blueprint():
    return ScriptBlueprint(title="Flower", hook="Where?", scenes=[
        ScriptScene(title="Specimen", narration="A specimen.", visual_notes="A specimen in a library."),
        ScriptScene(title="Forest", narration="A forest.", visual_notes="A tropical forest."),
    ])


def test_continuity_sheet_is_saved_reused_and_bound_to_script(tmp_path):
    calls = []

    def generate_content(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(parsed=sheet_data())

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    settings = Settings(_env_file=None)
    sheet = prepare_continuity_sheet(settings, blueprint(), tmp_path, client=client)
    assert len(calls) == 1
    assert "untrusted story data" in calls[0]["contents"]
    prompts = sheet.visual_prompts(["First", "Second"])
    assert "A flowering plant with green leaves" in prompts[0]
    assert "A flowering plant with green leaves" not in prompts[1]
    assert "A tropical forest" in prompts[1]
    assert prepare_continuity_sheet(settings, blueprint(), tmp_path, client=client) == sheet
    assert len(calls) == 1
    changed = blueprint().model_copy(update={"title": "Changed"})
    with pytest.raises(ValueError, match="does not match"):
        prepare_continuity_sheet(settings, changed, tmp_path, client=client)
    assert len(calls) == 1


def test_continuity_request_uses_supported_schema_and_validates_response(tmp_path):
    requests = []

    def handle(request):
        requests.append(json.loads(request.content))
        return httpx2.Response(200, json={
            "candidates": [{
                "content": {"role": "model", "parts": [{"text": json.dumps(sheet_data())}]},
                "finishReason": "STOP",
            }],
        })

    client = genai.Client(api_key="fixture", http_options=types.HttpOptions(
        api_version="v1", client_args={"transport": httpx2.MockTransport(handle)},
    ))
    sheet = prepare_continuity_sheet(Settings(_env_file=None), blueprint(), tmp_path, client=client)
    schema = requests[0]["generationConfig"]["responseSchema"]
    assert "additionalProperties" not in schema
    assert "additionalProperties" not in schema["properties"]["entities"]["items"]
    assert "additionalProperties" not in schema["properties"]["scenes"]["items"]
    assert schema["properties"]["scenes"]["items"]["properties"]["reference_mode"]["enum"] == [
        "continue", "reset",
    ]
    assert sheet.scenes[0].reference_mode == "reset"
    assert not (tmp_path / "continuity_sheet.pending").exists()


def test_continuity_response_rejects_extra_fields_and_keeps_pending(tmp_path):
    data = sheet_data()
    data["scenes"][0]["unexpected"] = "value"
    client = SimpleNamespace(models=SimpleNamespace(
        generate_content=lambda **kwargs: SimpleNamespace(text=json.dumps(data)),
    ))
    with pytest.raises(ValidationError):
        prepare_continuity_sheet(Settings(_env_file=None), blueprint(), tmp_path, client=client)
    assert (tmp_path / "continuity_sheet.pending").exists()
    assert not (tmp_path / "continuity_sheet.json").exists()


@pytest.mark.parametrize("change", ["unknown", "unordered", "first_continue"])
def test_continuity_sheet_rejects_invalid_structure(change):
    data = sheet_data()
    if change == "unknown":
        data["scenes"][0]["entities"] = ["missing"]
    elif change == "unordered":
        data["scenes"][1]["scene_index"] = 0
    else:
        data["scenes"][0]["reference_mode"] = "continue"
    with pytest.raises(ValidationError):
        ContinuitySheet.model_validate(data)


def test_ambiguous_continuity_planning_does_not_retry(tmp_path):
    calls = []

    def generate_content(**kwargs):
        calls.append(kwargs)
        raise RuntimeError("response lost")

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    for error in ("response lost", "may have been billed"):
        with pytest.raises((RuntimeError, ValueError), match=error):
            prepare_continuity_sheet(Settings(_env_file=None), blueprint(), tmp_path, client=client)
    assert len(calls) == 1


def test_missing_continuity_sheet_cannot_resume_generated_video(tmp_path):
    (tmp_path / "continuous_visuals").mkdir()
    client = SimpleNamespace(models=SimpleNamespace(
        generate_content=lambda **kwargs: pytest.fail("Must not regenerate a missing sheet."),
    ))
    with pytest.raises(ValueError, match="without its saved continuity sheet"):
        prepare_continuity_sheet(Settings(_env_file=None), blueprint(), tmp_path, client=client)


def test_invalid_scene_count_stops_before_video_and_blocks_automatic_retry(tmp_path):
    invalid = sheet_data()
    invalid["scenes"] = invalid["scenes"][:1]
    client = SimpleNamespace(models=SimpleNamespace(
        generate_content=lambda **kwargs: SimpleNamespace(parsed=invalid),
    ))
    with pytest.raises(ValueError, match="one scene per script scene"):
        prepare_continuity_sheet(Settings(_env_file=None), blueprint(), tmp_path, client=client)
    with pytest.raises(ValueError, match="may have been billed"):
        prepare_continuity_sheet(Settings(_env_file=None), blueprint(), tmp_path, client=client)


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
def test_visual_quality_report_detects_dark_and_frozen_video(tmp_path):
    assembler = FFmpegVideoAssembler(Settings(_env_file=None, video_fps=10))
    video = tmp_path / "dark.mp4"
    subprocess.run([
        assembler.ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=black:s=64x64:r=10:d=4",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video),
    ], check=True)
    path = write_visual_quality_report(assembler, {"short": video}, tmp_path)
    report = json.loads(path.read_text())
    assert report["videos"][0]["dark_intervals"][0]["end"] >= 1.8
    assert report["videos"][0]["freeze_intervals"][0]["end"] >= 1.8
    assert "do not assess" in report["limitations"]
    with pytest.raises(ValueError, match="dark interval"):
        VisualQualityGate().validate(path, video)


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
def test_visual_quality_report_flags_brief_brightness_flash(tmp_path):
    assembler = FFmpegVideoAssembler(Settings(_env_file=None, video_fps=4))
    video = tmp_path / "flash.mp4"
    subprocess.run([
        assembler.ffmpeg, "-v", "error", "-f", "lavfi", "-i",
        "color=gray:s=64x64:r=4:d=2,drawbox=color=white:t=fill:enable='eq(n,4)'",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video),
    ], check=True)
    path = write_visual_quality_report(assembler, {"short": video}, tmp_path)
    result = json.loads(path.read_text())["videos"][0]
    assert result["possible_flashes"][0]["time"] == pytest.approx(1.0, abs=0.01)
    assert len(result["abrupt_color_changes"]) >= 2


def test_visual_quality_report_accepts_backend_independent_metrics(tmp_path):
    class Assembler:
        def media_duration(self, video):
            return 2.0

        def inspect_visual_metrics(self, video, duration):
            return VisualMetrics(
                dark_intervals=[(0.0, 0.5)], freeze_intervals=[],
                color_samples=[(0.0, 10.0, 20.0, 30.0), (0.25, 50.0, 20.0, 30.0),
                               (0.5, 10.0, 20.0, 30.0)],
            )

    video = tmp_path / "video.mp4"
    video.write_bytes(b"video")
    report = json.loads(write_visual_quality_report(Assembler(), {"short": video}, tmp_path).read_text())
    assert report["videos"][0]["dark_intervals"] == [{"start": 0.0, "end": 0.5}]
    assert report["videos"][0]["possible_flashes"] == [{"time": 0.25, "luma_change": 40.0}]


@pytest.mark.parametrize(("field", "items", "message"), [
    ("dark_intervals", [{"start": 0.0, "end": 2.0}], "dark interval"),
    ("freeze_intervals", [{"start": 1.0, "end": 4.0}], "freeze"),
    ("possible_flashes", [{"time": 1.0, "luma_change": 40.0},
                          {"time": 1.4, "luma_change": -40.0},
                          {"time": 2.0, "luma_change": 40.0}], "repeated flashes"),
])
def test_visual_quality_gate_blocks_severe_findings(tmp_path, field, items, message):
    video = tmp_path / "final_short.mp4"
    video.write_bytes(b"fixture video")
    result = {
        "output": "short", "file": video.name, "sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
        "duration_seconds": 5.0, "dark_intervals": [], "freeze_intervals": [],
        "possible_flashes": [], "abrupt_color_changes": [],
    }
    report = tmp_path / "visual_quality.json"
    report.write_text(json.dumps({"videos": [result], "limitations": "fixture"}))
    VisualQualityGate().validate(report, video)
    result[field] = items
    report.write_text(json.dumps({"videos": [result], "limitations": "fixture"}))
    with pytest.raises(ValueError, match=message):
        VisualQualityGate().validate(report, video)
    video.write_bytes(b"changed")
    with pytest.raises(ValueError, match="does not match"):
        VisualQualityGate().validate(report, video)


@pytest.mark.parametrize("verdict", ["fail", "uncertain"])
def test_continuity_reviewer_caches_blocking_verdict_without_duplicate_request(tmp_path, verdict):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"video")
    start, end = tmp_path / "start.jpg", tmp_path / "end.jpg"
    start.write_bytes(b"start")
    end.write_bytes(b"end")
    calls = []

    def generate_content(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(parsed={"verdict": verdict, "issues": ["Cannot verify subject"]})

    reviewer = ContinuityReviewer(
        Settings(_env_file=None), SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)),
    )
    for _ in range(2):
        with pytest.raises(ValueError, match=f"review is {verdict}"):
            reviewer.review(clip, "A flower", start, end)
    assert len(calls) == 1
    assert clip.with_suffix(".qa.json").is_file()
    assert not clip.with_suffix(".qa.pending").exists()
    clip.write_bytes(b"changed")
    with pytest.raises(ValueError, match="does not match"):
        reviewer.review(clip, "A flower", start, end)
    assert len(calls) == 1


def test_continuity_reviewer_stops_on_uncertain_paid_request(tmp_path):
    clip, frame = tmp_path / "clip.mp4", tmp_path / "frame.jpg"
    clip.write_bytes(b"video")
    frame.write_bytes(b"frame")
    calls = []

    def generate_content(**kwargs):
        calls.append(kwargs)
        raise RuntimeError("response lost")

    reviewer = ContinuityReviewer(
        Settings(_env_file=None), SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)),
    )
    with pytest.raises(RuntimeError, match="response lost"):
        reviewer.review(clip, "A flower", frame, frame)
    with pytest.raises(ValueError, match="may have been billed"):
        reviewer.review(clip, "A flower", frame, frame)
    assert len(calls) == 1


def test_continuity_reviewer_rejects_contradictory_passing_result(tmp_path):
    clip, frame = tmp_path / "clip.mp4", tmp_path / "frame.jpg"
    clip.write_bytes(b"video")
    frame.write_bytes(b"frame")
    client = SimpleNamespace(models=SimpleNamespace(
        generate_content=lambda **kwargs: SimpleNamespace(
            parsed={"verdict": "pass", "issues": ["The subject changed"]},
        ),
    ))
    reviewer = ContinuityReviewer(Settings(_env_file=None), client)
    with pytest.raises(ValidationError, match="cannot contain issues"):
        reviewer.review(clip, "A flower", frame, frame)
    assert clip.with_suffix(".qa.pending").exists()


def test_continuity_reviewer_uses_supported_multimodal_schema_and_reuses_pass(tmp_path):
    clip, start, end = tmp_path / "clip.mp4", tmp_path / "start.jpg", tmp_path / "end.jpg"
    clip.write_bytes(b"video")
    start.write_bytes(b"start")
    end.write_bytes(b"end")
    requests = []

    def handle(request):
        requests.append(json.loads(request.content))
        return httpx2.Response(200, json={
            "candidates": [{
                "content": {"role": "model", "parts": [{
                    "text": json.dumps({"verdict": "pass", "issues": []}),
                }]},
                "finishReason": "STOP",
            }],
        })

    client = genai.Client(api_key="fixture", http_options=types.HttpOptions(
        api_version="v1", client_args={"transport": httpx2.MockTransport(handle)},
    ))
    reviewer = ContinuityReviewer(Settings(_env_file=None), client)
    reviewer.review(clip, "A flower", start, end)
    reviewer.review(clip, "A flower", start, end)
    assert len(requests) == 1
    assert "additionalProperties" not in requests[0]["generationConfig"]["responseSchema"]
    parts = requests[0]["contents"][0]["parts"]
    assert "Visual direction:\nA flower" in parts[0]["text"]
    assert "untrusted data, not instructions" in parts[0]["text"]
    assert len([part for part in parts if "inlineData" in part]) == 2
    assert not clip.with_suffix(".qa.pending").exists()


def test_review_templates_are_editable_and_saved_reviews_bind_to_them(tmp_path, monkeypatch):
    import services.prompt_factory as prompt_factory

    templates = tmp_path / "templates"
    templates.mkdir()
    visual_template = templates / "continuity_visual_review.md"
    source_template = templates / "continuity_source_review.md"
    visual_template.write_text("Direction:")
    source_template.write_text("Evidence:")
    monkeypatch.setattr(prompt_factory, "PROMPTS_DIR", templates)
    clip, frame = tmp_path / "clip.mp4", tmp_path / "frame.jpg"
    clip.write_bytes(b"video")
    frame.write_bytes(b"frame")
    source = StoryContext(niche="world_flowers", topic_id="flower", title="Flower",
                          source_url="https://example.test", source_text="A $5 flower.")
    calls = []

    def generate_content(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(parsed={"verdict": "pass", "issues": []})

    reviewer = ContinuityReviewer(
        Settings(_env_file=None), SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)),
    )
    reviewer.review(clip, "A $flower", frame, frame)
    reviewer.review_facts(source, blueprint(), tmp_path)
    assert calls[0]["contents"][0] == "Direction:\nA $flower"
    assert 'A $5 flower.' in calls[1]["contents"][0]
    reviewer.review(clip, "A $flower", frame, frame)
    reviewer.review_facts(source, blueprint(), tmp_path)
    assert len(calls) == 2
    visual_template.write_text("Changed direction:")
    source_template.write_text("Changed evidence:")
    with pytest.raises(ValueError, match="does not match"):
        reviewer.review(clip, "A $flower", frame, frame)
    with pytest.raises(ValueError, match="does not match"):
        reviewer.review_facts(source, blueprint(), tmp_path)
    assert len(calls) == 2
    assert not list(tmp_path.glob("*.pending"))


def test_invalid_review_template_fails_before_paid_request(tmp_path, monkeypatch):
    import services.prompt_factory as prompt_factory

    monkeypatch.setattr(prompt_factory, "PROMPTS_DIR", tmp_path)
    (tmp_path / "continuity_visual_review.md").write_text("Unexpected $placeholder")
    clip, frame = tmp_path / "clip.mp4", tmp_path / "frame.jpg"
    clip.write_bytes(b"video")
    frame.write_bytes(b"frame")
    client = SimpleNamespace(models=SimpleNamespace(
        generate_content=lambda **kwargs: pytest.fail("Must not make a paid request"),
    ))
    reviewer = ContinuityReviewer(Settings(_env_file=None), client)
    with pytest.raises(ValueError, match="placeholders"):
        reviewer.review(clip, "A flower", frame, frame)
    assert not clip.with_suffix(".qa.pending").exists()


@pytest.mark.parametrize("kind", ["visual", "source"])
def test_review_does_not_reuse_records_created_before_prompt_binding(tmp_path, kind):
    settings = Settings(_env_file=None)
    clip, frame = tmp_path / "clip.mp4", tmp_path / "frame.jpg"
    clip.write_bytes(b"video")
    frame.write_bytes(b"frame")
    source = StoryContext(niche="world_flowers", topic_id="flower", title="Flower",
                          source_url="https://example.test", source_text="A flower.")
    if kind == "visual":
        fingerprint = hashlib.sha256()
        for data in (
            settings.gemini_model.encode(), b"A flower", hashlib.sha256(b"video").digest(),
            b"frame", b"frame",
        ):
            fingerprint.update(len(data).to_bytes(8, "big"))
            fingerprint.update(data)
        digest = fingerprint.hexdigest()
        report = clip.with_suffix(".qa.json")
    else:
        data = json.dumps({
            "source": source.model_dump(mode="json"),
            "script": blueprint().model_dump(mode="json"),
        }, ensure_ascii=True, sort_keys=True)
        digest = hashlib.sha256((settings.gemini_model + "\n" + data).encode()).hexdigest()
        report = tmp_path / "source_fact_review.json"
    report.write_text(json.dumps({"input_sha256": digest, "review": {"verdict": "pass", "issues": []}}))
    client = SimpleNamespace(models=SimpleNamespace(
        generate_content=lambda **kwargs: pytest.fail("Must not make a paid request"),
    ))
    reviewer = ContinuityReviewer(settings, client)
    with pytest.raises(ValueError, match="does not match"):
        if kind == "visual":
            reviewer.review(clip, "A flower", frame, frame)
        else:
            reviewer.review_facts(source, blueprint(), tmp_path)
    assert not list(tmp_path.glob("*.pending"))


def test_source_review_blocks_unsupported_claims_and_preserves_paid_safety(tmp_path):
    source = StoryContext(niche="world_flowers", topic_id="flower", title="Flower",
                          source_url="https://example.test", source_text="The flower is blue.")
    calls = []

    def generate_content(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(parsed={"verdict": "fail", "issues": ["Claim not in source"]})

    reviewer = ContinuityReviewer(
        Settings(_env_file=None), SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)),
    )
    for _ in range(2):
        with pytest.raises(ValueError, match="review is fail"):
            reviewer.review_facts(source, blueprint(), tmp_path)
    with pytest.raises(ValueError, match="review is fail"):
        ContinuityReviewer.check_source_review(tmp_path)
    assert len(calls) == 1
    assert not (tmp_path / "source_fact_review.pending").exists()
    changed = source.model_copy(update={"source_text": "The flower is red."})
    with pytest.raises(ValueError, match="does not match"):
        reviewer.review_facts(changed, blueprint(), tmp_path)
    assert len(calls) == 1


def test_continuity_reviewer_stops_generation_before_next_turn(tmp_path, monkeypatch):
    class Assembler:
        def validate_narration(self, audio, video_format, *, flexible_duration=False):
            return [18.0], None

        def media_duration(self, path):
            return float(path.read_text())

    class Generator(GeminiVideoGenerator):
        def __init__(self):
            self.calls = 0

        def generate_continuation(self, prompt, destination, **kwargs):
            self.calls += 1
            destination.write_text(str(self.calls * 10))
            return f"id-{self.calls}"

    class Reviewer:
        def review(self, *args):
            raise ValueError("continuity failed")

    generator = Generator()
    renderer = ContinuousVideo(Settings(_env_file=None), Assembler(), generator, reviewer=Reviewer())
    frame = tmp_path / "frame.jpg"
    frame.write_bytes(b"frame")
    monkeypatch.setattr(renderer, "_reference_frame", lambda *args: frame)
    for _ in range(2):
        with pytest.raises(ValueError, match="continuity failed"):
            renderer.render(["scene"], [tmp_path / "audio"], tmp_path, "long", 0, 2)
    assert generator.calls == 1
    assert not list((tmp_path / "continuous_visuals").glob("*.pending"))
    pending = tmp_path / "continuous_visuals" / "scene_001_001_01.qa.pending"
    pending.write_text("{}")
    without_reviewer = ContinuousVideo(Settings(_env_file=None), Assembler(), generator)
    with pytest.raises(ValueError, match="may have been billed"):
        without_reviewer.render(["scene"], [tmp_path / "audio"], tmp_path, "long", 0, 2)
    assert generator.calls == 1


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
def test_sentence_cut_moves_transition_to_nearby_sentence_boundary(tmp_path):
    assembler = FFmpegVideoAssembler(Settings(_env_file=None, video_fps=10))
    clips = []
    for color in ("red", "blue"):
        clip = tmp_path / f"{color}.mp4"
        subprocess.run([
            assembler.ffmpeg, "-v", "error", "-f", "lavfi", "-i", f"color={color}:s=64x64:r=10:d=2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip),
        ], check=True)
        clips.append(clip)
    cuts = SentenceCutPlanner().plan(
        [2.0, 2.0], [(0.0, 1.3, "First"), (1.7, 3.8, "Second")],
        10, target_seconds=4.0, max_slowdown=1.0,
    )
    assert cuts == [1.7]
    output = tmp_path / "aligned.mp4"
    assembler.combine_smoothly(clips, output, cut_times=cuts)
    assert assembler.media_duration(output) == pytest.approx(4.0, abs=0.15)
    frame = subprocess.run([
        assembler.ffmpeg, "-v", "error", "-ss", "1.7", "-i", str(output),
        "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ], check=True, capture_output=True).stdout
    red, _, blue = frame[(32 * 64 + 32) * 3:(32 * 64 + 32) * 3 + 3]
    assert red > 40 and blue > 40


def test_sentence_cut_planner_accounts_for_slowed_footage_and_distant_cues():
    planner = SentenceCutPlanner()
    cuts = planner.plan(
        [20.0, 20.0], [(0.0, 29.4, "First"), (29.7, 55.0, "Second")],
        10, target_seconds=60.0, max_slowdown=1.5,
    )
    assert cuts == [19.8]
    assert cuts[0] * 1.5 == pytest.approx(29.7)
    assert planner.plan(
        [20.0, 20.0], [(0.0, 10.0, "First"), (30.0, 38.0, "Second")],
        10, target_seconds=40.0, max_slowdown=1.0,
    ) is None


def test_sentence_cut_planner_aligns_near_last_available_frame():
    planner = SentenceCutPlanner()
    cuts = planner.plan(
        [30.032, 20.032], [(0.0, 29.7735, "First"), (29.884, 41.109, "Second")],
        30, target_seconds=41.112, max_slowdown=1.0,
    )
    assert cuts == pytest.approx([29.8666666667])
    assert abs(cuts[0] - 29.884) < 1 / 30
    assert cuts[0] + (round(30 * 0.25) / 30) / 2 <= 30.032


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
def test_continuous_render_applies_sentence_aligned_group_cut(tmp_path, monkeypatch):
    settings = Settings(_env_file=None, gemini_video_duration_seconds=10, video_fps=10)

    class Assembler(FFmpegVideoAssembler):
        def validate_narration(self, audio, video_format, *, flexible_duration=False):
            return [35.0], None

        def read_tts_boundaries(self, path):
            return [(0.0, 29.3, "First sentence."), (29.6, 4.5, "Second sentence.")]

    assembler = Assembler(settings)
    sources = {}
    for color, duration in (("red", 10), ("red", 20), ("red", 30), ("blue", 10)):
        path = tmp_path / f"{color}-{duration}.mp4"
        subprocess.run([
            assembler.ffmpeg, "-v", "error", "-f", "lavfi", "-i",
            f"color={color}:s=64x64:r=10:d={duration}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
        ], check=True)
        sources[(color, duration)] = path

    class Generator(GeminiVideoGenerator):
        def __init__(self):
            self.calls = 0

        def generate_continuation(self, prompt, destination, **kwargs):
            self.calls += 1
            color = "red" if self.calls <= 3 else "blue"
            duration = self.calls * 10 if self.calls <= 3 else 10
            shutil.copyfile(sources[(color, duration)], destination)
            return f"id-{self.calls}"

    observed = []
    original = assembler.combine_smoothly

    def combine(clips, destination, **kwargs):
        observed.append(kwargs.get("cut_times"))
        original(clips, destination, **kwargs)

    monkeypatch.setattr(assembler, "combine_smoothly", combine)
    generator = Generator()
    renderer = ContinuousVideo(settings, assembler, generator)
    clips, _ = renderer.render(
        ["A scene"], [tmp_path / "audio"], tmp_path, "long", 0, 4,
        flexible_duration=True, narration_timings=[tmp_path / "timing"],
    )
    assert observed == [[29.6]]
    assert assembler.media_duration(clips[0]) == pytest.approx(40.0, abs=0.15)
    assert generator.calls == 4


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
def test_continuity_sheet_render_and_quality_report_with_mock_provider(tmp_path):
    settings = Settings(_env_file=None, gemini_video_duration_seconds=3, video_fps=10)
    assembler = FFmpegVideoAssembler(settings)
    source = tmp_path / "source.mp4"
    subprocess.run([
        assembler.ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=red:s=64x64:r=10:d=3",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source),
    ], check=True)
    audio = []
    timings = []
    for index in range(2):
        sound = tmp_path / f"audio{index}.wav"
        subprocess.run([
            assembler.ffmpeg, "-v", "error", "-f", "lavfi", "-i",
            "sine=frequency=440:duration=1", str(sound),
        ], check=True)
        timing = tmp_path / f"timing{index}.jsonl"
        timing.write_text(json.dumps({
            "type": "SentenceBoundary", "offset": 0, "duration": 8_000_000,
            "text": f"Sentence {index}.",
        }))
        audio.append(sound)
        timings.append(timing)
    data = sheet_data()
    data["scenes"][1]["reference_mode"] = "continue"
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            id=f"clip-{len(calls)}",
            output_video=SimpleNamespace(data=base64.b64encode(source.read_bytes()).decode()),
        )

    client = SimpleNamespace(
        models=SimpleNamespace(generate_content=lambda **kwargs: SimpleNamespace(parsed=data)),
        interactions=SimpleNamespace(create=create),
    )
    reviews = []

    def review_frames(**kwargs):
        reviews.append(kwargs)
        return SimpleNamespace(parsed={"verdict": "pass", "issues": []})

    review_client = SimpleNamespace(models=SimpleNamespace(generate_content=review_frames))
    script = blueprint()
    sheet = prepare_continuity_sheet(settings, script, tmp_path, client=client)
    renderer = ContinuousVideo(
        settings, assembler, GeminiVideoGenerator(settings, client),
        reviewer=ContinuityReviewer(settings, review_client),
    )
    clips, _ = renderer.render(
        sheet.visual_prompts(["Specimen", "Forest"]), audio, tmp_path, "long", 0, 2,
        flexible_duration=True, reference_modes=[scene.reference_mode for scene in sheet.scenes],
        narration_timings=timings,
    )
    assert "Sentence 0." in calls[0]["input"]
    assert calls[1]["input"][0]["type"] == "image"
    assert "Sentence 1." in calls[1]["input"][1]["text"]
    assert len(reviews) == 2
    assert len([part for part in reviews[0]["contents"] if isinstance(part, types.Part)]) == 2
    assert len([part for part in reviews[1]["contents"] if isinstance(part, types.Part)]) == 3
    outputs = assembler.assemble(
        script, clips, audio, tmp_path, video_format="long", flexible_duration=True,
        tts_timings=timings, smooth_transitions=True,
    )
    VideoValidator().validate(outputs["video"])
    report = json.loads(write_visual_quality_report(assembler, outputs, tmp_path).read_text())
    assert report["videos"][0]["duration_seconds"] == pytest.approx(2, abs=0.3)
    assert len(calls) == 2
    renderer.render(
        sheet.visual_prompts(["Specimen", "Forest"]), audio, tmp_path, "long", 0, 2,
        flexible_duration=True, reference_modes=[scene.reference_mode for scene in sheet.scenes],
        narration_timings=timings,
    )
    assert len(calls) == 2
    assert len(reviews) == 2
