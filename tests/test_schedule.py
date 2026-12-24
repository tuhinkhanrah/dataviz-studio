import json
import fcntl
import hashlib
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Event
from unittest.mock import MagicMock

import pytest
import numpy as np
from matplotlib import image as mpl_image
from matplotlib.figure import Figure
from pydantic import ValidationError

from cli import schedule as schedule_cli
from config.schedule import load_config
from services import scheduler as schedule
from config.settings import Settings
from services.thumbnail import create_thumbnail
from services.video_validation import VideoValidator
from services.youtube_publisher import YouTubePublisher


UTC = timezone.utc


def job(**overrides) -> schedule.ScheduleJob:
    return schedule.ScheduleJob.model_validate({
        "id": "economics_short", "enabled": True, "niche": "economics",
        "days": ["mon", "tue", "wed", "thu", "fri", "sat", "sun"],
        "time": "18:00", "allow_paid_video": True, **overrides,
    })


@pytest.mark.parametrize(
    ("now", "expected"),
    [
        ("2029-01-15T21:00:00+00:00", "2029-01-15T23:00:00+00:00"),
        ("2029-07-15T20:00:00+00:00", "2029-07-15T22:00:00+00:00"),
    ],
)
def test_due_slot_uses_eastern_daylight_saving(now: str, expected: str) -> None:
    assert schedule.due_slot(job(), datetime.fromisoformat(now)) == datetime.fromisoformat(expected)


@pytest.mark.parametrize(("now", "clock"), [
    ("2029-03-11T05:30:00+00:00", "02:30"),
    ("2029-11-04T04:30:00+00:00", "01:30"),
])
def test_due_slot_rejects_nonexistent_and_ambiguous_local_times(now: str, clock: str) -> None:
    with pytest.raises(ValueError, match="does not exist|ambiguous"):
        schedule.due_slot(job(time=clock), datetime.fromisoformat(now))


def test_due_slot_respects_days_and_lead_window() -> None:
    now = datetime.fromisoformat("2029-01-15T21:00:00+00:00")
    assert schedule.due_slot(job(days=["tue"]), now) is None
    assert schedule.due_slot(job(lead_minutes=60), now) is None
    assert schedule.due_slot(job(min_lead_minutes=150), now) is None


def test_configuration_rejects_invalid_jobs() -> None:
    with pytest.raises(ValidationError, match="min_lead_minutes"):
        job(lead_minutes=30, min_lead_minutes=30)
    with pytest.raises(ValidationError, match="Unknown IANA"):
        job(timezone="Invalid/Zone")
    with pytest.raises(ValidationError, match="quoted 24-hour HH:MM"):
        job(time="Sat 11:58 EST")
    with pytest.raises(ValidationError, match="quoted 24-hour HH:MM"):
        job(time=1158)
    with pytest.raises(ValidationError):
        job(niche="world_history")
    with pytest.raises(ValidationError, match="unique"):
        schedule.ScheduleConfig(jobs=[job(), job()])
    with pytest.raises(ValidationError):
        schedule.ScheduleConfig(poll_seconds=0, jobs=[])
    with pytest.raises(ValidationError):
        job(thumbnail="true")


def test_example_jobs_use_registered_niches_and_are_disabled() -> None:
    config = load_config(Path(__file__).resolve().parents[1] / "config/schedule.example.yaml")
    assert {item.niche for item in config.jobs} <= set(schedule.NicheFactory.names())
    space_story = next(item for item in config.jobs if item.id == "science_space_story_long")
    assert space_story.space_stories and space_story.format == "long"
    assert all(not item.enabled for item in config.jobs)
    assert all(
        not item.allow_paid_video
        for item in config.jobs if item.niche not in {"economics", "tech_sec"}
    )
    assert all(item.thumbnail for item in config.jobs)
    assert all(
        item.max_video_clips == 30
        for item in config.jobs
        if item.format == "long" and (item.niche in schedule.STORY_NICHES or item.space_stories)
    )
    chart_jobs = [item for item in config.jobs if item.niche in {"economics", "tech_sec"}]
    assert len(chart_jobs) == 4
    for item in chart_jobs:
        assert item.chart_mode == "timed-overlay" and item.allow_paid_video
        assert item.max_video_clips == (6 if item.format == "short" else 30)
    for item in config.jobs:
        assert len(item.tags) >= 4
        schedule.VideoMetadata(title="Example", category_id="27", tags=item.tags)
        values = item.model_dump()
        values["enabled"] = True
        values["allow_paid_video"] = True
        schedule.ScheduleJob.model_validate(values)


def test_shared_music_credit_is_explicit_and_can_be_overridden(tmp_path: Path) -> None:
    example = Path(__file__).resolve().parents[1] / "config/schedule.example.yaml"
    text = example.read_text(encoding="utf-8")
    config = load_config(example)
    music_jobs = [item for item in config.jobs if item.audio_mode == "music"]
    assert len(music_jobs) == 3
    assert all(item.music_credit == config.music_credits["morning"] for item in music_jobs)
    assert all(item.music_credit is None for item in config.jobs if item.audio_mode == "narration")

    custom = tmp_path / "schedule.yaml"
    custom.write_text(
        text.replace("music_credit: *morning_credit", "music_credit: Other artist and license", 1),
        encoding="utf-8",
    )
    updated = load_config(custom)
    assert updated.jobs[0].music_credit == "Other artist and license"
    assert updated.jobs[1].music_credit == updated.music_credits["morning"]


def test_example_short_days_and_eastern_overlap_windows() -> None:
    config = load_config(Path(__file__).resolve().parents[1] / "config/schedule.example.yaml")
    groups = [
        ({"economics", "tech_sec"}, {"mon", "wed", "fri"}, "12:00", "14:00"),
        ({"science_space"}, {"tue", "fri", "sun"}, "11:00", "13:00"),
        ({"nostalgia", "mythology", "world_history", "city_history"},
         {"tue", "thu", "sat"}, "10:00", "12:00"),
        ({"world_land_animals", "world_aquatic_animals", "world_trees", "world_birds", "world_flowers",
          "world_insects"},
         {"wed", "fri", "sun"}, "09:00", "11:00"),
    ]
    slots = set()
    for names, days, start, end in groups:
        for item in (item for item in config.jobs if item.niche in names and item.format == "short"):
            assert set(item.days) == days
            assert item.timezone == "America/New_York"
            assert start <= item.time <= end
            for day in item.days:
                assert (day, item.time) not in slots
                slots.add((day, item.time))


def test_story_jobs_require_explicit_paid_opt_in_and_supported_options() -> None:
    story = {"niche": "world_history", "motion": False}
    with pytest.raises(ValidationError, match="allow_paid_video"):
        job(**story, allow_paid_video=False)
    assert job(**story, allow_paid_video=True).max_video_clips == 6
    assert job(**story, allow_paid_video=True, format="long").format == "long"
    with pytest.raises(ValidationError, match="allow_paid_video"):
        job(**story, format="long", allow_paid_video=False)
    assert job(**story, allow_paid_video=True, thumbnail=True).thumbnail
    with pytest.raises(ValidationError, match="motion: false"):
        job(niche="world_history", allow_paid_video=True, motion=True)
    with pytest.raises(ValidationError):
        job(**story, allow_paid_video="true")
    with pytest.raises(ValidationError):
        job(**story, allow_paid_video=True, max_video_clips=0)
    assert job(**story, allow_paid_video=True, ai_video=True).ai_video


@pytest.mark.parametrize("mode", ["narration", "music", "narration-music", "none"])
def test_time_lapse_schedule_options(mode):
    options = {
        "niche": "city_time_machine", "motion": False, "continuous_video": True,
        "time_lapse": True, "review_required": True, "duration_seconds": 60,
        "audio_mode": mode,
    }
    if mode in ("music", "narration-music"):
        options.update(music_file="music.wav", music_credit="Artist and license")
    assert job(**options).audio_mode == mode


@pytest.mark.parametrize("changes", [
    {"review_required": False},
    {"duration_seconds": 29},
    {"duration_seconds": None},
    {"continuous_video": False},
    {"continuous_video_max_slowdown": 1.5},
    {"motion": True},
    {"niche": "world_history"},
    {"audio_mode": "music"},
    {"audio_mode": "none", "captions": "draft"},
    {"audio_mode": "none", "burn_captions": True},
    {"audio_mode": "none", "music_file": "music.wav", "music_credit": "Artist"},
    {"allow_paid_video": False},
])
def test_invalid_time_lapse_schedule_options_fail_closed(changes):
    options = {
        "niche": "city_time_machine", "motion": False, "continuous_video": True,
        "time_lapse": True, "review_required": True, "duration_seconds": 60,
    }
    options.update(changes)
    with pytest.raises(ValidationError):
        job(**options)


def test_food_history_schedule_requires_video_visuals():
    options = {"niche": "food_history", "motion": False}
    assert job(**options, allow_paid_video=True).niche == "food_history"
    assert job(**options, format="long", allow_paid_video=True).format == "long"
    assert job(**options, format="long", storyboard={
        "allow_paid_character_images": True, "max_character_images": 2,
    }, allow_paid_video=True).storyboard is not None


def test_automated_storyboard_requires_explicit_limits_and_valid_story_job() -> None:
    options = {"niche": "world_history", "motion": False, "format": "long"}
    image_options = {"allow_paid_character_images": True, "max_character_images": 2}
    assert job(**options, storyboard=image_options, max_video_clips=120).storyboard is not None
    with pytest.raises(ValidationError, match="allow_paid_character_images"):
        job(**options, storyboard={})
    with pytest.raises(ValidationError, match="max_character_images"):
        job(**options, storyboard={"allow_paid_character_images": True})
    with pytest.raises(ValidationError, match="allow_paid_video"):
        job(**options, storyboard={}, allow_paid_video=False)
    with pytest.raises(ValidationError, match="allow_paid_images"):
        job(**options, storyboard={"allow_paid_images": True})
    with pytest.raises(ValidationError, match="storytelling"):
        job(format="long", motion=False, storyboard={})
    with pytest.raises(ValidationError, match="space_stories requires"):
        job(**options, storyboard={}, space_stories=True)
    with pytest.raises(ValidationError, match="format: long"):
        job(niche="world_history", motion=False, storyboard={})
    assert schedule._config_hash(job(**options, storyboard=image_options)) != schedule._config_hash(
        job(**options, allow_paid_video=True)
    )


@pytest.mark.parametrize("old_option", [{"visual_mode": "mixed"}, {"mixed_video_clips": 2}])
def test_unsupported_visual_options_fail_closed(old_option):
    with pytest.raises(ValidationError):
        job(**old_option)


def test_scheduled_image_mode_requires_consent():
    options = {"niche": "world_history", "visual_mode": "images", "allow_paid_video": False}
    with pytest.raises(ValidationError, match="allow_paid_images"):
        job(**options)
    image_job = job(**options, allow_paid_images=True, max_images=10, motion=True)
    assert image_job.max_images == 10
    assert job(visual_mode="images", allow_paid_images=True).visual_mode == "images"
    with pytest.raises(ValidationError, match="video-only"):
        job(**options, allow_paid_images=True, continuous_video=True)
    assert schedule._config_hash(image_job) != schedule._config_hash(job(niche="world_history", motion=False))


@pytest.mark.parametrize("niche", ["economics", "tech_sec", "science_space"])
@pytest.mark.parametrize("mode", ["images", "hybrid"])
def test_scheduled_data_visual_modes_require_consent_and_route_to_pipeline(monkeypatch, niche, mode):
    pipeline = MagicMock()
    pipeline.run.return_value = {"short": Path("result.mp4")}
    monkeypatch.setattr(schedule, "VideoPipeline", lambda *args: pipeline)
    with pytest.raises(ValidationError, match="allow_paid_images"):
        job(niche=niche, visual_mode=mode, allow_paid_images=False)
    if mode == "hybrid":
        with pytest.raises(ValidationError, match="allow_paid_video"):
            job(niche=niche, visual_mode=mode, allow_paid_images=True, allow_paid_video=False)
    selected = job(niche=niche, visual_mode=mode, allow_paid_images=True,
                   allow_paid_video=mode == "hybrid", max_images=8)
    generation = schedule.ScheduledVideoGeneration(selected, Settings(_env_file=None))
    assert generation.generate() == {"short": Path("result.mp4")}
    options = pipeline.run.call_args.kwargs
    assert options["visual_mode"] == mode and options["max_images"] == 8
    assert options["allow_paid_images"] is True
    assert options["ai_video"] is (mode != "images")
    assert options.get("allow_paid_video", False) is (mode == "hybrid")


@pytest.mark.parametrize("mode", ["images", "hybrid"])
def test_scheduled_data_visual_mode_checks_only_needed_video_credentials(monkeypatch, mode):
    video_key = MagicMock(return_value="video-key")
    monkeypatch.setattr(Settings, "require_gemini_api_key", lambda self: "text-key")
    monkeypatch.setattr(Settings, "require_fred_api_key", lambda self: "fred-key")
    monkeypatch.setattr(Settings, "require_gemini_video_api_key", video_key)
    selected = job(visual_mode=mode, allow_paid_images=True, allow_paid_video=mode == "hybrid")
    schedule.ScheduledVideoGeneration(selected, Settings(_env_file=None, video_provider="gemini")).preflight()
    assert video_key.call_count == (1 if mode == "hybrid" else 0)


def test_data_ai_video_requires_opt_in() -> None:
    with pytest.raises(ValidationError, match="allow_paid_video"):
        job(ai_video=True, allow_paid_video=False)
    assert job(ai_video=True, allow_paid_video=True, thumbnail=True).thumbnail
    assert job(allow_paid_video=True).allow_paid_video
    assert job(max_video_clips=7).max_video_clips == 7
    with pytest.raises(ValidationError):
        job(ai_video="true", allow_paid_video=True)
    assert job(ai_video=True, allow_paid_video=True, max_video_clips=5).ai_video


def test_chart_modes_validate_and_hash_distinctly() -> None:
    paid = {"ai_video": True, "allow_paid_video": True}
    assert schedule._config_hash(job(**paid, chart_mode="ai-generated")) != schedule._config_hash(
        job(**paid, chart_mode="timed-overlay")
    )
    with pytest.raises(ValidationError):
        job(**paid, chart_mode="chart-only")
    with pytest.raises(ValidationError):
        job(**paid, chart_mode="split")
    assert job(chart_mode="timed-overlay").chart_mode == "timed-overlay"
    assert job(niche="science_space", **paid, chart_mode="ai-generated").chart_mode == "ai-generated"
    with pytest.raises(ValidationError, match="only for"):
        job(niche="world_history", motion=False, allow_paid_video=True, chart_mode="ai-generated")
    for value in (True, False):
        with pytest.raises(ValidationError, match="hybrid_charts"):
            job(**paid, hybrid_charts=value)


def test_scheduled_continuous_video_is_opt_in_and_rejects_incompatible_modes() -> None:
    default = job()
    values = default.model_dump(mode="json", exclude={
        "thumbnail", "ai_video", "chart_mode", "space_stories", "max_video_clips",
        "storyboard", "continuous_video", "continuous_video_max_slowdown",
        "visual_mode", "allow_paid_images", "max_images", "duration_seconds",
        "time_lapse", "audio_mode", "music_file", "music_credit", "review_required",
    })
    values["all_ai_video_version"] = 1
    expected = hashlib.sha256(
        json.dumps(values, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert schedule._config_hash(default) == expected
    assert schedule._config_hash(job(continuous_video=False)) == expected
    assert schedule._config_hash(job(continuous_video=True)) != expected
    old_continuous = job(continuous_video=True).model_dump(mode="json")
    for key in ("thumbnail", "ai_video", "chart_mode", "space_stories", "max_video_clips",
                "storyboard", "continuous_video_max_slowdown", "visual_mode",
                "allow_paid_images", "max_images", "duration_seconds",
                "time_lapse", "audio_mode", "music_file", "music_credit", "review_required"):
        old_continuous.pop(key)
    old_continuous["all_ai_video_version"] = 1
    assert schedule._config_hash(job(continuous_video=True)) == hashlib.sha256(
        json.dumps(old_continuous, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert job().continuous_video_max_slowdown == 1.0
    assert schedule._config_hash(job(continuous_video=True)) != schedule._config_hash(
        job(continuous_video=True, continuous_video_max_slowdown=1.5)
    )
    for invalid in (0.9, float("inf"), float("nan"), True, "1.5"):
        with pytest.raises(ValidationError, match="continuous_video_max_slowdown"):
            job(continuous_video=True, continuous_video_max_slowdown=invalid)
    with pytest.raises(ValidationError, match="requires continuous_video"):
        job(continuous_video_max_slowdown=1.5)
    with pytest.raises(ValidationError):
        job(continuous_video="true")
    with pytest.raises(ValidationError, match="allow_paid_video"):
        job(continuous_video=True, allow_paid_video=False)
    with pytest.raises(ValidationError, match="continuous_video"):
        job(continuous_video=True, chart_mode="timed-overlay")
    with pytest.raises(ValidationError, match="continuous_video"):
        job(niche="world_history", motion=False, format="long", continuous_video=True,
            storyboard={"allow_paid_character_images": True, "max_character_images": 1})


def test_old_environment_slowdown_does_not_override_job(monkeypatch) -> None:
    monkeypatch.setenv("CONTINUOUS_VIDEO_MAX_SLOWDOWN", "1.5")
    assert job(continuous_video=True).continuous_video_max_slowdown == 1.0
    assert not hasattr(Settings(_env_file=None), "continuous_video_max_slowdown")


@pytest.mark.parametrize("story", [False, True])
@pytest.mark.parametrize(("video_format", "slowdown"), [("short", 1.0), ("long", 1.5)])
def test_scheduler_passes_continuous_video_to_pipeline(
    scheduler_setup, monkeypatch, story, video_format, slowdown,
) -> None:
    settings, publisher, data_pipeline, _, slot = scheduler_setup
    selected = job(
        format=video_format, continuous_video=True, max_video_clips=12,
        continuous_video_max_slowdown=slowdown,
    )
    data_pipeline.run.return_value["video"] = data_pipeline.run.return_value["short"]
    pipeline = data_pipeline
    if story:
        settings = settings.model_copy(update={"youtube_world_history_channel_id": "story-channel"})
        selected = job(
            niche="world_history", motion=False, format=video_format, continuous_video=True,
            max_video_clips=12, continuous_video_max_slowdown=slowdown,
        )
        pipeline = MagicMock()
        pipeline.run.return_value = dict(data_pipeline.run.return_value)
        monkeypatch.setattr(schedule.NicheFactory, "create", lambda *args: MagicMock(spec=schedule.StoryNiche))
        monkeypatch.setattr(schedule, "StoryPipeline", lambda *args: pipeline)

    schedule.run_slot(selected, slot, settings)
    schedule.run_slot(selected, slot, settings)

    expected = {"max_video_clips": 12, "continuous_video": True,
                "continuous_video_max_slowdown": slowdown}
    if not story:
        expected["ai_video"] = True
    pipeline.run.assert_called_once_with(video_format, **expected)
    publisher.create_video.assert_called_once()


def test_scheduled_continuous_video_checks_provider_before_slot(scheduler_setup) -> None:
    settings, publisher, pipeline, _, slot = scheduler_setup
    settings = settings.model_copy(update={"gemini_video_duration_seconds": 15})
    with pytest.raises(ValueError, match="continuous_video requires Gemini"):
        schedule.run_slot(job(continuous_video=True), slot, settings)
    pipeline.run.assert_not_called()
    publisher.create_video.assert_not_called()
    assert not state_path(settings, slot).exists()


def test_space_stories_require_explicit_paid_opt_in_and_safe_options() -> None:
    options = {"niche": "science_space", "space_stories": True, "motion": False}
    with pytest.raises(ValidationError, match="allow_paid_video"):
        job(**options, allow_paid_video=False)
    selected = job(**options, allow_paid_video=True)
    assert schedule._config_hash(selected) != schedule._config_hash(job(niche="science_space"))
    with pytest.raises(ValidationError, match="science_space"):
        job(niche="economics", space_stories=True, motion=False, allow_paid_video=True)
    assert job(**options, ai_video=True, allow_paid_video=True).ai_video
    assert job(**options, format="long", allow_paid_video=True).format == "long"
    with pytest.raises(ValidationError, match="allow_paid_video"):
        job(**options, format="long", allow_paid_video=False)
    with pytest.raises(ValidationError, match="motion: false"):
        job(niche="science_space", space_stories=True, motion=True, allow_paid_video=True)


@pytest.mark.parametrize("thumbnail", [False, True])
def test_video_only_defaults_change_legacy_slot_hash(thumbnail: bool) -> None:
    selected = job(thumbnail=thumbnail)
    excluded = {"ai_video", "chart_mode", "allow_paid_video", "max_video_clips", "space_stories", "storyboard", "visual_mode", "mixed_video_clips", "allow_paid_images", "max_images"}
    if not thumbnail:
        excluded.add("thumbnail")
    old_values = selected.model_dump(
        mode="json", exclude=excluded,
    )
    old_json = json.dumps(old_values, sort_keys=True, separators=(",", ":"))
    assert schedule._config_hash(selected) != hashlib.sha256(old_json.encode()).hexdigest()


def test_story_slot_hash_changes_for_video_only_migration() -> None:
    selected = job(niche="world_history", motion=False, allow_paid_video=True)
    old_values = selected.model_dump(
        mode="json", exclude={"ai_video", "chart_mode", "thumbnail", "max_video_clips", "space_stories", "storyboard", "visual_mode", "mixed_video_clips", "allow_paid_images", "max_images"},
    )
    old_json = json.dumps(old_values, sort_keys=True, separators=(",", ":"))
    assert schedule._config_hash(selected) != hashlib.sha256(old_json.encode()).hexdigest()
    assert schedule._config_hash(job(ai_video=True, allow_paid_video=True)) != schedule._config_hash(job())


@pytest.mark.parametrize(
    ("video_format", "dimensions"),
    [("short", (1920, 1080)), ("long", (720, 1280))],
)
@pytest.mark.parametrize("title", [
    "Housing costs and their changes across American communities over the past year",
    "W" * 100,
])
def test_generated_thumbnail_uses_highlight_and_fits_title(
    tmp_path, monkeypatch, video_format, dimensions, title,
) -> None:
    (tmp_path / "script_blueprint.json").write_text(json.dumps({
        "title": title, "hook": "A change", "scenes": [
            {"title": "First", "narration": "First."},
            {"title": "Highlight", "narration": "Highlight.", "is_short_highlight": True},
        ],
    }))
    charts = tmp_path / "charts"
    charts.mkdir()
    mpl_image.imsave(charts / "scene_01.png", np.zeros((10, 10, 3)))
    mpl_image.imsave(charts / "scene_02.png", np.ones((10, 10, 3)))
    original_save = Figure.savefig
    title_bounds = []

    def save(figure, *args, **kwargs):
        figure.canvas.draw()
        text = figure.texts[0]
        title_bounds.append((text.get_text(), text.get_window_extent()))
        return original_save(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", save)
    result = create_thumbnail(tmp_path, video_format)
    pixels = mpl_image.imread(result)
    assert pixels.shape[:2] == dimensions
    assert "".join(title_bounds[0][0].split()) == "".join(title.split())
    box = title_bounds[0][1]
    assert 0 <= box.x0 < box.x1 <= dimensions[1]
    assert 0 <= box.y0 < box.y1 <= dimensions[0]
    assert pixels[int(dimensions[0] * 0.62), dimensions[1] // 2, :3].min() > 0.9


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is required for video thumbnails")
@pytest.mark.parametrize(("video_format", "dimensions"), [("short", (1920, 1080)), ("long", (720, 1280))])
def test_generated_thumbnail_uses_rendered_video_frame(tmp_path, video_format, dimensions) -> None:
    (tmp_path / "script_blueprint.json").write_text(json.dumps({
        "title": "A story", "hook": "A change",
        "scenes": [{"title": "First", "narration": "First."}],
    }))
    video = tmp_path / "final.mp4"
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
        "color=c=red:s=64x64:r=10:d=2", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video),
    ], check=True)

    thumbnail = create_thumbnail(tmp_path, video_format, video_path=video)

    pixels = mpl_image.imread(thumbnail)
    assert pixels.shape[:2] == dimensions
    red, green, blue = pixels[int(dimensions[0] * 0.62), dimensions[1] // 2, :3]
    assert red > 0.9 and green < 0.1 and blue < 0.1


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is required for video thumbnails")
def test_invalid_video_thumbnail_reports_failure(tmp_path) -> None:
    (tmp_path / "script_blueprint.json").write_text(json.dumps({
        "title": "A story", "hook": "A change",
        "scenes": [{"title": "First", "narration": "First."}],
    }))
    video = tmp_path / "invalid.mp4"
    video.write_bytes(b"not a video")

    with pytest.raises(RuntimeError, match="Cannot extract a thumbnail frame"):
        create_thumbnail(tmp_path, "short", video_path=video)
    assert not (tmp_path / "thumbnail.png").exists()


def test_status_lists_configured_windows_in_eastern_and_india(tmp_path: Path) -> None:
    now = datetime.fromisoformat("2029-01-15T20:00:00+00:00")
    config = schedule.ScheduleConfig(jobs=[job(days=["mon"])])

    result = schedule.status_report(config, tmp_path, now, 7)
    slot = result["jobs"][0]["planned_slots"][0]

    assert slot["publish_local"] == "2029-01-15T18:00:00-05:00"
    assert slot["publish_india"] == "2029-01-16T04:30:00+05:30"
    assert slot["publish_utc"] == "2029-01-15T23:00:00+00:00"
    assert slot["start_window_opens_local"] == "2029-01-15T15:00:00-05:00"
    assert slot["start_window_opens_india"] == "2029-01-16T01:30:00+05:30"
    assert slot["start_window_opens_utc"] == "2029-01-15T20:00:00+00:00"
    assert slot["start_window_closes_utc"] == "2029-01-15T22:30:00+00:00"
    assert slot["start_window"] == "open"
    assert result["summary"]["open_start_windows"] == 1
    assert not list(tmp_path.iterdir())
    closing = datetime.fromisoformat("2029-01-15T22:30:00+00:00")
    assert schedule.due_slot(config.jobs[0], closing) is not None
    assert schedule.status_report(config, tmp_path, closing, 1)["jobs"][0]["planned_slots"][0]["start_window"] == "open"


def test_status_shows_invalid_dst_slot_without_hiding_other_dates(tmp_path: Path) -> None:
    config = schedule.ScheduleConfig(jobs=[job(time="02:30", days=["sun", "mon"])])
    now = datetime.fromisoformat("2029-03-10T12:00:00+00:00")
    slots = schedule.status_report(config, tmp_path, now, 3)["jobs"][0]["planned_slots"]
    assert "does not exist" in slots[0]["error"]
    assert slots[1]["publish_local"].startswith("2029-03-12T02:30")


def test_status_includes_last_local_date_across_spring_transition(tmp_path: Path) -> None:
    config = schedule.ScheduleConfig(jobs=[job(time="00:00")])
    now = datetime.fromisoformat("2029-03-11T04:30:00+00:00")
    slots = schedule.status_report(config, tmp_path, now, 1)["jobs"][0]["planned_slots"]
    assert [slot["publish_local"] for slot in slots] == [
        "2029-03-11T00:00:00-05:00", "2029-03-12T00:00:00-04:00",
    ]


def test_status_keeps_recorded_schedule_separate_from_changed_config(tmp_path: Path) -> None:
    now = datetime.fromisoformat("2029-01-15T20:00:00+00:00")
    directory = tmp_path / "scheduled_uploads" / "economics_short"
    directory.mkdir(parents=True)
    state = schedule.SlotState(
        job_id="economics_short", niche="economics", channel_id="channel-one",
        config_hash="old", stage="scheduled", video_id="video-one",
        publish_at=datetime.fromisoformat("2029-01-15T22:00:00+00:00"),
    )
    schedule._write_state(directory / "2029-01-15.json", state)
    result = schedule.status_report(schedule.ScheduleConfig(jobs=[job()]), tmp_path, now, 1)
    entry = result["jobs"][0]
    assert entry["planned_slots"][0]["publish_utc"] == "2029-01-15T23:00:00+00:00"
    assert entry["local_records"][0]["publish_utc"] == "2029-01-15T22:00:00+00:00"
    assert result["summary"]["local_records_by_stage"] == {"scheduled": 1}


def test_status_reports_stale_and_unlocked_progress_without_an_eta(tmp_path: Path) -> None:
    now = datetime.now(UTC)
    directory = tmp_path / "scheduled_uploads" / "economics_short"
    directory.mkdir(parents=True)
    state = schedule.SlotState(
        job_id="economics_short", niche="economics", channel_id="channel-one",
        config_hash="test", stage="uploading", publish_at=now + timedelta(hours=2),
        upload_progress=schedule.UploadProgress(
            fraction=0.5, eta_seconds=42, observed_at=now - timedelta(seconds=61),
        ),
    )
    schedule._write_state(directory / "slot.json", state)
    config = schedule.ScheduleConfig(jobs=[job(enabled=False)])
    with (directory / "job.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        entry = schedule.status_report(config, tmp_path, now, 1)["jobs"][0]
        assert entry["job_lock_held"] is True
        assert entry["local_records"][0]["upload_progress"]["current"] is False
        assert entry["local_records"][0]["upload_progress"]["estimated_transfer_seconds_remaining"] is None
        fcntl.flock(lock, fcntl.LOCK_UN)
    state.upload_progress.observed_at = now
    schedule._write_state(directory / "slot.json", state)
    entry = schedule.status_report(config, tmp_path, now, 1)["jobs"][0]
    assert entry["job_lock_held"] is False
    assert entry["local_records"][0]["upload_progress"]["estimated_transfer_seconds_remaining"] is None


def test_status_preserves_unfinished_records_for_removed_jobs(tmp_path: Path) -> None:
    now = datetime.now(UTC)
    directory = tmp_path / "scheduled_uploads" / "old_job"
    directory.mkdir(parents=True)
    state = schedule.SlotState(
        job_id="old_job", niche="economics", channel_id="channel-one",
        config_hash="test", stage="uploading", publish_at=now - timedelta(days=1),
    )
    schedule._write_state(directory / "slot.json", state)
    report = schedule.status_report(schedule.ScheduleConfig(jobs=[]), tmp_path, now, 7)
    assert report["jobs"][0]["configured"] is False
    assert report["jobs"][0]["local_records"][0]["upload_progress"] is None


def test_dry_run_reports_due_job_without_running_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog) -> None:
    local = (datetime.now(UTC) + timedelta(minutes=90)).astimezone(schedule.ZoneInfo("America/New_York"))
    config = tmp_path / "schedule.yaml"
    config.write_text(json.dumps({"jobs": [job(
        days=[schedule.WEEKDAYS[local.weekday()]], time=local.strftime("%H:%M"),
    ).model_dump()]}))
    run_slot = MagicMock()
    settings = MagicMock(return_value=object())
    monkeypatch.setattr(schedule_cli, "Settings", settings)
    monkeypatch.setenv("DATAVIZ_ENV_FILE", str(tmp_path / "runtime.env"))
    monkeypatch.setattr(schedule, "run_slot", run_slot)
    monkeypatch.setattr("sys.argv", ["cli.schedule", "--config", str(config), "--dry-run"])

    with caplog.at_level("INFO"):
        assert schedule_cli.main() == 0
    assert "Due job economics_short" in caplog.text
    settings.assert_called_once_with(_env_file=str(tmp_path / "runtime.env"))
    run_slot.assert_not_called()


def test_scheduler_reloads_runtime_settings_between_checks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    local = (datetime.now(UTC) + timedelta(minutes=90)).astimezone(schedule.ZoneInfo("America/New_York"))
    config = tmp_path / "schedule.yaml"
    config.write_text(json.dumps({"jobs": [job(
        days=[schedule.WEEKDAYS[local.weekday()]], time=local.strftime("%H:%M"),
    ).model_dump()]}))
    runtime = tmp_path / "runtime.env"
    runtime.write_text("DEFAULT_VOICE=first\n")
    seen = []
    monkeypatch.setenv("DATAVIZ_ENV_FILE", str(runtime))
    monkeypatch.delenv("DEFAULT_VOICE", raising=False)
    monkeypatch.delenv("default_voice", raising=False)
    monkeypatch.setattr("sys.argv", ["cli.schedule", "--config", str(config)])
    monkeypatch.setattr(schedule, "run_slot", lambda selected, slot, settings: seen.append(settings.default_voice))

    assert schedule_cli.main() == 0
    runtime.write_text("DEFAULT_VOICE=second\n")
    assert schedule_cli.main() == 0
    assert seen == ["first", "second"]


def test_noninteractive_authorization_does_not_open_browser(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None, youtube_economics_channel_id="channel-one",
        youtube_token_dir=tmp_path, youtube_client_secrets_file=tmp_path / "missing.json",
    )
    with pytest.raises(RuntimeError, match="interactively first"):
        YouTubePublisher.authorize(settings, "economics", allow_interactive=False)


@pytest.fixture
def scheduler_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    settings = Settings(
        _env_file=None, state_dir=tmp_path / "state",
        gemini_api_key="test-key", fred_api_key="test-key",
        youtube_economics_channel_id="channel-one",
    )
    video = tmp_path / "run" / "final_short.mp4"
    video.parent.mkdir()
    video.write_bytes(b"fixture video")
    (video.parent / "subtitles.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nHello\n")
    publisher = MagicMock()
    publisher.create_video.return_value = {"id": "video-one"}
    publisher.get_video.return_value = {"status": {"privacyStatus": "private"}}
    pipeline = MagicMock()
    pipeline.run.return_value = {"short": video}
    authorize = MagicMock(return_value=publisher)
    monkeypatch.setattr(schedule.YouTubePublisher, "authorize", authorize)
    monkeypatch.setattr(schedule.NicheFactory, "create", lambda *args: object())
    monkeypatch.setattr(schedule, "VideoPipeline", lambda *args: pipeline)
    monkeypatch.setattr(schedule, "_run_metadata", lambda *args: ("Title", "Sources"))
    monkeypatch.setattr(schedule, "VideoValidator", MagicMock())
    monkeypatch.setattr(schedule, "VisualQualityGate", MagicMock())
    slot = (datetime.now(UTC) + timedelta(hours=2)).replace(microsecond=0)

    def update(video_id, *, publish_at):
        publisher.get_video.return_value = {
            "status": {"privacyStatus": "private", "publishAt": publish_at.isoformat()}
        }
        return {"id": video_id}

    publisher.update_video.side_effect = update
    return settings, publisher, pipeline, authorize, slot


def state_path(settings: Settings, slot: datetime) -> Path:
    day = slot.astimezone(schedule.ZoneInfo("America/New_York")).date()
    return settings.state_dir / "scheduled_uploads" / "economics_short" / f"{day}.json"


@pytest.mark.skipif(not shutil.which("ffprobe"), reason="ffprobe required")
def test_scheduled_time_lapse_waits_for_review_and_credits_music(scheduler_setup, monkeypatch):
    settings, publisher, data_pipeline, _, slot = scheduler_setup
    slot = slot.replace(second=0)
    settings = settings.model_copy(update={"youtube_city_time_machine_channel_id": "channel-one"})
    pipeline = MagicMock()
    pipeline.run.return_value = {"short": data_pipeline.run.return_value["short"]}
    monkeypatch.setattr(schedule.NicheFactory, "create", lambda *args: MagicMock(spec=schedule.StoryNiche))
    monkeypatch.setattr(schedule, "StoryPipeline", lambda *args: pipeline)
    music = Path(__file__).resolve().parents[1] / "assets/music/morning-kevin-macleod.mp3"
    credit = "Morning by Kevin MacLeod, CC BY 4.0; trimmed, faded and mixed."
    selected = job(
        niche="city_time_machine", motion=False, continuous_video=True, time_lapse=True,
        review_required=True, duration_seconds=60, audio_mode="music",
        music_file=music, music_credit=credit, max_video_clips=12,
        time=slot.astimezone(schedule.ZoneInfo("America/New_York")).strftime("%H:%M"),
    )
    schedule.run_slot(selected, slot, settings)
    schedule.run_slot(selected, slot, settings)
    state = schedule.SlotState.model_validate_json(state_path(settings, slot).read_text())
    assert state.stage == "awaiting_review"
    assert state.review_approved_at is None
    assert credit in publisher.create_video.call_args.args[1].description
    publisher.create_video.assert_called_once()
    publisher.update_video.assert_not_called()
    pipeline.run.assert_called_once_with(
        "short", max_video_clips=12, allow_paid_video=True, short_duration=60,
        continuous_video=True, continuous_video_max_slowdown=1.0,
        time_lapse=True, audio_mode="music", music_file=music,
    )

    day = slot.astimezone(schedule.ZoneInfo(selected.timezone)).date()
    schedule.ScheduledReview(selected, settings).approve(day)
    state = schedule.SlotState.model_validate_json(state_path(settings, slot).read_text())
    assert state.stage == "scheduled" and state.review_approved_at is not None
    publisher.create_video.assert_called_once()
    publisher.update_video.assert_called_once_with("video-one", publish_at=slot)
    with pytest.raises(ValueError, match="not awaiting approval"):
        schedule.ScheduledReview(selected, settings).approve(day)


def test_review_gate_does_not_schedule_without_recorded_approval(scheduler_setup):
    settings, publisher, pipeline, _, slot = scheduler_setup
    selected = job(review_required=True)
    schedule.run_slot(selected, slot, settings)
    path = state_path(settings, slot)
    state = schedule.SlotState.model_validate_json(path.read_text())
    state.stage = "uploaded"
    schedule._write_state(path, state)
    with pytest.raises(RuntimeError, match="Explicit review approval"):
        schedule.run_slot(selected, slot, settings)
    publisher.update_video.assert_not_called()
    pipeline.run.assert_called_once()


def test_approval_rejects_changed_config_and_reconciles_interrupted_approval(scheduler_setup, monkeypatch):
    settings, publisher, pipeline, _, slot = scheduler_setup
    slot = slot.replace(second=0)
    selected = job(review_required=True, time=slot.astimezone(schedule.ZoneInfo("America/New_York")).strftime("%H:%M"))
    schedule.run_slot(selected, slot, settings)
    day = slot.astimezone(schedule.ZoneInfo(selected.timezone)).date()
    with pytest.raises(ValueError, match="configuration changed"):
        schedule.ScheduledReview(selected.model_copy(update={"tags": ["changed"]}), settings).approve(day)
    publisher.update_video.assert_not_called()
    path = state_path(settings, slot)
    state = schedule.SlotState.model_validate_json(path.read_text())
    state.publish_at = slot + timedelta(seconds=30)
    schedule._write_state(path, state)
    with pytest.raises(ValueError, match="publication time is invalid"):
        schedule.ScheduledReview(selected, settings).approve(day)
    state.publish_at = slot
    schedule._write_state(path, state)
    with monkeypatch.context() as context:
        context.setattr(schedule, "run_slot", MagicMock(side_effect=RuntimeError("interrupted")))
        with pytest.raises(RuntimeError, match="interrupted"):
            schedule.ScheduledReview(selected, settings).approve(day)
    state = schedule.SlotState.model_validate_json(state_path(settings, slot).read_text())
    assert state.stage == "uploaded" and state.review_approved_at is not None
    schedule.reconcile_pending_schedules(selected, settings, datetime.now(UTC))
    assert schedule.SlotState.model_validate_json(state_path(settings, slot).read_text()).stage == "scheduled"
    publisher.update_video.assert_called_once()
    pipeline.run.assert_called_once()


def test_review_approval_leaves_expired_slot_private(scheduler_setup, monkeypatch):
    settings, publisher, _, _, slot = scheduler_setup
    slot = slot.replace(second=0)
    selected = job(review_required=True, time=slot.astimezone(schedule.ZoneInfo("America/New_York")).strftime("%H:%M"))
    schedule.run_slot(selected, slot, settings)
    path = state_path(settings, slot)

    class ExpiredClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return slot.astimezone(tz) if tz else slot.replace(tzinfo=None)

    monkeypatch.setattr(schedule, "datetime", ExpiredClock)
    day = slot.astimezone(schedule.ZoneInfo(selected.timezone)).date()
    with pytest.raises(ValueError, match="too close"):
        schedule.ScheduledReview(selected, settings).approve(day)
    assert schedule.SlotState.model_validate_json(path.read_text()).stage == "awaiting_review"
    publisher.update_video.assert_not_called()


def test_approval_cli_requires_explicit_confirmation(tmp_path, monkeypatch):
    config = tmp_path / "schedule.yaml"
    config.write_text(json.dumps({"jobs": [job(review_required=True).model_dump(mode="json")]}))
    review = MagicMock()
    constructor = MagicMock(return_value=review)
    monkeypatch.setattr(schedule, "ScheduledReview", constructor)
    monkeypatch.setattr(schedule_cli, "Settings", lambda **kwargs: Settings(_env_file=None))
    args = [
        "cli.schedule", "--config", str(config), "--approve-job", "economics_short",
        "--approve-date", "2030-01-02",
    ]
    monkeypatch.setattr("sys.argv", args)
    with pytest.raises(SystemExit):
        schedule_cli.main()
    constructor.assert_not_called()
    monkeypatch.setattr("sys.argv", [*args, "--confirm-approval"])
    assert schedule_cli.main() == 0
    assert constructor.call_args.args[0].id == "economics_short"
    assert review.approve.call_args.args[0].isoformat() == "2030-01-02"


def test_music_preflight_stops_before_generation_for_missing_file(scheduler_setup, monkeypatch, tmp_path):
    settings, publisher, pipeline, _, slot = scheduler_setup
    settings = settings.model_copy(update={"youtube_city_time_machine_channel_id": "channel-one"})
    selected = job(
        niche="city_time_machine", motion=False, continuous_video=True, time_lapse=True,
        review_required=True, duration_seconds=60, audio_mode="music",
        music_file=tmp_path / "missing.mp3", music_credit="Artist and license",
    )
    with pytest.raises(ValueError, match="Music file does not exist"):
        schedule.run_slot(selected, slot, settings)
    pipeline.run.assert_not_called()
    publisher.create_video.assert_not_called()
    assert not state_path(settings, slot).exists()


def test_schedules_private_upload_once(scheduler_setup) -> None:
    settings, publisher, pipeline, authorize, slot = scheduler_setup
    selected_job = job(captions="draft", tags=["economics"])

    schedule.run_slot(selected_job, slot, settings)
    schedule.run_slot(selected_job, slot, settings)

    pipeline.run.assert_called_once_with("short", ai_video=True, max_video_clips=6)
    authorize.assert_called_once_with(settings, "economics", allow_interactive=False)
    publisher.create_video.assert_called_once()
    schedule.VideoValidator.return_value.validate.assert_called_once_with(pipeline.run.return_value["short"])
    assert publisher.create_video.call_args.args[1].privacy == "private"
    assert "#Economics" in publisher.create_video.call_args.args[1].description
    assert publisher.create_video.call_args.args[1].synthetic_media is True
    publisher.upload_captions.assert_called_once()
    publisher.set_thumbnail.assert_not_called()
    assert publisher.upload_captions.call_args.kwargs["draft"] is True
    publisher.update_video.assert_called_once_with("video-one", publish_at=slot)
    saved = json.loads(state_path(settings, slot).read_text())
    assert saved["stage"] == "scheduled"
    assert saved["notification_events"] == []


def test_scheduler_uses_configured_niche_category(scheduler_setup, monkeypatch) -> None:
    settings, publisher, _, _, slot = scheduler_setup
    categories = MagicMock()
    categories.category_for.return_value = "22"
    monkeypatch.setattr(schedule, "YouTubeCategories", lambda: categories)
    schedule.run_slot(job(), slot, settings)
    assert publisher.create_video.call_args.args[1].category_id == "22"
    categories.category_for.assert_called_once_with("economics")


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
def test_invalid_video_stops_before_upload_and_is_not_regenerated(scheduler_setup, monkeypatch) -> None:
    settings, publisher, pipeline, _, slot = scheduler_setup
    monkeypatch.setattr(schedule, "VideoValidator", VideoValidator)
    settings = settings.model_copy(update={"notifications_enabled": True})

    with pytest.raises(ValueError, match="Cannot inspect video"):
        schedule.run_slot(job(), slot, settings)
    with pytest.raises(RuntimeError, match="pre-upload validation or preparation stopped"):
        schedule.run_slot(job(), slot, settings)

    state = schedule.SlotState.model_validate_json(state_path(settings, slot).read_text())
    assert state.stage == "validating"
    assert state.video_path == str(pipeline.run.return_value["short"].resolve())
    assert [(event.kind, event.stage) for event in state.notification_events] == [
        ("job_failed", "validating"),
    ]
    pipeline.run.assert_called_once()
    publisher.create_video.assert_not_called()
    publisher.update_video.assert_not_called()


def test_continuous_quality_failure_stops_before_upload(scheduler_setup) -> None:
    settings, publisher, pipeline, _, slot = scheduler_setup
    schedule.VisualQualityGate.return_value.validate.side_effect = ValueError("quality failure")
    selected = job(continuous_video=True)
    with pytest.raises(ValueError, match="quality failure"):
        schedule.run_slot(selected, slot, settings)
    with pytest.raises(RuntimeError, match="pre-upload validation"):
        schedule.run_slot(selected, slot, settings)
    assert schedule.SlotState.model_validate_json(state_path(settings, slot).read_text()).stage == "validating"
    pipeline.run.assert_called_once()
    publisher.create_video.assert_not_called()


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
def test_scheduled_upload_validates_real_video_before_upload(scheduler_setup, monkeypatch) -> None:
    settings, publisher, pipeline, _, slot = scheduler_setup
    video = pipeline.run.return_value["short"]
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-y",
        "-f", "lavfi", "-i", "color=red:s=64x64:r=10:d=1",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(video),
    ], check=True)

    def validate_before_upload(path):
        publisher.create_video.assert_not_called()
        state = schedule.SlotState.model_validate_json(state_path(settings, slot).read_text())
        assert state.stage == "validating"
        assert state.video_path == str(video.resolve())
        VideoValidator().validate(path)

    validator = MagicMock(spec=VideoValidator)
    validator.validate.side_effect = validate_before_upload
    monkeypatch.setattr(schedule, "VideoValidator", lambda: validator)
    schedule.run_slot(job(), slot, settings)
    publisher.create_video.assert_called_once()
    publisher.update_video.assert_called_once()


def test_notification_events_follow_confirmed_transitions(scheduler_setup) -> None:
    settings, publisher, _, _, slot = scheduler_setup
    settings = settings.model_copy(update={"notifications_enabled": True})
    schedule.run_slot(job(), slot, settings)
    schedule.run_slot(job(), slot, settings)
    state = schedule.SlotState.model_validate_json(state_path(settings, slot).read_text())
    assert [(event.kind, event.stage, event.video_id) for event in state.notification_events] == [
        ("uploaded", "uploaded", "video-one"), ("scheduled", "scheduled", "video-one"),
    ]
    publisher.create_video.assert_called_once()


def test_failure_notification_preserves_uncertain_upload_and_does_not_retry(scheduler_setup) -> None:
    settings, publisher, _, _, slot = scheduler_setup
    settings = settings.model_copy(update={"notifications_enabled": True})
    publisher.create_video.side_effect = ConnectionError("response lost")
    for error in (ConnectionError, RuntimeError):
        with pytest.raises(error):
            schedule.run_slot(job(), slot, settings)
    state = schedule.SlotState.model_validate_json(state_path(settings, slot).read_text())
    assert state.stage == "uploading"
    assert [(event.kind, event.stage) for event in state.notification_events] == [("job_failed", "uploading")]
    publisher.create_video.assert_called_once()


def test_failure_notification_write_error_preserves_original_failure(scheduler_setup, monkeypatch, caplog) -> None:
    settings, publisher, _, _, slot = scheduler_setup
    settings = settings.model_copy(update={"notifications_enabled": True})
    publisher.create_video.side_effect = ConnectionError("response lost")
    write_state = schedule._write_state

    def fail_notification_write(path, state):
        if any(event.kind == "job_failed" for event in state.notification_events):
            raise OSError("disk error")
        write_state(path, state)

    monkeypatch.setattr(schedule, "_write_state", fail_notification_write)
    with pytest.raises(ConnectionError, match="response lost"):
        schedule.run_slot(job(), slot, settings)
    state = schedule.SlotState.model_validate_json(state_path(settings, slot).read_text())
    assert state.stage == "uploading"
    assert "Could not save failure notification" in caplog.text
    publisher.create_video.assert_called_once()


def test_reconciled_schedule_records_confirmation_after_failure(scheduler_setup) -> None:
    settings, publisher, _, _, slot = scheduler_setup
    settings = settings.model_copy(update={"notifications_enabled": True})

    def lost_response(video_id, *, publish_at):
        publisher.get_video.return_value = {"status": {
            "privacyStatus": "private", "publishAt": publish_at.isoformat(),
        }}
        raise ConnectionError("response lost")

    publisher.update_video.side_effect = lost_response
    with pytest.raises(ConnectionError):
        schedule.run_slot(job(), slot, settings)
    schedule.run_slot(job(), slot, settings)
    state = schedule.SlotState.model_validate_json(state_path(settings, slot).read_text())
    assert [event.kind for event in state.notification_events] == ["uploaded", "job_failed", "scheduled"]
    publisher.create_video.assert_called_once()
    publisher.update_video.assert_called_once()


@pytest.mark.parametrize("niche", ["economics", "tech_sec", "science_space"])
@pytest.mark.parametrize("video_format", ["short", "long"])
def test_schedules_data_ai_video(scheduler_setup, monkeypatch, niche, video_format) -> None:
    settings, publisher, pipeline, authorize, slot = scheduler_setup
    settings = settings.model_copy(update={
        "youtube_tech_sec_channel_id": "tech-channel",
        "youtube_science_space_channel_id": "science-channel",
        "sec_user_agent": "Example contact@example.org",
    })
    pipeline.run.return_value["video"] = pipeline.run.return_value["short"]
    require_video_key = MagicMock(return_value="test-video-key")
    monkeypatch.setattr(Settings, "require_gemini_video_api_key", require_video_key)
    selected_job = job(
        niche=niche, format=video_format, ai_video=True, allow_paid_video=True, max_video_clips=8,
    )

    schedule.run_slot(selected_job, slot, settings)
    schedule.run_slot(selected_job, slot, settings)

    require_video_key.assert_called_once_with()
    pipeline.run.assert_called_once_with(video_format, ai_video=True, max_video_clips=8)
    authorize.assert_called_once_with(settings, niche, allow_interactive=False)
    publisher.create_video.assert_called_once()
    metadata = publisher.create_video.call_args.args[1]
    assert metadata.privacy == "private"
    assert metadata.synthetic_media is True
    assert metadata.category_id == ("27" if niche == "economics" else "28")
    publisher.set_thumbnail.assert_not_called()
    publisher.update_video.assert_called_once_with("video-one", publish_at=slot)


@pytest.mark.parametrize("mode", ["ai-generated", "timed-overlay"])
@pytest.mark.parametrize("video_format", ["short", "long"])
def test_schedules_selected_paid_chart_mode(scheduler_setup, monkeypatch, mode, video_format) -> None:
    settings, publisher, pipeline, _, slot = scheduler_setup
    max_clips = 6 if video_format == "short" else 30
    if video_format == "long":
        video = pipeline.run.return_value["short"].with_name("final_longform.mp4")
        video.write_bytes(b"long video")
        pipeline.run.return_value["video"] = video
    monkeypatch.setattr(Settings, "require_gemini_video_api_key", lambda self: "test-key")
    schedule.run_slot(
        job(format=video_format, ai_video=True, chart_mode=mode, allow_paid_video=True, max_video_clips=max_clips),
        slot, settings,
    )
    pipeline.run.assert_called_once_with(
        video_format, ai_video=True, max_video_clips=max_clips, chart_mode=mode,
    )
    assert publisher.create_video.call_args.args[0] == pipeline.run.return_value[
        "short" if video_format == "short" else "video"
    ]
    assert publisher.create_video.call_args.args[1].synthetic_media is True


def test_data_ai_video_missing_credentials_does_not_start(scheduler_setup, monkeypatch) -> None:
    settings, publisher, pipeline, _, slot = scheduler_setup
    require_video_key = MagicMock(side_effect=ValueError("video credentials unavailable"))
    monkeypatch.setattr(Settings, "require_gemini_video_api_key", require_video_key)

    with pytest.raises(ValueError, match="video credentials unavailable"):
        schedule.run_slot(job(ai_video=True, allow_paid_video=True), slot, settings)

    assert not state_path(settings, slot).exists()
    pipeline.run.assert_not_called()
    publisher.create_video.assert_not_called()


def test_direct_scheduler_call_without_paid_permission_does_not_generate(scheduler_setup):
    settings, publisher, pipeline, _, slot = scheduler_setup
    with pytest.raises(ValueError, match="allow_paid_video"):
        schedule.run_slot(job(enabled=False, allow_paid_video=False), slot, settings)
    assert not state_path(settings, slot).exists()
    pipeline.run.assert_not_called()
    publisher.create_video.assert_not_called()


def test_data_ai_video_uncertain_upload_is_not_retried(scheduler_setup, monkeypatch) -> None:
    settings, publisher, pipeline, _, slot = scheduler_setup
    monkeypatch.setattr(Settings, "require_gemini_video_api_key", MagicMock(return_value="test-key"))
    publisher.create_video.side_effect = RuntimeError("upload response lost")
    selected_job = job(ai_video=True, allow_paid_video=True)

    with pytest.raises(RuntimeError, match="upload response lost"):
        schedule.run_slot(selected_job, slot, settings)
    with pytest.raises(RuntimeError, match="uploading outcome is uncertain"):
        schedule.run_slot(selected_job, slot, settings)

    pipeline.run.assert_called_once()
    publisher.create_video.assert_called_once()
    publisher.update_video.assert_not_called()


def test_data_ai_video_uncertain_generation_is_not_retried(scheduler_setup, monkeypatch) -> None:
    settings, publisher, pipeline, _, slot = scheduler_setup
    monkeypatch.setattr(Settings, "require_gemini_video_api_key", MagicMock(return_value="test-key"))
    pipeline.run.side_effect = RuntimeError("video response lost")
    selected_job = job(ai_video=True, allow_paid_video=True)

    with pytest.raises(RuntimeError, match="video response lost"):
        schedule.run_slot(selected_job, slot, settings)
    with pytest.raises(RuntimeError, match="generating outcome is uncertain"):
        schedule.run_slot(selected_job, slot, settings)

    pipeline.run.assert_called_once()
    publisher.create_video.assert_not_called()


@pytest.mark.parametrize("video_format", ["short", "long"])
@pytest.mark.parametrize("upload_fails", [False, True])
def test_schedules_story_with_paid_opt_in(scheduler_setup, monkeypatch, upload_fails, video_format) -> None:
    settings, publisher, data_pipeline, _, slot = scheduler_setup
    settings = settings.model_copy(update={"youtube_world_history_channel_id": "story-channel"})
    story_niche = MagicMock(spec=schedule.StoryNiche)
    story_pipeline = MagicMock()
    long_video = data_pipeline.run.return_value["short"].with_name("final_longform.mp4")
    long_video.write_bytes(b"long video")
    story_pipeline.run.return_value = {"short": data_pipeline.run.return_value["short"], "video": long_video}
    story_constructor = MagicMock(return_value=story_pipeline)
    require_video_key = MagicMock(return_value="test-video-key")
    monkeypatch.setattr(schedule.NicheFactory, "create", lambda *args: story_niche)
    monkeypatch.setattr(schedule, "StoryPipeline", story_constructor)
    monkeypatch.setattr(Settings, "require_gemini_video_api_key", require_video_key)
    selected_job = job(
        niche="world_history", motion=False, format=video_format, allow_paid_video=True, max_video_clips=30,
    )
    if upload_fails:
        publisher.create_video.side_effect = RuntimeError("upload response lost")
        with pytest.raises(RuntimeError, match="upload response lost"):
            schedule.run_slot(selected_job, slot, settings)
        with pytest.raises(RuntimeError, match="uploading outcome is uncertain"):
            schedule.run_slot(selected_job, slot, settings)
        publisher.update_video.assert_not_called()
    else:
        schedule.run_slot(selected_job, slot, settings)
        schedule.run_slot(selected_job, slot, settings)
        publisher.update_video.assert_called_once_with("video-one", publish_at=slot)

    require_video_key.assert_called_once_with()
    story_constructor.assert_called_once()
    story_pipeline.run.assert_called_once_with(video_format, max_video_clips=30)
    data_pipeline.run.assert_not_called()
    publisher.create_video.assert_called_once()
    assert publisher.create_video.call_args.args[0].name == (
        "final_short.mp4" if video_format == "short" else "final_longform.mp4"
    )
    metadata = publisher.create_video.call_args.args[1]
    assert metadata.privacy == "private"
    assert metadata.synthetic_media is True
    assert metadata.category_id == "27"


def test_schedules_storyboard_without_intermediate_approval(scheduler_setup, monkeypatch) -> None:
    settings, publisher, data_pipeline, _, slot = scheduler_setup
    settings = settings.model_copy(update={"youtube_world_history_channel_id": "story-channel"})
    long_video = data_pipeline.run.return_value["short"].with_name("final_longform.mp4")
    long_video.write_bytes(b"long video")
    pipeline = MagicMock()
    pipeline.run.return_value = {"video": long_video}
    monkeypatch.setattr(schedule.NicheFactory, "create", lambda *args: MagicMock(spec=schedule.StoryNiche))
    monkeypatch.setattr(schedule, "AutomatedStoryboardPipeline", lambda *args: pipeline)
    require_video = MagicMock(return_value="test-video-key")
    monkeypatch.setattr(Settings, "require_gemini_video_api_key", require_video)
    selected = job(
        niche="world_history", motion=False, format="long", allow_paid_video=True,
        storyboard={"allow_paid_character_images": True, "max_character_images": 2}, max_video_clips=120,
    )
    schedule.run_slot(selected, slot, settings)
    schedule.run_slot(selected, slot, settings)
    pipeline.run.assert_called_once_with(max_video_clips=120, max_character_images=2, allow_character_images=True)
    require_video.assert_called_once()
    assert publisher.create_video.call_args.args[1].synthetic_media is True
    publisher.update_video.assert_called_once_with("video-one", publish_at=slot)


def test_direct_storyboard_scheduler_requires_character_image_permission(scheduler_setup, monkeypatch):
    settings, publisher, _, _, slot = scheduler_setup
    settings = settings.model_copy(update={"youtube_world_history_channel_id": "story-channel"})
    pipeline = MagicMock()
    monkeypatch.setattr(schedule, "AutomatedStoryboardPipeline", pipeline)
    selected = job(niche="world_history", motion=False, format="long", enabled=False,
                   storyboard={}, allow_paid_video=True)
    with pytest.raises(ValueError, match="allow_paid_character_images"):
        schedule.run_slot(selected, slot, settings)
    pipeline.assert_not_called()
    publisher.create_video.assert_not_called()
    assert not state_path(settings, slot).exists()


def test_schedules_story_shorts_as_generated_video(scheduler_setup, monkeypatch):
    settings, publisher, data_pipeline, _, slot = scheduler_setup
    settings = settings.model_copy(update={"youtube_engineering_channel_id": "engineering-channel"})
    pipeline = MagicMock()
    pipeline.run.return_value = {"short": data_pipeline.run.return_value["short"]}
    constructor = MagicMock(return_value=pipeline)
    monkeypatch.setattr(schedule.NicheFactory, "create", lambda *args: MagicMock(spec=schedule.StoryNiche))
    monkeypatch.setattr(schedule, "StoryPipeline", constructor)
    require_video = MagicMock(return_value="test-video-key")
    monkeypatch.setattr(Settings, "require_gemini_video_api_key", require_video)
    selected = job(niche="engineering", motion=False, allow_paid_video=True)
    schedule.run_slot(selected, slot, settings)
    pipeline.run.assert_called_once_with("short", max_video_clips=6)
    require_video.assert_called_once()
    assert constructor.call_args.args[1].video_motion is False
    publisher.update_video.assert_called_once_with("video-one", publish_at=slot)


def test_schedules_food_history_with_generated_video(scheduler_setup, monkeypatch):
    settings, publisher, data_pipeline, authorize, slot = scheduler_setup
    settings = settings.model_copy(update={"youtube_food_history_channel_id": "food-channel"})
    pipeline = MagicMock()
    pipeline.run.return_value = {"short": data_pipeline.run.return_value["short"]}
    monkeypatch.setattr(schedule.NicheFactory, "create", lambda *args: MagicMock(spec=schedule.StoryNiche))
    monkeypatch.setattr(schedule, "StoryPipeline", lambda *args: pipeline)
    monkeypatch.setattr(Settings, "require_gemini_video_api_key", MagicMock(return_value="test-video-key"))
    selected = job(niche="food_history", motion=False, allow_paid_video=True)
    schedule.run_slot(selected, slot, settings)
    pipeline.run.assert_called_once_with("short", max_video_clips=6)
    authorize.assert_called_once_with(settings, "food_history", allow_interactive=False)
    assert publisher.create_video.call_args.args[1].synthetic_media is True


def test_schedules_image_story_without_requiring_video_key(scheduler_setup, monkeypatch):
    settings, publisher, data_pipeline, _, slot = scheduler_setup
    settings = settings.model_copy(update={"youtube_world_history_channel_id": "story-channel"})
    pipeline = MagicMock()
    pipeline.run.return_value = {"short": data_pipeline.run.return_value["short"]}
    monkeypatch.setattr(schedule.NicheFactory, "create", lambda *args: MagicMock(spec=schedule.StoryNiche))
    monkeypatch.setattr(schedule, "StoryPipeline", lambda *args: pipeline)
    require_video = MagicMock(side_effect=AssertionError("video key is not required"))
    monkeypatch.setattr(Settings, "require_gemini_video_api_key", require_video)
    selected = job(
        niche="world_history", visual_mode="images", allow_paid_video=False,
        allow_paid_images=True, max_images=6, motion=True,
    )
    schedule.run_slot(selected, slot, settings)
    pipeline.run.assert_called_once_with(
        "short", max_video_clips=6, visual_mode="images", allow_paid_images=True, max_images=6,
    )
    require_video.assert_not_called()
    assert publisher.create_video.call_args.args[1].synthetic_media is True


def test_schedules_hybrid_story_with_duration_and_both_consents(scheduler_setup, monkeypatch):
    settings, publisher, data_pipeline, _, slot = scheduler_setup
    settings = settings.model_copy(update={"youtube_world_history_channel_id": "story-channel"})
    pipeline = MagicMock()
    pipeline.run.return_value = {"short": data_pipeline.run.return_value["short"]}
    monkeypatch.setattr(schedule.NicheFactory, "create", lambda *args: MagicMock(spec=schedule.StoryNiche))
    monkeypatch.setattr(schedule, "StoryPipeline", lambda *args: pipeline)
    require_video = MagicMock(return_value="test-video-key")
    monkeypatch.setattr(Settings, "require_gemini_video_api_key", require_video)
    selected = job(
        niche="world_history", visual_mode="hybrid", allow_paid_video=True,
        allow_paid_images=True, max_images=6, max_video_clips=8, duration_seconds=60,
    )
    schedule.run_slot(selected, slot, settings)
    pipeline.run.assert_called_once_with(
        "short", max_video_clips=8, visual_mode="hybrid", allow_paid_images=True,
        allow_paid_video=True, max_images=6, short_duration=60,
    )
    require_video.assert_called_once()
    assert publisher.create_video.call_args.args[1].synthetic_media is True
    with pytest.raises(ValidationError, match="allow_paid_video"):
        job(niche="world_history", visual_mode="hybrid", allow_paid_images=True, allow_paid_video=False)
    with pytest.raises(ValidationError, match="allow_paid_images"):
        job(niche="world_history", visual_mode="hybrid", allow_paid_images=False, allow_paid_video=True)


def test_schedules_data_shorts_using_ai_video_by_default(scheduler_setup, monkeypatch):
    settings, publisher, pipeline, _, slot = scheduler_setup
    require_video = MagicMock(return_value="test-video-key")
    monkeypatch.setattr(Settings, "require_gemini_video_api_key", require_video)
    selected = job(allow_paid_video=True)
    schedule.run_slot(selected, slot, settings)
    pipeline.run.assert_called_once_with("short", ai_video=True, max_video_clips=6)
    require_video.assert_called_once()
    publisher.update_video.assert_called_once_with("video-one", publish_at=slot)


@pytest.mark.parametrize("video_format", ["short", "long"])
def test_schedules_space_story_on_science_channel(scheduler_setup, monkeypatch, video_format) -> None:
    settings, publisher, data_pipeline, authorize, slot = scheduler_setup
    settings = settings.model_copy(update={"youtube_science_space_channel_id": "science-channel"})
    story_pipeline = MagicMock()
    long_video = data_pipeline.run.return_value["short"].with_name("final_longform.mp4")
    long_video.write_bytes(b"long video")
    story_pipeline.run.return_value = {"short": data_pipeline.run.return_value["short"], "video": long_video}
    monkeypatch.setattr(schedule, "StoryPipeline", lambda *args: story_pipeline)
    monkeypatch.setattr(Settings, "require_gemini_video_api_key", MagicMock(return_value="test-key"))
    selected_job = job(
        niche="science_space", space_stories=True, motion=False, format=video_format,
        allow_paid_video=True, max_video_clips=30,
    )
    schedule.run_slot(selected_job, slot, settings)
    schedule.run_slot(selected_job, slot, settings)
    story_pipeline.run.assert_called_once_with(video_format, max_video_clips=30)
    data_pipeline.run.assert_not_called()
    authorize.assert_called_once_with(settings, "science_space", allow_interactive=False)
    assert publisher.create_video.call_args.args[0].name == (
        "final_short.mp4" if video_format == "short" else "final_longform.mp4"
    )
    metadata = publisher.create_video.call_args.args[1]
    assert metadata.category_id == "28" and metadata.synthetic_media is True
    publisher.update_video.assert_called_once()


def test_story_video_credentials_checked_before_slot_generation(scheduler_setup, monkeypatch) -> None:
    settings, publisher, pipeline, _, slot = scheduler_setup
    settings = settings.model_copy(update={"youtube_world_history_channel_id": "story-channel"})
    require_video_key = MagicMock(side_effect=ValueError("video credentials unavailable"))
    monkeypatch.setattr(Settings, "require_gemini_video_api_key", require_video_key)
    selected_job = job(niche="world_history", motion=False, allow_paid_video=True)

    with pytest.raises(ValueError, match="video credentials unavailable"):
        schedule.run_slot(selected_job, slot, settings)

    assert not state_path(settings, slot).exists()
    pipeline.run.assert_not_called()
    publisher.create_video.assert_not_called()


def test_thumbnail_uploaded_after_processing_before_scheduling(scheduler_setup, monkeypatch) -> None:
    settings, publisher, pipeline, _, slot = scheduler_setup
    video = pipeline.run.return_value["short"]
    thumbnail = video.parent / "thumbnail.png"

    def create(run_dir, video_format, *, video_path):
        assert run_dir == video.parent and video_format == "short"
        assert video_path == video
        thumbnail.write_bytes(b"fixture thumbnail")
        return thumbnail

    create_image = MagicMock(side_effect=create)
    monkeypatch.setattr(schedule, "create_thumbnail", create_image)
    selected = job(thumbnail=True)
    schedule.run_slot(selected, slot, settings)
    schedule.run_slot(selected, slot, settings)
    create_image.assert_called_once()
    publisher.create_video.assert_called_once()
    publisher.set_thumbnail.assert_called_once_with("video-one", thumbnail)
    names = [call[0] for call in publisher.method_calls]
    assert names.index("wait_for_processing") < names.index("set_thumbnail") < names.index("update_video")
    saved = json.loads(state_path(settings, slot).read_text())
    assert saved["stage"] == "scheduled" and saved["thumbnail_done"] is True


@pytest.mark.parametrize("story", [False, True])
@pytest.mark.parametrize("video_format", ["short", "long"])
def test_ai_video_thumbnail_uses_final_video_and_is_uploaded(
    scheduler_setup, monkeypatch, story, video_format,
) -> None:
    settings, publisher, pipeline, _, slot = scheduler_setup
    video = pipeline.run.return_value["short"]
    if video_format == "long":
        video = video.with_name("final_longform.mp4")
        video.write_bytes(b"long video")
        pipeline.run.return_value["video"] = video
    thumbnail = video.parent / "thumbnail.png"
    thumbnail.write_bytes(b"fixture thumbnail")
    create_image = MagicMock(return_value=thumbnail)
    monkeypatch.setattr(schedule, "create_thumbnail", create_image)
    if story:
        settings = settings.model_copy(update={"youtube_world_history_channel_id": "story-channel"})
        monkeypatch.setattr(schedule.NicheFactory, "create", lambda *args: MagicMock(spec=schedule.StoryNiche))
        monkeypatch.setattr(schedule, "StoryPipeline", lambda *args: pipeline)
        selected = job(
            niche="world_history", motion=False, format=video_format, allow_paid_video=True, thumbnail=True,
        )
    else:
        selected = job(format=video_format, ai_video=True, allow_paid_video=True, thumbnail=True)

    schedule.run_slot(selected, slot, settings)
    schedule.run_slot(selected, slot, settings)

    create_image.assert_called_once_with(video.parent, video_format, video_path=video)
    publisher.create_video.assert_called_once()
    publisher.set_thumbnail.assert_called_once_with("video-one", thumbnail)
    publisher.update_video.assert_called_once_with("video-one", publish_at=slot)


def test_uncertain_thumbnail_blocks_retry_and_publication(scheduler_setup, monkeypatch) -> None:
    settings, publisher, pipeline, _, slot = scheduler_setup
    thumbnail = pipeline.run.return_value["short"].parent / "thumbnail.png"
    thumbnail.write_bytes(b"fixture thumbnail")
    monkeypatch.setattr(schedule, "create_thumbnail", lambda *args, **kwargs: thumbnail)
    publisher.set_thumbnail.side_effect = ConnectionError("response lost")
    with pytest.raises(ConnectionError, match="response lost"):
        schedule.run_slot(job(thumbnail=True), slot, settings)
    assert json.loads(state_path(settings, slot).read_text())["stage"] == "thumbnailing"
    with pytest.raises(RuntimeError, match="thumbnailing outcome is uncertain"):
        schedule.run_slot(job(thumbnail=True), slot, settings)
    publisher.create_video.assert_called_once()
    publisher.set_thumbnail.assert_called_once()
    publisher.update_video.assert_not_called()


def test_thumbnail_waits_for_processing_and_reuses_uploaded_video(scheduler_setup, monkeypatch) -> None:
    settings, publisher, pipeline, _, slot = scheduler_setup
    thumbnail = pipeline.run.return_value["short"].parent / "thumbnail.png"
    thumbnail.write_bytes(b"fixture thumbnail")
    create_image = MagicMock(return_value=thumbnail)
    monkeypatch.setattr(schedule, "create_thumbnail", create_image)
    publisher.wait_for_processing.side_effect = [TimeoutError("processing"), None]
    with pytest.raises(TimeoutError):
        schedule.run_slot(job(thumbnail=True), slot, settings)
    publisher.set_thumbnail.assert_not_called()
    publisher.update_video.assert_not_called()
    schedule.run_slot(job(thumbnail=True), slot, settings)
    create_image.assert_called_once()
    publisher.create_video.assert_called_once()
    publisher.set_thumbnail.assert_called_once()
    publisher.update_video.assert_called_once()


def test_thumbnail_generation_failure_prevents_upload(scheduler_setup, monkeypatch) -> None:
    settings, publisher, _, _, slot = scheduler_setup
    create_image = MagicMock(side_effect=FileNotFoundError("missing chart"))
    monkeypatch.setattr(schedule, "create_thumbnail", create_image)
    with pytest.raises(FileNotFoundError, match="missing chart"):
        schedule.run_slot(job(thumbnail=True), slot, settings)
    publisher.create_video.assert_not_called()
    publisher.update_video.assert_not_called()


def test_missing_saved_thumbnail_never_schedules_or_reuploads(scheduler_setup, monkeypatch) -> None:
    settings, publisher, pipeline, _, slot = scheduler_setup
    thumbnail = pipeline.run.return_value["short"].parent / "thumbnail.png"
    thumbnail.write_bytes(b"fixture thumbnail")
    create_image = MagicMock(return_value=thumbnail)
    monkeypatch.setattr(schedule, "create_thumbnail", create_image)
    publisher.wait_for_processing.side_effect = [TimeoutError("processing"), None]
    with pytest.raises(TimeoutError):
        schedule.run_slot(job(thumbnail=True), slot, settings)
    thumbnail.unlink()
    with pytest.raises(ValueError, match="Thumbnail must"):
        schedule.run_slot(job(thumbnail=True), slot, settings)
    create_image.assert_called_once()
    publisher.create_video.assert_called_once()
    publisher.set_thumbnail.assert_not_called()
    publisher.update_video.assert_not_called()


def test_status_shows_live_progress_from_upload_callback(scheduler_setup) -> None:
    settings, publisher, _, _, slot = scheduler_setup
    snapshots = []

    def upload(*args, on_progress):
        on_progress(0.5, 42)
        snapshots.append(schedule.status_report(
            schedule.ScheduleConfig(jobs=[job()]), settings.state_dir, datetime.now(UTC), 1,
        ))
        return {"id": "video-one"}

    publisher.create_video.side_effect = upload
    schedule.run_slot(job(), slot, settings)
    entry = snapshots[0]["jobs"][0]
    assert entry["job_lock_held"] is True
    assert entry["local_records"][0]["upload_progress"]["percent"] == 50
    assert entry["local_records"][0]["upload_progress"]["estimated_transfer_seconds_remaining"] == 42


def test_concurrent_runs_do_not_duplicate_uploads(scheduler_setup) -> None:
    settings, publisher, pipeline, _, slot = scheduler_setup
    entered, release = Event(), Event()

    def upload(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return {"id": "video-one"}

    publisher.create_video.side_effect = upload
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(schedule.run_slot, job(), slot, settings)
        assert entered.wait(5)
        second = executor.submit(schedule.run_slot, job(), slot, settings)
        release.set()
        first.result(timeout=5)
        second.result(timeout=5)
    pipeline.run.assert_called_once()
    publisher.create_video.assert_called_once()
    publisher.update_video.assert_called_once()


def test_uncertain_upload_is_never_retried(scheduler_setup) -> None:
    settings, publisher, pipeline, authorize, slot = scheduler_setup
    publisher.create_video.side_effect = ConnectionError("response lost")

    with pytest.raises(ConnectionError):
        schedule.run_slot(job(), slot, settings)
    with pytest.raises(RuntimeError, match="uploading outcome is uncertain"):
        schedule.run_slot(job(), slot, settings)

    pipeline.run.assert_called_once()
    publisher.create_video.assert_called_once()
    authorize.assert_called_once()


def test_unfinished_slot_blocks_later_dates_for_same_job(scheduler_setup) -> None:
    settings, publisher, _, _, slot = scheduler_setup
    publisher.create_video.side_effect = ConnectionError("response lost")
    with pytest.raises(ConnectionError):
        schedule.run_slot(job(), slot, settings)
    with pytest.raises(RuntimeError, match="Unfinished earlier slot"):
        schedule.run_slot(job(), slot + timedelta(days=1), settings)
    publisher.create_video.assert_called_once()


def test_manually_skipped_slot_stays_skipped_and_unblocks_later_dates(scheduler_setup) -> None:
    settings, publisher, _, _, slot = scheduler_setup
    publisher.create_video.side_effect = ConnectionError("response lost")
    with pytest.raises(ConnectionError):
        schedule.run_slot(job(), slot, settings)
    day = slot.astimezone(schedule.ZoneInfo("America/New_York")).date()
    schedule.resolve_slot(job(), day, settings)
    state = json.loads(state_path(settings, slot).read_text())
    assert state["stage"] == "resolved"
    assert state["resolved_at"] is not None
    schedule.run_slot(job(), slot, settings)
    publisher.create_video.assert_called_once()
    publisher.create_video.side_effect = None
    schedule.run_slot(job(), slot + timedelta(days=1), settings)
    assert publisher.create_video.call_count == 2


def test_lost_schedule_response_is_reconciled_without_reupload(scheduler_setup) -> None:
    settings, publisher, pipeline, _, slot = scheduler_setup

    def lost_response(video_id, *, publish_at):
        publisher.get_video.return_value = {
            "status": {"privacyStatus": "private", "publishAt": publish_at.isoformat()}
        }
        raise ConnectionError("response lost")

    publisher.update_video.side_effect = lost_response
    with pytest.raises(ConnectionError):
        schedule.run_slot(job(), slot, settings)
    schedule.run_slot(job(), slot, settings)

    pipeline.run.assert_called_once()
    publisher.create_video.assert_called_once()
    publisher.update_video.assert_called_once()
    assert json.loads(state_path(settings, slot).read_text())["stage"] == "scheduled"


def test_schedule_confirmation_waits_for_youtube_without_reupload(scheduler_setup, monkeypatch) -> None:
    settings, publisher, pipeline, _, slot = scheduler_setup
    private = {"status": {"privacyStatus": "private"}}
    confirmed = {"status": {"privacyStatus": "private", "publishAt": slot.isoformat()}}
    publisher.get_video.side_effect = [private, private, private, confirmed]
    sleep = MagicMock()
    monkeypatch.setattr(schedule.time_module, "sleep", sleep)

    schedule.run_slot(job(), slot, settings)

    assert [call.args[0] for call in sleep.call_args_list] == [2, 4]
    pipeline.run.assert_called_once()
    publisher.create_video.assert_called_once()
    publisher.update_video.assert_called_once()
    assert json.loads(state_path(settings, slot).read_text())["stage"] == "scheduled"


def test_unconfirmed_schedule_stays_blocked_after_bounded_checks(scheduler_setup, monkeypatch) -> None:
    settings, publisher, _, _, slot = scheduler_setup
    publisher.update_video.side_effect = None
    sleep = MagicMock()
    monkeypatch.setattr(schedule.time_module, "sleep", sleep)

    with pytest.raises(RuntimeError, match="did not confirm"):
        schedule.run_slot(job(), slot, settings)

    assert [call.args[0] for call in sleep.call_args_list] == [2, 4, 8, 15]
    assert json.loads(state_path(settings, slot).read_text())["stage"] == "scheduling"
    publisher.create_video.assert_called_once()
    publisher.update_video.assert_called_once()
    with pytest.raises(RuntimeError, match="Schedule outcome.*uncertain"):
        schedule.reconcile_pending_schedules(job(), settings, datetime.now(UTC))
    publisher.create_video.assert_called_once()
    publisher.update_video.assert_called_once()


def test_main_reconciles_pending_schedule_after_start_window(scheduler_setup, tmp_path, monkeypatch) -> None:
    settings, publisher, pipeline, _, _ = scheduler_setup
    slot = (datetime.now(UTC) + timedelta(minutes=1)).replace(microsecond=0)
    selected = job()
    path = state_path(settings, slot)
    path.parent.mkdir(parents=True)
    schedule._write_state(path, schedule.SlotState(
        job_id=selected.id, niche=selected.niche, channel_id="channel-one",
        config_hash=schedule._config_hash(selected), stage="scheduling",
        publish_at=slot, video_id="video-one",
    ))
    publisher.get_video.return_value = {
        "status": {"privacyStatus": "private", "publishAt": slot.isoformat()},
    }
    config = tmp_path / "schedule.yaml"
    config.write_text(json.dumps({"jobs": [selected.model_dump()]}))
    monkeypatch.setattr(schedule_cli, "Settings", lambda **kwargs: settings)
    monkeypatch.setattr(schedule, "due_slot", lambda *args: None)
    monkeypatch.setattr("sys.argv", ["cli.schedule", "--config", str(config)])

    assert schedule_cli.main() == 0
    assert json.loads(path.read_text())["stage"] == "scheduled"
    publisher.create_video.assert_not_called()
    publisher.update_video.assert_not_called()
    pipeline.run.assert_not_called()


def test_reconciliation_never_generates_if_record_disappears(scheduler_setup) -> None:
    settings, publisher, pipeline, _, slot = scheduler_setup
    with pytest.raises(RuntimeError, match="disappeared during reconciliation"):
        schedule.run_slot(job(), slot, settings, reconcile_only=True)
    publisher.create_video.assert_not_called()
    pipeline.run.assert_not_called()


def test_reconciliation_does_not_assume_public_video_was_scheduled(scheduler_setup) -> None:
    settings, publisher, _, _, _ = scheduler_setup
    slot = datetime.now(UTC) - timedelta(minutes=1)
    path = state_path(settings, slot)
    path.parent.mkdir(parents=True)
    schedule._write_state(path, schedule.SlotState(
        job_id=job().id, niche="economics", channel_id="channel-one",
        config_hash=schedule._config_hash(job()), stage="scheduling",
        publish_at=slot, video_id="video-one",
    ))
    schedule.reconcile_pending_schedules(job(), settings, datetime.now(UTC))
    assert json.loads(path.read_text())["stage"] == "scheduling"
    publisher.get_video.assert_not_called()


def test_changed_configuration_blocks_incomplete_slot(scheduler_setup) -> None:
    settings, publisher, _, _, slot = scheduler_setup
    publisher.wait_for_processing.side_effect = TimeoutError("processing")
    with pytest.raises(TimeoutError):
        schedule.run_slot(job(), slot, settings)
    with pytest.raises(RuntimeError, match="configuration changed"):
        schedule.run_slot(job(motion=False), slot, settings)
    publisher.create_video.assert_called_once()


def test_changed_slowdown_blocks_incomplete_continuous_slot(scheduler_setup) -> None:
    settings, publisher, pipeline, _, slot = scheduler_setup
    publisher.wait_for_processing.side_effect = TimeoutError("processing")
    with pytest.raises(TimeoutError):
        schedule.run_slot(job(continuous_video=True), slot, settings)
    with pytest.raises(RuntimeError, match="configuration changed"):
        schedule.run_slot(job(continuous_video=True, continuous_video_max_slowdown=1.5), slot, settings)
    pipeline.run.assert_called_once()
    publisher.create_video.assert_called_once()


def test_processing_timeout_resumes_without_another_upload(scheduler_setup) -> None:
    settings, publisher, pipeline, _, slot = scheduler_setup
    publisher.wait_for_processing.side_effect = [TimeoutError("processing"), None]
    with pytest.raises(TimeoutError):
        schedule.run_slot(job(), slot, settings)
    schedule.run_slot(job(), slot, settings)
    pipeline.run.assert_called_once()
    publisher.create_video.assert_called_once()
    publisher.update_video.assert_called_once()


def test_uncertain_caption_upload_does_not_repeat_or_publish(scheduler_setup) -> None:
    settings, publisher, _, _, slot = scheduler_setup
    publisher.upload_captions.side_effect = ConnectionError("response lost")
    with pytest.raises(ConnectionError):
        schedule.run_slot(job(captions="published"), slot, settings)
    with pytest.raises(RuntimeError, match="captioning outcome is uncertain"):
        schedule.run_slot(job(captions="published"), slot, settings)
    publisher.upload_captions.assert_called_once()
    publisher.update_video.assert_not_called()


def test_refuses_to_schedule_video_that_is_not_private(scheduler_setup) -> None:
    settings, publisher, _, _, slot = scheduler_setup
    publisher.get_video.return_value = {"status": {"privacyStatus": "public"}}

    with pytest.raises(RuntimeError, match="not an unscheduled private video"):
        schedule.run_slot(job(), slot, settings)
    publisher.update_video.assert_not_called()


def test_video_stays_private_when_publication_time_is_too_close(scheduler_setup) -> None:
    settings, publisher, _, _, _ = scheduler_setup
    slot = datetime.now(UTC) + timedelta(seconds=30)
    with pytest.raises(RuntimeError, match="remains private"):
        schedule.run_slot(job(), slot, settings)
    publisher.update_video.assert_not_called()
