from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from cli import generate as main
from config.settings import Settings
from cli.generate import build_parser


@pytest.mark.parametrize(
    ("args", "niche", "video_format"),
    [
        (["economics"], "economics", "all"),
        (["--niche", "economics", "--format", "short"], "economics", "short"),
        (["tech_sec", "--format", "long"], "tech_sec", "long"),
    ],
)
def test_cli_accepts_niche_forms_and_format(args, niche, video_format) -> None:
    parsed = build_parser().parse_args(args)
    assert (parsed.niche or parsed.niche_option) == niche
    assert parsed.format == video_format


def test_cli_rejects_conflicting_niches() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["economics", "--niche", "tech_sec"])


def test_cli_accepts_resume_directory() -> None:
    parsed = build_parser().parse_args(["economics", "--resume", "output/run"])
    assert str(parsed.resume) == "output/run"


def test_cli_accepts_native_audio_option() -> None:
    parsed = build_parser().parse_args(["economics", "--ai-video", "--native-audio"])
    assert parsed.native_audio and parsed.ai_video


def test_cli_accepts_continuous_video_option() -> None:
    parsed = build_parser().parse_args([
        "economics", "--ai-video", "--continuous-video", "--continuous-video-max-slowdown", "1.5",
    ])
    assert parsed.continuous_video and parsed.ai_video
    assert parsed.continuous_video_max_slowdown == 1.5


def test_cli_passes_slowdown_to_manual_pipeline(monkeypatch) -> None:
    pipeline = MagicMock()
    pipeline.run.return_value = {}
    monkeypatch.setattr(main, "Settings", lambda: object())
    monkeypatch.setattr(main.NicheFactory, "create", lambda *args: SimpleNamespace(name="economics"))
    monkeypatch.setattr(main, "VideoPipeline", lambda *args: pipeline)
    monkeypatch.setattr("sys.argv", [
        "cli.generate", "economics", "--format", "short", "--continuous-video",
        "--continuous-video-max-slowdown", "1.5", "--allow-paid-video",
    ])
    assert main.main() == 0
    assert pipeline.run.call_args.kwargs["continuous_video_max_slowdown"] == 1.5


@pytest.mark.parametrize("value", ["0.9", "nan", "inf"])
def test_cli_rejects_invalid_slowdown_before_generation(monkeypatch, value) -> None:
    monkeypatch.setattr(main, "Settings", lambda: object())
    monkeypatch.setattr("sys.argv", [
        "cli.generate", "economics", "--continuous-video", "--continuous-video-max-slowdown", value,
    ])
    with pytest.raises(ValueError, match="continuous_video_max_slowdown"):
        main.main()


def test_cli_rejects_slowdown_without_continuous_mode(monkeypatch) -> None:
    monkeypatch.setattr(main, "Settings", lambda: object())
    monkeypatch.setattr("sys.argv", ["cli.generate", "economics", "--continuous-video-max-slowdown", "1.5"])
    with pytest.raises(ValueError, match="requires continuous_video"):
        main.main()


def test_cli_image_mode_requires_image_consent_and_no_video_consent(monkeypatch):
    pipeline = MagicMock()
    pipeline.run.return_value = {}
    monkeypatch.setattr(main, "Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr(main, "StoryPipeline", lambda *args: pipeline)
    monkeypatch.setattr("sys.argv", ["cli.generate", "world_history", "--visual-mode", "images"])
    with pytest.raises(ValueError, match="allow-paid-images"):
        main.main()
    assert not pipeline.run.called
    monkeypatch.setattr("sys.argv", [
        "cli.generate", "world_history", "--format", "short", "--visual-mode", "images",
        "--allow-paid-images", "--max-images", "7",
    ])
    assert main.main() == 0
    assert pipeline.run.call_args.kwargs["visual_mode"] == "images"
    assert pipeline.run.call_args.kwargs["max_images"] == 7
    assert pipeline.run.call_args.kwargs["allow_paid_images"]


def test_city_cli_requires_short_and_visual_consent(monkeypatch):
    pipeline = MagicMock()
    pipeline.run.return_value = {}
    monkeypatch.setattr(main, "Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr(main, "StoryPipeline", lambda *args: pipeline)
    for args, message in [
        (["city_time_machine", "--format", "long", "--visual-mode", "images"], "City Time Machine"),
        (["city_time_machine", "--format", "short"], "allow-paid-video"),
        (["city_time_machine", "--format", "short", "--visual-mode", "images"], "allow-paid-images"),
    ]:
        monkeypatch.setattr("sys.argv", ["cli.generate", *args])
        with pytest.raises(ValueError, match=message):
            main.main()
    monkeypatch.setattr("sys.argv", [
        "cli.generate", "city_time_machine", "--format", "short", "--visual-mode", "images",
        "--allow-paid-images", "--max-images", "12",
    ])
    assert main.main() == 0
    assert pipeline.run.call_args.kwargs["max_images"] == 12


def test_cli_image_mode_rejects_video_only_or_data_options(monkeypatch):
    monkeypatch.setattr(main, "Settings", lambda: Settings(_env_file=None))
    for args in [
        ["economics", "--visual-mode", "images", "--allow-paid-images", "--chart-mode", "ai-generated"],
        ["economics", "--visual-mode", "images", "--allow-paid-images", "--native-audio"],
        ["world_history", "--visual-mode", "images", "--allow-paid-images", "--native-audio"],
        ["world_history", "--visual-mode", "images", "--allow-paid-images", "--continuous-video"],
    ]:
        monkeypatch.setattr("sys.argv", ["cli.generate", *args])
        with pytest.raises(ValueError):
            main.main()


@pytest.mark.parametrize("niche", ["economics", "tech_sec", "science_space"])
def test_cli_data_images_require_consent_and_do_not_require_video(monkeypatch, niche):
    pipeline = MagicMock()
    pipeline.run.return_value = {}
    monkeypatch.setattr(main, "Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr(main, "VideoPipeline", lambda *args: pipeline)
    monkeypatch.setattr("sys.argv", ["cli.generate", niche, "--visual-mode", "images"])
    with pytest.raises(ValueError, match="allow-paid-images"):
        main.main()
    monkeypatch.setattr("sys.argv", [
        "cli.generate", niche, "--format", "short", "--visual-mode", "images",
        "--allow-paid-images", "--max-images", "12", "--motion",
    ])
    assert main.main() == 0
    assert pipeline.run.call_args.kwargs["visual_mode"] == "images"
    assert pipeline.run.call_args.kwargs["ai_video"] is False
    assert pipeline.run.call_args.kwargs["allow_paid_images"] is True
    assert pipeline.run.call_args.kwargs["max_images"] == 12


@pytest.mark.parametrize("niche", ["economics", "tech_sec", "science_space"])
def test_cli_data_hybrid_requires_both_consents(monkeypatch, niche):
    pipeline = MagicMock()
    pipeline.run.return_value = {}
    monkeypatch.setattr(main, "Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr(main, "VideoPipeline", lambda *args: pipeline)
    base = ["cli.generate", niche, "--format", "short", "--visual-mode", "hybrid"]
    for flags in ([], ["--allow-paid-video"], ["--allow-paid-images"]):
        monkeypatch.setattr("sys.argv", [*base, *flags])
        with pytest.raises(ValueError, match="allow-paid"):
            main.main()
    monkeypatch.setattr("sys.argv", [*base, "--allow-paid-images", "--allow-paid-video"])
    assert main.main() == 0
    assert pipeline.run.call_args.kwargs["visual_mode"] == "hybrid"
    assert pipeline.run.call_args.kwargs["allow_paid_images"]
    assert pipeline.run.call_args.kwargs["allow_paid_video"]


@pytest.mark.parametrize(("mode", "option", "expected"), [
    ("images", [], True), ("images", ["--no-burn-captions"], False),
    ("hybrid", [], True), ("video", [], False), ("video", ["--burn-captions"], True),
])
def test_story_caption_defaults_can_be_overridden(monkeypatch, mode, option, expected):
    pipeline = MagicMock()
    pipeline.run.return_value = {}
    settings_seen = []
    monkeypatch.setattr(main, "Settings", lambda: Settings(_env_file=None))

    def create_pipeline(niche, settings):
        settings_seen.append(settings)
        return pipeline

    monkeypatch.setattr(main, "StoryPipeline", create_pipeline)
    flags = ["--allow-paid-images"] if mode == "images" else (
        ["--allow-paid-images", "--allow-paid-video"] if mode == "hybrid" else ["--allow-paid-video"]
    )
    monkeypatch.setattr("sys.argv", ["cli.generate", "world_history", "--visual-mode", mode, *flags, *option])
    assert main.main() == 0
    assert settings_seen[0].burn_captions is expected


def test_cli_hybrid_requires_both_consents_and_passes_duration(monkeypatch):
    pipeline = MagicMock()
    pipeline.run.return_value = {}
    monkeypatch.setattr(main, "Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr(main, "StoryPipeline", lambda *args: pipeline)
    base = ["cli.generate", "world_history", "--format", "all", "--visual-mode", "hybrid",
            "--short-duration", "60", "--long-duration", "180"]
    for flags in ([], ["--allow-paid-video"], ["--allow-paid-images"]):
        monkeypatch.setattr("sys.argv", [*base, *flags])
        with pytest.raises(ValueError, match="allow-paid"):
            main.main()
    monkeypatch.setattr("sys.argv", [*base, "--allow-paid-video", "--allow-paid-images"])
    assert main.main() == 0
    assert pipeline.run.call_args.kwargs["visual_mode"] == "hybrid"
    assert pipeline.run.call_args.kwargs["short_duration"] == 60
    assert pipeline.run.call_args.kwargs["long_duration"] == 180
    assert pipeline.run.call_args.kwargs["allow_paid_images"]
    assert pipeline.run.call_args.kwargs["allow_paid_video"]


def test_cli_rejects_duration_for_data_native_and_wrong_format(monkeypatch):
    monkeypatch.setattr(main, "Settings", lambda: Settings(_env_file=None))
    for args in [
        ["economics", "--short-duration", "60"],
        ["world_history", "--format", "short", "--short-duration", "61"],
        ["world_history", "--format", "long", "--long-duration", "119"],
        ["world_history", "--format", "short", "--long-duration", "180"],
        ["world_history", "--format", "short", "--short-duration", "60", "--native-audio"],
    ]:
        monkeypatch.setattr("sys.argv", ["cli.generate", *args])
        with pytest.raises(ValueError):
            main.main()
