import pytest

from main import build_parser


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
    parsed = build_parser().parse_args(["economics", "--ai-video", "--continuous-video"])
    assert parsed.continuous_video and parsed.ai_video
