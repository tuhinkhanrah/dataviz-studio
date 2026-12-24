import json
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import httplib2
from googleapiclient.errors import HttpError
from PIL import Image

from cli import youtube
from config.settings import Settings
from core.models import DatasetSummary, MetricSeries, Observation, ScriptBlueprint, ScriptScene
from services.video_hashtags import append_video_hashtags


@pytest.mark.parametrize("niche", youtube.NicheFactory.names())
def test_configured_channel_keywords_are_valid_for_each_niche(niche: str) -> None:
    assert youtube._channel_keywords(niche)


@pytest.mark.parametrize("niche", youtube.NicheFactory.names())
def test_channel_description_and_video_hashtags_exist_for_each_niche(niche: str) -> None:
    assert 0 < len(youtube._channel_description(niche)) <= 1000
    result = append_video_hashtags(niche, "A title", "A description")
    assert result.startswith("A description\n\n")
    assert len(result.splitlines()[-1].split()) == 3


def test_video_hashtags_use_matching_topics_and_avoid_duplicate_existing_hashtags() -> None:
    result = append_video_hashtags(
        "economics", "Housing market and mortgage rates", "Prices changed. #economics",
    )
    assert result == "Prices changed. #economics\n\n#HousingMarket #MortgageRates"
    assert append_video_hashtags("economics", "Housing market", result) == result


def test_video_hashtags_reject_description_that_cannot_fit() -> None:
    with pytest.raises(ValueError, match="5,000-character limit"):
        append_video_hashtags("economics", "Housing", "x" * 5000)


def test_video_hashtags_reject_unknown_niches() -> None:
    with pytest.raises(ValueError, match="Unknown YouTube niche"):
        append_video_hashtags("unknown", "Title", "Description")


def test_channel_command_uses_saved_description(monkeypatch) -> None:
    publisher = MagicMock()
    publisher.update_channel.return_value = {"id": "channel-one"}
    monkeypatch.setattr(youtube.YouTubePublisher, "authorize", lambda *args: publisher)
    monkeypatch.setattr(youtube, "Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr("sys.argv", [
        "cli.youtube", "--niche", "economics", "channel", "--use-description",
    ])

    assert youtube.main() == 0
    publisher.update_channel.assert_called_once_with(
        description=youtube._channel_description("economics"), keywords=None,
    )


def test_hashtags_command_updates_existing_video_without_reuploading(monkeypatch) -> None:
    publisher = MagicMock()
    publisher.get_video.return_value = {"snippet": {
        "title": "Housing market and mortgage rates", "description": "Original description",
    }}
    publisher.update_video.return_value = {"id": "video-one"}
    monkeypatch.setattr(youtube.YouTubePublisher, "authorize", lambda *args: publisher)
    monkeypatch.setattr(youtube, "Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr("sys.argv", [
        "cli.youtube", "--niche", "economics", "hashtags", "video-one", "--audio-language", "en-US",
    ])

    assert youtube.main() == 0
    publisher.update_video.assert_called_once_with(
        "video-one",
        description="Original description\n\n#HousingMarket #MortgageRates #Economics",
        audio_language="en-US", expected_description="Original description",
    )
    publisher.create_video.assert_not_called()


def test_hashtags_command_does_not_update_video_with_three_existing_hashtags(monkeypatch) -> None:
    publisher = MagicMock()
    publisher.get_video.return_value = {"snippet": {
        "title": "Housing", "description": "Description #One #Two #Three",
    }}
    monkeypatch.setattr(youtube.YouTubePublisher, "authorize", lambda *args: publisher)
    monkeypatch.setattr(youtube, "Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr("sys.argv", ["cli.youtube", "--niche", "economics", "hashtags", "video-one"])

    assert youtube.main() == 0
    publisher.update_video.assert_not_called()


def test_channel_command_applies_description_and_configured_keywords(monkeypatch, capsys) -> None:
    publisher = MagicMock()
    publisher.update_channel.return_value = {"id": "channel-one"}
    monkeypatch.setattr(youtube.YouTubePublisher, "authorize", lambda *args: publisher)
    monkeypatch.setattr(youtube, "Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr("sys.argv", [
        "cli.youtube", "--niche", "tech_sec", "channel",
        "--description", "Channel description", "--apply-keywords",
    ])

    assert youtube.main() == 0

    publisher.update_channel.assert_called_once_with(
        description="Channel description", keywords=youtube._channel_keywords("tech_sec"),
    )
    assert json.loads(capsys.readouterr().out)["id"] == "channel-one"


@pytest.mark.parametrize("args", [[], ["--description", ""], ["--description", "x" * 1001]])
def test_invalid_channel_command_fails_before_authorization(monkeypatch, args) -> None:
    authorize = MagicMock()
    monkeypatch.setattr(youtube.YouTubePublisher, "authorize", authorize)
    monkeypatch.setattr(youtube, "Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr("sys.argv", ["cli.youtube", "--niche", "economics", "channel", *args])

    with pytest.raises(ValueError):
        youtube.main()
    authorize.assert_not_called()


def test_channel_command_rejects_invalid_keywords_before_authorization(monkeypatch) -> None:
    authorize = MagicMock()
    monkeypatch.setattr(youtube, "get_plugin", lambda _: SimpleNamespace(keywords=['bad"keyword']))
    monkeypatch.setattr(youtube.YouTubePublisher, "authorize", authorize)
    monkeypatch.setattr(youtube, "Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr("sys.argv", [
        "cli.youtube", "--niche", "economics", "channel", "--apply-keywords",
    ])

    with pytest.raises(ValueError, match="Channel keywords"):
        youtube.main()
    authorize.assert_not_called()


def test_upload_metadata_uses_saved_run_and_eastern_schedule(tmp_path: Path) -> None:
    dataset = DatasetSummary(
        niche="economics", title="Rates", source="fixture",
        series=[MetricSeries(
            key="rates", label="Mortgage rate", unit="%", frequency="weekly", source="https://example.org",
            observations=[Observation(observed_at="2029-01-01", value=5)],
        )],
        metrics=[],
    )
    blueprint = ScriptBlueprint(
        title="A video title", hook="A factual hook.",
        scenes=[ScriptScene(title="Scene", narration="Narration.")],
    )
    (tmp_path / "dataset_summary.json").write_text(dataset.model_dump_json())
    (tmp_path / "script_blueprint.json").write_text(blueprint.model_dump_json())
    args = youtube.build_parser().parse_args([
        "--niche", "economics", "upload", "--file", "video.mp4",
        "--from-run", str(tmp_path), "--publish-at", "2029-07-15T09:00",
    ])

    metadata = youtube._upload_metadata(args)

    assert metadata.title == "A video title"
    assert "Mortgage rate: https://example.org" in metadata.description
    assert "#MortgageRates" in metadata.description
    assert metadata.body()["status"]["publishAt"] == "2029-07-15T13:00:00Z"
    assert metadata.category_id == "27"


def test_upload_invalid_thumbnail_fails_before_authorization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video")
    authorize = MagicMock()
    monkeypatch.setattr(youtube.YouTubePublisher, "authorize", authorize)
    monkeypatch.setattr("sys.argv", [
        "cli.youtube", "--niche", "economics", "upload", "--file", str(video),
        "--title", "Title", "--thumbnail", str(tmp_path / "missing.png"),
    ])

    with pytest.raises(ValueError, match="Thumbnail"):
        youtube.main()
    authorize.assert_not_called()


def test_upload_reports_video_id_when_thumbnail_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video")
    thumbnail = tmp_path / "thumbnail.png"
    thumbnail.write_bytes(b"image")
    publisher = MagicMock()
    publisher.create_video.return_value = {"id": "video-one"}
    publisher.wait_for_processing.side_effect = TimeoutError("still processing")
    monkeypatch.setattr(youtube.YouTubePublisher, "authorize", lambda *a: publisher)
    monkeypatch.setattr(youtube, "Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr("sys.argv", [
        "cli.youtube", "--niche", "economics", "upload", "--file", str(video),
        "--title", "Title", "--thumbnail", str(thumbnail),
    ])

    with pytest.raises(RuntimeError, match="Do not upload again"):
        youtube.main()
    assert json.loads(capsys.readouterr().out)["video_id"] == "video-one"


def _saved_data_run(path: Path, video_format: str, visual_mode: str) -> None:
    dataset = DatasetSummary(
        niche="economics", title="Rates", source="fixture",
        series=[MetricSeries(
            key="rates", label="Mortgage rate", unit="%", frequency="weekly",
            source="https://example.org",
            observations=[Observation(observed_at="2029-01-01", value=5)],
        )],
        metrics=[],
    )
    blueprint = ScriptBlueprint(
        title="Saved title", hook="A factual hook.",
        scenes=[ScriptScene(title="Scene", narration="Narration.", is_short_highlight=True)],
    )
    (path / "dataset_summary.json").write_text(dataset.model_dump_json())
    (path / "script_blueprint.json").write_text(blueprint.model_dump_json())
    (path / "run_metadata.json").write_text(json.dumps({
        "video_format": video_format, "visual_mode": visual_mode,
    }))


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
def test_upload_rejects_invalid_generated_video_before_authorization(tmp_path, monkeypatch):
    _saved_data_run(tmp_path, "short", "ai_video")
    video = tmp_path / "final_short.mp4"
    video.write_bytes(b"not a video")
    authorize = MagicMock()
    monkeypatch.setattr(youtube.YouTubePublisher, "authorize", authorize)
    monkeypatch.setattr(youtube, "Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr("sys.argv", [
        "cli.youtube", "--niche", "economics", "upload", "--file", str(video), "--title", "Title",
    ])
    with pytest.raises(ValueError, match="Cannot inspect video"):
        youtube.main()
    authorize.assert_not_called()


def test_upload_external_file_does_not_require_generated_video_format(tmp_path, monkeypatch):
    _saved_data_run(tmp_path, "short", "ai_video")
    video = tmp_path / "external.mp4"
    video.write_bytes(b"external video")
    publisher = MagicMock()
    publisher.create_video.return_value = {"id": "video-one", "status": {"privacyStatus": "private"}}
    validator = MagicMock()
    monkeypatch.setattr(youtube, "VideoValidator", validator)
    monkeypatch.setattr(youtube.YouTubePublisher, "authorize", lambda *args: publisher)
    monkeypatch.setattr(youtube, "Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr("sys.argv", [
        "cli.youtube", "--niche", "economics", "upload", "--file", str(video), "--title", "Title",
    ])
    assert youtube.main() == 0
    validator.assert_not_called()
    publisher.create_video.assert_called_once()


@pytest.mark.parametrize(
    ("filename", "expected_size", "expected_color"),
    [("final_short.mp4", (1080, 1920), "blue"),
     ("final_longform.mp4", (1280, 720), "red")],
)
def test_upload_generates_chart_thumbnail_before_upload(
    tmp_path, monkeypatch, capsys, filename, expected_size, expected_color,
) -> None:
    _saved_data_run(tmp_path, "all", "charts")
    charts = tmp_path / "charts"
    charts.mkdir()
    Image.new("RGB", (20, 20), "red").save(charts / "scene_01.png")
    Image.new("RGB", (20, 20), "blue").save(charts / "short.png")
    video = tmp_path / filename
    video.write_bytes(b"video")
    thumbnail = tmp_path / "thumbnail.png"
    publisher = MagicMock()
    publisher.create_video.return_value = {"id": "video-one", "status": {"privacyStatus": "private"}}
    generator = MagicMock(wraps=youtube.create_thumbnail)
    monkeypatch.setattr(youtube, "create_thumbnail", generator)
    monkeypatch.setattr(youtube, "VideoValidator", MagicMock())
    monkeypatch.setattr(youtube, "Settings", lambda: Settings(_env_file=None))

    def authorize(*args):
        assert thumbnail.is_file()
        return publisher

    monkeypatch.setattr(youtube.YouTubePublisher, "authorize", authorize)
    monkeypatch.setattr("sys.argv", [
        "cli.youtube", "--niche", "economics", "upload", "--file", str(video),
        "--from-run", str(tmp_path), "--title", "Custom title", "--generate-thumbnail",
    ])

    assert youtube.main() == 0

    with Image.open(thumbnail) as image:
        assert image.size == expected_size
        red, _, blue = image.convert("RGB").getpixel(
            (expected_size[0] // 2, int(expected_size[1] * 0.62))
        )
        assert red > blue if expected_color == "red" else blue > red
    assert generator.call_args.kwargs["title"] == "Custom title"
    assert generator.call_args.kwargs["video_path"] is None
    publisher.wait_for_processing.assert_called_once_with("video-one", timeout=1800)
    publisher.set_thumbnail.assert_called_once_with("video-one", thumbnail)
    assert json.loads(capsys.readouterr().out)["video_id"] == "video-one"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is required for video thumbnails")
@pytest.mark.parametrize("legacy", [False, True])
def test_upload_generates_thumbnail_from_ai_video(tmp_path, monkeypatch, legacy) -> None:
    _saved_data_run(tmp_path, "short", "ai_video")
    if not legacy:
        (tmp_path / "run_metadata.json").write_text(json.dumps({
            "video_format": "short", "ai_video_only": True,
        }))
    video = tmp_path / "final_short.mp4"
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
        "color=c=red:s=64x64:r=10:d=2", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video),
    ], check=True)
    publisher = MagicMock()
    publisher.create_video.return_value = {"id": "video-one", "status": {"privacyStatus": "private"}}
    monkeypatch.setattr(youtube, "VideoValidator", MagicMock())
    monkeypatch.setattr(youtube.YouTubePublisher, "authorize", lambda *args: publisher)
    monkeypatch.setattr(youtube, "Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr("sys.argv", [
        "cli.youtube", "--niche", "economics", "upload", "--file", str(video),
        "--from-run", str(tmp_path), "--generate-thumbnail",
    ])

    assert youtube.main() == 0

    thumbnail = tmp_path / "thumbnail.png"
    with Image.open(thumbnail) as image:
        assert image.size == (1080, 1920)
        red, green, blue = image.convert("RGB").getpixel((540, 1190))
        assert red > 200 and green < 50 and blue < 50
    publisher.set_thumbnail.assert_called_once_with("video-one", thumbnail)


def test_story_thumbnail_uses_video_frame(tmp_path, monkeypatch) -> None:
    (tmp_path / "run_metadata.json").write_text(json.dumps({"video_format": "short"}))
    (tmp_path / "story_context.json").touch()
    video = tmp_path / "final_short.mp4"
    create = MagicMock(return_value=tmp_path / "thumbnail.png")
    monkeypatch.setattr(youtube, "create_thumbnail", create)

    youtube._generate_run_thumbnail(tmp_path, video, "Story title")

    create.assert_called_once_with(
        tmp_path, "short", video_path=video, overwrite=False, title="Story title",
    )


@pytest.mark.parametrize("visual_mode", ["images", "hybrid"])
def test_data_visual_thumbnail_uses_video_frame(tmp_path, monkeypatch, visual_mode) -> None:
    (tmp_path / "run_metadata.json").write_text(json.dumps({
        "video_format": "short", "visual_mode": visual_mode,
    }))
    video = tmp_path / "final_short.mp4"
    create = MagicMock(return_value=tmp_path / "thumbnail.png")
    monkeypatch.setattr(youtube, "create_thumbnail", create)
    youtube._generate_run_thumbnail(tmp_path, video, "Data title")
    create.assert_called_once_with(
        tmp_path, "short", video_path=video, overwrite=False, title="Data title",
    )


def test_generated_thumbnail_does_not_overwrite_existing_file(tmp_path, monkeypatch) -> None:
    _saved_data_run(tmp_path, "short", "charts")
    video = tmp_path / "final_short.mp4"
    video.write_bytes(b"video")
    thumbnail = tmp_path / "thumbnail.png"
    thumbnail.write_bytes(b"existing image")
    authorize = MagicMock()
    monkeypatch.setattr(youtube.YouTubePublisher, "authorize", authorize)
    monkeypatch.setattr(youtube, "Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr("sys.argv", [
        "cli.youtube", "--niche", "economics", "upload", "--file", str(video),
        "--from-run", str(tmp_path), "--generate-thumbnail",
    ])

    with pytest.raises(FileExistsError, match="Thumbnail already exists"):
        youtube.main()
    assert thumbnail.read_bytes() == b"existing image"
    authorize.assert_not_called()


def test_generated_thumbnail_requires_saved_run_before_authorization(tmp_path, monkeypatch) -> None:
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video")
    authorize = MagicMock()
    monkeypatch.setattr(youtube.YouTubePublisher, "authorize", authorize)
    monkeypatch.setattr(youtube, "Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr("sys.argv", [
        "cli.youtube", "--niche", "economics", "upload", "--file", str(video),
        "--title", "Title", "--generate-thumbnail",
    ])

    with pytest.raises(ValueError, match="requires --from-run"):
        youtube.main()
    authorize.assert_not_called()


def test_generated_thumbnail_requires_unambiguous_all_format_video(tmp_path, monkeypatch) -> None:
    _saved_data_run(tmp_path, "all", "charts")
    video = tmp_path / "renamed.mp4"
    video.write_bytes(b"video")
    authorize = MagicMock()
    monkeypatch.setattr(youtube.YouTubePublisher, "authorize", authorize)
    monkeypatch.setattr(youtube, "Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr("sys.argv", [
        "cli.youtube", "--niche", "economics", "upload", "--file", str(video),
        "--from-run", str(tmp_path), "--generate-thumbnail",
    ])

    with pytest.raises(ValueError, match="all-format run"):
        youtube.main()
    authorize.assert_not_called()


def test_generated_short_thumbnail_requires_vertical_chart_for_all_format_run(
    tmp_path, monkeypatch,
) -> None:
    _saved_data_run(tmp_path, "all", "charts")
    video = tmp_path / "final_short.mp4"
    video.write_bytes(b"video")
    charts = tmp_path / "charts"
    charts.mkdir()
    Image.new("RGB", (20, 20), "red").save(charts / "scene_01.png")
    authorize = MagicMock()
    monkeypatch.setattr(youtube.YouTubePublisher, "authorize", authorize)
    monkeypatch.setattr(youtube, "Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr("sys.argv", [
        "cli.youtube", "--niche", "economics", "upload", "--file", str(video),
        "--from-run", str(tmp_path), "--generate-thumbnail",
    ])

    with pytest.raises(FileNotFoundError, match="short.png"):
        youtube.main()
    assert not (tmp_path / "thumbnail.png").exists()
    authorize.assert_not_called()


def test_generated_thumbnail_and_supplied_thumbnail_are_exclusive() -> None:
    with pytest.raises(SystemExit):
        youtube.build_parser().parse_args([
            "--niche", "economics", "upload", "--file", "video.mp4",
            "--thumbnail", "image.png", "--generate-thumbnail",
        ])


def test_generated_thumbnail_failure_after_upload_preserves_id_and_image(
    tmp_path, monkeypatch, capsys,
) -> None:
    _saved_data_run(tmp_path, "short", "charts")
    charts = tmp_path / "charts"
    charts.mkdir()
    Image.new("RGB", (20, 20), "red").save(charts / "scene_01.png")
    video = tmp_path / "final_short.mp4"
    video.write_bytes(b"video")
    publisher = MagicMock()
    publisher.create_video.return_value = {"id": "video-one", "status": {"privacyStatus": "private"}}
    publisher.wait_for_processing.side_effect = TimeoutError("still processing")
    monkeypatch.setattr(youtube, "VideoValidator", MagicMock())
    monkeypatch.setattr(youtube.YouTubePublisher, "authorize", lambda *args: publisher)
    monkeypatch.setattr(youtube, "Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr("sys.argv", [
        "cli.youtube", "--niche", "economics", "upload", "--file", str(video),
        "--from-run", str(tmp_path), "--generate-thumbnail",
    ])

    with pytest.raises(RuntimeError, match="Do not upload again"):
        youtube.main()
    assert json.loads(capsys.readouterr().out)["video_id"] == "video-one"
    assert (tmp_path / "thumbnail.png").is_file()
    publisher.set_thumbnail.assert_not_called()


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is required for video thumbnails")
def test_existing_video_generates_and_sets_thumbnail_from_local_video(
    tmp_path, monkeypatch, capsys,
) -> None:
    _saved_data_run(tmp_path, "short", "charts")
    video = tmp_path / "final_short.mp4"
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
        "color=c=red:s=64x64:r=10:d=2", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video),
    ], check=True)
    publisher = MagicMock()
    publisher.set_thumbnail.return_value = {"items": [{"kind": "thumbnail"}]}
    monkeypatch.setattr(youtube.YouTubePublisher, "authorize", lambda *args: publisher)
    monkeypatch.setattr(youtube, "Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr("sys.argv", [
        "cli.youtube", "--niche", "economics", "thumbnail", "video-one",
        "--generate-thumbnail", "--from-run", str(tmp_path),
    ])

    assert youtube.main() == 0

    thumbnail = tmp_path / "thumbnail.png"
    with Image.open(thumbnail) as image:
        assert image.size == (1080, 1920)
        red, green, blue = image.convert("RGB").getpixel((540, 1190))
        assert red > 200 and green < 50 and blue < 50
    publisher.wait_for_processing.assert_called_once_with("video-one", timeout=1800)
    publisher.set_thumbnail.assert_called_once_with("video-one", thumbnail)
    publisher.create_video.assert_not_called()
    assert json.loads(capsys.readouterr().out)["items"][0]["kind"] == "thumbnail"


def test_existing_video_can_select_local_output_from_all_format_run(tmp_path, monkeypatch) -> None:
    _saved_data_run(tmp_path, "all", "ai_video")
    short = tmp_path / "final_short.mp4"
    long = tmp_path / "final_longform.mp4"
    short.write_bytes(b"short")
    long.write_bytes(b"long")
    thumbnail = tmp_path / "thumbnail.png"

    def create(*args, **kwargs):
        Image.new("RGB", (10, 10), "red").save(thumbnail)
        return thumbnail

    generator = MagicMock(side_effect=create)
    publisher = MagicMock()
    publisher.set_thumbnail.return_value = {"items": []}
    monkeypatch.setattr(youtube, "create_thumbnail", generator)
    monkeypatch.setattr(youtube.YouTubePublisher, "authorize", lambda *args: publisher)
    monkeypatch.setattr(youtube, "Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr("sys.argv", [
        "cli.youtube", "--niche", "economics", "thumbnail", "video-one",
        "--generate-thumbnail", "--from-run", str(tmp_path), "--video", str(short),
    ])

    assert youtube.main() == 0

    generator.assert_called_once_with(
        tmp_path, "short", video_path=short, overwrite=False, title="Saved title",
    )
    publisher.set_thumbnail.assert_called_once_with("video-one", thumbnail)
    publisher.create_video.assert_not_called()


def test_existing_video_requires_explicit_choice_if_run_has_two_outputs(tmp_path, monkeypatch) -> None:
    _saved_data_run(tmp_path, "all", "ai_video")
    (tmp_path / "final_short.mp4").write_bytes(b"short")
    (tmp_path / "final_longform.mp4").write_bytes(b"long")
    authorize = MagicMock()
    monkeypatch.setattr(youtube.YouTubePublisher, "authorize", authorize)
    monkeypatch.setattr(youtube, "Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr("sys.argv", [
        "cli.youtube", "--niche", "economics", "thumbnail", "video-one",
        "--generate-thumbnail", "--from-run", str(tmp_path),
    ])

    with pytest.raises(ValueError, match="specify --video"):
        youtube.main()
    assert not (tmp_path / "thumbnail.png").exists()
    authorize.assert_not_called()


def test_existing_video_generated_thumbnail_requires_run(tmp_path, monkeypatch) -> None:
    authorize = MagicMock()
    monkeypatch.setattr(youtube.YouTubePublisher, "authorize", authorize)
    monkeypatch.setattr(youtube, "Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr("sys.argv", [
        "cli.youtube", "--niche", "economics", "thumbnail", "video-one",
        "--generate-thumbnail",
    ])

    with pytest.raises(ValueError, match="requires --from-run"):
        youtube.main()
    authorize.assert_not_called()


def test_existing_video_generated_thumbnail_preserves_existing_image(tmp_path, monkeypatch) -> None:
    _saved_data_run(tmp_path, "short", "ai_video")
    (tmp_path / "final_short.mp4").write_bytes(b"video")
    thumbnail = tmp_path / "thumbnail.png"
    thumbnail.write_bytes(b"existing image")
    authorize = MagicMock()
    monkeypatch.setattr(youtube.YouTubePublisher, "authorize", authorize)
    monkeypatch.setattr(youtube, "Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr("sys.argv", [
        "cli.youtube", "--niche", "economics", "thumbnail", "video-one",
        "--generate-thumbnail", "--from-run", str(tmp_path),
    ])

    with pytest.raises(FileExistsError, match="Thumbnail already exists"):
        youtube.main()
    assert thumbnail.read_bytes() == b"existing image"
    authorize.assert_not_called()


def test_existing_video_still_accepts_thumbnail_file(tmp_path, monkeypatch) -> None:
    thumbnail = tmp_path / "existing.png"
    Image.new("RGB", (10, 10), "red").save(thumbnail)
    publisher = MagicMock()
    publisher.set_thumbnail.return_value = {"items": []}
    monkeypatch.setattr(youtube.YouTubePublisher, "authorize", lambda *args: publisher)
    monkeypatch.setattr(youtube, "Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr("sys.argv", [
        "cli.youtube", "--niche", "economics", "thumbnail", "video-one",
        "--file", str(thumbnail),
    ])

    assert youtube.main() == 0
    publisher.set_thumbnail.assert_called_once_with("video-one", thumbnail)
    publisher.create_video.assert_not_called()


def test_delete_confirmation_is_checked_before_authorization(monkeypatch: pytest.MonkeyPatch) -> None:
    authorize = MagicMock()
    monkeypatch.setattr(youtube.YouTubePublisher, "authorize", authorize)
    monkeypatch.setattr("sys.argv", [
        "cli.youtube", "--niche", "tech_sec", "delete", "video-one", "--confirm", "other",
    ])
    with pytest.raises(ValueError, match="--confirm"):
        youtube.main()
    authorize.assert_not_called()


def test_banner_command_validates_before_authorizing_and_updates_channel(tmp_path, monkeypatch, capsys):
    banner = tmp_path / "banner.jpg"
    authorize = MagicMock()
    monkeypatch.setattr(youtube.YouTubePublisher, "authorize", authorize)
    monkeypatch.setattr(youtube, "Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr("sys.argv", [
        "cli.youtube", "--niche", "economics", "banner", "--file", str(banner),
    ])
    with pytest.raises(ValueError, match="Banner"):
        youtube.main()
    authorize.assert_not_called()

    Image.new("RGB", (2048, 1152)).save(banner)
    publisher = authorize.return_value
    publisher.set_banner.return_value = {"url": "https://example.test/banner"}
    assert youtube.main() == 0
    publisher.set_banner.assert_called_once_with(banner)
    assert json.loads(capsys.readouterr().out)["url"] == "https://example.test/banner"


@pytest.mark.parametrize(("niche", "category"), [("science_space", "28"), ("economics", "27")])
def test_new_niche_uploads_have_channel_settings_and_categories(niche: str, category: str) -> None:
    args = youtube.build_parser().parse_args([
        "--niche", niche, "upload", "--file", "video.mp4", "--title", "Title",
    ])
    settings = Settings(
        _env_file=None, youtube_science_space_channel_id="space-channel",
        youtube_economics_channel_id="economics-channel",
    )
    assert youtube._upload_metadata(args).category_id == category
    assert settings.require_youtube_channel_id(niche).endswith("-channel")


@pytest.mark.parametrize(
    "niche",
    ["world_land_animals", "world_aquatic_animals", "world_trees", "world_birds", "world_flowers",
     "world_insects"],
)
def test_nature_manual_upload_defaults_to_education_category(niche: str) -> None:
    args = youtube.build_parser().parse_args([
        "--niche", niche, "upload", "--file", "video.mp4", "--title", "Title",
    ])
    assert youtube._upload_metadata(args).category_id == "27"


def test_story_manual_upload_category_matches_scheduler_and_allows_override() -> None:
    args = youtube.build_parser().parse_args([
        "--niche", "world_history", "upload", "--file", "video.mp4", "--title", "Title",
    ])
    assert youtube._upload_metadata(args).category_id == "27"
    args.category = "22"
    assert youtube._upload_metadata(args).category_id == "22"


def test_manual_upload_uses_configured_niche_category(monkeypatch) -> None:
    categories = MagicMock()
    categories.category_for.return_value = "22"
    monkeypatch.setattr(youtube, "YouTubeCategories", lambda: categories)
    args = youtube.build_parser().parse_args([
        "--niche", "world_history", "upload", "--file", "video.mp4", "--title", "Title",
    ])
    assert youtube._upload_metadata(args).category_id == "22"
    categories.category_for.assert_called_once_with("world_history")


def test_trending_command_uses_public_api_key_and_chart_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    class Request:
        def __init__(self, response):
            self.response = response

        def execute(self):
            return self.response

    class Videos:
        def list(self, **kwargs):
            calls.append(kwargs)
            return Request({
                "items": [{
                    "id": "video-id", "snippet": {
                        "title": "Trending topic", "channelTitle": "Channel",
                        "publishedAt": "2026-12-19T00:00:00Z",
                        "channelId": "channel-id", "description": "A description",
                        "tags": ["science"], "categoryId": "28",
                        "thumbnails": {"high": {"url": "https://example.test/thumb.jpg"}},
                    }, "statistics": {
                        "viewCount": "1234", "likeCount": "45", "commentCount": "6",
                    }, "contentDetails": {"duration": "PT1H2M3S", "definition": "hd",
                                          "caption": "true"},
                }],
                "nextPageToken": "next",
            })

    monkeypatch.setattr(youtube, "build", lambda *args, **kwargs: (
        calls.append((args, kwargs)) or SimpleNamespace(videos=lambda: Videos())
    ))
    args = youtube.build_parser().parse_args([
        "trending", "--region", "in", "--category", "28", "--limit", "3",
    ])
    result = youtube._fetch_trending(args, Settings(_env_file=None, youtube_api_key="secret-key"))

    assert calls[0] == (("youtube", "v3"), {"developerKey": "secret-key"})
    assert calls[1] == {
        "part": "id,snippet,statistics,contentDetails", "chart": "mostPopular",
        "regionCode": "IN", "maxResults": 3, "videoCategoryId": "28",
    }
    assert result["videos"][0]["url"] == "https://www.youtube.com/watch?v=video-id"
    assert result["videos"][0]["view_count"] == "1234"
    assert result["videos"][0]["duration_seconds"] == 3723
    assert result["videos"][0]["like_count"] == "45"
    assert result["videos"][0]["thumbnail"] == "https://example.test/thumb.jpg"
    assert result["next_page_token"] == "next"


def test_search_command_gets_statistics_for_keyword_results(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    class Request:
        def __init__(self, response):
            self.response = response

        def execute(self):
            return self.response

    class Api:
        def search(self):
            return SimpleNamespace(list=lambda **kwargs: (
                calls.append(("search", kwargs)) or Request({
                    "items": [{"id": {"videoId": "one"}}, {"id": {"videoId": "two"}}],
                    "nextPageToken": "next",
                })
            ))

        def videos(self):
            return SimpleNamespace(list=lambda **kwargs: (
                calls.append(("videos", kwargs)) or Request({
                    "items": [
                        {"id": "two", "snippet": {"title": "Second"},
                         "statistics": {"viewCount": "20"},
                         "contentDetails": {"duration": "PT59S"}},
                        {"id": "one", "snippet": {"title": "First"},
                         "statistics": {"viewCount": "10"},
                         "contentDetails": {"duration": "PT3M"}},
                    ],
                })
            ))

    monkeypatch.setattr(youtube, "build", lambda *args, **kwargs: Api())
    args = youtube.build_parser().parse_args([
        "search", "space science", "--published-after", "2026-12-01T00:00:00Z",
        "--order", "viewCount", "--duration", "short",
    ])
    result = youtube._fetch_search(args, Settings(_env_file=None, youtube_api_key="secret-key"))

    assert calls[0][1]["q"] == "space science"
    assert calls[0][1]["publishedAfter"] == "2026-12-01T00:00:00Z"
    assert calls[0][1]["videoDuration"] == "short"
    assert calls[1][1]["id"] == "one,two"
    assert [video["title"] for video in result["videos"]] == ["First", "Second"]
    assert [video["duration_seconds"] for video in result["videos"]] == [180, 59]
    assert result["next_page_token"] == "next"


@pytest.mark.parametrize(
    ("duration", "seconds"),
    [("PT5S", 5), ("PT1M2S", 62), ("PT2H3M4S", 7384), ("PT0S", 0), (None, None)],
)
def test_video_duration_parser(duration: str | None, seconds: int | None) -> None:
    assert youtube._duration_seconds(duration) == seconds


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["trending", "--limit", "51"], "--limit"),
        (["trending", "--region", "USA"], "--region"),
        (["trending", "--category", "science"], "--category"),
        (["search", "topic", "--published-after", "2026-12-01"], "timezone"),
    ],
)
def test_trend_options_are_validated_before_api_call(
    arguments: list[str], message: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    build = MagicMock()
    monkeypatch.setattr(youtube, "build", build)
    args = youtube.build_parser().parse_args(arguments)

    with pytest.raises(ValueError, match=message):
        youtube._fetch_trending(args, Settings(_env_file=None, youtube_api_key="secret-key")) \
            if args.action == "trending" else youtube._fetch_search(
                args, Settings(_env_file=None, youtube_api_key="secret-key")
            )
    build.assert_not_called()


def test_trend_main_does_not_require_niche_or_oauth(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
) -> None:
    monkeypatch.setattr("sys.argv", ["cli.youtube", "trending", "--region", "US"])
    monkeypatch.setattr(youtube, "Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr(youtube, "_fetch_trending", lambda args, settings: {"videos": []})
    authorize = MagicMock()
    monkeypatch.setattr(youtube.YouTubePublisher, "authorize", authorize)

    assert youtube.main() == 0
    assert json.loads(capsys.readouterr().out) == {"videos": []}
    authorize.assert_not_called()


def test_youtube_api_key_is_required_without_exposing_it() -> None:
    with pytest.raises(ValueError, match="YOUTUBE_API_KEY"):
        Settings(_env_file=None).require_youtube_api_key()


def test_trending_api_errors_are_reported_without_echoing_key(monkeypatch: pytest.MonkeyPatch) -> None:
    class Request:
        def execute(self):
            raise HttpError(
                httplib2.Response({"status": "403"}),
                b'{"error":{"message":"Access denied"}}',
                uri="https://youtube.googleapis.com/?key=secret-key",
            )

    class Videos:
        def list(self, **kwargs):
            return Request()

    monkeypatch.setattr(youtube, "build", lambda *args, **kwargs: (
        SimpleNamespace(videos=lambda: Videos())
    ))
    args = youtube.build_parser().parse_args(["trending"])

    with pytest.raises(RuntimeError, match="HTTP 403") as error:
        youtube._fetch_trending(args, Settings(_env_file=None, youtube_api_key="secret-key"))
    assert "secret-key" not in str(error.value)
