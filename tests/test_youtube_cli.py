import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import httplib2
from googleapiclient.errors import HttpError
from PIL import Image

import youtube
from config.settings import Settings
from core.models import DatasetSummary, MetricSeries, Observation, ScriptBlueprint, ScriptScene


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
        "youtube.py", "--niche", "economics", "upload", "--file", str(video),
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
        "youtube.py", "--niche", "economics", "upload", "--file", str(video),
        "--title", "Title", "--thumbnail", str(thumbnail),
    ])

    with pytest.raises(RuntimeError, match="Do not upload again"):
        youtube.main()
    assert json.loads(capsys.readouterr().out)["video_id"] == "video-one"


def test_delete_confirmation_is_checked_before_authorization(monkeypatch: pytest.MonkeyPatch) -> None:
    authorize = MagicMock()
    monkeypatch.setattr(youtube.YouTubePublisher, "authorize", authorize)
    monkeypatch.setattr("sys.argv", [
        "youtube.py", "--niche", "tech_sec", "delete", "video-one", "--confirm", "other",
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
        "youtube.py", "--niche", "economics", "banner", "--file", str(banner),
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
    ["world_land_animals", "world_aquatic_animals", "world_trees", "world_birds", "world_flowers"],
)
def test_nature_manual_upload_defaults_to_education_category(niche: str) -> None:
    args = youtube.build_parser().parse_args([
        "--niche", niche, "upload", "--file", "video.mp4", "--title", "Title",
    ])
    assert youtube._upload_metadata(args).category_id == "27"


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
    monkeypatch.setattr("sys.argv", ["youtube.py", "trending", "--region", "US"])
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
