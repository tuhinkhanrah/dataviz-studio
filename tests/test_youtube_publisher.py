import json
import os
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from google.auth.credentials import AnonymousCredentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from googleapiclient.http import MediaUploadProgress
from PIL import Image

from config.settings import Settings
from services.youtube_publisher import (
    INDIA,
    VideoMetadata,
    YouTubePublisher,
    next_eastern_morning,
    parse_publish_time,
    validate_banner_file,
)


@pytest.fixture
def api() -> MagicMock:
    service = MagicMock()
    service.channels.return_value.list.return_value.execute.return_value = {
        "items": [{
            "id": "channel-one",
            "contentDetails": {"relatedPlaylists": {"uploads": "uploads-one"}},
        }]
    }
    service.videos.return_value.list.return_value.execute.return_value = {
        "items": [{
            "id": "video-one",
            "snippet": {
                "channelId": "channel-one", "title": "Original", "description": "Original description",
                "tags": ["old"], "categoryId": "27", "defaultLanguage": "en-US",
                "defaultAudioLanguage": "en-US", "thumbnails": {"default": {}},
            },
            "status": {
                "privacyStatus": "private", "license": "youtube", "embeddable": True,
                "publicStatsViewable": True, "selfDeclaredMadeForKids": False,
                "publishAt": "2029-01-15T14:00:00Z", "uploadStatus": "processed",
            },
            "processingDetails": {"processingStatus": "succeeded"},
        }]
    }
    service.videos.return_value.update.return_value.execute.return_value = {"id": "video-one"}
    service.thumbnails.return_value.set.return_value.execute.return_value = {"items": [{}]}
    service.captions.return_value.insert.return_value.execute.return_value = {"id": "caption-one"}
    return service


@pytest.mark.parametrize(
    ("timestamp", "utc_hour", "india_hour"),
    [("2029-01-15T09:00", 14, 19), ("2029-07-15T09:00", 13, 18)],
)
def test_eastern_schedule_tracks_daylight_saving(timestamp, utc_hour, india_hour) -> None:
    result = parse_publish_time(timestamp)
    assert result.hour == utc_hour
    india = result.astimezone(INDIA)
    assert (india.hour, india.minute) == (india_hour, 30)


@pytest.mark.parametrize(
    "timestamp", ["2029-03-11T02:30", "2029-11-04T01:30"]
)
def test_dst_nonexistent_or_ambiguous_time_is_rejected(timestamp: str) -> None:
    with pytest.raises(ValueError, match="daylight|ambiguous"):
        parse_publish_time(timestamp)


def test_explicit_offset_resolves_ambiguous_time_and_next_morning_rolls_forward() -> None:
    assert parse_publish_time("2029-11-04T01:30-05:00").hour == 6
    assert next_eastern_morning(datetime(2029, 7, 1, 13, tzinfo=timezone.utc)) == datetime(
        2029, 7, 2, 13, tzinfo=timezone.utc
    )


def test_upload_is_resumable_private_and_uses_us_language(api: MagicMock, tmp_path: Path) -> None:
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video")
    request = api.videos.return_value.insert.return_value
    progress = MagicMock()
    progress.progress.return_value = 0.5
    request.next_chunk.side_effect = [(progress, None), (None, {"id": "video-one"})]
    publisher = YouTubePublisher(api, "channel-one")

    result = publisher.create_video(video, VideoMetadata(title="A title", category_id="27"))

    assert result["id"] == "video-one"
    body = api.videos.return_value.insert.call_args.kwargs["body"]
    assert body["status"] == {"privacyStatus": "private"}
    assert body["snippet"]["defaultLanguage"] == body["snippet"]["defaultAudioLanguage"] == "en-US"
    assert api.videos.return_value.insert.call_args.kwargs["media_body"].resumable() is True
    assert all(call.kwargs == {"num_retries": 5} for call in request.next_chunk.call_args_list)


def test_upload_reports_transfer_estimate_after_a_progress_event(api: MagicMock, tmp_path: Path) -> None:
    video = tmp_path / "video.mp4"
    video.write_bytes(b"0123456789")
    api.videos.return_value.insert.return_value.next_chunk.side_effect = [
        (MediaUploadProgress(5, 10), None), (None, {"id": "video-one"}),
    ]
    progress = MagicMock()

    YouTubePublisher(api, "channel-one").create_video(
        video, VideoMetadata(title="A title", category_id="27"), on_progress=progress,
    )

    progress.assert_called_once()
    fraction, eta = progress.call_args.args
    assert fraction == 0.5
    assert eta is not None and eta >= 0


def test_upload_does_not_invent_eta_before_progress(api: MagicMock, tmp_path: Path) -> None:
    video = tmp_path / "video.mp4"
    video.write_bytes(b"0123456789")
    api.videos.return_value.insert.return_value.next_chunk.side_effect = [
        (MediaUploadProgress(0, 10), None), (None, {"id": "video-one"}),
    ]
    progress = MagicMock()
    YouTubePublisher(api, "channel-one").create_video(
        video, VideoMetadata(title="A title", category_id="27"), on_progress=progress,
    )
    progress.assert_called_once_with(0.0, None)


def test_upload_schedule_requires_private_and_future_time() -> None:
    scheduled = parse_publish_time("2029-07-15T09:00")
    body = VideoMetadata(title="Title", category_id="27", publish_at=scheduled).body()
    assert body["status"] == {"privacyStatus": "private", "publishAt": "2029-07-15T13:00:00Z"}
    with pytest.raises(ValueError, match="private"):
        VideoMetadata(title="Title", category_id="27", privacy="public", publish_at=scheduled)
    with pytest.raises(ValueError, match="future"):
        VideoMetadata(title="Title", category_id="27", publish_at=datetime(2000, 1, 1, tzinfo=timezone.utc))


def test_upload_retries_a_transient_connection_error(
    api: MagicMock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video")
    request = api.videos.return_value.insert.return_value
    request.next_chunk.side_effect = [ConnectionError("fixture"), (None, {"id": "video-one"})]
    monkeypatch.setattr("services.youtube_publisher.time.sleep", lambda _: None)

    result = YouTubePublisher(api, "channel-one").create_video(
        video, VideoMetadata(title="Title", category_id="27")
    )

    assert result["id"] == "video-one"
    assert request.next_chunk.call_count == 2


def test_upload_stops_after_repeated_network_failures(
    api: MagicMock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video")
    api.videos.return_value.insert.return_value.next_chunk.side_effect = ConnectionError("fixture")
    monkeypatch.setattr("services.youtube_publisher.time.sleep", lambda _: None)

    with pytest.raises(RuntimeError, match="Check YouTube Studio"):
        YouTubePublisher(api, "channel-one").create_video(
            video, VideoMetadata(title="Title", category_id="27")
        )


def test_wrong_or_ambiguous_channel_cannot_upload(api: MagicMock, tmp_path: Path) -> None:
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video")
    api.channels.return_value.list.return_value.execute.return_value["items"].append({"id": "other"})

    with pytest.raises(ValueError, match="does not match"):
        YouTubePublisher(api, "channel-one").create_video(
            video, VideoMetadata(title="Title", category_id="27")
        )
    api.videos.return_value.insert.assert_not_called()


def test_list_uses_owned_uploads_playlist_and_page_token(api: MagicMock) -> None:
    publisher = YouTubePublisher(api, "channel-one")
    publisher.list_videos(page_size=10, page_token="next")
    assert api.playlistItems.return_value.list.call_args.kwargs == {
        "part": "snippet,contentDetails", "playlistId": "uploads-one",
        "maxResults": 10, "pageToken": "next",
    }


def _channel_branding_responses(
    api: MagicMock, channel: dict, *, channel_id="channel-one", snippet=None,
) -> None:
    identity = api.channels.return_value.list.return_value.execute.return_value
    api.channels.return_value.list.return_value.execute.side_effect = [
        identity,
        {"items": [{
            "id": channel_id,
            "snippet": {"defaultLanguage": "en-US"} if snippet is None else snippet,
            "brandingSettings": {"channel": channel, "image": {"bannerExternalUrl": "read-only"}},
        }]},
    ]
    api.channels.return_value.update.return_value.execute.return_value = {"id": "channel-one"}


def test_channel_description_update_preserves_writable_branding(api: MagicMock) -> None:
    _channel_branding_responses(api, {
        "title": "Read-only title", "description": "Original", "keywords": '"old keyword"',
        "country": "US", "defaultLanguage": "en-US", "unsubscribedTrailer": "trailer",
        "trackingAnalyticsAccountId": "tracking",
    })

    YouTubePublisher(api, "channel-one").update_channel(description="Updated description")

    assert api.channels.return_value.update.call_args.kwargs == {
        "part": "brandingSettings",
        "body": {"id": "channel-one", "brandingSettings": {"channel": {
            "description": "Updated description", "keywords": '"old keyword"',
            "country": "US", "defaultLanguage": "en-US", "unsubscribedTrailer": "trailer",
            "trackingAnalyticsAccountId": "tracking",
        }}},
    }


def test_channel_keywords_merge_without_duplicates_and_preserve_description(api: MagicMock) -> None:
    _channel_branding_responses(api, {
        "description": "Original", "keywords": '"Big Tech Earnings" existing',
        "defaultLanguage": "en-US",
    })

    YouTubePublisher(api, "channel-one").update_channel(
        keywords=["big tech earnings", "SEC filings", "existing"],
    )

    channel = api.channels.return_value.update.call_args.kwargs["body"]["brandingSettings"]["channel"]
    assert channel["description"] == "Original"
    assert channel["keywords"] == '"Big Tech Earnings" existing "SEC filings"'


@pytest.mark.parametrize("channel", [
    {"defaultLanguage": "en-US", "keywords": "a" * 499},
    {"defaultLanguage": "en-US", "keywords": '"unfinished'},
])
def test_channel_keywords_reject_overflow_or_malformed_existing_values(api: MagicMock, channel) -> None:
    _channel_branding_responses(api, channel)
    with pytest.raises(ValueError):
        YouTubePublisher(api, "channel-one").update_channel(keywords=["new keyword"])
    api.channels.return_value.update.assert_not_called()


def test_channel_update_rejects_mismatched_branding_response(api: MagicMock) -> None:
    _channel_branding_responses(api, {"defaultLanguage": "en-US"}, channel_id="other")
    with pytest.raises(ValueError, match="different or ambiguous"):
        YouTubePublisher(api, "channel-one").update_channel(description="Updated")
    api.channels.return_value.update.assert_not_called()


def test_channel_update_requires_known_default_language(api: MagicMock) -> None:
    _channel_branding_responses(api, {}, snippet={})
    with pytest.raises(RuntimeError, match="default language"):
        YouTubePublisher(api, "channel-one").update_channel(description="Updated")
    api.channels.return_value.update.assert_not_called()


def test_channel_update_preserves_language_from_snippet_when_branding_omits_it(api: MagicMock) -> None:
    _channel_branding_responses(api, {"description": "Original"})

    YouTubePublisher(api, "channel-one").update_channel(description="Updated")

    channel = api.channels.return_value.update.call_args.kwargs["body"]["brandingSettings"]["channel"]
    assert channel["defaultLanguage"] == "en-US"


def test_update_preserves_metadata_and_does_not_send_read_only_fields(api: MagicMock) -> None:
    publisher = YouTubePublisher(api, "channel-one")
    publisher.update_video("video-one", description="Updated")
    args = api.videos.return_value.update.call_args.kwargs
    assert args["part"] == "snippet"
    assert args["body"] == {
        "id": "video-one",
        "snippet": {
            "title": "Original", "description": "Updated", "tags": ["old"],
            "categoryId": "27", "defaultLanguage": "en-US", "defaultAudioLanguage": "en-US",
        },
    }


def test_video_update_rejects_changed_description(api: MagicMock) -> None:
    with pytest.raises(RuntimeError, match="description changed"):
        YouTubePublisher(api, "channel-one").update_video(
            "video-one", description="With hashtags", expected_description="Outdated description",
        )
    api.videos.return_value.update.assert_not_called()


def test_status_update_preserves_schedule_and_other_settings(api: MagicMock) -> None:
    YouTubePublisher(api, "channel-one").update_video("video-one", synthetic_media=True)
    body = api.videos.return_value.update.call_args.kwargs["body"]
    assert body["status"] == {
        "privacyStatus": "private", "license": "youtube", "embeddable": True,
        "publicStatsViewable": True, "selfDeclaredMadeForKids": False,
        "publishAt": "2029-01-15T14:00:00Z", "containsSyntheticMedia": True,
    }
    assert "snippet" not in body


def test_update_to_public_removes_pending_schedule(api: MagicMock) -> None:
    YouTubePublisher(api, "channel-one").update_video("video-one", privacy="public")
    status = api.videos.return_value.update.call_args.kwargs["body"]["status"]
    assert status["privacyStatus"] == "public"
    assert "publishAt" not in status
    assert "containsSyntheticMedia" not in status


def test_update_schedules_private_and_can_cancel_schedule(api: MagicMock) -> None:
    publisher = YouTubePublisher(api, "channel-one")
    publisher.update_video("video-one", publish_at=parse_publish_time("2029-07-15T09:00"))
    status = api.videos.return_value.update.call_args.kwargs["body"]["status"]
    assert status["privacyStatus"] == "private"
    assert status["publishAt"] == "2029-07-15T13:00:00Z"
    publisher.update_video("video-one", cancel_schedule=True)
    status = api.videos.return_value.update.call_args.kwargs["body"]["status"]
    assert "publishAt" not in status


def test_update_cannot_overwrite_unknown_status_settings(api: MagicMock) -> None:
    item = api.videos.return_value.list.return_value.execute.return_value["items"][0]
    del item["status"]["embeddable"]
    with pytest.raises(ValueError, match="embeddable"):
        YouTubePublisher(api, "channel-one").update_video("video-one", privacy="unlisted")
    api.videos.return_value.update.assert_not_called()


def test_wrong_owner_and_unconfirmed_deletion_are_rejected(api: MagicMock) -> None:
    publisher = YouTubePublisher(api, "channel-one")
    with pytest.raises(ValueError, match="confirmation"):
        publisher.delete_video("video-one", confirm="other")
    item = api.videos.return_value.list.return_value.execute.return_value["items"][0]
    item["snippet"]["channelId"] = "other"
    with pytest.raises(ValueError, match="does not belong"):
        publisher.delete_video("video-one", confirm="video-one")
    api.videos.return_value.delete.assert_not_called()


def test_confirmed_delete_and_thumbnail_require_finished_processing(api: MagicMock, tmp_path: Path) -> None:
    publisher = YouTubePublisher(api, "channel-one")
    thumbnail = tmp_path / "thumbnail.png"
    thumbnail.write_bytes(b"image")
    item = api.videos.return_value.list.return_value.execute.return_value["items"][0]
    item["processingDetails"]["processingStatus"] = "processing"
    with pytest.raises(RuntimeError, match="not finished"):
        publisher.set_thumbnail("video-one", thumbnail)
    item["processingDetails"]["processingStatus"] = "succeeded"
    publisher.set_thumbnail("video-one", thumbnail)
    api.thumbnails.return_value.set.assert_called_once()
    publisher.delete_video("video-one", confirm="video-one")
    api.videos.return_value.delete.assert_called_once_with(id="video-one")


@pytest.mark.parametrize(("extension", "mime"), [("jpg", "image/jpeg"), ("png", "image/png")])
def test_banner_upload_verifies_channel_and_uses_banner_endpoint(api, tmp_path, extension, mime):
    banner = tmp_path / f"banner.{extension}"
    Image.new("RGB", (2048, 1152), "blue").save(banner)
    api.channelBanners.return_value.insert.return_value.execute.return_value = {"url": "https://example.test/banner"}
    result = YouTubePublisher(api, "channel-one").set_banner(banner)

    assert result["url"] == "https://example.test/banner"
    arguments = api.channelBanners.return_value.insert.call_args.kwargs
    assert arguments["channelId"] == "channel-one"
    assert arguments["media_body"].mimetype() == mime
    assert arguments["media_body"].stream().closed
    api.channels.return_value.update.assert_not_called()


def test_banner_rejects_wrong_channel_and_unconfirmed_response(api, tmp_path):
    banner = tmp_path / "banner.png"
    Image.new("RGB", (2048, 1152)).save(banner)
    api.channels.return_value.list.return_value.execute.return_value["items"][0]["id"] = "other"
    with pytest.raises(ValueError, match="does not match"):
        YouTubePublisher(api, "channel-one").set_banner(banner)
    api.channelBanners.return_value.insert.assert_not_called()

    api.channels.return_value.list.return_value.execute.return_value["items"][0]["id"] = "channel-one"
    api.channelBanners.return_value.insert.return_value.execute.return_value = {"url": ""}
    with pytest.raises(RuntimeError, match="check Studio"):
        YouTubePublisher(api, "channel-one").set_banner(banner)


def test_banner_request_matches_installed_youtube_api_schema(tmp_path):
    banner = tmp_path / "banner.jpg"
    Image.new("RGB", (2048, 1152)).save(banner)
    service = build("youtube", "v3", credentials=AnonymousCredentials(),
                    cache_discovery=False, static_discovery=True)
    media = MediaFileUpload(str(banner), mimetype="image/jpeg")
    try:
        request = service.channelBanners().insert(channelId="channel-one", media_body=media)
        assert request.method == "POST"
        assert "/upload/youtube/v3/channelBanners/insert" in request.uri
        assert "channelId=channel-one" in request.uri
    finally:
        media.stream().close()


def test_banner_validates_format_size_and_dimensions(tmp_path):
    with pytest.raises(ValueError, match="existing PNG or JPEG"):
        validate_banner_file(tmp_path / "missing.png")
    banner = tmp_path / "banner.png"
    banner.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="valid, readable"):
        validate_banner_file(banner)
    Image.new("RGB", (2048, 1152)).save(banner, format="JPEG")
    with pytest.raises(ValueError, match="contents must match"):
        validate_banner_file(banner)
    Image.new("RGB", (1600, 900)).save(banner)
    with pytest.raises(ValueError, match="2048x1152"):
        validate_banner_file(banner)
    Image.new("RGB", (2048, 1200)).save(banner)
    with pytest.raises(ValueError, match="16:9"):
        validate_banner_file(banner)
    with banner.open("wb") as file:
        file.truncate(6 * 1024 * 1024 + 1)
    with pytest.raises(ValueError, match="6 MiB"):
        validate_banner_file(banner)


def test_caption_upload_defaults_to_draft_and_checks_owner(api: MagicMock, tmp_path: Path) -> None:
    captions = tmp_path / "subtitles.srt"
    captions.write_text("1\n00:00:00,000 --> 00:00:01,000\nHello\n")
    publisher = YouTubePublisher(api, "channel-one")
    publisher.upload_captions("video-one", captions)

    arguments = api.captions.return_value.insert.call_args.kwargs
    assert arguments["body"] == {
        "snippet": {
            "videoId": "video-one", "language": "en-US", "name": "Captions", "isDraft": True,
        }
    }


def test_processing_failure_is_reported(api: MagicMock) -> None:
    item = api.videos.return_value.list.return_value.execute.return_value["items"][0]
    item["processingDetails"]["processingStatus"] = "failed"
    with pytest.raises(RuntimeError, match="processing failed"):
        YouTubePublisher(api, "channel-one").wait_for_processing("video-one")


def test_oauth_saves_separate_private_token_only_after_channel_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, api: MagicMock
) -> None:
    secret = tmp_path / "client.json"
    secret.write_text("{}")
    settings = Settings(
        _env_file=None, youtube_client_secrets_file=secret, youtube_token_dir=tmp_path / "tokens",
        youtube_economics_channel_id="channel-one",
    )
    credentials = MagicMock()
    credentials.valid = True
    credentials.to_json.return_value = '{"token": "fixture"}'
    flow = MagicMock()
    flow.run_local_server.return_value = credentials
    monkeypatch.setattr("services.youtube_publisher.InstalledAppFlow.from_client_secrets_file", lambda *a: flow)
    monkeypatch.setattr("services.youtube_publisher.build", lambda *a, **k: api)

    YouTubePublisher.authorize(settings, "economics")

    token = settings.youtube_token_dir / "token_economics.json"
    assert json.loads(token.read_text()) == {"token": "fixture"}
    assert os.stat(token).st_mode & 0o077 == 0
    assert not (settings.youtube_token_dir / "token_tech_sec.json").exists()


def test_oauth_does_not_save_token_for_wrong_channel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, api: MagicMock
) -> None:
    secret = tmp_path / "client.json"
    secret.write_text("{}")
    settings = Settings(
        _env_file=None, youtube_client_secrets_file=secret, youtube_token_dir=tmp_path / "tokens",
        youtube_tech_sec_channel_id="other",
    )
    flow = MagicMock()
    flow.run_local_server.return_value.valid = True
    monkeypatch.setattr("services.youtube_publisher.InstalledAppFlow.from_client_secrets_file", lambda *a: flow)
    monkeypatch.setattr("services.youtube_publisher.build", lambda *a, **k: api)

    with pytest.raises(ValueError, match="does not match"):
        YouTubePublisher.authorize(settings, "tech_sec")
    assert not (settings.youtube_token_dir / "token_tech_sec.json").exists()


def test_expired_oauth_token_is_refreshed_and_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, api: MagicMock
) -> None:
    token = tmp_path / "token_economics.json"
    token.write_text('{"fake": true}')
    token.chmod(0o600)
    settings = Settings(
        _env_file=None, youtube_token_dir=tmp_path, youtube_economics_channel_id="channel-one",
    )
    credentials = MagicMock()
    credentials.has_scopes.return_value = True
    credentials.expired = True
    credentials.refresh_token = "fixture"
    credentials.valid = True
    credentials.to_json.return_value = '{"refreshed": true}'
    monkeypatch.setattr(
        "services.youtube_publisher.Credentials.from_authorized_user_file", lambda *a: credentials
    )
    monkeypatch.setattr("services.youtube_publisher.build", lambda *a, **k: api)

    YouTubePublisher.authorize(settings, "economics")

    credentials.refresh.assert_called_once()
    assert json.loads(token.read_text()) == {"refreshed": True}


def test_oauth_refuses_insecure_existing_token(tmp_path: Path) -> None:
    token = tmp_path / "token_economics.json"
    token.write_text('{"fake": true}')
    token.chmod(0o644)
    settings = Settings(
        _env_file=None, youtube_token_dir=tmp_path, youtube_economics_channel_id="channel-one",
    )
    with pytest.raises(PermissionError, match="0600"):
        YouTubePublisher.authorize(settings, "economics")


def test_network_errors_do_not_become_success_shaped_results(api: MagicMock) -> None:
    api.channels.return_value.list.return_value.execute.side_effect = ConnectionError("unavailable")
    with pytest.raises(ConnectionError, match="unavailable"):
        YouTubePublisher(api, "channel-one").list_videos()
