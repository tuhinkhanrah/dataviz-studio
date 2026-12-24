import http.client
import logging
import math
import os
import random
import shlex
import tempfile
import time
from datetime import datetime, time as wall_time, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Literal
from zoneinfo import ZoneInfo

import httplib2
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from PIL import Image
from pydantic import BaseModel, Field, field_validator, model_validator

from config.settings import Settings

logger = logging.getLogger(__name__)
SCOPES = ["https://www.googleapis.com/auth/youtube.force-ssl"]
EASTERN = ZoneInfo("America/New_York")
INDIA = ZoneInfo("Asia/Kolkata")
Privacy = Literal["private", "unlisted", "public"]


def parse_publish_time(value: str) -> datetime:
    """Interpret a naive ISO timestamp in Eastern time and return UTC."""
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("Publish time must be an ISO timestamp, e.g. 2027-07-01T09:00.") from error
    if parsed.tzinfo is None:
        candidates = [
            parsed.replace(tzinfo=EASTERN, fold=fold)
            for fold in (0, 1)
        ]
        valid = [
            item for item in candidates
            if item.astimezone(timezone.utc).astimezone(EASTERN).replace(tzinfo=None) == parsed
        ]
        offsets = {item.utcoffset() for item in valid}
        if not valid:
            raise ValueError("That Eastern time does not exist due to daylight saving time.")
        if len(offsets) > 1:
            raise ValueError("That Eastern time is ambiguous; supply an explicit UTC offset.")
        parsed = valid[0]
    return parsed.astimezone(timezone.utc)


def next_eastern_morning(now: datetime | None = None) -> datetime:
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("Current time must include a timezone.")
    eastern_now = now.astimezone(EASTERN)
    candidate = datetime.combine(eastern_now.date(), wall_time(9), EASTERN)
    if candidate <= eastern_now + timedelta(minutes=1):
        candidate += timedelta(days=1)
    return candidate.astimezone(timezone.utc)


def _validate_publish_time(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Publish time must include a timezone.")
    value = value.astimezone(timezone.utc)
    if value <= datetime.now(timezone.utc) + timedelta(minutes=1):
        raise ValueError("Scheduled publish time must be at least one minute in the future.")
    return value


class VideoMetadata(BaseModel):
    title: str = Field(min_length=1, max_length=100)
    description: str = Field(default="", max_length=5000)
    tags: list[str] = Field(default_factory=list)
    category_id: str = Field(min_length=1)
    default_language: str = Field(default="en-US", min_length=1)
    audio_language: str = Field(default="en-US", min_length=1)
    privacy: Privacy = "private"
    publish_at: datetime | None = None
    made_for_kids: bool | None = None
    synthetic_media: bool | None = None

    @field_validator("title", "description")
    @classmethod
    def validate_text(cls, value: str) -> str:
        if "<" in value or ">" in value:
            raise ValueError("YouTube titles and descriptions cannot contain < or >.")
        if not value.strip() and value:
            raise ValueError("Text cannot contain only whitespace.")
        return value

    @field_validator("tags")
    @classmethod
    def validate_tags(cls, value: list[str]) -> list[str]:
        if any(not tag.strip() or len(tag) > 100 for tag in value):
            raise ValueError("Tags must be nonempty and at most 100 characters.")
        size = sum(len(tag) + (2 if " " in tag else 0) for tag in value)
        size += max(0, len(value) - 1)
        if size > 500:
            raise ValueError("YouTube tags exceed the 500-character limit.")
        return value

    @model_validator(mode="after")
    def validate_schedule(self) -> "VideoMetadata":
        if self.publish_at is not None and self.privacy != "private":
            raise ValueError("Scheduled videos must be private.")
        _validate_publish_time(self.publish_at)
        return self

    def body(self) -> dict[str, Any]:
        snippet: dict[str, Any] = {
            "title": self.title,
            "description": self.description,
            "tags": self.tags,
            "categoryId": self.category_id,
            "defaultLanguage": self.default_language,
            "defaultAudioLanguage": self.audio_language,
        }
        status: dict[str, Any] = {"privacyStatus": self.privacy}
        if self.publish_at is not None:
            status["publishAt"] = _youtube_time(self.publish_at)
        if self.made_for_kids is not None:
            status["selfDeclaredMadeForKids"] = self.made_for_kids
        if self.synthetic_media is not None:
            status["containsSyntheticMedia"] = self.synthetic_media
        return {"snippet": snippet, "status": status}


def _youtube_time(value: datetime) -> str:
    result = _validate_publish_time(value)
    assert result is not None
    if result.microsecond:
        result = result.replace(microsecond=0) + timedelta(seconds=1)
    return result.isoformat(timespec="seconds").replace("+00:00", "Z")


def validate_video_file(video: Path) -> None:
    if not video.is_file() or video.stat().st_size == 0:
        raise ValueError(f"Video file does not exist or is empty: {video}")


def validate_thumbnail_file(image: Path) -> str:
    suffix = image.suffix.lower()
    if suffix not in (".png", ".jpg", ".jpeg") or not image.is_file():
        raise ValueError("Thumbnail must be an existing PNG or JPEG file.")
    if not 4 <= image.stat().st_size <= 50 * 1024 * 1024:
        raise ValueError("Thumbnail must be between 4 bytes and 50 MiB.")
    return "image/png" if suffix == ".png" else "image/jpeg"


def validate_banner_file(image: Path) -> str:
    suffix = image.suffix.lower()
    if suffix not in (".png", ".jpg", ".jpeg") or not image.is_file():
        raise ValueError("Banner must be an existing PNG or JPEG file.")
    if not 0 < image.stat().st_size <= 6 * 1024 * 1024:
        raise ValueError("Banner must be nonempty and no larger than 6 MiB.")
    try:
        with Image.open(image) as banner:
            expected_format = "PNG" if suffix == ".png" else "JPEG"
            if banner.format != expected_format:
                raise ValueError("Banner file contents must match its PNG or JPEG extension.")
            width, height = banner.size
            if width < 2048 or height < 1152 or width * 9 != height * 16:
                raise ValueError("Banner must be 16:9 and at least 2048x1152 pixels.")
            banner.verify()
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError(f"Banner is not a valid, readable image: {image}") from error
    return "image/png" if suffix == ".png" else "image/jpeg"


def validate_caption_file(captions: Path) -> None:
    if captions.suffix.lower() != ".srt" or not captions.is_file():
        raise ValueError("Captions must be an existing timed SRT file.")
    if not 0 < captions.stat().st_size <= 20 * 1024 * 1024:
        raise ValueError("Caption file must be nonempty and no larger than 20 MiB.")


def validate_channel_description(description: str) -> None:
    if not description.strip() or len(description) > 1000:
        raise ValueError("Channel description must be nonblank and at most 1,000 characters.")


def merge_channel_keywords(existing: str, keywords: list[str]) -> str:
    if not keywords or any(
        not isinstance(keyword, str) or not keyword.strip() or keyword != keyword.strip()
        or '"' in keyword or "\\" in keyword or any(char in keyword for char in "\r\n\t")
        for keyword in keywords
    ):
        raise ValueError("Channel keywords must be nonblank strings without quotes or control whitespace.")
    lexer = shlex.shlex(existing, posix=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    lexer.quotes = '"'
    lexer.escape = ""
    try:
        present = {keyword.casefold() for keyword in lexer}
    except ValueError as error:
        raise ValueError("Existing channel keywords are malformed; inspect them in YouTube Studio.") from error
    additions = []
    for keyword in keywords:
        if keyword.casefold() not in present:
            additions.append(f'"{keyword}"' if " " in keyword else keyword)
            present.add(keyword.casefold())
    combined = " ".join(part for part in (existing.strip(), *additions) if part)
    if len(combined) > 500:
        raise ValueError("Combined channel keywords exceed 500 characters; review them in YouTube Studio.")
    return combined


class YouTubePublisher:
    def __init__(self, service: Any, channel_id: str) -> None:
        if not channel_id.strip():
            raise ValueError("An expected YouTube channel ID is required.")
        self.service = service
        self.channel_id = channel_id
        self._channel: dict[str, Any] | None = None

    @classmethod
    def authorize(
        cls, settings: Settings, niche: str, *, allow_interactive: bool = True,
    ) -> "YouTubePublisher":
        channel_id = settings.require_youtube_channel_id(niche)
        token_path = settings.youtube_token_dir / f"token_{niche}.json"
        credentials = None
        changed = False
        if token_path.exists():
            if token_path.stat().st_mode & 0o077:
                raise PermissionError(f"Restrict YouTube token permissions to 0600: {token_path}")
            credentials = Credentials.from_authorized_user_file(str(token_path))
            if not credentials.has_scopes(SCOPES):
                logger.info("Saved YouTube credentials lack the required scope; requesting authorization")
                credentials = None
        if credentials and credentials.expired and credentials.refresh_token:
            credentials.refresh(Request())
            changed = True
        if not credentials or not credentials.valid:
            if not allow_interactive:
                raise RuntimeError(
                    f"YouTube authorization is required for {niche}. Run "
                    f"'python -m cli.youtube --niche {niche} list' interactively first."
                )
            if not settings.youtube_client_secrets_file.is_file():
                raise FileNotFoundError(
                    f"OAuth desktop client file not found: {settings.youtube_client_secrets_file}"
                )
            logger.info("Starting YouTube OAuth authorization for %s", niche)
            flow = InstalledAppFlow.from_client_secrets_file(
                str(settings.youtube_client_secrets_file), SCOPES
            )
            credentials = flow.run_local_server(port=0, prompt="consent")
            if not credentials.refresh_token:
                raise RuntimeError("YouTube authorization did not return a refresh token; authorize again.")
            changed = True
        publisher = cls(build("youtube", "v3", credentials=credentials), channel_id)
        try:
            publisher._channel_info()
        except ValueError as error:
            raise ValueError(
                f"{error} If saved credentials point to the wrong channel, remove "
                f"{token_path} and authorize again."
            ) from error
        if changed:
            token_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            temp_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=token_path.parent, delete=False
                ) as file:
                    temp_path = Path(file.name)
                    file.write(credentials.to_json())
                    file.flush()
                    os.fsync(file.fileno())
                temp_path.replace(token_path)
            finally:
                if temp_path is not None:
                    temp_path.unlink(missing_ok=True)
        return publisher

    def _channel_info(self) -> dict[str, Any]:
        if self._channel is None:
            response = self.service.channels().list(
                part="id,contentDetails", mine=True
            ).execute(num_retries=3)
            items = response.get("items", [])
            if len(items) != 1 or items[0].get("id") != self.channel_id:
                raise ValueError(
                    f"Authorized YouTube channel does not match configured channel {self.channel_id}. "
                    "Authorize the intended channel before retrying."
                )
            self._channel = items[0]
        return self._channel

    def create_video(
        self, video: Path, metadata: VideoMetadata, *,
        on_progress: Callable[[float, float | None], None] | None = None,
    ) -> dict[str, Any]:
        validate_video_file(video)
        self._channel_info()
        body = metadata.body()
        media = MediaFileUpload(
            str(video), mimetype="application/octet-stream",
            chunksize=8 * 1024 * 1024, resumable=True,
        )
        try:
            request = self.service.videos().insert(
                part="snippet,status", body=body, media_body=media,
            )
            response = None
            retries = 0
            started = time.monotonic()
            while response is None:
                try:
                    progress, response = request.next_chunk(num_retries=5)
                except (httplib2.HttpLib2Error, OSError, http.client.HTTPException):
                    retries += 1
                    if retries > 5:
                        raise RuntimeError(
                            "YouTube upload was interrupted after repeated network errors. "
                            "Check YouTube Studio before retrying."
                        ) from None
                    logger.warning("YouTube upload connection interrupted; retrying (%d/5)", retries)
                    time.sleep(random.random() * 2 ** retries)
                    continue
                retries = 0
                if progress is not None:
                    fraction = progress.progress()
                    if not math.isfinite(fraction) or not 0 <= fraction <= 1:
                        raise RuntimeError("YouTube returned invalid upload progress; check Studio before retrying.")
                    elapsed = time.monotonic() - started
                    eta = elapsed * (1 - fraction) / fraction if fraction > 0 and elapsed > 0 else None
                    if eta is not None and not math.isfinite(eta):
                        eta = None
                    logger.info(
                        "YouTube upload progress: %.0f%%; estimated transfer time remaining: %s",
                        fraction * 100, f"{eta:.0f} seconds" if eta is not None else "unavailable",
                    )
                    if on_progress is not None:
                        on_progress(fraction, eta)
        finally:
            media.stream().close()
        if not isinstance(response, dict) or not response.get("id"):
            raise RuntimeError("YouTube did not return a video ID after upload; check Studio before retrying.")
        logger.info("Uploaded YouTube video %s", response["id"])
        return response

    def get_video(self, video_id: str) -> dict[str, Any]:
        self._channel_info()
        response = self.service.videos().list(
            part="snippet,status,contentDetails,processingDetails", id=video_id
        ).execute(num_retries=3)
        items = response.get("items", [])
        if len(items) != 1:
            raise ValueError(f"YouTube video not found or inaccessible: {video_id}")
        if items[0].get("snippet", {}).get("channelId") != self.channel_id:
            raise ValueError(f"Video {video_id} does not belong to the configured channel.")
        return items[0]

    def list_videos(self, *, page_size: int = 25, page_token: str | None = None) -> dict[str, Any]:
        if not 1 <= page_size <= 50:
            raise ValueError("Page size must be between 1 and 50.")
        channel = self._channel_info()
        uploads = channel.get("contentDetails", {}).get("relatedPlaylists", {}).get("uploads")
        if not uploads:
            raise RuntimeError("The authorized channel did not provide an uploads playlist.")
        arguments: dict[str, Any] = {
            "part": "snippet,contentDetails", "playlistId": uploads, "maxResults": page_size,
        }
        if page_token:
            arguments["pageToken"] = page_token
        return self.service.playlistItems().list(**arguments).execute(num_retries=3)

    def update_channel(
        self, *, description: str | None = None, keywords: list[str] | None = None,
    ) -> dict[str, Any]:
        if description is None and keywords is None:
            raise ValueError("Specify a channel description or keywords to update.")
        if description is not None:
            validate_channel_description(description)
        if keywords is not None:
            merge_channel_keywords("", keywords)
        self._channel_info()
        response = self.service.channels().list(
            part="snippet,brandingSettings", mine=True,
        ).execute(num_retries=3)
        items = response.get("items") if isinstance(response, dict) else None
        if (not isinstance(items, list) or len(items) != 1
                or not isinstance(items[0], dict) or items[0].get("id") != self.channel_id):
            raise ValueError("YouTube returned a different or ambiguous channel.")
        item = items[0]
        branding = item.get("brandingSettings")
        if not isinstance(branding, dict) or not isinstance(branding.get("channel"), dict):
            raise RuntimeError("YouTube did not return channel branding settings; cannot safely update.")
        current = branding["channel"]
        writable = (
            "description", "keywords", "trackingAnalyticsAccountId",
            "unsubscribedTrailer", "defaultLanguage", "country",
        )
        channel = {key: current[key] for key in writable if key in current}
        if not channel.get("defaultLanguage"):
            snippet = item.get("snippet", {})
            if not isinstance(snippet, dict) or not snippet.get("defaultLanguage"):
                raise RuntimeError(
                    "YouTube did not return the channel's default language; "
                    "set it in YouTube Studio before updating branding."
                )
            channel["defaultLanguage"] = snippet["defaultLanguage"]
        if description is not None:
            channel["description"] = description
        if keywords is not None:
            existing = channel.get("keywords", "")
            if not isinstance(existing, str):
                raise RuntimeError("YouTube returned invalid channel keywords.")
            channel["keywords"] = merge_channel_keywords(existing, keywords)
        result = self.service.channels().update(
            part="brandingSettings",
            body={"id": self.channel_id, "brandingSettings": {"channel": channel}},
        ).execute(num_retries=3)
        if not isinstance(result, dict) or result.get("id") != self.channel_id:
            raise RuntimeError("YouTube returned an unexpected channel response; check Studio before retrying.")
        return result

    def update_video(
        self, video_id: str, *, title: str | None = None, description: str | None = None,
        tags: list[str] | None = None, category_id: str | None = None,
        default_language: str | None = None, audio_language: str | None = None,
        privacy: Privacy | None = None, publish_at: datetime | None = None,
        cancel_schedule: bool = False, made_for_kids: bool | None = None,
        synthetic_media: bool | None = None, expected_description: str | None = None,
    ) -> dict[str, Any]:
        snippet_changes = {
            "title": title, "description": description, "tags": tags,
            "categoryId": category_id, "defaultLanguage": default_language,
            "defaultAudioLanguage": audio_language,
        }
        status_changes = {
            "privacyStatus": privacy, "selfDeclaredMadeForKids": made_for_kids,
            "containsSyntheticMedia": synthetic_media,
        }
        snippet_changes = {key: value for key, value in snippet_changes.items() if value is not None}
        status_changes = {key: value for key, value in status_changes.items() if value is not None}
        if privacy is not None and privacy not in ("private", "unlisted", "public"):
            raise ValueError("Invalid YouTube privacy status.")
        if not snippet_changes and not status_changes and publish_at is None and not cancel_schedule:
            raise ValueError("Specify at least one video update.")
        if publish_at is not None and (cancel_schedule or privacy not in (None, "private")):
            raise ValueError("Scheduling requires private privacy and cannot cancel the schedule.")
        if publish_at is not None:
            status_changes.update(privacyStatus="private", publishAt=_youtube_time(publish_at))
        existing = self.get_video(video_id)
        if expected_description is not None:
            current_snippet = existing.get("snippet", {})
            if not isinstance(current_snippet, dict) or current_snippet.get("description", "") != expected_description:
                raise RuntimeError("Video description changed; inspect it before retrying.")
        body: dict[str, Any] = {"id": video_id}
        if snippet_changes:
            current = existing.get("snippet", {})
            writable = ("title", "description", "tags", "categoryId", "defaultLanguage", "defaultAudioLanguage")
            snippet = {key: current[key] for key in writable if key in current}
            snippet.update(snippet_changes)
            if "defaultAudioLanguage" not in snippet:
                raise ValueError("Set the audio language explicitly; YouTube did not return the existing value.")
            VideoMetadata(
                title=snippet.get("title", ""), description=snippet.get("description", ""),
                tags=snippet.get("tags", []), category_id=snippet.get("categoryId", ""),
                default_language=snippet.get("defaultLanguage") or "en-US",
                audio_language=snippet["defaultAudioLanguage"],
            )
            body["snippet"] = snippet
        if status_changes or cancel_schedule:
            current = existing.get("status", {})
            writable = (
                "privacyStatus", "license", "embeddable", "publicStatsViewable",
                "selfDeclaredMadeForKids", "publishAt",
            )
            for key in ("privacyStatus", "license", "embeddable", "publicStatsViewable"):
                if key not in current:
                    raise ValueError(f"Cannot safely update status: YouTube did not return {key}.")
            status = {key: current[key] for key in writable if key in current}
            status.update(status_changes)
            if cancel_schedule or status.get("privacyStatus") != "private":
                status.pop("publishAt", None)
            body["status"] = status
        parts = ",".join(key for key in ("snippet", "status") if key in body)
        response = self.service.videos().update(part=parts, body=body).execute(num_retries=3)
        if not isinstance(response, dict) or response.get("id") != video_id:
            raise RuntimeError("YouTube returned an unexpected update response; check Studio before retrying.")
        return response

    def set_banner(self, image: Path) -> dict[str, Any]:
        mime = validate_banner_file(image)
        self._channel_info()
        media = MediaFileUpload(str(image), mimetype=mime)
        try:
            response = self.service.channelBanners().insert(
                channelId=self.channel_id, media_body=media,
            ).execute()
        finally:
            media.stream().close()
        if not isinstance(response, dict) or not isinstance(response.get("url"), str) or not response["url"].strip():
            raise RuntimeError("YouTube returned an unexpected banner response; check Studio before retrying.")
        return response

    def set_thumbnail(self, video_id: str, image: Path) -> dict[str, Any]:
        mime = validate_thumbnail_file(image)
        video = self.get_video(video_id)
        if video.get("processingDetails", {}).get("processingStatus") != "succeeded":
            raise RuntimeError(f"Video {video_id} has not finished processing; wait before setting a thumbnail.")
        media = MediaFileUpload(str(image), mimetype=mime)
        try:
            response = self.service.thumbnails().set(
                videoId=video_id, media_body=media
            ).execute(num_retries=3)
        finally:
            media.stream().close()
        if not isinstance(response, dict) or not response.get("items"):
            raise RuntimeError("YouTube returned an unexpected thumbnail response; check Studio before retrying.")
        return response

    def wait_for_processing(self, video_id: str, *, timeout: float = 1800) -> None:
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Processing timeout must be positive.")
        deadline = time.monotonic() + timeout
        while True:
            video = self.get_video(video_id)
            state = video.get("processingDetails", {}).get("processingStatus")
            if state == "succeeded":
                return
            if state in ("failed", "terminated"):
                raise RuntimeError(f"YouTube video {video_id} processing {state}.")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"YouTube video {video_id} is still processing.")
            logger.info("Waiting for YouTube video %s processing (%s)", video_id, state or "pending")
            time.sleep(min(15, remaining))

    def upload_captions(
        self, video_id: str, captions: Path, *, language: str = "en-US",
        name: str = "Captions", draft: bool = True,
    ) -> dict[str, Any]:
        validate_caption_file(captions)
        if not language.strip() or not name.strip() or len(name.encode("utf-8")) > 150:
            raise ValueError("Caption language and name are required; the name is limited to 150 bytes.")
        self.get_video(video_id)
        media = MediaFileUpload(str(captions), mimetype="application/octet-stream")
        try:
            response = self.service.captions().insert(
                part="snippet",
                body={"snippet": {
                    "videoId": video_id, "language": language, "name": name, "isDraft": draft,
                }},
                media_body=media,
            ).execute(num_retries=3)
        finally:
            media.stream().close()
        if not isinstance(response, dict) or not response.get("id"):
            raise RuntimeError("YouTube returned an unexpected caption response; check Studio before retrying.")
        return response

    def delete_video(self, video_id: str, *, confirm: str) -> None:
        if not video_id or confirm != video_id:
            raise ValueError("Deletion requires confirmation matching the video ID.")
        self.get_video(video_id)
        self.service.videos().delete(id=video_id).execute(num_retries=3)
