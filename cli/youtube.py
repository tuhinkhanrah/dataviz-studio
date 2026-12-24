import argparse
import json
import logging
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from config.settings import Settings
from core.niche_policy import get_plugin
from niches.factory import NicheFactory
from services.run_metadata import run_metadata as _run_metadata
from services.thumbnail import create_thumbnail
from services.video_hashtags import append_video_hashtags
from services.video_validation import VideoValidator
from services.youtube_categories import YouTubeCategories
from services.youtube_publisher import (
    EASTERN,
    INDIA,
    VideoMetadata,
    YouTubePublisher,
    merge_channel_keywords,
    next_eastern_morning,
    parse_publish_time,
    validate_banner_file,
    validate_caption_file,
    validate_channel_description,
    validate_thumbnail_file,
    validate_video_file,
)

def _schedule_arguments(parser: argparse.ArgumentParser) -> None:
    schedule = parser.add_mutually_exclusive_group()
    schedule.add_argument(
        "--publish-at",
        help="ISO date and time; without an offset, interpreted as US Eastern time.",
    )
    schedule.add_argument(
        "--next-morning", action="store_true",
        help="Schedule for the next 9:00 AM US Eastern time.",
    )


def _metadata_arguments(parser: argparse.ArgumentParser, *, update: bool) -> None:
    parser.add_argument("--title")
    parser.add_argument("--description")
    tags = parser.add_mutually_exclusive_group()
    tags.add_argument("--tag", action="append", dest="tags", help="Repeat to add tags.")
    if update:
        tags.add_argument("--clear-tags", action="store_true")
    parser.add_argument("--category", help="YouTube category ID.")
    parser.add_argument("--language", help="Metadata language, e.g. en-US.")
    parser.add_argument("--audio-language", help="Spoken language, e.g. en-US.")
    parser.add_argument("--privacy", choices=("private", "unlisted", "public"))
    parser.add_argument("--made-for-kids", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--synthetic-media", action=argparse.BooleanOptionalAction, default=None)
    _schedule_arguments(parser)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Research trends and manage YouTube videos.")
    parser.add_argument("--niche", choices=NicheFactory.names())
    parser.add_argument("--log-level", default="INFO", choices=("INFO", "WARNING", "ERROR"))
    actions = parser.add_subparsers(dest="action", required=True)

    trending = actions.add_parser("trending", help="List popular videos in a region.")
    _trend_arguments(trending)
    trending.add_argument("--region", default="US", help="Two-letter region code (default: US).")
    trending.add_argument("--category", help="Optional YouTube video category ID.")

    search = actions.add_parser("search", help="Search videos by keyword and return view counts.")
    _trend_arguments(search)
    search.add_argument("query", help="Search keywords.")
    search.add_argument("--region", default="US", help="Two-letter region code (default: US).")
    search.add_argument("--published-after", help="Only videos published after an RFC3339 timestamp.")
    search.add_argument(
        "--order", choices=("relevance", "date", "viewCount", "rating", "title", "videoCount"),
        default="relevance",
    )
    search.add_argument("--duration", choices=("any", "short", "medium", "long"), default="any")

    upload = actions.add_parser("upload", help="Upload a video; private unless explicitly changed.")
    upload.add_argument("--file", type=Path, required=True)
    upload.add_argument("--from-run", type=Path, help="Use a saved run's title and source details.")
    thumbnails = upload.add_mutually_exclusive_group()
    thumbnails.add_argument("--thumbnail", type=Path)
    thumbnails.add_argument(
        "--generate-thumbnail", action="store_true",
        help="Create a thumbnail from the saved run; requires --from-run.",
    )
    upload.add_argument("--captions", type=Path, help="Timed SRT; uploaded as a draft by default.")
    upload.add_argument("--publish-captions", action="store_true", help="Make uploaded captions public.")
    upload.add_argument("--processing-timeout", type=float, default=1800)
    _metadata_arguments(upload, update=False)

    listing = actions.add_parser("list", help="List a page of channel uploads.")
    listing.add_argument("--page-size", type=int, default=25)
    listing.add_argument("--page-token")

    get = actions.add_parser("get", help="Read a channel-owned video.")
    get.add_argument("video_id")

    update = actions.add_parser("update", help="Update video metadata or scheduling.")
    update.add_argument("video_id")
    update.add_argument("--cancel-schedule", action="store_true")
    _metadata_arguments(update, update=True)

    thumbnail = actions.add_parser("thumbnail", help="Set a thumbnail after video processing.")
    thumbnail.add_argument("video_id")
    thumbnail_source = thumbnail.add_mutually_exclusive_group(required=True)
    thumbnail_source.add_argument("--file", type=Path)
    thumbnail_source.add_argument(
        "--generate-thumbnail", action="store_true",
        help="Create a thumbnail from a local run's video; requires --from-run.",
    )
    thumbnail.add_argument("--from-run", type=Path, help="Saved run used to generate the thumbnail.")
    thumbnail.add_argument(
        "--video", type=Path,
        help="Local video to use when the run contains more than one output.",
    )
    thumbnail.add_argument("--processing-timeout", type=float, default=1800)

    banner = actions.add_parser("banner", help="Add or replace the configured channel's banner.")
    banner.add_argument("--file", type=Path, required=True, help="16:9 PNG or JPEG image.")

    channel = actions.add_parser("channel", help="Update the configured channel's description or keywords.")
    descriptions = channel.add_mutually_exclusive_group()
    descriptions.add_argument("--description", help="New channel description (up to 1,000 characters).")
    descriptions.add_argument(
        "--use-description", action="store_true",
        help="Use this niche's configured plugin description.",
    )
    channel.add_argument(
        "--apply-keywords", action="store_true",
        help="Add this niche's configured channel keywords without removing existing keywords.",
    )

    hashtags = actions.add_parser("hashtags", help="Add relevant hashtags to an uploaded video's description.")
    hashtags.add_argument("video_id")
    hashtags.add_argument("--audio-language", help="Audio language if YouTube did not return one, e.g. en-US.")

    captions = actions.add_parser("captions", help="Upload a timed SRT caption track.")
    captions.add_argument("video_id")
    captions.add_argument("--file", type=Path, required=True)
    captions.add_argument("--language", default="en-US")
    captions.add_argument("--name", default="Captions")
    captions.add_argument("--publish", action="store_true", help="Make the caption track public.")

    delete = actions.add_parser("delete", help="Permanently delete a channel-owned video.")
    delete.add_argument("video_id")
    delete.add_argument("--confirm", required=True, metavar="VIDEO_ID")
    return parser


def _trend_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--limit", type=int, default=25, help="Results per page (1–50).")
    parser.add_argument("--page-token", help="Token from the previous page.")


def _validate_trend_options(args: argparse.Namespace) -> None:
    if not 1 <= args.limit <= 50:
        raise ValueError("--limit must be between 1 and 50.")
    if not re.fullmatch(r"[A-Za-z]{2}", args.region):
        raise ValueError("--region must be a two-letter country code such as US or IN.")
    if args.action == "trending" and args.category and not args.category.isdigit():
        raise ValueError("--category must be a numeric YouTube category ID.")
    if args.action == "search" and args.published_after:
        try:
            published_after = datetime.fromisoformat(
                args.published_after.replace("Z", "+00:00")
            )
        except ValueError as error:
            raise ValueError("--published-after must be an RFC3339 timestamp.") from error
        if published_after.tzinfo is None or published_after.utcoffset() is None:
            raise ValueError("--published-after must include a timezone, e.g. 2026-12-01T00:00:00Z.")


def _api_error(error: HttpError) -> RuntimeError:
    status = getattr(error.resp, "status", "unknown")
    return RuntimeError(f"YouTube Data API request failed (HTTP {status}). Check API access and query options.")


def _fetch_trending(args: argparse.Namespace, settings: Settings) -> dict[str, Any]:
    _validate_trend_options(args)
    api = build("youtube", "v3", developerKey=settings.require_youtube_api_key())
    params: dict[str, Any] = {
        "part": "id,snippet,statistics,contentDetails",
        "chart": "mostPopular",
        "regionCode": args.region.upper(),
        "maxResults": args.limit,
    }
    if args.category:
        params["videoCategoryId"] = args.category
    if args.page_token:
        params["pageToken"] = args.page_token
    try:
        response = api.videos().list(**params).execute()
    except HttpError as error:
        raise _api_error(error) from None
    return _format_video_response(response)


def _fetch_search(args: argparse.Namespace, settings: Settings) -> dict[str, Any]:
    _validate_trend_options(args)
    api = build("youtube", "v3", developerKey=settings.require_youtube_api_key())
    params: dict[str, Any] = {
        "part": "snippet",
        "q": args.query,
        "type": "video",
        "order": args.order,
        "regionCode": args.region.upper(),
        "videoDuration": args.duration,
        "maxResults": args.limit,
    }
    if args.published_after:
        params["publishedAfter"] = args.published_after
    if args.page_token:
        params["pageToken"] = args.page_token
    try:
        response = api.search().list(**params).execute()
        ids = [
            item.get("id", {}).get("videoId")
            for item in response.get("items", [])
            if item.get("id", {}).get("videoId")
        ]
        if not ids:
            return _format_video_response(response)
        details = api.videos().list(
            part="id,snippet,statistics,contentDetails", id=",".join(ids)
        ).execute()
    except HttpError as error:
        raise _api_error(error) from None
    by_id = {item["id"]: item for item in details.get("items", [])}
    ordered = [by_id[video_id] for video_id in ids if video_id in by_id]
    return _format_video_response({**response, "items": ordered})


def _format_video_response(response: dict[str, Any]) -> dict[str, Any]:
    videos = []
    for item in response.get("items", []):
        snippet = item.get("snippet", {})
        statistics = item.get("statistics", {})
        content = item.get("contentDetails", {})
        video_id = item.get("id")
        if isinstance(video_id, dict):
            video_id = video_id.get("videoId")
        if not video_id:
            continue
        thumbnails = snippet.get("thumbnails", {})
        thumbnail = next(
            (thumbnails[key].get("url") for key in ("maxres", "standard", "high", "medium", "default")
             if isinstance(thumbnails.get(key), dict) and thumbnails[key].get("url")),
            None,
        )
        duration = content.get("duration")
        videos.append({
            "id": video_id,
            "title": snippet.get("title", ""),
            "channel": snippet.get("channelTitle", ""),
            "channel_id": snippet.get("channelId"),
            "published_at": snippet.get("publishedAt"),
            "description": snippet.get("description", ""),
            "tags": snippet.get("tags", []),
            "category_id": snippet.get("categoryId"),
            "live_broadcast_content": snippet.get("liveBroadcastContent"),
            "thumbnail": thumbnail,
            "duration": duration,
            "duration_seconds": _duration_seconds(duration),
            "definition": content.get("definition"),
            "caption_available": content.get("caption"),
            "view_count": statistics.get("viewCount"),
            "like_count": statistics.get("likeCount"),
            "comment_count": statistics.get("commentCount"),
            "url": f"https://www.youtube.com/watch?v={video_id}",
        })
    result: dict[str, Any] = {"videos": videos}
    if response.get("nextPageToken"):
        result["next_page_token"] = response["nextPageToken"]
    return result


def _duration_seconds(value: str | None) -> int | None:
    if not value:
        return None
    match = re.fullmatch(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", value)
    if match is None:
        return None
    hours, minutes, seconds = (int(part or 0) for part in match.groups())
    return hours * 3600 + minutes * 60 + seconds


def _scheduled_time(args: argparse.Namespace) -> datetime | None:
    if args.publish_at:
        result = parse_publish_time(args.publish_at)
    elif args.next_morning:
        result = next_eastern_morning()
    else:
        return None
    logging.info(
        "Requested publish time: %s Eastern / %s India / %s UTC",
        result.astimezone(EASTERN).isoformat(timespec="minutes"),
        result.astimezone(INDIA).isoformat(timespec="minutes"),
        result.isoformat(timespec="minutes"),
    )
    return result


def _upload_metadata(args: argparse.Namespace) -> VideoMetadata:
    title = args.title
    description = args.description
    if args.from_run:
        run_title, run_description = _run_metadata(args.from_run, args.niche)
        if title is None:
            title = run_title
        if description is None:
            description = run_description
    if title is None:
        raise ValueError("Specify --title or --from-run for the uploaded video.")
    return VideoMetadata(
        title=title,
        description=append_video_hashtags(args.niche, title, description if description is not None else ""),
        tags=args.tags or [],
        category_id=args.category or YouTubeCategories().category_for(args.niche),
        default_language=args.language or "en-US",
        audio_language=args.audio_language or "en-US",
        privacy=args.privacy or "private",
        publish_at=_scheduled_time(args),
        made_for_kids=args.made_for_kids,
        synthetic_media=args.synthetic_media,
    )


def _generate_run_thumbnail(
    run_dir: Path, video: Path, title: str, *, from_video: bool = False,
) -> Path:
    metadata = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError("Saved run metadata must be an object.")
    run_format = metadata.get("video_format")
    if run_format not in ("short", "long", "all"):
        raise ValueError("Saved run has an invalid video format.")
    output_format: Literal["short", "long"]
    if video.name == "final_short.mp4":
        output_format = "short"
    elif video.name == "final_longform.mp4":
        output_format = "long"
    elif run_format == "short":
        output_format = "short"
    elif run_format == "long":
        output_format = "long"
    else:
        raise ValueError(
            "For an all-format run, use final_short.mp4 or final_longform.mp4 "
            "to identify the thumbnail format."
        )
    if run_format not in (output_format, "all"):
        raise ValueError("Video file does not match the saved run format.")

    if (run_dir / "story_context.json").is_file():
        video_source = video
    elif metadata.get("ai_video_only") is True or metadata.get("visual_mode") in ("ai_video", "images", "hybrid"):
        video_source = video
    elif metadata.get("visual_mode") == "charts":
        if not from_video and run_format == "all" and output_format == "short":
            short_chart = run_dir / "charts" / "short.png"
            if not short_chart.is_file():
                raise FileNotFoundError(f"Cannot create thumbnail: chart not found: {short_chart}")
        video_source = video if from_video else None
    else:
        raise ValueError("Saved run has an invalid or missing visual mode.")
    thumbnail = create_thumbnail(
        run_dir, output_format, video_path=video_source, overwrite=False, title=title,
    )
    logging.info("Generated thumbnail: %s", thumbnail)
    return thumbnail


def _find_run_video(run_dir: Path) -> Path:
    videos = [
        path for path in (run_dir / "final_short.mp4", run_dir / "final_longform.mp4")
        if path.is_file()
    ]
    if not videos:
        raise FileNotFoundError(f"No rendered video found in {run_dir}; specify --video.")
    if len(videos) > 1:
        raise ValueError("Run contains both Short and long-form videos; specify --video.")
    return videos[0]


def _channel_keywords(niche: str) -> list[str]:
    keywords = get_plugin(niche).keywords.copy()
    merge_channel_keywords("", keywords)
    return keywords


def _channel_description(niche: str) -> str:
    description = get_plugin(niche).description
    validate_channel_description(description)
    return description


def main() -> int:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    settings = Settings()
    if args.action == "trending":
        print(json.dumps(_fetch_trending(args, settings), indent=2))
        return 0
    if args.action == "search":
        print(json.dumps(_fetch_search(args, settings), indent=2))
        return 0
    if args.niche is None:
        raise ValueError("--niche is required for channel management and publishing actions.")
    metadata = _upload_metadata(args) if args.action == "upload" else None
    if args.action == "upload":
        validate_video_file(args.file)
        if args.captions:
            validate_caption_file(args.captions)
        if args.publish_captions and not args.captions:
            raise ValueError("--publish-captions requires --captions.")
        if args.generate_thumbnail and not args.from_run:
            raise ValueError("--generate-thumbnail requires --from-run.")
        if args.thumbnail or args.generate_thumbnail or args.captions:
            if not math.isfinite(args.processing_timeout) or args.processing_timeout <= 0:
                raise ValueError("Processing timeout must be positive.")
        if args.generate_thumbnail:
            assert args.from_run is not None and metadata is not None
            args.thumbnail = _generate_run_thumbnail(args.from_run, args.file, metadata.title)
        if args.thumbnail:
            validate_thumbnail_file(args.thumbnail)
    if args.action == "captions":
        validate_caption_file(args.file)
    if args.action == "thumbnail":
        if not math.isfinite(args.processing_timeout) or args.processing_timeout <= 0:
            raise ValueError("Processing timeout must be positive.")
        if args.generate_thumbnail:
            if not args.from_run:
                raise ValueError("--generate-thumbnail requires --from-run.")
            video = args.video if args.video is not None else _find_run_video(args.from_run)
            validate_video_file(video)
            title, _ = _run_metadata(args.from_run, args.niche)
            args.file = _generate_run_thumbnail(args.from_run, video, title, from_video=True)
        elif args.from_run or args.video:
            raise ValueError("--from-run and --video require --generate-thumbnail.")
        validate_thumbnail_file(args.file)
    if args.action == "banner":
        validate_banner_file(args.file)
    keywords = None
    if args.action == "channel":
        if args.description is None and not args.use_description and not args.apply_keywords:
            raise ValueError("Specify --description, --use-description, or --apply-keywords.")
        if args.use_description:
            args.description = _channel_description(args.niche)
        if args.description is not None:
            validate_channel_description(args.description)
        if args.apply_keywords:
            keywords = _channel_keywords(args.niche)
    if args.action == "delete" and args.confirm != args.video_id:
        raise ValueError("Deletion requires --confirm to match the video ID.")
    if args.action == "upload" and (
        args.file.name in {"final_short.mp4", "final_longform.mp4", "final_short_compatible.mp4"}
        and (args.file.parent / "run_metadata.json").is_file()
    ):
        VideoValidator().validate(args.file)
    publisher = YouTubePublisher.authorize(settings, args.niche)
    if args.action == "upload":
        assert metadata is not None
        result = publisher.create_video(args.file, metadata)
        video_id = result["id"]
        status = result.get("status")
        if not isinstance(status, dict):
            logging.warning("YouTube did not return video status; verify privacy and scheduling in Studio.")
            status = {}
        elif status.get("privacyStatus") != metadata.privacy:
            logging.warning("YouTube returned a different privacy status; verify the video in Studio.")
        if metadata.publish_at is not None and not status.get("publishAt"):
            logging.warning("YouTube did not confirm the requested schedule; verify the video in Studio.")
        print(json.dumps({
            "video_id": video_id, "url": f"https://youtu.be/{video_id}", "status": status,
        }), flush=True)
        if args.thumbnail or args.captions:
            try:
                publisher.wait_for_processing(video_id, timeout=args.processing_timeout)
                if args.thumbnail:
                    publisher.set_thumbnail(video_id, args.thumbnail)
                if args.captions:
                    publisher.upload_captions(
                        video_id, args.captions, language=metadata.audio_language,
                        draft=not args.publish_captions,
                    )
            except (HttpError, OSError, TimeoutError, ValueError, RuntimeError) as error:
                raise RuntimeError(
                    f"Video {video_id} was uploaded, but a post-upload action failed. "
                    "Do not upload again; check Studio and retry the failed action."
                ) from error
        return 0
    if args.action == "list":
        result = publisher.list_videos(page_size=args.page_size, page_token=args.page_token)
    elif args.action == "get":
        result = publisher.get_video(args.video_id)
    elif args.action == "update":
        result = publisher.update_video(
            args.video_id, title=args.title, description=args.description,
            tags=[] if args.clear_tags else args.tags, category_id=args.category,
            default_language=args.language, audio_language=args.audio_language,
            privacy=args.privacy, publish_at=_scheduled_time(args),
            cancel_schedule=args.cancel_schedule, made_for_kids=args.made_for_kids,
            synthetic_media=args.synthetic_media,
        )
    elif args.action == "thumbnail":
        publisher.wait_for_processing(args.video_id, timeout=args.processing_timeout)
        result = publisher.set_thumbnail(args.video_id, args.file)
    elif args.action == "banner":
        result = publisher.set_banner(args.file)
    elif args.action == "channel":
        result = publisher.update_channel(description=args.description, keywords=keywords)
    elif args.action == "hashtags":
        video = publisher.get_video(args.video_id)
        snippet = video.get("snippet")
        if not isinstance(snippet, dict) or not isinstance(snippet.get("title"), str):
            raise RuntimeError("YouTube did not return the video's title; cannot add hashtags.")
        description = snippet.get("description", "")
        if not isinstance(description, str):
            raise RuntimeError("YouTube returned an invalid video description.")
        updated = append_video_hashtags(args.niche, snippet["title"], description)
        if updated == description:
            result = {"video_id": args.video_id, "updated": False, "description": description}
        else:
            result = publisher.update_video(
                args.video_id, description=updated, audio_language=args.audio_language,
                expected_description=description,
            )
    elif args.action == "captions":
        result = publisher.upload_captions(
            args.video_id, args.file, language=args.language,
            name=args.name, draft=not args.publish,
        )
    else:
        publisher.delete_video(args.video_id, confirm=args.confirm)
        result = {"deleted": args.video_id}
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
