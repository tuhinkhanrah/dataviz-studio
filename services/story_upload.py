import json
import os
from pathlib import Path

from services.run_metadata import run_metadata as _run_metadata
from services.video_hashtags import append_video_hashtags
from services.video_validation import VideoValidator
from services.youtube_categories import YouTubeCategories
from services.youtube_publisher import VideoMetadata, YouTubePublisher, validate_video_file


def upload_story_outputs(
    publisher: YouTubePublisher, niche: str, outputs: dict[str, Path],
) -> dict[str, str]:
    videos = [(name, outputs[name]) for name in ("video", "short") if name in outputs]
    if not videos:
        raise ValueError("No story video is available to upload.")
    metadata_by_name = {}
    validator = VideoValidator()
    for name, video in videos:
        validate_video_file(video)
        validator.validate(video)
        title, description = _run_metadata(video.parent, niche)
        metadata_by_name[name] = VideoMetadata(
            title=title, description=append_video_hashtags(niche, title, description),
            category_id=YouTubeCategories().category_for(niche),
            privacy="private", synthetic_media=True,
        )
    uploaded = {}
    for name, video in videos:
        marker = video.parent / f"youtube_upload_{name}.json"
        try:
            with marker.open("x", encoding="utf-8") as file:
                json.dump({"status": "in_progress"}, file)
                file.flush()
                os.fsync(file.fileno())
        except FileExistsError as error:
            raise RuntimeError(
                f"Upload marker already exists: {marker}. Check YouTube Studio before retrying; "
                "the previous upload may already have succeeded."
            ) from error
        try:
            result = publisher.create_video(video, metadata_by_name[name])
            video_id = result["id"]
            if not isinstance(video_id, str) or not video_id:
                raise ValueError("YouTube returned an invalid video ID.")
            temporary = marker.with_suffix(".tmp")
            try:
                with temporary.open("w", encoding="utf-8") as file:
                    json.dump({"status": "uploaded", "video_id": video_id}, file)
                    file.flush()
                    os.fsync(file.fileno())
                temporary.replace(marker)
            finally:
                temporary.unlink(missing_ok=True)
            uploaded[name] = video_id
        except Exception as error:
            raise RuntimeError(
                f"Upload outcome for {video} is uncertain. Check YouTube Studio and "
                f"{marker} before any retry to avoid a duplicate."
            ) from error
    return uploaded
