import json
import logging
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class VideoValidator:
    def __init__(self) -> None:
        ffmpeg = shutil.which("ffmpeg")
        ffprobe = shutil.which("ffprobe")
        if ffmpeg is None or ffprobe is None:
            raise RuntimeError("FFmpeg and ffprobe are required to validate video before upload.")
        self.ffmpeg = ffmpeg
        self.ffprobe = ffprobe

    def validate(self, video: Path) -> None:
        metadata = self._probe(video)
        self._validate_format(video, metadata)
        self._decode(video)
        logger.info("Final video playback validation passed: %s", video)

    def _probe(self, video: Path) -> dict[str, Any]:
        try:
            result = subprocess.run(
                [
                    self.ffprobe, "-v", "error", "-show_entries",
                    "format=format_name:stream=codec_type,codec_name,profile,pix_fmt,width,height,duration",
                    "-of", "json", str(video),
                ],
                check=True, capture_output=True, text=True,
            )
        except subprocess.CalledProcessError as error:
            raise ValueError(f"Cannot inspect video {video}: {error.stderr.strip()}") from error
        except OSError as error:
            raise RuntimeError(f"Could not run ffprobe for {video}: {error}") from error
        try:
            metadata = json.loads(result.stdout)
            if not isinstance(metadata, dict):
                raise ValueError("Expected an object containing video metadata.")
        except ValueError as error:
            raise ValueError(f"Video is not compatible for upload: {video}: {error}") from error
        return metadata

    @staticmethod
    def _validate_format(video: Path, metadata: dict[str, Any]) -> None:
        try:
            formats = metadata["format"]["format_name"].split(",")
            streams = metadata["streams"]
            video_streams = [stream for stream in streams if stream["codec_type"] == "video"]
            audio_streams = [stream for stream in streams if stream["codec_type"] == "audio"]
            if "mp4" not in formats or len(video_streams) != 1 or len(audio_streams) != 1:
                raise ValueError("Expected an MP4 with exactly one video and one audio stream.")
            picture, sound = video_streams[0], audio_streams[0]
            if picture.get("codec_name") != "h264" or picture.get("pix_fmt") != "yuv420p":
                raise ValueError("Expected H.264 video with yuv420p pixel format.")
            if sound.get("codec_name") != "aac" or sound.get("profile") != "LC":
                raise ValueError("Expected AAC-LC audio.")
            if int(picture["width"]) <= 0 or int(picture["height"]) <= 0:
                raise ValueError("Video dimensions must be positive.")
            if not all(
                math.isfinite(float(stream["duration"])) and float(stream["duration"]) > 0
                for stream in (picture, sound)
            ):
                raise ValueError("Video and audio durations must be positive and finite.")
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            raise ValueError(f"Video is not compatible for upload: {video}: {error}") from error

    def _decode(self, video: Path) -> None:
        logger.info("Decoding final video and audio before upload: %s", video)
        try:
            subprocess.run(
                [
                    self.ffmpeg, "-nostdin", "-hide_banner", "-v", "error", "-xerror",
                    "-err_detect", "explode", "-i", str(video),
                    "-map", "0:v:0", "-map", "0:a:0", "-f", "null", "-",
                ],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
            )
        except subprocess.CalledProcessError as error:
            raise ValueError(f"Video or audio failed to decode: {video}: {error.stderr.strip()}") from error
        except OSError as error:
            raise RuntimeError(f"Could not run FFmpeg for {video}: {error}") from error
