import json
import shutil
import subprocess

import pytest

from services.video_validation import VideoValidator


pytestmark = pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required",
)


def make_video(path, *, pixel_format="yuv420p", audio=True):
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
        "testsrc2=size=64x64:rate=10:duration=1",
    ]
    if audio:
        command.extend(["-f", "lavfi", "-i", "sine=frequency=440:duration=1"])
    command.extend(["-c:v", "libx264", "-threads", "1", "-pix_fmt", pixel_format])
    if audio:
        command.extend(["-c:a", "aac"])
    subprocess.run([*command, str(path)], check=True)


def test_valid_video_passes_full_decode(tmp_path):
    video = tmp_path / "valid.mp4"
    make_video(video)
    VideoValidator().validate(video)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"pixel_format": "yuv444p"}, "H.264 video with yuv420p"),
        ({"audio": False}, "exactly one video and one audio"),
    ],
)
def test_incompatible_streams_are_rejected(tmp_path, options, message):
    video = tmp_path / "invalid.mp4"
    make_video(video, **options)
    with pytest.raises(ValueError, match=message):
        VideoValidator().validate(video)


@pytest.mark.parametrize("stream", ["v:0", "a:0"])
def test_corrupt_packet_is_rejected_after_metadata_probe(tmp_path, stream):
    video = tmp_path / "corrupt.mp4"
    make_video(video)
    result = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", stream, "-show_entries",
        "packet=pos", "-read_intervals", "%+#7", "-of", "json", str(video),
    ], check=True, capture_output=True, text=True)
    position = int(json.loads(result.stdout)["packets"][-1]["pos"])
    content = bytearray(video.read_bytes())
    content[position:position + 4] = b"\xff" * 4
    video.write_bytes(content)
    with pytest.raises(ValueError, match="failed to decode"):
        VideoValidator().validate(video)


def test_missing_ffmpeg_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setattr("services.video_validation.shutil.which", lambda name: None)
    with pytest.raises(RuntimeError, match="FFmpeg and ffprobe are required"):
        VideoValidator()
