import json
import math
import re
import tempfile
from collections.abc import Callable
from pathlib import Path
from subprocess import CompletedProcess

from core.interfaces import VisualMetrics

_NUMBER = r"[0-9]+(?:\.[0-9]+)?"
_BLACK = re.compile(rf"black_start:({_NUMBER})\s+black_end:({_NUMBER})")
_FREEZE_START = re.compile(rf"freeze_start:\s*({_NUMBER})")
_FREEZE_END = re.compile(rf"freeze_end:\s*({_NUMBER})")
_FRAME = re.compile(rf"Parsed_metadata_\d+.*frame:\s*\d+.*pts_time:({_NUMBER})")
_COLOR = re.compile(rf"lavfi\.signalstats\.([YUV])AVG=({_NUMBER})")


class FFmpegMediaOperations:
    def __init__(
        self, ffmpeg: str, ffprobe: str, *,
        run: Callable[..., CompletedProcess[str]],
        timing_filter: Callable[[Path, float], str],
        concat_escape: Callable[[Path], str],
    ) -> None:
        self.ffmpeg = ffmpeg
        self.ffprobe = ffprobe
        self.run = run
        self.timing_filter = timing_filter
        self.concat_escape = concat_escape

    def extract_frame_before(self, clip: Path, end: float, image: Path) -> None:
        result = self.run([
            self.ffprobe, "-v", "error", "-select_streams", "v:0",
            "-show_entries", "frame=best_effort_timestamp_time", "-of", "json", str(clip),
        ], capture_output=True)
        try:
            frames = json.loads(result.stdout)["frames"]
            times = [float(frame["best_effort_timestamp_time"]) for frame in frames]
        except (ValueError, KeyError, TypeError) as error:
            raise RuntimeError(f"Could not inspect video frame timestamps: {clip}.") from error
        if not times or not all(math.isfinite(value) for value in times):
            raise RuntimeError(f"Video has no valid frame timestamps: {clip}.")
        start = times[0]
        visible = [value - start for value in times if 0 <= value - start < end]
        if not visible:
            raise RuntimeError(f"No visible frame found before {end:.3f}s: {clip}.")
        timestamp = max(0.0, max(visible) - 0.000001)
        with tempfile.TemporaryDirectory(prefix="frame-", dir=clip.parent) as tmp:
            frame = Path(tmp) / "frame.jpg"
            self.run([
                self.ffmpeg, "-hide_banner", "-loglevel", "error", "-nostats", "-y",
                "-ss", f"{timestamp:.6f}", "-i", str(clip), "-frames:v", "1", str(frame),
            ])
            if not frame.is_file() or frame.stat().st_size == 0:
                raise ValueError(f"Could not extract a reference frame from {clip}.")
            frame.replace(image)

    def encode_storyboard_shot(self, source: Path, destination: Path, duration: float, fps: int) -> None:
        if duration < 1 / fps:
            raise ValueError("A shot is shorter than one video frame; edit the storyboard before rendering.")
        base = "scale=1920:1080:force_original_aspect_ratio=increase,crop=1920:1080"
        filters = f"{base}{self.timing_filter(source, duration)},fps={fps}"
        self.run([
            self.ffmpeg, "-hide_banner", "-loglevel", "error", "-nostats", "-y",
            "-i", str(source), "-vf", f"{filters},setsar=1,format=yuv420p",
            "-an", "-t", f"{duration:.6f}", "-c:v", "libx264",
            "-preset", "veryfast", "-r", str(fps), str(destination),
        ])

    def encode_hybrid_shot(
        self, source: Path, destination: Path, frames: int, fps: int, *, vertical: bool,
    ) -> None:
        if frames < 1 or fps < 1:
            raise ValueError("Hybrid shots need at least one frame and a positive frame rate.")
        width, height = (1080, 1920) if vertical else (1920, 1080)
        command = [self.ffmpeg, "-hide_banner", "-loglevel", "error", "-nostats", "-y"]
        if source.suffix.lower() != ".mp4":
            command.extend(["-loop", "1", "-framerate", str(fps)])
        command.extend([
            "-i", str(source), "-vf",
            f"scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},fps={fps},setsar=1,format=yuv420p",
            "-an", "-frames:v", str(frames), "-c:v", "libx264",
            "-preset", "veryfast", "-bf", "0", "-r", str(fps), str(destination),
        ])
        self.run(command)

    def concatenate_storyboard_shots(self, clips: list[Path], destination: Path, manifest: Path) -> None:
        manifest.write_text("".join(
            f"file '{self.concat_escape(path.resolve())}'\n" for path in clips
        ), encoding="utf-8")
        self.run([
            self.ffmpeg, "-hide_banner", "-loglevel", "error", "-nostats", "-y",
            "-f", "concat", "-safe", "0", "-i", str(manifest), "-c", "copy", str(destination),
        ])

    def inspect_visual_metrics(self, video: Path, duration: float) -> VisualMetrics:
        result = self.run([
            self.ffmpeg, "-hide_banner", "-nostats", "-loglevel", "info",
            "-i", str(video), "-map", "0:v:0",
            "-vf", (
                "scale=160:-2,blackdetect=d=0.05:pix_th=0.10,freezedetect=n=-50dB:d=1,"
                "fps=4,signalstats,metadata=mode=print"
            ),
            "-an", "-f", "null", "-",
        ], capture_output=True)
        dark = [(float(start), float(end)) for start, end in _BLACK.findall(result.stderr)]
        freezes: list[tuple[float, float]] = []
        samples: list[tuple[float, float, float, float]] = []
        freeze_start = None
        timestamp = None
        values: dict[str, float] = {}
        for line in result.stderr.splitlines():
            start = _FREEZE_START.search(line)
            end = _FREEZE_END.search(line)
            if start:
                freeze_start = float(start.group(1))
            if end and freeze_start is not None:
                freezes.append((freeze_start, float(end.group(1))))
                freeze_start = None
            frame = _FRAME.search(line)
            if frame:
                if timestamp is not None:
                    if set(values) != {"Y", "U", "V"}:
                        raise RuntimeError("Incomplete FFmpeg visual quality color metrics.")
                    samples.append((timestamp, values["Y"], values["U"], values["V"]))
                timestamp = float(frame.group(1))
                values = {}
            color = _COLOR.search(line)
            if color and timestamp is not None:
                values[color.group(1)] = float(color.group(2))
        if freeze_start is not None:
            freezes.append((freeze_start, duration))
        if timestamp is not None:
            if set(values) != {"Y", "U", "V"}:
                raise RuntimeError("Incomplete FFmpeg visual quality color metrics.")
            samples.append((timestamp, values["Y"], values["U"], values["V"]))
        if not samples:
            raise RuntimeError("FFmpeg produced no visual quality color metrics.")
        return VisualMetrics(dark, freezes, samples)
