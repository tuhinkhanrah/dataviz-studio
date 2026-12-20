import json
import logging
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

from config.settings import Settings
from core.interfaces import VideoAssembler
from core.models import ScriptBlueprint, ScriptScene, VideoFormat

logger = logging.getLogger(__name__)


class ShortNarrationTooLong(ValueError):
    def __init__(self, duration: float) -> None:
        self.duration = duration
        super().__init__(
            f"Short narration is {duration:.1f} seconds; reaching "
            "the 55-second target would require a speed adjustment above "
            "1.25x. Regenerate the script or adjust the voice."
        )


class FFmpegVideoAssembler(VideoAssembler):
    def __init__(self, settings: Settings) -> None:
        self.fps = settings.video_fps
        self.video_motion = settings.video_motion
        self.burn_captions = settings.burn_captions
        ffmpeg = shutil.which("ffmpeg")
        ffprobe = shutil.which("ffprobe")
        if ffmpeg is None or ffprobe is None:
            raise RuntimeError(
                "FFmpeg and ffprobe are required. Install FFmpeg and ensure both "
                "commands are available on PATH."
            )
        self.ffmpeg = ffmpeg
        self.ffprobe = ffprobe

    def assemble(
        self,
        blueprint: ScriptBlueprint,
        images: list[Path],
        audio_files: list[Path],
        output_dir: Path,
        video_format: VideoFormat = "all",
        short_image: Path | None = None,
        *,
        flexible_duration: bool = False,
        tts_timings: list[Path] | None = None,
        chart_overlays: list[Path | None] | None = None,
        short_chart: Path | None = None,
        chart_intervals: list[tuple[float, float] | None] | None = None,
        chart_positions: list[str | None] | None = None,
    ) -> dict[str, Path]:
        if not (len(blueprint.scenes) == len(images) == len(audio_files)):
            raise ValueError("Each script scene must have one image and one audio file.")
        if chart_overlays is not None and len(chart_overlays) != len(images):
            raise ValueError("Chart overlays must match the number of scenes.")
        if short_chart is not None and video_format != "all":
            raise ValueError("A separate Short chart requires format 'all'.")
        if chart_intervals is not None:
            if chart_overlays is None or len(chart_intervals) != len(images):
                raise ValueError("Timed chart intervals must match the chart overlays.")
            if chart_positions is None or len(chart_positions) != len(images):
                raise ValueError("Timed chart positions must match the chart overlays.")
            for chart, interval, position in zip(chart_overlays, chart_intervals, chart_positions):
                if (chart is None) != (interval is None):
                    raise ValueError("Each timed chart requires exactly one timing interval.")
                if (chart is None and position is not None) or (
                    chart is not None and position not in ("top", "center", "bottom")
                ):
                    raise ValueError("Each timed chart requires a valid position.")
                if interval is not None and (
                    len(interval) != 2 or not all(math.isfinite(value) for value in interval)
                    or interval[0] < 0 or interval[1] <= interval[0]
                ):
                    raise ValueError("Timed chart intervals must have valid start and end times.")
            if video_format == "all" and (
                (short_chart is None) != (chart_intervals[blueprint.short_scene_index] is None)
            ):
                raise ValueError("The Short chart must match the highlighted scene's timing.")
        elif chart_positions is not None:
            raise ValueError("Chart positions require timed chart intervals.")
        for chart in [*(chart_overlays or []), short_chart]:
            if chart is not None and not chart.is_file():
                raise FileNotFoundError(f"Chart overlay does not exist: {chart}")
        if tts_timings is not None:
            if len(tts_timings) != len(audio_files):
                raise ValueError("Each narration file requires timing metadata.")
            for path in tts_timings:
                self._read_tts_boundaries(path)
        output_dir.mkdir(parents=True, exist_ok=True)
        if video_format == "all" and short_image is None:
            raise ValueError("A vertical highlight chart is required for format 'all'.")
        long_video = output_dir / "final_longform.mp4"
        short_video = output_dir / "final_short.mp4"
        subtitles = output_dir / "subtitles.srt"
        durations, narration_speed = self.validate_narration(
            audio_files, video_format, flexible_duration=flexible_duration,
        )
        outputs = {"subtitles": subtitles}

        with tempfile.TemporaryDirectory(prefix="dataviz-scenes-", dir=output_dir) as tmp:
            temporary_dir = Path(tmp)
            scene_audio = audio_files
            scene_durations = durations
            if narration_speed is not None:
                scene_audio = []
                scene_durations = []
                for index, audio in enumerate(audio_files):
                    adjusted = temporary_dir / f"audio_{index + 1:03d}.wav"
                    logger.info("Adjusting narration speed %d/%d", index + 1, len(audio_files))
                    self._run([
                        self.ffmpeg, "-hide_banner", "-loglevel", "error", "-nostats",
                        "-y", "-i", str(audio), "-af", f"atempo={narration_speed:.8f}",
                        "-c:a", "pcm_s16le", str(adjusted),
                    ])
                    scene_audio.append(adjusted)
                    scene_durations.append(self._media_duration(adjusted))
            clips: list[Path] = []
            clip_durations: list[float] = []
            vertical = video_format == "short"
            width, height = (1080, 1920) if vertical else (1920, 1080)
            for index, (image, audio, duration) in enumerate(
                zip(images, scene_audio, scene_durations)
            ):
                logger.info(
                    "Encoding %s scene %d/%d",
                    "vertical" if vertical else "landscape",
                    index + 1,
                    len(images),
                )
                clip = temporary_dir / f"scene_{index + 1:03d}.mp4"
                self._create_scene_clip(
                    image, audio, clip, width=width, height=height,
                    max_duration=duration + 1 / self.fps,
                    **({"chart_overlay": chart_overlays[index]} if chart_overlays else {}),
                    **({"chart_interval": tuple(
                        point / (narration_speed or 1.0) for point in chart_intervals[index]
                    )} if chart_intervals and chart_intervals[index] is not None else {}),
                    **({"chart_position": chart_positions[index]} if chart_positions else {}),
                )
                clips.append(clip)
                clip_durations.append(self._media_duration(clip))
            logger.info("Writing subtitles (%.1f seconds of video)", sum(clip_durations))
            if tts_timings is None:
                self._write_subtitles(
                    blueprint.scenes, clip_durations, subtitles,
                    max_characters=42 if vertical else 84,
                )
            else:
                self._write_tts_subtitles(
                    tts_timings, clip_durations, subtitles, speed=narration_speed or 1.0,
                    max_characters=42 if vertical else 84,
                )
            concat_file = temporary_dir / "clips.txt"
            concat_file.write_text(
                "".join(f"file '{self._concat_escape(path)}'\n" for path in clips),
                encoding="utf-8",
            )
            destination = short_video if vertical else long_video
            logger.info("Combining %d scene clips into %s", len(clips), destination)
            command = [
                self.ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostats",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_file),
                "-c",
                "copy",
            ]
            command.extend(["-movflags", "+faststart", str(destination)])
            self._run(command)
            actual_duration = self._media_duration(destination)
            if vertical and not 45 <= actual_duration < 58:
                raise ValueError(
                    f"Rendered Short is {actual_duration:.1f} seconds; it must "
                    "be at least 45 and under 58 seconds."
                )
            if not vertical and not flexible_duration and not 480 <= actual_duration <= 600:
                raise ValueError(
                    f"Rendered long-form video is {actual_duration:.1f} seconds; "
                    "expected 480 to 600 seconds."
                )
            if self.burn_captions:
                self._burn_subtitles(destination, subtitles, vertical=vertical)
            outputs["short" if vertical else "video"] = destination

        if video_format == "all":
            short_index = blueprint.short_scene_index
            if short_image is None:
                raise ValueError("A vertical highlight chart is required for format 'all'.")
            speed = durations[short_index] / 45.0
            if not 0.8 <= speed <= 1.25:
                logger.warning(
                    "Adjusting Short highlight narration speed to %.2fx to fit 45 seconds",
                    speed,
                )
            logger.info("Encoding vertical Short from scene %d", short_index + 1)
            self._create_scene_clip(
                short_image,
                audio_files[short_index],
                short_video,
                width=1080,
                height=1920,
                max_duration=45.0,
                audio_speed=speed,
                **({"chart_overlay": short_chart} if short_chart is not None else {}),
                **({"chart_interval": tuple(
                    point / speed for point in chart_intervals[short_index]
                )} if chart_intervals and chart_intervals[short_index] is not None else {}),
                **({"chart_position": chart_positions[short_index]} if chart_positions else {}),
            )
            short_duration = self._media_duration(short_video)
            if not 44.9 <= short_duration <= 45.1:
                raise ValueError(
                    f"Rendered highlight Short is {short_duration:.2f} seconds; "
                    "expected approximately 45 seconds."
                )
            short_subtitles = output_dir / "short_subtitles.srt"
            highlight = blueprint.model_copy(
                update={"scenes": [blueprint.scenes[short_index]]}
            )
            if tts_timings is None:
                self._write_subtitles(
                    highlight.scenes, [45.0], short_subtitles,
                    max_duration=45.0, max_characters=42,
                )
            else:
                self._write_tts_subtitles(
                    [tts_timings[short_index]], [45.0], short_subtitles,
                    speed=speed, max_characters=42,
                )
            if self.burn_captions:
                self._burn_subtitles(short_video, short_subtitles, vertical=True)
            outputs["short"] = short_video
            outputs["short_subtitles"] = short_subtitles
        logger.info("Video assembly complete")
        return outputs

    def validate_native_clip(self, clip: Path) -> None:
        result = self._run(
            [self.ffprobe, "-v", "error", "-show_entries", "stream=codec_type,start_time,duration",
             "-of", "json", str(clip)],
            capture_output=True,
        )
        try:
            streams = json.loads(result.stdout)["streams"]
            kinds = {stream["codec_type"] for stream in streams}
        except (ValueError, KeyError, TypeError) as error:
            raise RuntimeError(f"Could not inspect generated video streams: {clip}") from error
        if not {"audio", "video"} <= kinds:
            raise ValueError(
                f"Generated clip lacks video or native audio: {clip}. "
                "Inspect it and remove it before retrying if regeneration is desired."
            )
        try:
            selected = {kind: next(stream for stream in streams if stream["codec_type"] == kind)
                        for kind in ("audio", "video")}
            starts = {kind: float(stream["start_time"]) for kind, stream in selected.items()}
            durations = {kind: float(stream["duration"]) for kind, stream in selected.items()}
        except (KeyError, StopIteration, TypeError, ValueError) as error:
            raise ValueError(f"Generated clip has unreadable stream timing: {clip}.") from error
        if (not all(math.isfinite(start) for start in starts.values())
                or abs(starts["audio"] - starts["video"]) > 0.05):
            raise ValueError(
                f"Generated clip audio and video have incompatible start times: {clip}. "
                "Inspect it before retrying."
            )
        if (not all(math.isfinite(duration) and duration > 0 for duration in durations.values())
                or abs(durations["audio"] - durations["video"]) > 0.25):
            raise ValueError(
                f"Generated clip audio and video have incompatible durations: {clip}. "
                "Inspect it before retrying."
            )
        self._media_duration(clip)

    def assemble_native(
        self, scenes: list[ScriptScene], clips: list[Path],
        highlights: list[ScriptScene], short_clips: list[Path], output_dir: Path,
        video_format: VideoFormat, *, flexible_duration: bool = False,
    ) -> dict[str, Path]:
        if self.video_motion:
            raise ValueError("--motion is not supported with native-audio video.")
        if not scenes or len(scenes) != len(clips):
            raise ValueError("Each native-audio segment requires one generated clip.")
        if video_format == "all" and (not highlights or len(highlights) != len(short_clips)):
            raise ValueError("Each native-audio highlight segment requires one generated clip.")
        _, speed = self.validate_narration(
            clips, video_format, flexible_duration=flexible_duration,
        )
        outputs: dict[str, Path] = {}
        output_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="dataviz-native-", dir=output_dir) as tmp:
            temporary_dir = Path(tmp)
            vertical = video_format == "short"
            destination = output_dir / ("final_short.mp4" if vertical else "final_longform.mp4")
            subtitles = output_dir / "subtitles.srt"
            self._assemble_native_clips(
                scenes, clips, temporary_dir, destination, subtitles,
                vertical=vertical, speed=speed or 1.0,
            )
            actual = self._media_duration(destination)
            if vertical and not 45 <= actual < 58:
                raise ValueError(
                    f"Rendered Short is {actual:.1f} seconds; it must be at least "
                    "45 and under 58 seconds."
                )
            if not vertical and not flexible_duration and not 480 <= actual <= 600:
                raise ValueError(
                    f"Rendered long-form video is {actual:.1f} seconds; expected 480 to 600 seconds."
                )
            outputs["short" if vertical else "video"] = destination
            outputs["subtitles"] = subtitles
            if video_format == "all":
                highlight_duration = sum(self._media_duration(clip) for clip in short_clips)
                highlight_speed = highlight_duration / 45
                if not 0.8 <= highlight_speed <= 1.25:
                    logger.warning(
                        "Adjusting native Short highlight audio and video speed to %.2fx",
                        highlight_speed,
                    )
                short = output_dir / "final_short.mp4"
                short_subtitles = output_dir / "short_subtitles.srt"
                for _ in range(3):
                    self._assemble_native_clips(
                        highlights, short_clips, temporary_dir, short, short_subtitles,
                        vertical=True, speed=highlight_speed,
                    )
                    short_duration = self._media_duration(short)
                    if 44.9 <= short_duration <= 45.1:
                        break
                    highlight_speed *= short_duration / 45
                    logger.info("Refining native highlight speed to %.3fx", highlight_speed)
                if not 44.9 <= short_duration <= 45.1:
                    raise ValueError(
                        f"Rendered highlight Short is {short_duration:.2f} seconds; "
                        "expected approximately 45 seconds."
                    )
                outputs["short"] = short
                outputs["short_subtitles"] = short_subtitles
        return outputs

    def _assemble_native_clips(
        self, scenes: list[ScriptScene], clips: list[Path], temporary_dir: Path,
        destination: Path, subtitles: Path, *, vertical: bool, speed: float,
    ) -> None:
        width, height = (1080, 1920) if vertical else (1920, 1080)
        scale = (
            f"scale={width}:{height}:force_original_aspect_ratio="
            f"{'increase' if vertical else 'decrease'}"
        )
        if vertical:
            scale += f",crop={width}:{height}"
        else:
            scale += f",pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
        encoded: list[Path] = []
        durations: list[float] = []
        for index, clip in enumerate(clips):
            path = temporary_dir / f"native_{index:03d}.mp4"
            audio = temporary_dir / f"native_{index:03d}.wav"
            logger.info("Encoding native-audio clip %d/%d", index + 1, len(clips))
            self._run([
                self.ffmpeg, "-hide_banner", "-loglevel", "error", "-nostats", "-y",
                "-i", str(clip), "-map", "0:a:0", "-af", self._tempo_filter(speed),
                "-c:a", "pcm_s16le", str(audio),
            ])
            audio_duration = self._media_duration(audio)
            self._run([
                self.ffmpeg, "-hide_banner", "-loglevel", "error", "-nostats", "-y",
                "-i", str(clip), "-i", str(audio), "-map", "0:v:0", "-map", "1:a:0",
                "-vf", (
                    f"setpts=(PTS-STARTPTS)/{speed:.8f},{scale},setsar=1,format=yuv420p,"
                    f"tpad=stop_mode=clone:stop_duration={audio_duration:.8f},"
                    f"fps={self.fps},trim=duration={audio_duration:.8f}"
                ),
                "-c:v", "libx264", "-preset", "veryfast",
                "-r", str(self.fps), "-c:a", "aac", "-b:a", "160k",
                "-ar", "48000", "-ac", "2",
                "-movflags", "+faststart", str(path),
            ])
            encoded.append(path)
            durations.append(self._media_duration(path))
        self._write_subtitles(scenes, durations, subtitles, max_characters=42 if vertical else 84)
        concat_file = temporary_dir / "native_clips.txt"
        concat_file.write_text(
            "".join(f"file '{self._concat_escape(path)}'\n" for path in encoded),
            encoding="utf-8",
        )
        self._run([
            self.ffmpeg, "-hide_banner", "-loglevel", "error", "-nostats", "-y",
            "-f", "concat", "-safe", "0", "-i", str(concat_file), "-c", "copy",
            "-movflags", "+faststart", str(destination),
        ])
        if self.burn_captions:
            self._burn_subtitles(destination, subtitles, vertical=vertical)

    def validate_narration(
        self, audio_files: list[Path], video_format: VideoFormat, *,
        flexible_duration: bool = False,
    ) -> tuple[list[float], float | None]:
        logger.info("Measuring durations for %d audio files", len(audio_files))
        durations = [self._media_duration(path) for path in audio_files]
        total_duration = sum(durations)
        if video_format == "short":
            if total_duration < 45:
                raise ValueError(
                    f"Short narration is {total_duration:.1f} seconds; it must be "
                    "at least 45 seconds. Regenerate the script or adjust the voice."
                )
            if total_duration >= 57:
                speed = total_duration / 55
                if speed > 1.25:
                    raise ShortNarrationTooLong(total_duration)
                logger.info(
                    "Adjusting Short narration speed to %.3fx to fit the duration limit",
                    speed,
                )
                return durations, speed
        if video_format != "short" and not flexible_duration and total_duration < 480:
            raise ValueError(
                f"Long-form narration is {total_duration:.1f} seconds; expected "
                "480 to 600 seconds. Regenerate the script or adjust the voice."
            )
        narration_speed = None
        if video_format != "short" and not flexible_duration and total_duration > 590:
            narration_speed = total_duration / 590
            if narration_speed > 1.15:
                raise ValueError(
                    f"Long-form narration is {total_duration:.1f} seconds; reaching "
                    "the 590-second target would require a speed adjustment above "
                    "1.15x. Regenerate the script or adjust the voice."
                )
            logger.info(
                "Adjusting long-form narration speed to %.3fx to fit the duration limit",
                narration_speed,
            )
        return durations, narration_speed

    def validate_tts_timings(self, timings: list[Path], audio_files: list[Path]) -> None:
        if len(timings) != len(audio_files):
            raise ValueError("Each narration file requires timing metadata.")
        for timing, audio in zip(timings, audio_files):
            boundaries = self._read_tts_boundaries(timing)
            audio_duration = self._media_duration(audio)
            if any(start + duration > audio_duration + 0.5 for start, duration, _ in boundaries):
                raise ValueError(f"Narration timing metadata exceeds the audio duration: {timing}.")

    def _create_scene_clip(
        self,
        image: Path,
        audio: Path,
        destination: Path,
        *,
        width: int,
        height: int,
        max_duration: float | None = None,
        audio_speed: float | None = None,
        chart_overlay: Path | None = None,
        chart_interval: tuple[float, float] | None = None,
        chart_position: str | None = None,
    ) -> None:
        scale_filter = (
            f"scale={width}:{height}:force_original_aspect_ratio="
            f"{'increase' if height > width else 'decrease'}"
        )
        if height > width:
            scale_filter += f",crop={width}:{height}"
        else:
            scale_filter += f",pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
        if self.video_motion:
            duration = max_duration if max_duration is not None else self._media_duration(audio)
            frames = max(1, round(duration * self.fps))
            scale_filter += (
                f",zoompan=z='1+0.05*min(on/{frames},1)':"
                f"x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':"
                f"d=1:s={width}x{height}:fps={self.fps}"
            )
        scale_filter += ",setsar=1,format=yuv420p"
        command = [
            self.ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostats",
            "-y",
        ]
        if image.suffix.lower() == ".mp4":
            command.extend(["-stream_loop", "-1"])
        else:
            command.extend(["-loop", "1", "-framerate", str(self.fps)])
        command.extend([
            "-i",
            str(image),
            "-i",
            str(audio),
        ])
        if chart_overlay is not None:
            if max_duration is None or not math.isfinite(max_duration) or max_duration <= 0:
                raise ValueError("Chart overlays require a positive scene duration.")
            command.extend(["-loop", "1", "-framerate", str(self.fps), "-i", str(chart_overlay)])
            if chart_interval is None:
                if chart_position is not None:
                    raise ValueError("Chart position requires a timing interval.")
                chart_filter = (
                    f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
                    f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1"
                )
                placement = f"0:0:enable='lt(t,{max_duration * 0.6:.6f})'"
            else:
                start, end = chart_interval
                if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end <= max_duration + 0.5):
                    raise ValueError("Chart timing must fit within the scene.")
                if chart_position not in ("top", "center", "bottom"):
                    raise ValueError("Timed charts require a valid position.")
                max_height = 0.38 if height > width else 0.48
                chart_filter = (
                    f"scale={int(width * 0.9)}:{int(height * max_height)}:"
                    "force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1"
                )
                y = {"top": "H*0.06", "center": "(H-h)/2", "bottom": "H-h-H*0.16"}[chart_position]
                placement = f"(W-w)/2:{y}:enable='between(t,{start:.6f},{end:.6f})'"
            filters = (
                f"[0:v]{scale_filter}[background];[2:v]{chart_filter}[chart];"
                f"[background][chart]overlay={placement}"
                ",format=yuv420p[video]"
            )
            command.extend(["-filter_complex", filters, "-map", "[video]"])
        else:
            if chart_interval is not None or chart_position is not None:
                raise ValueError("A chart timing interval requires a chart.")
            command.extend(["-map", "0:v:0", "-vf", scale_filter])
        command.extend(["-map", "1:a:0", "-c:v", "libx264", "-preset", "veryfast"])
        if image.suffix.lower() != ".mp4":
            command.extend(["-tune", "stillimage"])
        command.extend([
            "-r",
            str(self.fps),
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-shortest",
        ])
        if audio_speed is not None:
            factors = [self._tempo_filter(audio_speed)]
            if max_duration is not None:
                factors.append("apad")
            command.extend(["-af", ",".join(factors)])
        if max_duration is not None:
            command.extend(["-t", str(max_duration)])
        command.extend(["-movflags", "+faststart", str(destination)])
        self._run(command)

    @staticmethod
    def _tempo_filter(speed: float) -> str:
        factors = []
        while speed < 0.5:
            factors.append("atempo=0.5")
            speed /= 0.5
        while speed > 2.0:
            factors.append("atempo=2.0")
            speed /= 2.0
        factors.append(f"atempo={speed:.8f}")
        return ",".join(factors)

    def _media_duration(self, media: Path) -> float:
        result = self._run(
            [
                self.ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(media),
            ],
            capture_output=True,
        )
        try:
            duration = float(result.stdout.strip())
        except ValueError as error:
            raise RuntimeError(f"Could not read media duration for {media}.") from error
        if not math.isfinite(duration) or duration <= 0:
            raise RuntimeError(f"Media file has an invalid duration: {media}.")
        return duration

    def _run(
        self,
        command: list[str],
        *,
        capture_output: bool = False,
        cwd: Path | None = None,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            command,
            check=True,
            text=True,
            capture_output=capture_output,
            cwd=cwd,
        )

    def _burn_subtitles(self, video: Path, subtitles: Path, *, vertical: bool) -> None:
        with tempfile.TemporaryDirectory(prefix="dataviz-captions-", dir=video.parent) as tmp:
            directory = Path(tmp).resolve()
            local_subtitles = directory / "captions.srt"
            shutil.copyfile(subtitles, local_subtitles)
            output = directory / "captioned.mp4"
            size = 10 if vertical else 15
            style = (
                f"FontName=DejaVu Sans,FontSize={size},PrimaryColour=&H00FFFFFF,"
                "OutlineColour=&H80000000,BorderStyle=3,Outline=1,Shadow=0,MarginV=18,Alignment=2"
            )
            logger.info("Burning approximate subtitles into %s", video.name)
            self._run([
                self.ffmpeg, "-hide_banner", "-loglevel", "error", "-nostats", "-y",
                "-i", str(video.resolve()), "-vf", f"subtitles=captions.srt:force_style='{style}'",
                "-c:v", "libx264", "-preset", "veryfast", "-c:a", "copy",
                "-movflags", "+faststart", str(output),
            ], cwd=directory)
            output.replace(video)

    @staticmethod
    def _concat_escape(path: Path) -> str:
        return str(path.resolve()).replace("\\", "\\\\").replace("'", "'\\''")

    def _write_subtitles(
        self,
        scenes: list[ScriptScene],
        durations: list[float],
        destination: Path,
        *,
        max_duration: float | None = None,
        max_characters: int = 84,
    ) -> None:
        blocks: list[str] = []
        cursor = 0.0
        sequence = 1
        for scene, duration in zip(scenes, durations):
            chunks = self._subtitle_chunks(scene.narration, max_characters=max_characters)
            total_characters = sum(len(chunk) for chunk in chunks)
            elapsed = 0.0
            for chunk in chunks:
                chunk_duration = duration * len(chunk) / total_characters
                start = cursor + elapsed
                end = cursor + elapsed + chunk_duration
                if max_duration is not None:
                    if start >= max_duration:
                        break
                    end = min(end, max_duration)
                blocks.extend(
                    [
                        str(sequence),
                        f"{self._srt_time(start)} --> {self._srt_time(end)}",
                        chunk,
                        "",
                    ]
                )
                sequence += 1
                elapsed += chunk_duration
            cursor += duration
        destination.write_text("\n".join(blocks), encoding="utf-8")

    @staticmethod
    def _read_tts_boundaries(path: Path) -> list[tuple[float, float, str]]:
        boundaries = []
        last_start = -1.0
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                item = json.loads(line)
                if not isinstance(item, dict) or item.get("type") != "SentenceBoundary":
                    raise ValueError("Expected sentence timing metadata.")
                offset, duration, text = item["offset"], item["duration"], item["text"]
                if (not isinstance(offset, (int, float)) or not isinstance(duration, (int, float))
                        or not math.isfinite(offset) or not math.isfinite(duration)
                        or offset < 0 or duration <= 0 or not isinstance(text, str) or not text.strip()):
                    raise ValueError("Invalid sentence timing metadata.")
                start = offset / 10_000_000
                if start < last_start:
                    raise ValueError("Sentence timings are not ordered.")
                boundaries.append((start, duration / 10_000_000, text.strip()))
                last_start = start
        except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
            raise ValueError(f"Invalid narration timing metadata: {path}") from error
        if not boundaries:
            raise ValueError(f"No narration timing metadata in {path}.")
        return boundaries

    def _write_tts_subtitles(
        self, timings: list[Path], durations: list[float], destination: Path, *,
        speed: float, max_characters: int,
    ) -> None:
        blocks = []
        cursor = 0.0
        sequence = 1
        for path, scene_duration in zip(timings, durations):
            for start, duration, text in self._read_tts_boundaries(path):
                chunks = self._subtitle_chunks(text, max_characters=max_characters)
                total = sum(len(chunk) for chunk in chunks)
                elapsed = 0.0
                for chunk in chunks:
                    part = duration * len(chunk) / total
                    begin = min(scene_duration, (start + elapsed) / speed)
                    end = min(scene_duration, (start + elapsed + part) / speed)
                    if end > begin:
                        blocks.extend([
                            str(sequence), f"{self._srt_time(cursor + begin)} --> {self._srt_time(cursor + end)}",
                            chunk, "",
                        ])
                        sequence += 1
                    elapsed += part
            cursor += scene_duration
        if not blocks:
            raise ValueError("Narration timings do not overlap the rendered video.")
        destination.write_text("\n".join(blocks), encoding="utf-8")

    @staticmethod
    def _subtitle_chunks(text: str, max_characters: int = 84) -> list[str]:
        words = text.split()
        if not words:
            return [""]
        chunks: list[str] = []
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip()
            if current and len(candidate) > max_characters:
                chunks.append(current)
                current = word
            else:
                current = candidate
        if current:
            chunks.append(current)
        return chunks

    @staticmethod
    def _srt_time(seconds: float) -> str:
        milliseconds = round(seconds * 1000)
        hours, remainder = divmod(milliseconds, 3_600_000)
        minutes, remainder = divmod(remainder, 60_000)
        whole_seconds, milliseconds = divmod(remainder, 1000)
        return (
            f"{hours:02d}:{minutes:02d}:{whole_seconds:02d},"
            f"{milliseconds:03d}"
        )
