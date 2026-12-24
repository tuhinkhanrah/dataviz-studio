import io
import json
import math
import shutil
import subprocess
import wave
from pathlib import Path

from services.atomic_file import atomic_write
from services.story_provenance import file_sha256


class TimeLapseAudio:
    sample_rate = 24000
    music_volume = 0.20
    max_fade_seconds = 2.0

    def validate_music(self, path: Path) -> str:
        if not path.is_file():
            raise ValueError(f"Music file does not exist: {path}")
        ffprobe = shutil.which("ffprobe")
        if ffprobe is None:
            raise RuntimeError("FFmpeg and ffprobe are required for background music.")
        try:
            result = subprocess.run(
                [ffprobe, "-v", "error", "-select_streams", "a:0", "-show_entries",
                 "stream=codec_type:format=duration", "-of", "json", str(path)],
                check=True, capture_output=True, text=True,
            )
        except subprocess.CalledProcessError as error:
            raise ValueError(f"Could not inspect music file {path}: {error.stderr.strip()}") from error
        info = json.loads(result.stdout)
        if not info.get("streams"):
            raise ValueError(f"Music file has no audio stream: {path}")
        try:
            duration = float(info.get("format", {}).get("duration", 0))
        except (TypeError, ValueError) as error:
            raise ValueError(f"Music file has no usable duration: {path}") from error
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError(f"Music file has no usable duration: {path}")
        return file_sha256(path)

    def silent_scene_audio(self, output_dir: Path, scene_count: int, duration: float) -> list[Path]:
        if scene_count < 1 or not math.isfinite(duration) or duration <= 0:
            raise ValueError("A silent timeline needs scenes and a positive duration.")
        total = round(duration * self.sample_rate)
        if total < scene_count:
            raise ValueError("Timeline duration is too short for its scenes.")
        output_dir.mkdir(parents=True, exist_ok=True)
        files = []
        for index in range(scene_count):
            samples = (index + 1) * total // scene_count - index * total // scene_count
            path = output_dir / f"scene_{index + 1:02d}.wav"
            content = self._silent_wav(samples)
            if path.exists() and path.read_bytes() != content:
                raise ValueError(f"Saved silent timeline audio does not match the requested duration: {path}")
            if not path.exists():
                atomic_write(path, content)
            files.append(path)
        return files

    def mix_music(self, video: Path, music: Path, expected_sha256: str, duration: float) -> None:
        if self.validate_music(music) != expected_sha256:
            raise ValueError("Music file changed since the run was started.")
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("FFmpeg is required for background music.")
        temporary = video.with_name(f".{video.stem}.music.tmp.mp4")
        try:
            subprocess.run(
                [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostats", "-y",
                 "-i", str(video), "-stream_loop", "-1", "-i", str(music),
                 "-filter_complex", self._music_filter(duration),
                 "-map", "0:v:0", "-map", "[a]", "-c:v", "copy", "-c:a", "aac",
                 "-t", f"{duration:.6f}", "-movflags", "+faststart", str(temporary)],
                check=True, capture_output=True, text=True,
            )
            temporary.replace(video)
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"Could not mix background music: {error.stderr.strip()}") from error
        finally:
            temporary.unlink(missing_ok=True)

    def _silent_wav(self, samples: int) -> bytes:
        data = io.BytesIO()
        with wave.open(data, "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(self.sample_rate)
            stream.writeframes(b"\0\0" * samples)
        return data.getvalue()

    def _music_filter(self, duration: float) -> str:
        fade = min(self.max_fade_seconds, duration / 4)
        return (
            f"[1:a]volume={self.music_volume},atrim=duration={duration:.6f},"
            f"afade=t=in:st=0:d={fade:.6f},"
            f"afade=t=out:st={duration - fade:.6f}:d={fade:.6f}[bg];"
            "[0:a][bg]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,"
            "alimiter=limit=0.95[a]"
        )
