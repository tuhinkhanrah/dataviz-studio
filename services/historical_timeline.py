import io
import re
import shutil
import subprocess
import tempfile
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from core.models import ScriptBlueprint, StoryContext
from services.atomic_file import atomic_write


_ERA = re.compile(r"([1-9]\d{0,3}) (BCE|CE)")


class HistoricalTimelineValidator:
    def validate(
        self, story: StoryContext, blueprint: ScriptBlueprint, *,
        require_modern: bool = True, min_scenes: int = 8,
    ) -> list[str]:
        if not min_scenes <= len(blueprint.scenes) <= 12:
            raise ValueError(f"Timelines require {min_scenes} to 12 dated scenes.")
        labels = []
        years = []
        for scene in blueprint.scenes:
            label = scene.title.strip()
            match = _ERA.fullmatch(label)
            if match is None:
                raise ValueError("Each historical timeline scene title must be a year followed by BCE or CE.")
            year, era = int(match.group(1)), match.group(2)
            if not self._source_contains_year(story.source_text, year, era):
                raise ValueError(f"Historical timeline year {scene.title!r} is not present in the research source.")
            years.append(-year if era == "BCE" else year)
            labels.append(label)
        if years != sorted(years) or len(set(years)) < 3 or (require_modern and years[-1] < 1900):
            raise ValueError("Timeline years must be chronological, cover at least three dates, and meet the modern-era requirement when applicable.")
        return labels

    def _source_contains_year(self, source: str, year: int, era: str) -> bool:
        if era == "BCE":
            pattern = rf"(?<!\d){year}\s*(?:BCE|BC)\b"
        else:
            pattern = rf"(?<!\d){year}(?!\d)(?!\s*(?:BCE|BC)\b)"
        return re.search(pattern, source, re.IGNORECASE) is not None


class TimelineLabeler:
    def label_images(self, images: list[Path], labels: list[str], output_dir: Path) -> list[Path]:
        if len(images) != len(labels):
            raise ValueError("Every timeline image needs a date label.")
        output_dir.mkdir(parents=True, exist_ok=True)
        outputs = []
        for index, (source, label) in enumerate(zip(images, labels), 1):
            destination = output_dir / f"scene_{index:03d}.png"
            self._label_image(source, label, destination)
            outputs.append(destination)
        return outputs

    def label_videos(
        self, videos: list[Path], labels: list[str], output_dir: Path, *,
        reveal_title: str | None = None, persistent_question: str | None = None,
    ) -> list[Path]:
        if len(videos) != len(labels):
            raise ValueError("Every timeline video needs a date label.")
        if persistent_question is not None and (not persistent_question.strip() or reveal_title is None):
            raise ValueError("A persistent timeline question requires text and a final reveal.")
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("FFmpeg is required to label timeline videos.")
        output_dir.mkdir(parents=True, exist_ok=True)
        outputs = []
        with tempfile.TemporaryDirectory(prefix="timeline-text-") as directory:
            question = Path(directory) / "question.txt"
            answer = Path(directory) / "answer.txt"
            if reveal_title is not None:
                if not reveal_title.strip():
                    raise ValueError("Timeline reveal cannot be blank.")
                if persistent_question is not None:
                    question.write_text(textwrap.fill(persistent_question, width=28), encoding="utf-8")
                answer.write_text(textwrap.fill(reveal_title, width=28), encoding="utf-8")
            for index, (source, label) in enumerate(zip(videos, labels), 1):
                if _ERA.fullmatch(label) is None:
                    raise ValueError("Invalid timeline date label.")
                destination = output_dir / f"scene_{index:03d}.mp4"
                temporary = output_dir / f".scene_{index:03d}.mp4"
                text = (answer if index == len(videos)
                        else question if persistent_question is not None else None)
                filters = self._video_filters(
                    label, text if reveal_title is not None else None,
                    **({"stacked": True} if persistent_question is not None else {}),
                )
                try:
                    subprocess.run([
                        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostats", "-y",
                        "-i", str(source), "-vf", filters,
                        "-c:v", "libx264", "-preset", "veryfast", "-c:a", "copy", str(temporary),
                    ], check=True, capture_output=True, text=True)
                    temporary.replace(destination)
                except subprocess.CalledProcessError as error:
                    raise RuntimeError(f"Failed to label timeline video: {error.stderr}") from error
                finally:
                    temporary.unlink(missing_ok=True)
                outputs.append(destination)
        return outputs

    def _label_image(self, source: Path, label: str, destination: Path) -> None:
        with Image.open(source) as image:
            image = image.convert("RGB")
            draw = ImageDraw.Draw(image)
            font = ImageFont.truetype("DejaVuSans-Bold.ttf", max(24, image.width // 19))
            margin = max(12, image.width // 20, image.height // 20)
            left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
            padding = max(8, image.width // 70)
            draw.rounded_rectangle(
                (margin, margin, margin + right - left + 2 * padding,
                 margin + bottom - top + 2 * padding),
                radius=padding, fill="#152234",
            )
            draw.text((margin + padding - left, margin + padding - top), label, font=font, fill="white")
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            atomic_write(destination, buffer.getvalue())

    def _video_filters(self, label: str, text: Path | None, *, stacked: bool = False) -> str:
        filters = (
            f"drawtext=font='DejaVu Sans':text='{label}':x=w*0.05:y=h*0.05:"
            "fontsize=w/19:fontcolor=white:box=1:boxcolor=0x152234:boxborderw=10"
        )
        if text is not None:
            y = "h*0.05+w/19+22" if stacked else "h*0.15"
            filters += (
                f",drawtext=font='DejaVu Sans':textfile='{text}':expansion=none:"
                f"x=w*0.05:y={y}:fontsize=w/25:fontcolor=white:"
                "box=1:boxcolor=0x152234:boxborderw=10"
            )
        return filters
