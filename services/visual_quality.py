import hashlib
import json
import logging
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from core.interfaces import AdvancedVideoAssembler

logger = logging.getLogger(__name__)


class QualityInterval(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: float = Field(ge=0, allow_inf_nan=False)
    end: float = Field(ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def valid_interval(self) -> "QualityInterval":
        if self.end < self.start:
            raise ValueError("Quality interval ends before it starts.")
        return self


class QualityFlash(BaseModel):
    model_config = ConfigDict(extra="forbid")

    time: float = Field(ge=0, allow_inf_nan=False)
    luma_change: float = Field(allow_inf_nan=False)


class QualityColorChange(BaseModel):
    model_config = ConfigDict(extra="forbid")

    time: float = Field(ge=0, allow_inf_nan=False)
    max_yuv_change: float = Field(ge=0, allow_inf_nan=False)


class VideoQualityReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    output: str
    file: str
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    duration_seconds: float = Field(gt=0, allow_inf_nan=False)
    dark_intervals: list[QualityInterval]
    freeze_intervals: list[QualityInterval]
    possible_flashes: list[QualityFlash]
    abrupt_color_changes: list[QualityColorChange]


class VisualQualityReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    videos: list[VideoQualityReport] = Field(min_length=1)
    limitations: str


def _file_sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


class VisualQualityGate:
    def validate(self, report_path: Path, video: Path) -> None:
        try:
            report = VisualQualityReport.model_validate_json(report_path.read_text(encoding="utf-8"))
        except (OSError, ValidationError) as error:
            raise ValueError(f"Cannot validate visual quality report {report_path}: {error}") from error
        matching = [item for item in report.videos if item.file == video.name]
        if len(matching) != 1 or matching[0].sha256 != _file_sha256(video):
            raise ValueError(f"Visual quality report does not match the video: {video}.")
        result = matching[0]
        if any(interval.end - interval.start >= 2.0 for interval in result.dark_intervals):
            raise ValueError(f"Visual quality gate found a dark interval of at least 2 seconds: {video}.")
        if any(interval.end - interval.start >= 3.0 for interval in result.freeze_intervals):
            raise ValueError(f"Visual quality gate found a freeze of at least 3 seconds: {video}.")
        times = sorted(item.time for item in result.possible_flashes)
        if any(end - start <= 1.0 for start, end in zip(times, times[2:])):
            raise ValueError(f"Visual quality gate found repeated flashes: {video}.")


def write_visual_quality_report(
    assembler: AdvancedVideoAssembler, outputs: dict[str, Path], output_dir: Path,
) -> Path:
    videos = [(name, outputs[name]) for name in ("video", "short") if name in outputs]
    if not videos:
        raise ValueError("No rendered video is available for visual quality checks.")
    reports = []
    for name, video in videos:
        duration = assembler.media_duration(video)
        metrics = assembler.inspect_visual_metrics(video, duration)
        black = [{"start": start, "end": end} for start, end in metrics.dark_intervals]
        freezes = [{"start": start, "end": end} for start, end in metrics.freeze_intervals]
        samples = metrics.color_samples
        color_changes = []
        flashes = []
        for before, after in zip(samples, samples[1:]):
            change = max(abs(a - b) for a, b in zip(before[1:], after[1:]))
            if change >= 35:
                color_changes.append({"time": after[0], "max_yuv_change": round(change, 1)})
        for before, middle, after in zip(samples, samples[1:], samples[2:]):
            if (abs(middle[1] - before[1]) >= 35 and abs(middle[1] - after[1]) >= 35
                    and abs(after[1] - before[1]) <= 15):
                flashes.append({"time": middle[0], "luma_change": round(middle[1] - before[1], 1)})
        if black or freezes or color_changes or flashes:
            logger.warning(
                "Visual quality review for %s: %d dark intervals, %d freezes, "
                "%d possible flashes and %d abrupt color changes; inspect %s.",
                name, len(black), len(freezes), len(flashes), len(color_changes), video,
            )
        reports.append({
            "output": name, "file": video.name, "duration_seconds": duration,
            "sha256": _file_sha256(video),
            "dark_intervals": black, "freeze_intervals": freezes,
            "possible_flashes": flashes, "abrupt_color_changes": color_changes,
        })
    path = output_dir / "visual_quality.json"
    path.write_text(json.dumps({
        "videos": reports,
        "limitations": (
            "These heuristic checks sample color at 4 frames per second and can miss artifacts. "
            "Dark frames, freezes, flashes and color changes can be intentional. "
            "They do not assess subject identity, story accuracy or overall quality."
        ),
    }, indent=2), encoding="utf-8")
    return path
