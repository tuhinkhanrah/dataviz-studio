from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from core.models import (
    ChartCue,
    DatasetSummary,
    ScriptBlueprint,
    ScriptScene,
    Topic,
    VideoFormat,
)


class Niche(ABC):
    name: str
    persona: str

    def begin_run(self) -> None:
        """Discard per-run source caches before checking freshness."""

    def timeframes(self) -> tuple[int, ...]:
        """Return supported topic horizons; an empty tuple preserves the base catalog."""
        return ()

    def max_observation_age(self, frequency: str) -> int | None:
        """Return the maximum source age in days, or None when not configured."""
        return None

    def requires_source_update(self) -> bool:
        """Whether previously used sources must change before they can be reused."""
        return True

    @abstractmethod
    def topics(self) -> list[Topic]:
        """Return the niche's available topics in rotation order."""

    @abstractmethod
    def fetch_dataset(self, topic: Topic | None = None) -> DatasetSummary:
        """Fetch source observations and calculate their summaries."""


class ScriptWriter(ABC):
    def select_chart_cues(
        self, dataset: DatasetSummary, blueprint: ScriptBlueprint,
        sentences: list[list[str]],
    ) -> list[ChartCue]:
        raise NotImplementedError("This script writer does not support timed chart cues.")

    @abstractmethod
    def generate(
        self, dataset: DatasetSummary, persona: str, video_format: VideoFormat = "all"
    ) -> ScriptBlueprint:
        """Generate a validated scene-by-scene script."""


class SpeechSynthesizer(ABC):
    async def synthesize_scenes_timed(
        self, scenes: list[ScriptScene], destination: Path,
    ) -> tuple[list[Path], list[Path]]:
        raise NotImplementedError("This synthesizer does not provide narration timing metadata.")

    @abstractmethod
    async def synthesize(self, text: str, destination: Path) -> Path:
        """Synthesize speech for a single scene."""

    @abstractmethod
    async def synthesize_scenes(
        self,
        scenes: list[ScriptScene],
        destination: Path,
        *,
        concurrency: int = 3,
    ) -> list[Path]:
        """Synthesize speech for scenes in script order."""


class ChartRenderer(ABC):
    @abstractmethod
    def render(
        self,
        dataset: DatasetSummary,
        scene: ScriptScene,
        destination: Path,
        *,
        vertical: bool = False,
        compact: bool = False,
    ) -> Path:
        """Render a visual for one scene."""


class VideoAssembler(ABC):
    @abstractmethod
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
        smooth_transitions: bool = False,
        continuous_video_max_slowdown: float = 1.0,
        color_grade: bool = False,
        short_duration: int | None = None,
        long_duration: int | None = None,
        include_subtitles: bool = True,
    ) -> dict[str, Path]:
        """Assemble scene media into a long-form video and vertical Short."""


@dataclass(frozen=True)
class VisualMetrics:
    dark_intervals: list[tuple[float, float]]
    freeze_intervals: list[tuple[float, float]]
    color_samples: list[tuple[float, float, float, float]]


class AdvancedVideoAssembler(VideoAssembler):
    """Media capabilities required by timed, continuous, and native-video pipelines."""

    video_motion: bool

    @abstractmethod
    def validate_narration(
        self, audio_files: list[Path], video_format: VideoFormat, *, flexible_duration: bool = False,
        short_duration: int | None = None, long_duration: int | None = None,
        highlight_index: int | None = None,
    ) -> tuple[list[float], float | None]: ...

    @abstractmethod
    def validate_tts_timings(self, timings: list[Path], audio_files: list[Path]) -> None: ...

    @abstractmethod
    def validate_native_clip(self, clip: Path) -> None: ...

    @abstractmethod
    def assemble_native(
        self, scenes: list[ScriptScene], clips: list[Path], highlights: list[ScriptScene],
        short_clips: list[Path], output_dir: Path, video_format: VideoFormat, *,
        flexible_duration: bool = False,
    ) -> dict[str, Path]: ...

    @abstractmethod
    def media_duration(self, media: Path) -> float: ...

    @abstractmethod
    def adjust_narration(self, audio: Path, destination: Path, speed: float) -> None: ...

    @abstractmethod
    def combine_smoothly(
        self, clips: list[Path], destination: Path, *, cut_times: list[float] | None = None,
    ) -> None: ...

    def split_timeline_video(
        self, video: Path, durations: list[float], output_dir: Path,
    ) -> list[Path]:
        raise NotImplementedError("This assembler does not support timeline video splitting.")

    @abstractmethod
    def extract_frame_before(self, clip: Path, end: float, image: Path) -> None: ...

    @abstractmethod
    def encode_storyboard_shot(self, source: Path, destination: Path, duration: float, fps: int) -> None: ...

    def encode_hybrid_shot(
        self, source: Path, destination: Path, frames: int, fps: int, *, vertical: bool,
    ) -> None:
        raise NotImplementedError("This assembler does not support hybrid shots.")

    @abstractmethod
    def concatenate_storyboard_shots(self, clips: list[Path], destination: Path, manifest: Path) -> None: ...

    @abstractmethod
    def inspect_visual_metrics(self, video: Path, duration: float) -> VisualMetrics: ...

    @abstractmethod
    def read_tts_boundaries(self, path: Path) -> list[tuple[float, float, str]]: ...


class VideoGenerator(ABC):
    @abstractmethod
    def generate(self, prompt: str, destination: Path, *, vertical: bool) -> Path:
        """Generate one visual clip and save it to destination."""

    def generate_from_image(self, prompt: str, image: Path, destination: Path, *, vertical: bool) -> Path:
        raise NotImplementedError("This video generator does not support image references.")


class ImageGenerator(ABC):
    @abstractmethod
    def generate(self, prompt: str, destination: Path, *, vertical: bool) -> Path:
        """Generate one scene image and save it to destination."""

    def generate_from_reference(
        self, prompt: str, reference: Path, destination: Path, *, vertical: bool,
    ) -> Path:
        raise NotImplementedError("This image generator does not support reference images.")
