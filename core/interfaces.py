from abc import ABC, abstractmethod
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
    ) -> dict[str, Path]:
        """Assemble scene media into a long-form video and vertical Short."""


class VideoGenerator(ABC):
    @abstractmethod
    def generate(self, prompt: str, destination: Path, *, vertical: bool) -> Path:
        """Generate one visual clip and save it to destination."""
