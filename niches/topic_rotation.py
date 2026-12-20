import fcntl
import hashlib
import json
import logging
import math
import os
import tempfile
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator

from pydantic import BaseModel, Field

from core.interfaces import Niche
from core.models import AnomalySignal, ChartStyle, DatasetSummary, Topic
from niches.base_niche import BaseNiche
from niches.topic_analysis import strongest_signal

logger = logging.getLogger(__name__)
COOLDOWN_DAYS = 120
STYLES: tuple[ChartStyle, ...] = (
    "line", "bar_comparison", "dual_axis", "stat_card"
)


class TopicUnavailableError(ValueError):
    """The source does not contain all data required for a topic."""


class HistoryEntry(BaseModel):
    topic_id: str
    angle: str
    datasets: tuple[str, ...]
    companies: tuple[str, ...] = ()
    fingerprints: dict[str, str]
    generated_at: datetime
    title: str
    style: ChartStyle
    palette_index: int
    combination_key: str | None = None


class TopicHistory(BaseModel):
    entries: list[HistoryEntry] = Field(default_factory=list)


class TopicRotationManager:
    def __init__(self, state_dir: Path, niche: str) -> None:
        if not niche or not niche.replace("_", "").isalnum():
            raise ValueError(f"Invalid niche name for topic history: {niche!r}")
        self.state_dir = state_dir
        self.history_path = state_dir / f"{niche}_history.json"
        self.lock_path = state_dir / f"{niche}.lock"
        self.history = TopicHistory()

    @contextmanager
    def locked(self) -> Iterator["TopicRotationManager"]:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a", encoding="utf-8") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                if self.history_path.exists():
                    self.history = TopicHistory.model_validate_json(
                        self.history_path.read_text(encoding="utf-8")
                    )
                else:
                    self.history = TopicHistory()
                yield self
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    @staticmethod
    def candidates(niche: Niche) -> list[Topic]:
        topics = niche.topics()
        horizons = niche.timeframes()
        if not horizons:
            return topics
        candidates = [
            topic.model_copy(update={
                "id": topic.id if years == 10 else f"{topic.id}__{years}y",
                "base_id": topic.id,
                "title": f"{topic.title} ({years}-year history)",
                "timeframe_years": years,
            })
            for topic in topics for years in horizons
        ]
        if len({item.id for item in candidates}) != len(candidates):
            raise ValueError(f"Duplicate topic IDs configured for {niche.name}.")
        return candidates

    @staticmethod
    def combination_key(topic: Topic) -> str:
        identity = json.dumps({
            "datasets": sorted(topic.datasets),
            "companies": sorted(topic.companies),
            "angle": topic.angle,
            "timeframe_years": topic.timeframe_years,
        }, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(identity.encode("utf-8")).hexdigest()

    def select(
        self, niche: Niche, *, topic_id: str | None = None
    ) -> tuple[Topic, DatasetSummary, dict[str, str]]:
        niche.begin_run()
        topics = self.candidates(niche)
        if not topics:
            raise ValueError(f"No topics configured for {niche.name}.")
        if topic_id is not None and not any(topic.id == topic_id for topic in topics):
            raise ValueError(f"Saved topic {topic_id!r} is not in the current catalog.")
        previous = self.history.entries[-1].topic_id if self.history.entries else None
        start = next(
            (index + 1 for index, topic in enumerate(topics) if topic.id == previous),
            0,
        )
        now = datetime.now(timezone.utc)
        recent = [
            item for item in self.history.entries
            if item.generated_at > now - timedelta(days=COOLDOWN_DAYS)
        ]
        latest_fingerprints: dict[str, str] = {}
        for entry in self.history.entries:
            latest_fingerprints.update(entry.fingerprints)
        scanned: dict[
            str, tuple[DatasetSummary, dict[str, str], AnomalySignal | None] | None
        ] = {}
        best: tuple[Topic, DatasetSummary, dict[str, str]] | None = None
        best_rank: tuple[bool, float] = (False, 0)
        logger.info("Ranking %d topic combinations using source observations", len(topics))
        for offset in range(len(topics)):
            topic = topics[(start + offset) % len(topics)]
            if topic_id is not None and topic.id != topic_id:
                continue
            key = self.combination_key(topic)
            if any(
                item.combination_key == key
                if item.combination_key is not None
                else item.topic_id in (topic.id, topic.base_id)
                for item in recent
            ):
                continue
            base_id = topic.base_id or topic.id
            if base_id not in scanned:
                logger.info("Checking topic source and freshness: %s", base_id)
                try:
                    source = niche.fetch_dataset(topic)
                    fingerprints = self.fingerprints(topic, source)
                except TopicUnavailableError as error:
                    logger.warning("Skipping unavailable topic %s: %s", base_id, error)
                    scanned[base_id] = None
                    continue
                stale = []
                for series in source.series:
                    max_age = niche.max_observation_age(series.frequency)
                    latest_date = max(item.observed_at for item in series.observations)
                    age = (date.today() - latest_date).days
                    if age < 0 or (max_age is not None and age > max_age):
                        stale.append(series.key)
                if stale:
                    logger.info("Skipping topic %s: stale or future observations in %s", base_id, ", ".join(stale))
                    scanned[base_id] = None
                    continue
                unchanged = [
                    item for item, fingerprint in fingerprints.items()
                    if niche.requires_source_update() and item in latest_fingerprints and not self._is_updated(
                        item, latest_fingerprints[item], fingerprint
                    )
                ]
                if unchanged:
                    logger.info("Skipping topic %s: source data has not changed", base_id)
                    scanned[base_id] = None
                    continue
                scanned[base_id] = (source, fingerprints, strongest_signal(source))
            data = scanned[base_id]
            if data is None:
                continue
            source, fingerprints, signal = data
            try:
                dataset = self._window_dataset(source, topic)
            except TopicUnavailableError as error:
                logger.info("Skipping topic %s: %s", topic.id, error)
                continue
            rank = (signal is not None, signal.percentile if signal else 0)
            if best is None or rank > best_rank:
                best = (topic, dataset.model_copy(update={"anomaly": signal}), fingerprints)
                best_rank = rank
        if best is None:
            raise RuntimeError(
                f"No fresh {niche.name} topic is available: its combination is within "
                "the 120-day cooldown, source data is stale, unchanged or unavailable, "
                "or history is insufficient."
            )
        topic, dataset, fingerprints = best
        previous_style = self.history.entries[-1].style if self.history.entries else None
        styles = [style for style in STYLES if style != "dual_axis" or len(dataset.series) >= 2]
        style = next(
            (styles[(len(self.history.entries) + i) % len(styles)]
             for i in range(len(styles))
             if styles[(len(self.history.entries) + i) % len(styles)] != previous_style),
            styles[0],
        )
        previous_palette = self.history.entries[-1].palette_index if self.history.entries else -1
        dataset = dataset.model_copy(update={
            "title": topic.title,
            "topic_id": topic.id,
            "recent_titles": [entry.title for entry in self.history.entries[-5:]],
            "chart_style": style,
            "palette_index": 1 - previous_palette if previous_palette in (0, 1) else 0,
            "timeframe_years": topic.timeframe_years,
        })
        logger.info(
            "Selected topic: %s (style: %s, anomaly percentile: %s)",
            topic.title, style, f"{best_rank[1]:.2f}" if best_rank[0] else "unavailable",
        )
        return topic, dataset, fingerprints

    @staticmethod
    def _window_dataset(dataset: DatasetSummary, topic: Topic) -> DatasetSummary:
        if topic.timeframe_years is None:
            return dataset
        latest = max(
            observation.observed_at for series in dataset.series for observation in series.observations
        )
        try:
            cutoff = latest.replace(year=latest.year - topic.timeframe_years)
        except ValueError:
            cutoff = latest.replace(year=latest.year - topic.timeframe_years, day=28)
        tolerances = {"weekly": 10, "monthly": 35, "quarterly": 100, "annual": 370}
        max_lags = {"weekly": 14, "monthly": 65, "quarterly": 185, "annual": 550}
        observations_per_year = {"weekly": 52, "monthly": 12, "quarterly": 4, "annual": 1}
        series_list = []
        for series in dataset.series:
            ordered = sorted(series.observations, key=lambda item: item.observed_at)
            tolerance = tolerances.get(series.frequency, 0)
            observations = [item for item in ordered if item.observed_at >= cutoff]
            earlier = [item for item in ordered if item.observed_at < cutoff]
            if (
                earlier and observations and observations[0].observed_at > cutoff
                and (cutoff - earlier[-1].observed_at).days <= tolerance
            ):
                observations.insert(0, earlier[-1])
            minimum = max(2, math.ceil(
                topic.timeframe_years * observations_per_year.get(series.frequency, 1) * 0.75
            ))
            if (
                len(observations) < minimum
                or observations[0].observed_at > cutoff + timedelta(days=tolerance)
                or (latest - observations[-1].observed_at).days > max_lags.get(series.frequency, 0)
            ):
                raise TopicUnavailableError(f"Insufficient {topic.timeframe_years}-year history for {series.key}.")
            series_list.append(series.model_copy(update={"observations": observations}))
        return dataset.model_copy(update={
            "series": series_list,
            "metrics": [BaseNiche._summarize(series) for series in series_list],
        })

    @staticmethod
    def fingerprints(topic: Topic, dataset: DatasetSummary) -> dict[str, str]:
        by_key = {series.key: series for series in dataset.series}
        missing = [key for key in topic.datasets if key not in by_key or not by_key[key].observations]
        if missing:
            raise TopicUnavailableError(f"Missing series: {', '.join(missing)}")
        fingerprints = {}
        for key in topic.datasets:
            latest = max(by_key[key].observations, key=lambda item: item.observed_at)
            fingerprints[key] = json.dumps(
                [latest.observed_at.isoformat(), latest.value],
                separators=(",", ":"), allow_nan=False,
            )
        for ticker in topic.companies:
            filing_dates = [
                observation.filed_at
                for series in dataset.series
                if series.key.startswith(f"{ticker.lower()}_")
                for observation in series.observations
                if observation.filed_at is not None
            ]
            if not filing_dates:
                raise TopicUnavailableError(f"No filing date is available for {ticker}.")
            fingerprints[f"company:{ticker}"] = max(filing_dates).isoformat()
        return fingerprints

    @staticmethod
    def _is_updated(key: str, previous: str, current: str) -> bool:
        if key.startswith("company:"):
            return current > previous
        previous_date, previous_value = json.loads(previous)
        current_date, current_value = json.loads(current)
        return current_date > previous_date or (
            current_date == previous_date and current_value != previous_value
        )

    def record(
        self, topic: Topic, dataset: DatasetSummary, fingerprints: dict[str, str], title: str
    ) -> None:
        history = self.history.model_copy(deep=True)
        history.entries.append(
            HistoryEntry(
                topic_id=topic.id,
                angle=topic.angle,
                datasets=topic.datasets,
                companies=topic.companies,
                fingerprints=fingerprints,
                generated_at=datetime.now(timezone.utc),
                title=title,
                style=dataset.chart_style,
                palette_index=dataset.palette_index,
                combination_key=self.combination_key(topic),
            )
        )
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.state_dir, delete=False
            ) as file:
                temporary_path = Path(file.name)
                file.write(history.model_dump_json(indent=2))
                file.flush()
                os.fsync(file.fileno())
            temporary_path.replace(self.history_path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        self.history = history
