import threading
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from core.interfaces import Niche
from core.models import DatasetSummary, MetricSeries, Observation, Topic
from niches.topic_rotation import TopicRotationManager, TopicUnavailableError


class RotationNiche(Niche):
    name = "economics"
    persona = "Analyst"

    def __init__(self, topics: list[Topic]) -> None:
        self.available = topics
        self.values: dict[str, tuple[date, float]] = {}
        self.checked: list[str] = []
        self.unavailable: set[str] = set()
        self.filing_dates: dict[str, date] = {}

    def topics(self) -> list[Topic]:
        return self.available

    def fetch_dataset(self, topic: Topic | None = None) -> DatasetSummary:
        assert topic is not None
        self.checked.append(topic.id)
        if topic.id in self.unavailable:
            raise TopicUnavailableError("No matching observations")
        series = []
        for key in topic.datasets:
            day, value = self.values.get(key, (date(2025, 1, 1), 10))
            ticker = key.split("_", 1)[0].upper()
            series.append(
                MetricSeries(
                    key=key, label=key, unit="USD", frequency="quarterly", source="fixture",
                    observations=[
                        Observation(
                            observed_at=day,
                            value=value,
                            filed_at=(
                                self.filing_dates.get(ticker, date(2025, 2, 1))
                                if ticker in topic.companies else None
                            ),
                        )
                    ],
                )
            )
        return DatasetSummary(niche=self.name, title=topic.title, source="fixture", series=series, metrics=[])


def test_history_blocks_combination_but_allows_another_company_with_same_angle(tmp_path: Path) -> None:
    first = Topic(id="first", title="First", angle="revenue", datasets=("aapl_revenue",), companies=("AAPL",))
    same_angle = Topic(id="angle", title="Angle", angle="revenue", datasets=("msft_income",), companies=("MSFT",))
    same_data = Topic(id="data", title="Data", angle="other", datasets=("aapl_revenue",), companies=("NVDA",))
    same_company = Topic(id="company", title="Company", angle="rd", datasets=("aapl_rd",), companies=("AAPL",))
    next_topic = Topic(id="next", title="Next", angle="cash", datasets=("nvda_cash",), companies=("NVDA",))
    niche = RotationNiche([first, same_angle, same_data, same_company, next_topic])
    manager = TopicRotationManager(tmp_path, niche.name)

    with manager.locked():
        selected, dataset, fingerprints = manager.select(niche)
        assert selected == first
        manager.record(selected, dataset, fingerprints, "First title")

    with TopicRotationManager(tmp_path, niche.name).locked() as manager:
        selected, dataset, _ = manager.select(niche)
        assert selected == same_angle
        assert dataset.recent_titles == ["First title"]
        assert dataset.chart_style != manager.history.entries[-1].style
        assert dataset.palette_index != manager.history.entries[-1].palette_index
        assert niche.checked.count("first") == 1


def test_stale_data_stays_blocked_after_cooldown_until_observation_changes(tmp_path: Path) -> None:
    topic = Topic(id="first", title="First", angle="first", datasets=("metric",))
    niche = RotationNiche([topic])
    manager = TopicRotationManager(tmp_path, niche.name)
    with manager.locked():
        selected, dataset, fingerprints = manager.select(niche)
        manager.record(selected, dataset, fingerprints, "Title")

    manager.history.entries[0].generated_at = datetime.now(timezone.utc) - timedelta(days=121)
    manager.history_path.write_text(manager.history.model_dump_json(), encoding="utf-8")
    with manager.locked():
        with pytest.raises(RuntimeError, match="No fresh"):
            manager.select(niche)
        niche.values["metric"] = (date(2024, 12, 1), 20)
        with pytest.raises(RuntimeError, match="No fresh"):
            manager.select(niche)
        niche.values["metric"] = (date(2025, 1, 1), 11)
        selected, _, _ = manager.select(niche)
        assert selected == topic


def test_unavailable_topic_is_skipped_but_unexpected_errors_propagate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = Topic(id="first", title="First", angle="first", datasets=("first",))
    second = Topic(id="second", title="Second", angle="second", datasets=("second",))
    niche = RotationNiche([first, second])
    niche.unavailable.add("first")
    with TopicRotationManager(tmp_path, niche.name).locked() as manager:
        topic, _, _ = manager.select(niche)
        assert topic == second
        assert not manager.history_path.exists()
        def fail(topic):
            raise RuntimeError("Network failed")

        monkeypatch.setattr(niche, "fetch_dataset", fail)
        with pytest.raises(RuntimeError, match="Network failed"):
            manager.select(niche)


def test_filing_freshness_requires_a_newer_company_filing(tmp_path: Path) -> None:
    topic = Topic(id="first", title="First", angle="income", datasets=("aapl_income",), companies=("AAPL",))
    niche = RotationNiche([topic])
    manager = TopicRotationManager(tmp_path, niche.name)
    with manager.locked():
        selected, dataset, fingerprints = manager.select(niche)
        manager.record(selected, dataset, fingerprints, "Title")
    manager.history.entries[0].generated_at = datetime.now(timezone.utc) - timedelta(days=121)
    manager.history_path.write_text(manager.history.model_dump_json(), encoding="utf-8")
    niche.values["aapl_income"] = (date(2025, 1, 1), 11)
    with manager.locked():
        with pytest.raises(RuntimeError, match="No fresh"):
            manager.select(niche)
        niche.filing_dates["AAPL"] = date(2025, 5, 1)
        selected, _, _ = manager.select(niche)
        assert selected == topic


def test_stale_topic_is_skipped_for_next_fresh_topic(tmp_path: Path) -> None:
    first = Topic(id="first", title="First", angle="first", datasets=("metric",))
    stale = Topic(id="stale", title="Stale", angle="stale", datasets=("metric",))
    fresh = Topic(id="fresh", title="Fresh", angle="fresh", datasets=("fresh_metric",))
    niche = RotationNiche([first, stale, fresh])
    manager = TopicRotationManager(tmp_path, niche.name)
    with manager.locked():
        selected, dataset, fingerprints = manager.select(niche)
        manager.record(selected, dataset, fingerprints, "Title")
    manager.history.entries[0].generated_at = datetime.now(timezone.utc) - timedelta(days=121)
    manager.history_path.write_text(manager.history.model_dump_json(), encoding="utf-8")

    with manager.locked():
        selected, _, _ = manager.select(niche)

    assert selected == fresh
    assert niche.checked[-3:] == ["stale", "fresh", "first"]


def test_only_last_five_titles_are_sent_to_the_next_topic(tmp_path: Path) -> None:
    topics = [
        Topic(id=f"topic{i}", title=f"Topic {i}", angle=f"angle{i}", datasets=(f"data{i}",))
        for i in range(7)
    ]
    niche = RotationNiche(topics)
    with TopicRotationManager(tmp_path, niche.name).locked() as manager:
        for index in range(6):
            topic, dataset, fingerprints = manager.select(niche)
            manager.record(topic, dataset, fingerprints, f"Title {index}")
        _, dataset, _ = manager.select(niche)

    assert dataset.recent_titles == [f"Title {index}" for index in range(1, 6)]


def test_history_lock_serializes_concurrent_runs(tmp_path: Path) -> None:
    first_locked = threading.Event()
    release_first = threading.Event()
    second_locked = threading.Event()

    def first() -> None:
        with TopicRotationManager(tmp_path, "economics").locked():
            first_locked.set()
            assert release_first.wait(5)

    def second() -> None:
        assert first_locked.wait(5)
        with TopicRotationManager(tmp_path, "economics").locked():
            second_locked.set()

    one = threading.Thread(target=first)
    two = threading.Thread(target=second)
    one.start()
    two.start()
    try:
        assert first_locked.wait(5)
        assert not second_locked.wait(0.1)
    finally:
        release_first.set()
        one.join(5)
        two.join(5)
    assert second_locked.is_set()
    assert not one.is_alive() and not two.is_alive()


class HorizonNiche(RotationNiche):
    def timeframes(self) -> tuple[int, ...]:
        return (1, 5, 10, 20)

    def fetch_dataset(self, topic: Topic | None = None) -> DatasetSummary:
        assert topic is not None
        self.checked.append(topic.id)
        rows = [
            Observation(observed_at=date(year, month, 1), value=100 + (year - 2004) * 12 + month)
            for year in range(2004, 2026)
            for month in range(1, 13)
        ]
        if "metric" in self.values:
            rows[-1] = rows[-1].model_copy(update={"value": self.values["metric"][1]})
        series = MetricSeries(
            key="metric", label="Metric", unit="USD", frequency="monthly",
            source="fixture", observations=rows,
        )
        return DatasetSummary(niche=self.name, title=topic.title, source="fixture", series=[series], metrics=[])


def test_dynamic_horizons_filter_data_and_preserve_legacy_topic_id(tmp_path: Path) -> None:
    niche = HorizonNiche([Topic(id="metric", title="Metric", angle="trend", datasets=("metric",))])
    candidates = TopicRotationManager.candidates(niche)
    assert {item.id for item in candidates} == {
        "metric__1y", "metric__5y", "metric", "metric__20y",
    }

    with TopicRotationManager(tmp_path, niche.name).locked() as manager:
        topic, dataset, _ = manager.select(niche, topic_id="metric__20y")

    assert topic.timeframe_years == dataset.timeframe_years == 20
    assert dataset.series[0].observations[0].observed_at == date(2005, 12, 1)
    assert dataset.metrics[0].minimum == dataset.series[0].observations[0].value
    assert len(niche.checked) == 1


def test_combination_cooldown_and_source_freshness_are_independent(tmp_path: Path) -> None:
    niche = HorizonNiche([Topic(id="metric", title="Metric", angle="trend", datasets=("metric",))])
    manager = TopicRotationManager(tmp_path, niche.name)
    with manager.locked():
        topic, dataset, fingerprints = manager.select(niche, topic_id="metric__1y")
        manager.record(topic, dataset, fingerprints, "Title")
        with pytest.raises(RuntimeError, match="No fresh"):
            manager.select(niche, topic_id="metric__5y")
        niche.values["metric"] = (date(2025, 12, 1), 999)
        with pytest.raises(RuntimeError, match="120-day"):
            manager.select(niche, topic_id="metric__1y")
        selected, _, _ = manager.select(niche, topic_id="metric__5y")

    assert selected.timeframe_years == 5


def test_legacy_history_cools_down_all_horizons(tmp_path: Path) -> None:
    niche = HorizonNiche([Topic(id="metric", title="Metric", angle="trend", datasets=("metric",))])
    manager = TopicRotationManager(tmp_path, niche.name)
    with manager.locked():
        topic, dataset, fingerprints = manager.select(niche, topic_id="metric")
        manager.record(topic, dataset, fingerprints, "Old title")
    manager.history.entries[0].combination_key = None
    manager.history_path.write_text(manager.history.model_dump_json(), encoding="utf-8")
    niche.values["metric"] = (date(2025, 12, 1), 999)

    with manager.locked(), pytest.raises(RuntimeError, match="120-day"):
        manager.select(niche)


def test_combination_cooldown_expires_at_120_days(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FrozenDateTime(datetime):
        current = datetime(2026, 1, 1, tzinfo=timezone.utc)

        @classmethod
        def now(cls, tz=None):
            return cls.current

    monkeypatch.setattr("niches.topic_rotation.datetime", FrozenDateTime)
    topic = Topic(id="first", title="First", angle="first", datasets=("metric",))
    niche = RotationNiche([topic])
    with TopicRotationManager(tmp_path, niche.name).locked() as manager:
        selected, dataset, fingerprints = manager.select(niche)
        manager.record(selected, dataset, fingerprints, "Title")
        niche.values["metric"] = (date(2025, 1, 1), 11)
        FrozenDateTime.current += timedelta(days=120, seconds=-1)
        with pytest.raises(RuntimeError, match="120-day"):
            manager.select(niche)
        FrozenDateTime.current += timedelta(seconds=1)
        selected, _, _ = manager.select(niche)
    assert selected == topic


def test_window_handles_leap_day_and_rejects_lagging_comparison() -> None:
    def series(key: str, dates: list[date]) -> MetricSeries:
        return MetricSeries(
            key=key, label=key, unit="USD", frequency="annual", source="fixture",
            observations=[Observation(observed_at=day, value=10) for day in dates],
        )

    topic = Topic(id="leap", title="Leap", angle="trend", datasets=("a",), timeframe_years=1)
    dataset = DatasetSummary(
        niche="test", title="Test", source="fixture", metrics=[],
        series=[series("a", [date(2023, 2, 28), date(2024, 2, 29)])],
    )
    window = TopicRotationManager._window_dataset(dataset, topic)
    assert window.series[0].observations[0].observed_at == date(2023, 2, 28)

    lagging = series("b", [date(2020, 2, 28), date(2021, 2, 28)])
    dataset.series.append(lagging)
    with pytest.raises(TopicUnavailableError, match="Insufficient"):
        TopicRotationManager._window_dataset(dataset, topic)


def test_ranking_prefers_more_unusual_fresh_change(tmp_path: Path) -> None:
    topics = [
        Topic(id="quiet", title="Quiet", angle="quiet", datasets=("quiet",)),
        Topic(id="surge", title="Surge", angle="surge", datasets=("surge",)),
    ]

    class SignalNiche(RotationNiche):
        def fetch_dataset(self, topic: Topic | None = None) -> DatasetSummary:
            assert topic is not None
            values = [100 + index for index in range(60)]
            if topic.id == "surge":
                values[-1] += 50
            observations = [
                Observation(observed_at=date(2024, 1, 1) + timedelta(weeks=index), value=value)
                for index, value in enumerate(values)
            ]
            return DatasetSummary(
                niche=self.name, title=topic.title, source="fixture", metrics=[],
                series=[MetricSeries(
                    key=topic.id, label=topic.title, unit="USD", frequency="weekly",
                    source="fixture", observations=observations,
                )],
            )

    with TopicRotationManager(tmp_path, "economics").locked() as manager:
        selected, dataset, _ = manager.select(SignalNiche(topics))

    assert selected.id == "surge"
    assert dataset.anomaly is not None
    assert dataset.anomaly.series_key == "surge"
    assert dataset.anomaly.percentile == 1


def test_stale_and_future_observations_are_not_fresh_topics(tmp_path: Path) -> None:
    class RecentNiche(RotationNiche):
        def max_observation_age(self, frequency: str) -> int | None:
            return 30

    topic = Topic(id="first", title="First", angle="first", datasets=("metric",))
    niche = RecentNiche([topic])
    with TopicRotationManager(tmp_path, niche.name).locked() as manager:
        niche.values["metric"] = (date.today() - timedelta(days=31), 10)
        with pytest.raises(RuntimeError, match="No fresh"):
            manager.select(niche)
        niche.values["metric"] = (date.today() + timedelta(days=1), 10)
        with pytest.raises(RuntimeError, match="No fresh"):
            manager.select(niche)
        niche.values["metric"] = (date.today() - timedelta(days=30), 10)
        selected, _, _ = manager.select(niche)

    assert selected == topic


def test_combination_hash_ignores_dataset_and_company_order() -> None:
    first = Topic(
        id="one", title="One", angle="comparison",
        datasets=("a", "b"), companies=("AAPL", "MSFT"), timeframe_years=5,
    )
    second = Topic(
        id="two", title="Two", angle="comparison",
        datasets=("b", "a"), companies=("MSFT", "AAPL"), timeframe_years=5,
    )
    assert TopicRotationManager.combination_key(first) == TopicRotationManager.combination_key(second)
    assert TopicRotationManager.combination_key(first) != TopicRotationManager.combination_key(
        second.model_copy(update={"timeframe_years": 10})
    )
