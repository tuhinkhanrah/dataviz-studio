from datetime import date, timedelta

from core.models import DatasetSummary, MetricSeries, Observation
from niches.topic_analysis import strongest_signal


def _dataset(series: MetricSeries) -> DatasetSummary:
    return DatasetSummary(niche="economics", title="Fixture", source="fixture", series=[series], metrics=[])


def test_weekly_rate_signal_uses_percentage_points_and_52_week_range() -> None:
    values = [4.0 + index * 0.01 for index in range(60)]
    values[-1] += 1
    series = MetricSeries(
        key="rate", label="Rate", unit="%", frequency="weekly", source="fixture",
        observations=[
            Observation(observed_at=date(2024, 1, 1) + timedelta(weeks=index), value=value)
            for index, value in enumerate(values)
        ],
    )

    signal = strongest_signal(_dataset(series))

    assert signal is not None
    assert signal.change_unit == "percentage points"
    assert signal.change > 1
    assert signal.percentile == 1
    assert signal.is_52_week_high is True
    assert signal.is_52_week_low is False


def test_monthly_signal_compares_same_season_not_previous_month() -> None:
    observations = [
        Observation(observed_at=date(year, month, 1), value=100 + month * 10)
        for year in range(2020, 2026)
        for month in range(1, 13)
    ]
    series = MetricSeries(
        key="prices", label="Prices", unit="USD", frequency="monthly",
        source="fixture", observations=observations,
    )

    signal = strongest_signal(_dataset(series))

    assert signal is not None
    assert signal.previous_date == date(2024, 12, 1)
    assert signal.change == 0
    assert signal.percentile == 0
    assert signal.change_unit == "percent"


def test_near_zero_or_negative_baselines_are_not_ranked_as_huge_growth() -> None:
    series = MetricSeries(
        key="earnings", label="Earnings", unit="USD", frequency="weekly", source="fixture",
        observations=[
            Observation(
                observed_at=date(2024, 1, 1) + timedelta(weeks=index),
                value=(0.000000000001 if index == 58 else 100.0),
            )
            for index in range(60)
        ],
    )

    assert strongest_signal(_dataset(series)) is None


def test_sparse_observations_do_not_claim_a_52_week_range() -> None:
    series = MetricSeries(
        key="sparse", label="Sparse", unit="USD", frequency="monthly", source="fixture",
        observations=[
            Observation(observed_at=date(year, 1, 1), value=float(year))
            for year in range(2020, 2026)
        ],
    )
    signal = strongest_signal(_dataset(series))
    assert signal is not None
    assert signal.is_52_week_high is None
    assert signal.is_52_week_low is None
