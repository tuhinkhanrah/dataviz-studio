from datetime import date

import pytest

from core.models import MetricSeries, Observation
from niches.base_niche import BaseNiche


def test_quarterly_summary_calculates_quarter_and_year_changes() -> None:
    series = MetricSeries(
        key="revenue",
        label="Revenue",
        unit="USD",
        frequency="quarterly",
        source="test",
        observations=[
            Observation(observed_at=date(2023, 3, 31), value=100),
            Observation(observed_at=date(2023, 6, 30), value=110),
            Observation(observed_at=date(2023, 9, 30), value=120),
            Observation(observed_at=date(2023, 12, 31), value=130),
            Observation(observed_at=date(2024, 3, 31), value=150),
        ],
    )

    summary = BaseNiche._summarize(series)

    assert summary.latest_value == 150
    assert summary.quarter_over_quarter_pct == pytest.approx(15.3846153846)
    assert summary.year_over_year_pct == pytest.approx(50)


def test_summary_omits_percentage_when_prior_value_is_zero() -> None:
    series = MetricSeries(
        key="employment",
        label="Employment",
        unit="index",
        frequency="quarterly",
        source="test",
        observations=[
            Observation(observed_at=date(2023, 3, 31), value=0),
            Observation(observed_at=date(2023, 6, 30), value=10),
        ],
    )

    summary = BaseNiche._summarize(series)

    assert summary.quarter_over_quarter_pct is None


def test_summary_does_not_compare_against_a_stale_period() -> None:
    series = MetricSeries(
        key="revenue",
        label="Revenue",
        unit="USD",
        frequency="quarterly",
        source="test",
        observations=[
            Observation(observed_at=date(2023, 3, 31), value=100),
            Observation(observed_at=date(2023, 6, 30), value=110),
            Observation(observed_at=date(2024, 3, 31), value=150),
        ],
    )

    summary = BaseNiche._summarize(series)

    assert summary.quarter_over_quarter_pct is None
    assert summary.year_over_year_pct == pytest.approx(50)


def test_summary_omits_growth_rate_for_negative_prior_value() -> None:
    series = MetricSeries(
        key="net_income",
        label="Net income",
        unit="USD",
        frequency="quarterly",
        source="test",
        observations=[
            Observation(observed_at=date(2023, 3, 31), value=-20),
            Observation(observed_at=date(2023, 6, 30), value=-10),
        ],
    )

    summary = BaseNiche._summarize(series)

    assert summary.quarter_over_quarter_pct is None
