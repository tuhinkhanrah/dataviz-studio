from bisect import bisect_left
from datetime import timedelta
import math
from statistics import median

from core.models import AnomalySignal, DatasetSummary, MetricSeries

_COMPARISONS = {
    "weekly": (7, 3),
    "monthly": (365, 20),
    "quarterly": (365, 45),
    "annual": (365, 60),
}


def strongest_signal(dataset: DatasetSummary) -> AnomalySignal | None:
    signals = [signal for series in dataset.series if (signal := _signal(series)) is not None]
    return max(signals, key=lambda signal: signal.percentile, default=None)


def _signal(series: MetricSeries) -> AnomalySignal | None:
    comparison = _COMPARISONS.get(series.frequency)
    if comparison is None:
        return None
    by_date = {item.observed_at: item for item in series.observations}
    observations = [by_date[day] for day in sorted(by_date)]
    if len(observations) < 5:
        return None
    dates = [item.observed_at for item in observations]
    nonzero = [abs(item.value) for item in observations if item.value != 0]
    floor = max(median(nonzero) * 0.01, 1e-12) if nonzero else 1e-12
    changes: list[tuple[int, int, float]] = []
    interval, tolerance = comparison
    for index in range(1, len(observations)):
        target = dates[index] - timedelta(days=interval)
        insertion = bisect_left(dates, target, 0, index)
        choices = [item for item in (insertion - 1, insertion) if 0 <= item < index]
        if not choices:
            continue
        previous = min(choices, key=lambda item: abs((dates[item] - target).days))
        if abs((dates[previous] - target).days) > tolerance:
            continue
        old, new = observations[previous].value, observations[index].value
        if series.unit == "%":
            change = new - old
        elif old > floor and new >= 0:
            change = (new / old - 1) * 100
        else:
            continue
        if not math.isfinite(change):
            continue
        changes.append((index, previous, change))
    if not changes or changes[-1][0] != len(observations) - 1:
        return None
    baseline = [abs(item[2]) for item in changes[-61:-1]]
    if len(baseline) < 3:
        return None
    index, previous, change = changes[-1]
    magnitude = abs(change)
    percentile = 0.0 if magnitude == 0 else (
        sum(item < magnitude for item in baseline)
        + 0.5 * sum(item == magnitude for item in baseline)
    ) / len(baseline)
    last_year = dates[-1] - timedelta(days=365)
    year_values = [item.value for item in observations if item.observed_at >= last_year]
    period_tolerance = {"weekly": 10, "monthly": 35, "quarterly": 100, "annual": 370}
    minimum_year_values = {"weekly": 39, "monthly": 9, "quarterly": 3, "annual": 2}
    full_year = len(year_values) >= minimum_year_values[series.frequency] and dates[0] <= last_year and any(
        last_year <= day <= last_year + timedelta(days=period_tolerance[series.frequency])
        for day in dates
    )
    return AnomalySignal(
        series_key=series.key,
        latest_date=dates[index],
        previous_date=dates[previous],
        latest_value=observations[index].value,
        previous_value=observations[previous].value,
        change=change,
        change_unit="percentage points" if series.unit == "%" else "percent",
        percentile=percentile,
        baseline_count=len(baseline),
        is_52_week_high=(observations[-1].value == max(year_values)) if full_year else None,
        is_52_week_low=(observations[-1].value == min(year_values)) if full_year else None,
    )
