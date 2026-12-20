from abc import ABC

import numpy as np
import pandas as pd

from core.models import (
    DatasetSummary,
    MetricSeries,
    MetricSummary,
    Observation,
)


class BaseNiche(ABC):
    name: str
    title: str
    source: str

    def max_observation_age(self, frequency: str) -> int | None:
        return {"weekly": 35, "monthly": 120, "quarterly": 210, "annual": 550}.get(frequency)

    def _make_dataset(self, series: list[MetricSeries]) -> DatasetSummary:
        populated_series = [item for item in series if item.observations]
        if not populated_series:
            raise ValueError(f"{self.name} returned no usable observations.")
        return DatasetSummary(
            niche=self.name,
            title=self.title,
            source=self.source,
            series=populated_series,
            metrics=[self._summarize(item) for item in populated_series],
        )

    @staticmethod
    def _summarize(series: MetricSeries) -> MetricSummary:
        observations_by_date = {
            item.observed_at: item
            for item in sorted(series.observations, key=lambda item: item.observed_at)
        }
        ordered = list(observations_by_date.values())
        values = pd.Series(
            [item.value for item in ordered],
            index=pd.DatetimeIndex([item.observed_at for item in ordered]),
            dtype="float64",
        )
        latest = float(values.iloc[-1])

        if series.frequency == "weekly":
            qoq_months, yoy_months, tolerance_days = None, None, 14
            qoq_days, yoy_days = 91, 364
        elif series.frequency == "monthly":
            qoq_months, yoy_months, tolerance_days = 3, 12, 20
            qoq_days = yoy_days = None
        elif series.frequency == "quarterly":
            qoq_months, yoy_months, tolerance_days = 3, 12, 45
            qoq_days = yoy_days = None
        elif series.frequency == "annual":
            qoq_months, yoy_months, tolerance_days = None, 12, 60
            qoq_days = yoy_days = None
        else:
            qoq_months = yoy_months = tolerance_days = None
            qoq_days = yoy_days = None

        def percent_change(months: int | None, days: int | None) -> float | None:
            if months is None and days is None:
                return None
            target = values.index[-1]
            if months is not None:
                target -= pd.DateOffset(months=months)
            if days is not None:
                target -= pd.Timedelta(days=days)
            matches = values.index.get_indexer(
                [target],
                method="nearest",
                tolerance=pd.Timedelta(days=tolerance_days),
            )
            previous_index = int(matches[0])
            if previous_index < 0:
                return None
            previous = float(values.iloc[previous_index])
            if previous <= 0:
                return None
            return float((latest / previous - 1) * 100)

        return MetricSummary(
            series_key=series.key,
            label=series.label,
            unit=series.unit,
            latest_value=latest,
            latest_date=ordered[-1].observed_at,
            minimum=float(values.min()),
            maximum=float(values.max()),
            average=float(values.mean()),
            observation_count=len(values),
            quarter_over_quarter_pct=percent_change(qoq_months, qoq_days),
            year_over_year_pct=percent_change(yoy_months, yoy_days),
        )

    @staticmethod
    def _observations(rows: list[tuple[str, float]]) -> list[Observation]:
        observations = [
            Observation(observed_at=day, value=value)
            for day, value in rows
            if np.isfinite(value)
        ]
        return sorted(observations, key=lambda item: item.observed_at)
