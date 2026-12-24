from datetime import date, timedelta
import logging
from typing import Any

import requests

from config.settings import Settings
from config.catalogs import EconomicsCatalog, load_catalog
from core.http import create_http_session
from core.interfaces import Niche
from core.models import DatasetSummary, MetricSeries, Observation, Topic
from niches.base_niche import BaseNiche
from niches.topic_rotation import TopicUnavailableError

logger = logging.getLogger(__name__)


class EconomicsNiche(BaseNiche, Niche):
    name = "economics"

    def __init__(
        self,
        settings: Settings,
        session: requests.Session | None = None,
        *, catalog: EconomicsCatalog | None = None, name: str | None = None,
    ) -> None:
        self.name = name or type(self).name
        self._catalog = catalog or load_catalog(type(self).name, EconomicsCatalog)
        self.title, self.source, self.persona = self._catalog.title, self._catalog.source, self._catalog.persona
        self._series_definitions, self._comparisons = self._catalog.series_definitions, self._catalog.comparisons
        self.settings = settings
        self._session = session if session is not None else create_http_session()
        self._series_cache: dict[str, list[Observation]] = {}

    def begin_run(self) -> None:
        self._series_cache.clear()

    def timeframes(self) -> tuple[int, ...]:
        return (1, 5, 10, 20)

    def topics(self) -> list[Topic]:
        singles = [
            Topic(id=key, title=label, angle=key, datasets=(key,))
            for key, _, label, _, _ in self._series_definitions
        ]
        comparisons = [
            Topic(id=key, title=title, angle=key, datasets=datasets)
            for key, title, datasets in self._comparisons
        ]
        return singles + comparisons

    def fetch_dataset(self, topic: Topic | None = None) -> DatasetSummary:
        api_key = self.settings.require_fred_api_key()
        start = (date.today() - timedelta(days=366 * 21)).isoformat()
        series: list[MetricSeries] = []
        definitions = (
            self._series_definitions[:4]
            if topic is None
            else tuple(item for item in self._series_definitions if item[0] in topic.datasets)
        )
        if topic is not None and len(definitions) != len(topic.datasets):
            raise ValueError(f"Unknown economics series in topic {topic.id}.")
        for index, (key, series_id, label, unit, frequency) in enumerate(
            definitions, start=1
        ):
            logger.info(
                "Fetching FRED series %d/%d: %s (%s)",
                index,
                len(definitions),
                series_id,
                label,
            )
            if series_id not in self._series_cache:
                self._series_cache[series_id] = self._fetch_series(api_key, series_id, start)
            rows = self._series_cache[series_id]
            if topic is not None and not rows:
                raise TopicUnavailableError(f"FRED series {series_id} has no observations.")
            logger.info("FRED series %s: %d observations", series_id, len(rows))
            series.append(
                MetricSeries(
                    key=key,
                    label=label,
                    unit=unit,
                    frequency=frequency,
                    observations=rows,
                    source=f"https://fred.stlouisfed.org/series/{series_id}",
                )
            )
        return self._make_dataset(series)

    def _fetch_series(
        self,
        api_key: str,
        series_id: str,
        observation_start: str,
    ) -> list[Observation]:
        try:
            response = self._session.get(
                "https://api.stlouisfed.org/fred/series/observations",
                params={
                    "series_id": series_id,
                    "api_key": api_key,
                    "file_type": "json",
                    "observation_start": observation_start,
                    "sort_order": "asc",
                },
                timeout=self.settings.request_timeout_seconds,
            )
            response.raise_for_status()
        except requests.RequestException as error:
            details = str(error).replace(api_key, "[redacted]")
            raise RuntimeError(
                f"FRED request failed for {series_id}: {details}"
            ) from None
        payload: dict[str, Any] = response.json()
        rows = payload.get("observations")
        if not isinstance(rows, list):
            raise ValueError(f"FRED returned no observations for {series_id}.")

        observations: list[Observation] = []
        for row in rows:
            raw_value = row.get("value")
            if raw_value in (None, ".", ""):
                continue
            try:
                observations.append(
                    Observation(
                        observed_at=row["date"],
                        value=float(raw_value),
                    )
                )
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"FRED returned an invalid observation for {series_id}: {row!r}"
                ) from error
        return observations
