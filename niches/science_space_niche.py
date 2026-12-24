from datetime import date, datetime
import math
from typing import Any

import requests

from config.settings import Settings
from config.catalogs import SpaceCatalog, load_catalog
from core.http import create_http_session
from core.interfaces import Niche
from core.models import DatasetSummary, MetricSeries, Observation, Topic
from niches.base_niche import BaseNiche
from niches.topic_rotation import TopicUnavailableError


class ScienceSpaceNiche(BaseNiche, Niche):
    name = "science_space"
    _url = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
    _query = (
        "select disc_year,discoverymethod,count(*) as planets from pscomppars "
        "where disc_year is not null group by disc_year,discoverymethod order by disc_year"
    )
    _solar_url = "https://services.swpc.noaa.gov/json/solar-cycle/observed-solar-cycle-indices.json"
    _fireball_url = "https://ssd-api.jpl.nasa.gov/fireball.api"

    def __init__(
        self, settings: Settings, session: requests.Session | None = None, *,
        catalog: SpaceCatalog | None = None, name: str | None = None,
    ) -> None:
        self.name = name or type(self).name
        self._catalog = catalog or load_catalog(type(self).name, SpaceCatalog)
        self.title, self.source, self.persona = self._catalog.title, self._catalog.source, self._catalog.persona
        self._methods = self._catalog.methods
        self.settings = settings
        self._session = session if session is not None else create_http_session()
        self._rows: list[dict[str, Any]] | None = None
        self._solar_rows: list[dict[str, Any]] | None = None
        self._fireball_observations: list[Observation] | None = None

    def begin_run(self) -> None:
        self._rows = None
        self._solar_rows = None
        self._fireball_observations = None

    def topics(self) -> list[Topic]:
        return [
            Topic(id=key, title=f"Confirmed exoplanets by discovery year: {label}",
                  angle=key, datasets=(key,))
            for key, (label, _) in self._methods.items()
        ] + [
            Topic(id="solar_sunspots", title="The Sun's changing activity",
                  angle="Monthly observed sunspot numbers", datasets=("solar_sunspots",)),
            Topic(id="fireball_reports", title="Reported atmospheric fireballs",
                  angle="Annual NASA CNEOS fireball reports", datasets=("fireball_reports",)),
        ]

    def fetch_dataset(self, topic: Topic | None = None) -> DatasetSummary:
        topic = topic or self.topics()[0]
        if topic.datasets == ("solar_sunspots",):
            return self._solar_dataset()
        if topic.datasets == ("fireball_reports",):
            return self._fireball_dataset()
        if len(topic.datasets) != 1 or topic.datasets[0] not in self._methods:
            raise ValueError(f"Unknown exoplanet topic {topic.id}.")
        key = topic.datasets[0]
        label, method = self._methods[key]
        if self._rows is None:
            response = self._session.get(
                self._url, params={"query": self._query, "format": "json"},
                timeout=self.settings.request_timeout_seconds,
            )
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, list) or not payload:
                raise ValueError("NASA Exoplanet Archive returned no grouped discovery data.")
            if any(not isinstance(row, dict) for row in payload):
                raise ValueError("NASA Exoplanet Archive returned an invalid discovery row.")
            self._rows = payload
        counts: dict[int, int] = {}
        years: list[int] = []
        current_year = date.today().year
        for row in self._rows:
            try:
                year = int(row["disc_year"])
                count = int(row["planets"])
                discovery_method = row["discoverymethod"]
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError("NASA Exoplanet Archive returned an invalid discovery row.") from error
            if year < 1 or year > current_year or count < 0:
                raise ValueError("NASA Exoplanet Archive returned an invalid discovery count or year.")
            if year == current_year:
                continue
            years.append(year)
            if method is None or discovery_method == method:
                counts[year] = counts.get(year, 0) + count
        if not years or (method is not None and not counts):
            raise TopicUnavailableError(f"No completed discovery years are available for {label}.")
        observations = [
            Observation(observed_at=date(year, 12, 31), value=counts.get(year, 0))
            for year in range(min(years), max(years) + 1)
        ]
        return self._make_dataset([
            MetricSeries(
                key=key, label=f"Confirmed planets, {label.lower()}", unit="planets",
                frequency="annual", observations=observations,
                source="https://exoplanetarchive.ipac.caltech.edu/",
            )
        ])

    def _solar_dataset(self) -> DatasetSummary:
        if self._solar_rows is None:
            try:
                response = self._session.get(
                    self._solar_url, timeout=self.settings.request_timeout_seconds,
                )
                response.raise_for_status()
                payload = response.json()
            except (requests.RequestException, ValueError) as error:
                raise TopicUnavailableError("NOAA solar-cycle data is unavailable.") from error
            if not isinstance(payload, list) or not payload or any(not isinstance(row, dict) for row in payload):
                raise TopicUnavailableError("NOAA returned invalid solar-cycle data.")
            self._solar_rows = payload
        observations = []
        seen = set()
        current_month = date.today().replace(day=1)
        try:
            for row in self._solar_rows:
                month = date.fromisoformat(f"{row['time-tag']}-01")
                value = float(row["ssn"])
                if month in seen or not math.isfinite(value):
                    raise ValueError("Duplicate month or non-finite value.")
                seen.add(month)
                if 0 <= value and month < current_month:
                    observations.append(Observation(observed_at=month, value=value))
        except (KeyError, TypeError, ValueError) as error:
            raise TopicUnavailableError("NOAA returned invalid solar-cycle observations.") from error
        if not observations:
            raise TopicUnavailableError("NOAA returned no completed monthly sunspot observations.")
        observations.sort(key=lambda item: item.observed_at)
        dataset = self._make_dataset([MetricSeries(
            key="solar_sunspots", label="Monthly mean sunspot number", unit="sunspot number",
            frequency="monthly", observations=observations, source=self._solar_url,
        )])
        return dataset.model_copy(update={"title": "Solar Activity", "source": "NOAA Space Weather Prediction Center"})

    def _fireball_dataset(self) -> DatasetSummary:
        if self._fireball_observations is None:
            try:
                response = self._session.get(self._fireball_url, timeout=self.settings.request_timeout_seconds)
                response.raise_for_status()
                payload = response.json()
                if not isinstance(payload, dict) or payload["signature"]["version"] != "1.2":
                    raise ValueError("Unexpected API version.")
                fields, rows = payload["fields"], payload["data"]
                if (not isinstance(fields, list) or fields.count("date") != 1
                        or not isinstance(rows, list) or int(payload["count"]) != len(rows)):
                    raise ValueError("Invalid response fields or count.")
                index = fields.index("date")
                counts: dict[int, int] = {}
                today = date.today()
                for row in rows:
                    if not isinstance(row, list) or len(row) != len(fields):
                        raise ValueError("Invalid fireball row.")
                    event = datetime.strptime(row[index], "%Y-%m-%d %H:%M:%S").date()
                    if event > today:
                        raise ValueError("Future fireball event.")
                    if event.year < today.year:
                        counts[event.year] = counts.get(event.year, 0) + 1
                if not counts:
                    raise ValueError("No completed fireball reporting years.")
                self._fireball_observations = [
                    Observation(observed_at=date(year, 12, 31), value=counts.get(year, 0))
                    for year in range(min(counts), max(counts) + 1)
                ]
            except (requests.RequestException, KeyError, TypeError, ValueError) as error:
                raise TopicUnavailableError("NASA CNEOS fireball data is unavailable or invalid.") from error
        dataset = self._make_dataset([MetricSeries(
            key="fireball_reports", label="Reported fireball events", unit="reports",
            frequency="annual", observations=self._fireball_observations,
            source="https://cneos.jpl.nasa.gov/fireballs/",
        )])
        return dataset.model_copy(update={"title": "Reported Fireball Events", "source": "NASA JPL CNEOS"})
