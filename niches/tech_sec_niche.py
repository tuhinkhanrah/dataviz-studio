from collections import OrderedDict
from datetime import date, timedelta
import logging
import time
from typing import Any, Literal

import requests

from config.settings import Settings
from config.catalogs import TechCatalog, load_catalog
from core.http import create_http_session
from core.interfaces import Niche
from core.models import DatasetSummary, MetricSeries, Observation, Topic
from niches.base_niche import BaseNiche
from niches.topic_rotation import TopicUnavailableError

logger = logging.getLogger(__name__)


class TechSECNiche(BaseNiche, Niche):
    name = "tech_sec"

    def __init__(
        self,
        settings: Settings,
        session: requests.Session | None = None,
        *, catalog: TechCatalog | None = None, name: str | None = None,
    ) -> None:
        self.name = name or type(self).name
        self._catalog = catalog or load_catalog(type(self).name, TechCatalog)
        self.title, self.source, self.persona = self._catalog.title, self._catalog.source, self._catalog.persona
        self._companies, self._tickers = self._catalog.companies, self._catalog.tickers
        self._metrics, self._derived_metrics = self._catalog.metrics, self._catalog.derived_metrics
        self.settings = settings
        self._session = session if session is not None else create_http_session()
        self._facts_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._ticker_map: dict[str, tuple[str, str]] | None = None
        self._last_request = 0.0

    def begin_run(self) -> None:
        self._facts_cache.clear()
        self._ticker_map = None

    def timeframes(self) -> tuple[int, ...]:
        return (1, 5, 10)

    def topics(self) -> list[Topic]:
        topics = []
        for ticker in self._tickers:
            prefix = ticker.lower()
            for angle, title, metrics, frequency in self._catalog.topic_specs:
                topics.append(
                    Topic(
                        id=f"{prefix}_{angle}",
                        title=f"{ticker}: {title}",
                        angle=angle,
                        datasets=tuple(f"{prefix}_{metric}_{frequency}" for metric in metrics),
                        companies=(ticker,),
                    )
                )
        for first, second in self._catalog.comparisons:
            topics.append(
                Topic(
                    id=f"{first.lower()}_{second.lower()}_comparison",
                    title=f"{first} vs. {second}: revenue and R&D",
                    angle="company_revenue_research_comparison",
                    datasets=tuple(
                        f"{ticker.lower()}_{metric}_quarterly"
                        for ticker in (first, second)
                        for metric in ("revenue", "research_development")
                    ),
                    companies=(first, second),
                )
            )
            for angle, title, metrics, frequency in self._catalog.comparison_specs:
                topics.append(
                    Topic(
                        id=f"{first.lower()}_{second.lower()}_{angle}_comparison",
                        title=f"{first} vs. {second}: {title}",
                        angle=f"company_{angle}_comparison",
                        datasets=tuple(
                            f"{ticker.lower()}_{metric}_{frequency}"
                            for ticker in (first, second)
                            for metric in metrics
                        ),
                        companies=(first, second),
                    )
                )
        return topics

    def fetch_dataset(self, topic: Topic | None = None) -> DatasetSummary:
        if topic is not None:
            return self._fetch_topic_dataset(topic)
        user_agent = self.settings.require_sec_user_agent()
        window_start = date.today() - timedelta(days=365 * 10)
        series: list[MetricSeries] = []
        for index, (ticker, (company, cik)) in enumerate(self._companies.items(), start=1):
            logger.info(
                "Fetching SEC company facts %d/%d: %s (%s)",
                index,
                len(self._companies),
                company,
                ticker,
            )
            series_count = len(series)
            response = self._session.get(
                f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json",
                headers={
                    "User-Agent": user_agent,
                    "Accept-Encoding": "gzip, deflate",
                },
                timeout=self.settings.request_timeout_seconds,
            )
            response.raise_for_status()
            payload: dict[str, Any] = response.json()
            facts = payload.get("facts", {}).get("us-gaap", {})
            if not isinstance(facts, dict):
                raise ValueError(f"SEC returned no US-GAAP facts for {ticker}.")

            for metric_key, (metric_label, tags) in self._metrics.items():
                if metric_key in ("cash", "long_term_debt"):
                    continue
                raw_facts = self._find_metric_facts(facts, tags)
                if not raw_facts:
                    continue
                quarterly, annual = self._normalize_periods(raw_facts)
                quarterly = [
                    item for item in quarterly if item.observed_at >= window_start
                ]
                annual = [
                    item for item in annual if item.observed_at >= window_start
                ]
                for frequency, observations in (
                    ("quarterly", quarterly),
                    ("annual", annual),
                ):
                    if observations:
                        series.append(
                            MetricSeries(
                                key=f"{ticker.lower()}_{metric_key}_{frequency}",
                                label=f"{company} {metric_label} ({frequency})",
                                unit="USD",
                                frequency=frequency,
                                observations=observations,
                                source=f"https://www.sec.gov/edgar/browse/?CIK={cik}",
                            )
                        )
            logger.info(
                "SEC company %s: %d usable series", ticker, len(series) - series_count
            )
        return self._make_dataset(series)

    def _sec_json(self, url: str) -> dict[str, Any]:
        delay = 0.12 - (time.monotonic() - self._last_request)
        if delay > 0:
            time.sleep(delay)
        response = self._session.get(
            url,
            headers={"User-Agent": self.settings.require_sec_user_agent()},
            timeout=self.settings.request_timeout_seconds,
        )
        self._last_request = time.monotonic()
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError(f"SEC returned an invalid object from {url}.")
        return payload

    def _lookup_company(self, ticker: str) -> tuple[str, str]:
        if ticker in self._companies:
            return self._companies[ticker]
        if self._ticker_map is None:
            payload = self._sec_json("https://www.sec.gov/files/company_tickers.json")
            self._ticker_map = {}
            for entry in payload.values():
                if not isinstance(entry, dict):
                    raise ValueError("SEC company ticker directory contains an invalid entry.")
                try:
                    symbol = str(entry["ticker"]).upper()
                    self._ticker_map[symbol] = (
                        str(entry["title"]), f"{int(entry['cik_str']):010d}"
                    )
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError("SEC company ticker directory contains an invalid entry.") from error
        if ticker not in self._ticker_map:
            raise TopicUnavailableError(f"Ticker {ticker} is not in the SEC directory.")
        return self._ticker_map[ticker]

    def _fetch_topic_dataset(self, topic: Topic) -> DatasetSummary:
        self.settings.require_sec_user_agent()
        window_start = date.today() - timedelta(days=366 * 11)
        series: list[MetricSeries] = []
        for ticker in topic.companies:
            company, cik = self._lookup_company(ticker)
            if ticker not in self._facts_cache:
                logger.info("Fetching SEC company facts: %s (%s)", company, ticker)
                try:
                    payload = self._sec_json(
                        f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
                    )
                except requests.HTTPError as error:
                    if error.response is not None and error.response.status_code == 404:
                        raise TopicUnavailableError(
                            f"SEC company facts are unavailable for {ticker}."
                        ) from error
                    raise
                facts = payload.get("facts", {}).get("us-gaap", {})
                if not isinstance(facts, dict):
                    raise ValueError(f"SEC returned invalid US-GAAP facts for {ticker}.")
                self._facts_cache[ticker] = facts
                if len(self._facts_cache) > 2:
                    self._facts_cache.popitem(last=False)
            facts = self._facts_cache[ticker]
            self._facts_cache.move_to_end(ticker)
            normalized: dict[tuple[str, str], list[Observation]] = {}

            def raw_observations(metric_key: str, frequency: str) -> list[Observation]:
                cache_key = (metric_key, frequency)
                if cache_key not in normalized:
                    metric_label, tags = self._metrics[metric_key]
                    raw_facts = self._find_metric_facts(facts, tags)
                    if not raw_facts:
                        raise TopicUnavailableError(f"SEC has no {metric_label} facts for {ticker}.")
                    if metric_key in ("cash", "long_term_debt"):
                        observations = self._annual_balance_observations(raw_facts)
                    else:
                        quarterly, annual = self._normalize_periods(raw_facts)
                        observations = quarterly if frequency == "quarterly" else annual
                    normalized[cache_key] = [
                        observation for observation in observations
                        if observation.observed_at >= window_start
                    ]
                return normalized[cache_key]

            for metric_key in (*self._metrics, *self._derived_metrics):
                for frequency in ("quarterly", "annual"):
                    key = f"{ticker.lower()}_{metric_key}_{frequency}"
                    if key not in topic.datasets:
                        continue
                    if metric_key in self._derived_metrics:
                        metric_label, first, second, operation = self._derived_metrics[metric_key]
                        observations = self._combine_observations(
                            raw_observations(first, frequency),
                            raw_observations(second, frequency),
                            operation,
                        )
                        unit = "%" if operation == "percent" else "USD"
                    else:
                        metric_label = self._metrics[metric_key][0]
                        observations = raw_observations(metric_key, frequency)
                        unit = "USD"
                    if not observations:
                        raise TopicUnavailableError(f"SEC has no usable {key} observations.")
                    series.append(
                        MetricSeries(
                            key=key,
                            label=f"{company} {metric_label} ({frequency})",
                            unit=unit,
                            frequency=frequency,
                            observations=observations,
                            source=f"https://www.sec.gov/edgar/browse/?CIK={cik}",
                        )
                    )
        if {item.key for item in series} != set(topic.datasets):
            raise TopicUnavailableError(f"SEC topic {topic.id} is missing required series.")
        if len(series) > 1 and all(
            all(item.period_start is not None for item in metric.observations)
            for metric in series
        ):
            periods = [
                {(item.period_start, item.observed_at) for item in metric.observations
                 if item.period_start is not None}
                for metric in series
            ]
            common = set.intersection(*periods)
            if not common:
                raise TopicUnavailableError(f"SEC topic {topic.id} has no matching reporting periods.")
            series = [
                metric.model_copy(update={
                    "observations": [item for item in metric.observations
                                     if (item.period_start, item.observed_at) in common],
                })
                for metric in series
            ]
        return self._make_dataset(series)

    @staticmethod
    def _combine_observations(
        first: list[Observation],
        second: list[Observation],
        operation: Literal["difference", "percent"],
    ) -> list[Observation]:
        by_period = {
            (item.period_start, item.observed_at): item
            for item in second if item.period_start is not None
        }
        combined = []
        for item in first:
            if item.period_start is None:
                continue
            other = by_period.get((item.period_start, item.observed_at))
            if other is None or (operation == "percent" and other.value <= 0):
                continue
            if item.filed_at is None or other.filed_at is None:
                raise ValueError("SEC derived metrics require filing dates.")
            if operation == "difference":
                value = item.value - other.value
            elif operation == "percent":
                value = item.value / other.value * 100
            else:
                raise ValueError(f"Unknown SEC metric operation: {operation}")
            latest = item if item.filed_at >= other.filed_at else other
            combined.append(Observation(
                observed_at=item.observed_at,
                period_start=item.period_start,
                value=value,
                form=latest.form,
                filed_at=latest.filed_at,
            ))
        return combined

    @staticmethod
    def _annual_balance_observations(entries: list[dict[str, Any]]) -> list[Observation]:
        observations = []
        for entry in entries:
            if not str(entry.get("form", "")).startswith("10-K"):
                continue
            try:
                observations.append(
                    Observation(
                        observed_at=entry["end"],
                        value=entry["val"],
                        form=entry["form"],
                        filed_at=entry["filed"],
                    )
                )
            except (KeyError, TypeError, ValueError):
                continue
        return TechSECNiche._deduplicate_observations(observations)

    @staticmethod
    def _find_metric_facts(
        facts: dict[str, Any],
        candidate_tags: tuple[str, ...],
    ) -> list[dict[str, Any]]:
        for tag in candidate_tags:
            definition = facts.get(tag)
            units = definition.get("units", {}) if isinstance(definition, dict) else {}
            entries = units.get("USD", []) if isinstance(units, dict) else []
            if entries:
                return entries
        return []

    @staticmethod
    def _normalize_periods(
        entries: list[dict[str, Any]],
    ) -> tuple[list[Observation], list[Observation]]:
        grouped: dict[tuple[str, str, str, int | None], dict[str, Any]] = {}
        for entry in entries:
            form = str(entry.get("form", ""))
            if not form.startswith(("10-Q", "10-K")):
                continue
            start = entry.get("start")
            end = entry.get("end")
            if not start or not end:
                continue
            try:
                period_start = date.fromisoformat(start)
                period_end = date.fromisoformat(end)
                value = float(entry["val"])
                filed_at = date.fromisoformat(entry["filed"])
                fy_raw = entry.get("fy")
                fy = int(fy_raw) if fy_raw is not None else None
            except (KeyError, TypeError, ValueError):
                continue
            duration = (period_end - period_start).days + 1
            if duration < 60 or duration > 400:
                continue
            identity = (start, end, form, fy)
            previous = grouped.get(identity)
            if previous is None or filed_at > previous["_filed_date"]:
                grouped[identity] = {
                    "start": period_start,
                    "end": period_end,
                    "form": form,
                    "fy": fy,
                    "value": value,
                    "filed_at": filed_at,
                    "duration": duration,
                    "_filed_date": filed_at,
                }

        periods = list(grouped.values())
        quarterly: list[Observation] = []
        quarterly_periods: list[dict[str, Any]] = []
        cumulative: list[dict[str, Any]] = []
        annual: dict[tuple[int | None, date], dict[str, Any]] = {}

        for period in periods:
            duration = period["duration"]
            if period["form"].startswith("10-K") and duration >= 330:
                identity = (period["fy"], period["end"])
                current = annual.get(identity)
                if current is None or period["filed_at"] > current["filed_at"]:
                    annual[identity] = period
            elif period["form"].startswith("10-Q"):
                if 70 <= duration <= 110:
                    quarterly_periods.append(period)
                    quarterly.append(
                        Observation(
                            observed_at=period["end"],
                            period_start=period["start"],
                            value=period["value"],
                            form=period["form"],
                            filed_at=period["filed_at"],
                        )
                    )
                elif 150 <= duration <= 310:
                    cumulative.append(period)

        cumulative.sort(key=lambda item: (item["fy"] or 0, item["end"]))
        preceding_periods = quarterly_periods + cumulative
        for current in cumulative:
            prior_candidates = [
                prior
                for prior in preceding_periods
                if prior["fy"] == current["fy"]
                and prior["start"] == current["start"]
                and prior["filed_at"] <= current["filed_at"]
                and 60 <= (current["end"] - prior["end"]).days <= 120
            ]
            if not prior_candidates:
                continue
            prior = max(
                prior_candidates,
                key=lambda item: (item["end"], item["filed_at"]),
            )
            value = current["value"] - prior["value"]
            latest = max((current, prior), key=lambda period: period["filed_at"])
            quarterly.append(
                Observation(
                    observed_at=current["end"],
                    period_start=prior["end"] + timedelta(days=1),
                    value=value,
                    form=latest["form"],
                    filed_at=latest["filed_at"],
                )
            )

        for yearly in annual.values():
            prior_year_to_date = [
                period
                for period in cumulative
                if period["fy"] == yearly["fy"]
                and period["start"] == yearly["start"]
                and period["filed_at"] <= yearly["filed_at"]
                and 60 <= (yearly["end"] - period["end"]).days <= 120
            ]
            if prior_year_to_date:
                last_quarter = max(
                    prior_year_to_date,
                    key=lambda item: (item["end"], item["filed_at"]),
                )
                value = yearly["value"] - last_quarter["value"]
                latest = max((yearly, last_quarter), key=lambda period: period["filed_at"])
                quarterly.append(
                    Observation(
                        observed_at=yearly["end"],
                        period_start=last_quarter["end"] + timedelta(days=1),
                        value=value,
                        form=latest["form"],
                        filed_at=latest["filed_at"],
                    )
                )

        quarterly = TechSECNiche._deduplicate_observations(quarterly)
        annual_observations = [
            Observation(
                observed_at=period["end"],
                period_start=period["start"],
                value=period["value"],
                form=period["form"],
                filed_at=period["filed_at"],
            )
            for period in annual.values()
        ]
        return quarterly, TechSECNiche._deduplicate_observations(annual_observations)

    @staticmethod
    def _deduplicate_observations(
        observations: list[Observation],
    ) -> list[Observation]:
        by_date: dict[date, Observation] = {}
        for observation in observations:
            current = by_date.get(observation.observed_at)
            if current is None or observation.filed_at > current.filed_at:
                by_date[observation.observed_at] = observation
        return [by_date[day] for day in sorted(by_date)]
