import logging
from datetime import date, timedelta
from typing import Any

import pytest
import requests

from config.settings import Settings
from niches.economics_niche import EconomicsNiche
from niches.tech_sec_niche import TechSECNiche
from niches.topic_rotation import TopicRotationManager


class FixtureResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self.payload


class FixtureSession:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def get(self, url: str, **kwargs: Any) -> FixtureResponse:
        self.calls.append((url, kwargs))
        return FixtureResponse(self.payload)


def test_economics_fetches_and_skips_missing_fred_values(
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = FixtureSession(
        {
            "observations": [
                {"date": "2025-01-01", "value": "."},
                {"date": "2025-02-01", "value": "3.5"},
            ]
        }
    )
    settings = Settings(_env_file=None, fred_api_key="test-key")

    with caplog.at_level(logging.INFO):
        dataset = EconomicsNiche(settings, session=session).fetch_dataset()

    assert len(session.calls) == 4
    assert len(dataset.series) == 4
    assert all(len(series.observations) == 1 for series in dataset.series)
    assert session.calls[0][1]["params"]["api_key"] == "test-key"
    assert "Fetching FRED series 1/4: MORTGAGE30US" in caplog.text
    assert "FRED series MORTGAGE30US: 1 observations" in caplog.text
    assert "test-key" not in caplog.text


def test_fred_errors_do_not_expose_the_api_key() -> None:
    class FailedResponse:
        def raise_for_status(self) -> None:
            raise requests.HTTPError(
                "request failed: https://api.stlouisfed.org/?api_key=secret-key"
            )

    class FailedSession:
        def get(self, url: str, **kwargs: Any) -> FailedResponse:
            return FailedResponse()

    settings = Settings(_env_file=None, fred_api_key="secret-key")
    niche = EconomicsNiche(settings, session=FailedSession())

    with pytest.raises(RuntimeError) as error:
        niche._fetch_series("secret-key", "MORTGAGE30US", "2025-01-01")

    assert "secret-key" not in str(error.value)
    assert "[redacted]" in str(error.value)


def test_sec_fetch_uses_padded_company_facts_urls_and_configured_agent(
    caplog: pytest.LogCaptureFixture,
) -> None:
    entries = [
        {
            "start": "2025-01-01",
            "end": "2025-03-31",
            "val": 100,
            "form": "10-Q",
            "fy": 2025,
            "filed": "2025-05-01",
        },
        {
            "start": "2025-01-01",
            "end": "2025-12-31",
            "val": 500,
            "form": "10-K",
            "fy": 2025,
            "filed": "2026-02-01",
        },
    ]
    facts = {
        tag: {"units": {"USD": entries}}
        for tag in (
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "NetIncomeLoss",
            "ResearchAndDevelopmentExpense",
        )
    }
    session = FixtureSession({"facts": {"us-gaap": facts}})
    settings = Settings(
        _env_file=None,
        sec_user_agent="DataVizStudio analyst@example.org",
    )

    with caplog.at_level(logging.INFO):
        dataset = TechSECNiche(settings, session=session).fetch_dataset()

    assert len(session.calls) == 4
    assert session.calls[0][0].endswith("CIK0000320193.json")
    assert session.calls[0][1]["headers"]["User-Agent"] == (
        "DataVizStudio analyst@example.org"
    )
    assert any(series.key == "aapl_revenue_annual" for series in dataset.series)
    assert "Fetching SEC company facts 1/4: Apple (AAPL)" in caplog.text
    assert "SEC company AAPL: 6 usable series" in caplog.text
    assert "analyst@example.org" not in caplog.text


def test_economics_topics_cover_series_and_comparisons() -> None:
    niche = EconomicsNiche(Settings(_env_file=None, fred_api_key="test-key"))
    topics = niche.topics()

    assert len(topics) >= 20
    assert {"housing_wages", "debt_savings"} <= {topic.id for topic in topics}
    assert len(next(topic for topic in topics if topic.id == "housing_wages").datasets) == 2
    assert len(TopicRotationManager.candidates(niche)) >= 100


def test_sec_topics_cover_many_companies_and_balance_facts() -> None:
    entries = [
        {"end": "2025-12-31", "val": 100, "form": "10-K", "filed": "2026-02-01"},
        {"end": "2025-12-31", "val": 120, "form": "10-K/A", "filed": "2026-03-01"},
    ]
    facts = {
        tag: {"units": {"USD": entries}}
        for tag in ("CashAndCashEquivalentsAtCarryingValue", "LongTermDebtNoncurrent")
    }
    session = FixtureSession({"facts": {"us-gaap": facts}})
    niche = TechSECNiche(
        Settings(_env_file=None, sec_user_agent="DataVizStudio analyst@example.org"),
        session=session,
    )
    topics = niche.topics()
    topic = next(item for item in topics if item.id == "aapl_annual_cash_debt")

    dataset = niche.fetch_dataset(topic)

    assert len({company for item in topics for company in item.companies}) >= 50
    assert len(TopicRotationManager.candidates(niche)) > 500
    assert {series.key for series in dataset.series} == set(topic.datasets)
    assert all(series.observations[-1].value == 120 for series in dataset.series)


def test_source_cache_is_reset_between_freshness_checks(tmp_path) -> None:
    session = FixtureSession({"observations": [
        {"date": (date.today() - timedelta(weeks=53 - index)).isoformat(), "value": "3.5"}
        for index in range(54)
    ]})
    niche = EconomicsNiche(Settings(_env_file=None, fred_api_key="test-key"), session=session)
    with TopicRotationManager(tmp_path, niche.name).locked() as manager:
        manager.select(niche, topic_id="mortgage_rate__1y")
        session.payload["observations"][-1]["value"] = "4.5"
        _, dataset, _ = manager.select(niche, topic_id="mortgage_rate__1y")

    assert len(session.calls) == 2
    assert dataset.series[0].observations[-1].value == 4.5


def test_full_economics_scan_fetches_each_series_once(tmp_path) -> None:
    session = FixtureSession({"observations": [
        {"date": (date.today() - timedelta(weeks=53 - index)).isoformat(), "value": str(100 + index)}
        for index in range(54)
    ]})
    niche = EconomicsNiche(Settings(_env_file=None, fred_api_key="test-key"), session=session)
    with TopicRotationManager(tmp_path, niche.name).locked() as manager:
        manager.select(niche)

    series_ids = [call[1]["params"]["series_id"] for call in session.calls]
    assert len(series_ids) == len(niche._series_definitions)
    assert len(series_ids) == len(set(series_ids))


def test_sec_company_facts_cache_is_bounded_and_reuses_entries(monkeypatch) -> None:
    entries = [
        {"end": "2025-12-31", "val": 100, "form": "10-K", "filed": "2026-02-01"},
    ]
    facts = {
        tag: {"units": {"USD": entries}}
        for tag in ("CashAndCashEquivalentsAtCarryingValue", "LongTermDebtNoncurrent")
    }
    session = FixtureSession({"facts": {"us-gaap": facts}})
    niche = TechSECNiche(
        Settings(_env_file=None, sec_user_agent="DataVizStudio analyst@example.org"),
        session=session,
    )
    monkeypatch.setattr("niches.tech_sec_niche.time.sleep", lambda _: None)
    topics = {topic.id: topic for topic in niche.topics()}

    for symbol in ("aapl", "msft", "aapl", "nvda"):
        niche.fetch_dataset(topics[f"{symbol}_annual_cash_debt"])

    assert len(session.calls) == 3
    assert list(niche._facts_cache) == ["AAPL", "NVDA"]


def test_sec_resolves_tickers_through_official_directory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entries = [
        {
            "start": "2025-01-01", "end": "2025-03-31", "val": 100,
            "form": "10-Q", "fy": 2025, "filed": "2025-05-01",
        }
    ]
    facts = {
        tag: {"units": {"USD": entries}}
        for tag in ("RevenueFromContractWithCustomerExcludingAssessedTax", "NetIncomeLoss")
    }

    class DirectorySession(FixtureSession):
        def get(self, url: str, **kwargs: Any) -> FixtureResponse:
            self.calls.append((url, kwargs))
            if url.endswith("/company_tickers.json"):
                return FixtureResponse({"0": {"ticker": "PLTR", "title": "Palantir", "cik_str": 1321655}})
            return FixtureResponse({"facts": {"us-gaap": facts}})

    monkeypatch.setattr("niches.tech_sec_niche.time.sleep", lambda _: None)
    session = DirectorySession({})
    niche = TechSECNiche(
        Settings(_env_file=None, sec_user_agent="DataVizStudio analyst@example.org"),
        session=session,
    )
    topic = next(item for item in niche.topics() if item.id == "pltr_quarterly_revenue_income")

    dataset = niche.fetch_dataset(topic)

    assert session.calls[0][0].endswith("/files/company_tickers.json")
    assert session.calls[1][0].endswith("CIK0001321655.json")
    assert {series.key for series in dataset.series} == set(topic.datasets)
