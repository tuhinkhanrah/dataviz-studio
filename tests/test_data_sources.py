import logging
from datetime import date, timedelta
from typing import Any

import pytest
import requests

from config.settings import Settings
from core.models import Observation
from niches.economics_niche import EconomicsNiche
from niches.tech_sec_niche import TechSECNiche
from niches.topic_rotation import TopicRotationManager, TopicUnavailableError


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


@pytest.mark.parametrize(
    ("topic_id", "series_id", "unit", "frequency", "label"),
    [
        ("healthcare_spending", "DHLCRC1Q027SBEA", "billions of USD", "quarterly",
         "seasonally adjusted annual rate"),
        ("medical_prices", "CPIMEDSL", "index 1982-1984=100", "monthly",
         "Medical care"),
        ("nonfinancial_equity_value", "NCBCEL", "millions of USD", "quarterly",
         "Nonfinancial corporate equity liabilities"),
        ("farm_product_prices", "WPU01", "index 1982=100", "monthly",
         "not seasonally adjusted"),
        ("diesel_prices", "GASDESW", "USD per gallon", "weekly", "diesel"),
    ],
)
def test_economics_sector_topics_fetch_the_configured_series(
    topic_id, series_id, unit, frequency, label,
) -> None:
    session = FixtureSession({"observations": [{"date": "2025-01-01", "value": "100"}]})
    niche = EconomicsNiche(Settings(_env_file=None, fred_api_key="test-key"), session=session)
    topic = next(topic for topic in niche.topics() if topic.id == topic_id)

    dataset = niche.fetch_dataset(topic)

    assert session.calls[0][1]["params"]["series_id"] == series_id
    assert dataset.series[0].key == topic_id
    assert dataset.series[0].source == f"https://fred.stlouisfed.org/series/{series_id}"
    assert dataset.series[0].unit == unit
    assert dataset.series[0].frequency == frequency
    assert label in dataset.series[0].label
    assert any(candidate.id == f"{topic_id}__1y"
               for candidate in TopicRotationManager.candidates(niche))


def test_economics_trade_comparison_fetches_both_annualized_flows() -> None:
    session = FixtureSession({"observations": [{"date": "2025-01-01", "value": "100"}]})
    niche = EconomicsNiche(Settings(_env_file=None, fred_api_key="test-key"), session=session)
    topic = next(topic for topic in niche.topics() if topic.id == "trade_flows")

    dataset = niche.fetch_dataset(topic)

    assert [call[1]["params"]["series_id"] for call in session.calls] == ["EXPGS", "IMPGS"]
    assert {series.key for series in dataset.series} == {"exports", "imports"}
    assert all(series.unit == "billions of USD" and series.frequency == "quarterly"
               and "annual rate" in series.label for series in dataset.series)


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


@pytest.mark.parametrize(("ticker", "company", "cik"), [
    ("PLTR", "Palantir", 1321655),
    ("MSI", "Motorola Solutions", 68505),
    ("XYZ", "Block", 1512673),
    ("ADSK", "Autodesk", 769397),
])
def test_sec_resolves_tickers_through_official_directory(
    monkeypatch: pytest.MonkeyPatch, ticker: str, company: str, cik: int,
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
                return FixtureResponse({"0": {"ticker": ticker, "title": company, "cik_str": cik}})
            return FixtureResponse({"facts": {"us-gaap": facts}})

    monkeypatch.setattr("niches.tech_sec_niche.time.sleep", lambda _: None)
    session = DirectorySession({})
    niche = TechSECNiche(
        Settings(_env_file=None, sec_user_agent="DataVizStudio analyst@example.org"),
        session=session,
    )
    topic = next(item for item in niche.topics() if item.id == f"{ticker.lower()}_quarterly_revenue_income")

    dataset = niche.fetch_dataset(topic)

    assert session.calls[0][0].endswith("/files/company_tickers.json")
    assert session.calls[1][0].endswith(f"CIK{cik:010d}.json")
    assert {series.key for series in dataset.series} == set(topic.datasets)


def _sec_ytd_entries(values: list[float]) -> list[dict[str, Any]]:
    return [
        {"start": "2025-01-01", "end": end, "val": value,
         "form": form, "fy": 2025, "filed": filed}
        for end, form, filed, value in zip(
            ("2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"),
            ("10-Q", "10-Q", "10-Q", "10-K"),
            ("2025-05-01", "2025-08-01", "2025-11-01", "2026-02-01"),
            values,
        )
    ]


def test_sec_financial_topics_calculate_quarterly_and_annual_metrics() -> None:
    facts = {
        tag: {"units": {"USD": _sec_ytd_entries(values)}}
        for tag, values in {
            "RevenueFromContractWithCustomerExcludingAssessedTax": [200, 400, 600, 800],
            "GrossProfit": [80, 160, 240, 320],
            "OperatingIncomeLoss": [-20, 0, 20, 40],
            "NetCashProvidedByUsedInOperatingActivities": [100, 210, 330, 500],
            "PaymentsToAcquirePropertyPlantAndEquipment": [20, 45, 80, 125],
        }.items()
    }
    session = FixtureSession({"facts": {"us-gaap": facts}})
    niche = TechSECNiche(
        Settings(_env_file=None, sec_user_agent="DataVizStudio analyst@example.org"),
        session=session,
    )
    topics = {topic.id: topic for topic in niche.topics()}

    quarterly = niche.fetch_dataset(topics["aapl_quarterly_free_cash_flow"]).series[0]
    annual = niche.fetch_dataset(topics["aapl_annual_free_cash_flow"]).series[0]
    margins = niche.fetch_dataset(topics["aapl_quarterly_margins"]).series

    assert [item.value for item in quarterly.observations] == [80, 85, 85, 125]
    assert annual.observations[0].value == 375
    assert quarterly.unit == annual.unit == "USD"
    assert {series.key: series.observations[0].value for series in margins} == {
        "aapl_gross_margin_quarterly": 40,
        "aapl_operating_margin_quarterly": -10,
    }
    assert all(series.unit == "%" for series in margins)
    assert len(session.calls) == 1


def test_sec_derived_metrics_require_matching_periods_and_positive_revenue() -> None:
    def observation(start, end, value, filed):
        return Observation(period_start=start, observed_at=end, value=value,
                           form="10-Q", filed_at=filed)

    numerators = [
        observation("2025-01-01", "2025-03-31", 10, "2025-05-01"),
        observation("2025-04-01", "2025-06-30", 20, "2025-08-01"),
        observation("2025-07-01", "2025-09-30", 30, "2025-11-01"),
    ]
    denominators = [
        observation("2025-01-01", "2025-03-31", 0, "2025-05-01"),
        observation("2025-04-02", "2025-06-30", 100, "2025-08-01"),
        observation("2025-07-01", "2025-09-30", 100, "2025-11-15"),
    ]

    result = TechSECNiche._combine_observations(numerators, denominators, "percent")

    assert len(result) == 1
    assert result[0].value == 30
    assert result[0].filed_at == date(2025, 11, 15)

    negative = TechSECNiche._combine_observations(
        [observation("2025-01-01", "2025-03-31", -5, "2025-05-01")],
        [observation("2025-01-01", "2025-03-31", 20, "2025-05-01")],
        "difference",
    )
    assert negative[0].value == -25


def test_sec_free_cash_flow_skips_missing_capital_expenditure_facts() -> None:
    facts = {"NetCashProvidedByUsedInOperatingActivities": {
        "units": {"USD": _sec_ytd_entries([100, 210, 330, 500])},
    }}
    niche = TechSECNiche(
        Settings(_env_file=None, sec_user_agent="DataVizStudio analyst@example.org"),
        session=FixtureSession({"facts": {"us-gaap": facts}}),
    )
    topics = {item.id: item for item in niche.topics()}

    with pytest.raises(TopicUnavailableError, match="no Property and equipment purchases"):
        niche.fetch_dataset(topics["aapl_annual_free_cash_flow"])
    standalone = niche.fetch_dataset(topics["aapl_annual_operating_cash_flow"])
    assert standalone.series[0].observations[0].value == 500


def test_sec_cash_flow_topic_requires_aligned_component_periods() -> None:
    operating = _sec_ytd_entries([100, 210, 330, 500])[0]
    spending = dict(operating, start="2025-01-02", val=20)
    facts = {
        "NetCashProvidedByUsedInOperatingActivities": {"units": {"USD": [operating]}},
        "PaymentsToAcquirePropertyPlantAndEquipment": {"units": {"USD": [spending]}},
    }
    niche = TechSECNiche(
        Settings(_env_file=None, sec_user_agent="DataVizStudio analyst@example.org"),
        session=FixtureSession({"facts": {"us-gaap": facts}}),
    )
    topic = next(item for item in niche.topics() if item.id == "aapl_quarterly_cash_flow")

    with pytest.raises(TopicUnavailableError, match="no matching reporting periods"):
        niche.fetch_dataset(topic)


def test_sec_company_comparison_aligns_exact_reporting_periods(monkeypatch) -> None:
    def entry(start, end, value):
        return {"start": start, "end": end, "val": value, "form": "10-Q",
                "fy": 2025, "filed": "2025-08-01"}

    class CompanySession(FixtureSession):
        def get(self, url: str, **kwargs: Any) -> FixtureResponse:
            self.calls.append((url, kwargs))
            if "0001018724" in url:
                entries = [entry("2025-01-01", "2025-03-31", 100),
                           entry("2025-04-02", "2025-06-30", 200)]
            else:
                entries = [entry("2025-01-01", "2025-03-31", 300),
                           entry("2025-04-01", "2025-06-30", 400)]
            return FixtureResponse({"facts": {"us-gaap": {
                "RevenueFromContractWithCustomerExcludingAssessedTax": {
                    "units": {"USD": entries},
                },
            }}})

    monkeypatch.setattr("niches.tech_sec_niche.time.sleep", lambda _: None)
    niche = TechSECNiche(
        Settings(_env_file=None, sec_user_agent="DataVizStudio analyst@example.org"),
        session=CompanySession({}),
    )
    topic = next(item for item in niche.topics() if item.id == "amzn_msft_revenue_comparison")

    dataset = niche.fetch_dataset(topic)

    assert [[observation.value for observation in series.observations]
            for series in dataset.series] == [[100], [300]]
    assert all(series.observations[0].period_start == date(2025, 1, 1)
               for series in dataset.series)


def test_sec_company_comparison_skips_nonmatching_reporting_periods(monkeypatch) -> None:
    class CompanySession(FixtureSession):
        def get(self, url: str, **kwargs: Any) -> FixtureResponse:
            start = "2025-01-01" if "0001018724" in url else "2025-01-02"
            entry = {"start": start, "end": "2025-03-31", "val": 100,
                     "form": "10-Q", "fy": 2025, "filed": "2025-05-01"}
            return FixtureResponse({"facts": {"us-gaap": {
                "RevenueFromContractWithCustomerExcludingAssessedTax": {
                    "units": {"USD": [entry]},
                },
            }}})

    monkeypatch.setattr("niches.tech_sec_niche.time.sleep", lambda _: None)
    niche = TechSECNiche(
        Settings(_env_file=None, sec_user_agent="DataVizStudio analyst@example.org"),
        session=CompanySession({}),
    )
    topic = next(item for item in niche.topics() if item.id == "amzn_msft_revenue_comparison")

    with pytest.raises(TopicUnavailableError, match="no matching reporting periods"):
        niche.fetch_dataset(topic)
