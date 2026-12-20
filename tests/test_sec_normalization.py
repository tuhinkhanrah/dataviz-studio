from niches.tech_sec_niche import TechSECNiche


def test_sec_cumulative_ytd_facts_are_converted_to_quarters() -> None:
    facts = [
        {
            "start": "2023-01-01",
            "end": "2023-03-31",
            "val": 100,
            "form": "10-Q",
            "fy": 2023,
            "filed": "2023-05-01",
        },
        {
            "start": "2023-01-01",
            "end": "2023-06-30",
            "val": 210,
            "form": "10-Q",
            "fy": 2023,
            "filed": "2023-08-01",
        },
        {
            "start": "2023-01-01",
            "end": "2023-09-30",
            "val": 330,
            "form": "10-Q",
            "fy": 2023,
            "filed": "2023-11-01",
        },
        {
            "start": "2023-01-01",
            "end": "2023-12-31",
            "val": 500,
            "form": "10-K",
            "fy": 2023,
            "filed": "2024-02-01",
        },
    ]

    quarterly, annual = TechSECNiche._normalize_periods(facts)

    assert [observation.value for observation in quarterly] == [100, 110, 120, 170]
    assert [observation.value for observation in annual] == [500]


def test_sec_quarter_conversion_preserves_negative_net_income() -> None:
    facts = [
        {
            "start": "2023-01-01",
            "end": "2023-03-31",
            "val": -20,
            "form": "10-Q",
            "fy": 2023,
            "filed": "2023-05-01",
        },
        {
            "start": "2023-01-01",
            "end": "2023-06-30",
            "val": -45,
            "form": "10-Q",
            "fy": 2023,
            "filed": "2023-08-01",
        },
    ]

    quarterly, _ = TechSECNiche._normalize_periods(facts)

    assert [observation.value for observation in quarterly] == [-20, -25]


def test_sec_uses_amended_ytd_value_when_deriving_quarter() -> None:
    facts = [
        {
            "start": "2023-01-01",
            "end": "2023-03-31",
            "val": 100,
            "form": "10-Q",
            "fy": 2023,
            "filed": "2023-05-01",
        },
        {
            "start": "2023-01-01",
            "end": "2023-03-31",
            "val": 110,
            "form": "10-Q/A",
            "fy": 2023,
            "filed": "2023-07-01",
        },
        {
            "start": "2023-01-01",
            "end": "2023-06-30",
            "val": 210,
            "form": "10-Q",
            "fy": 2023,
            "filed": "2023-08-01",
        },
    ]

    quarterly, _ = TechSECNiche._normalize_periods(facts)

    assert [observation.value for observation in quarterly] == [110, 100]
