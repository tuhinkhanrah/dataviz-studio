from datetime import date
from pathlib import Path

import pytest

from core.models import (
    DatasetSummary,
    MetricSeries,
    Observation,
    ScriptScene,
)
from services.chart_renderer import MatplotlibChartRenderer


def test_chart_renderer_creates_a_png(tmp_path: Path) -> None:
    series = MetricSeries(
        key="home_price",
        label="Median home price",
        unit="USD",
        frequency="quarterly",
        source="fixture",
        observations=[
            Observation(observed_at=date(2024, 3, 31), value=400_000),
            Observation(observed_at=date(2024, 6, 30), value=425_000),
        ],
    )
    dataset = DatasetSummary(
        niche="economics",
        title="Housing data",
        source="fixture",
        series=[series],
        metrics=[],
    )
    scene = ScriptScene(
        title="Prices rose",
        narration="The median price rose.",
        metric_key=series.key,
    )
    destination = tmp_path / "chart.png"

    MatplotlibChartRenderer().render(dataset, scene, destination)

    assert destination.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.parametrize("style", ["line", "bar_comparison", "dual_axis", "stat_card"])
def test_chart_styles_render_for_multi_series_topics(tmp_path: Path, style: str) -> None:
    series = [
        MetricSeries(
            key=key, label=key, unit=unit, frequency="quarterly", source="fixture",
            observations=[
                Observation(observed_at=date(2024, 3, 31), value=10),
                Observation(observed_at=date(2024, 6, 30), value=12),
            ],
        )
        for key, unit in (("price", "USD"), ("rate", "%"))
    ]
    dataset = DatasetSummary(
        niche="economics", title="Comparison", source="fixture",
        series=series, metrics=[], chart_style=style, palette_index=1,
    )
    destination = tmp_path / f"{style}.png"

    MatplotlibChartRenderer().render(
        dataset, ScriptScene(title="Comparison", narration="Details.", metric_key="price"),
        destination,
    )

    assert destination.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_bar_comparison_uses_both_compatible_series(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from matplotlib.axes import Axes

    series = [
        MetricSeries(
            key=key, label=key, unit="USD", frequency="quarterly", source="fixture",
            observations=[Observation(observed_at=date(2025, 3, 31), value=value)],
        )
        for key, value in (("revenue", 120), ("income", 40))
    ]
    dataset = DatasetSummary(
        niche="tech_sec", title="Comparison", source="fixture", series=series,
        metrics=[], chart_style="bar_comparison",
    )
    bars = []
    original_bar = Axes.bar

    def capture_bar(axis, labels, values, *args, **kwargs):
        bars.append((labels, values))
        return original_bar(axis, labels, values, *args, **kwargs)

    monkeypatch.setattr(Axes, "bar", capture_bar)
    MatplotlibChartRenderer().render(
        dataset, ScriptScene(title="Comparison", narration="Details.", metric_key="revenue"),
        tmp_path / "comparison.png",
    )

    assert bars[0][1] == [120.0, 40.0]
    assert "revenue" in bars[0][0][0]
    assert "income" in bars[0][0][1]


def test_scene_visual_window_limits_plotted_observations(tmp_path: Path, monkeypatch) -> None:
    from matplotlib.axes import Axes

    observations = [
        Observation(observed_at=date(year, 1, 1), value=year)
        for year in (2023, 2024, 2025, 2026)
    ]
    dataset = DatasetSummary(
        niche="economics", title="Rates", source="fixture", metrics=[],
        series=[MetricSeries(key="rate", label="Rate", unit="%", frequency="annual",
                             source="fixture", observations=observations)],
    )
    plotted = []
    original = Axes.plot

    def capture(axis, dates, values, *args, **kwargs):
        plotted.append((list(dates), list(values)))
        return original(axis, dates, values, *args, **kwargs)

    monkeypatch.setattr(Axes, "plot", capture)
    MatplotlibChartRenderer().render(
        dataset,
        ScriptScene(title="Historical", narration="Earlier rates.", metric_key="rate",
                    visual_start=date(2024, 1, 1), visual_end=date(2025, 12, 31)),
        tmp_path / "window.png",
    )
    assert plotted[0][0] == [date(2024, 1, 1), date(2025, 1, 1)]
    assert plotted[0][1] == [2024, 2025]


def test_comparison_scene_plots_four_separate_series(tmp_path: Path, monkeypatch) -> None:
    from matplotlib.axes import Axes

    series = [
        MetricSeries(
            key=f"metric_{index}", label=f"Metric {index}", unit=unit,
            frequency="annual", source=f"source_{index}",
            observations=[Observation(observed_at=date(2024, 1, 1), value=index),
                          Observation(observed_at=date(2025, 1, 1), value=index + 1)],
        )
        for index, unit in enumerate(("%", "USD", "index", "%"))
    ]
    dataset = DatasetSummary(niche="economics", title="Four", source="fixture", series=series, metrics=[])
    plotted = []
    original = Axes.plot

    def capture(axis, dates, values, *args, **kwargs):
        plotted.append(list(values))
        return original(axis, dates, values, *args, **kwargs)

    monkeypatch.setattr(Axes, "plot", capture)
    MatplotlibChartRenderer().render(
        dataset,
        ScriptScene(title="Comparison", narration="Four measures.", chart_view="comparison",
                    comparison_metrics=[item.key for item in series]),
        tmp_path / "comparison.png",
    )
    assert plotted == [[0, 1], [1, 2], [2, 3], [3, 4]]
