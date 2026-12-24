from datetime import date
from pathlib import Path

import numpy as np
import pytest
from matplotlib import image as mpl_image

from core.models import (
    AnomalySignal,
    DatasetSummary,
    MetricSeries,
    MetricSummary,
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


def test_vertical_chart_fits_text_and_uses_separated_date_labels(tmp_path, monkeypatch):
    from matplotlib.figure import Figure
    from matplotlib.text import Text

    observations = [
        Observation(observed_at=date(2025 + index // 12, index % 12 + 1, 1), value=900 + index)
        for index in range(13)
    ]
    series = MetricSeries(
        key="prices", label="Tuition, other school fees, and childcare consumer price index, seasonally adjusted",
        unit="index 1982-1984=100", frequency="monthly",
        source="https://fred.stlouisfed.org/series/CUSR0000SEEB", observations=observations,
    )
    dataset = DatasetSummary(niche="economics", title="Prices", source=series.source, series=[series], metrics=[])
    scene = ScriptScene(
        title="What This Index Means for Households", narration="Prices increased.", metric_key=series.key,
    )
    original = Figure.savefig

    def check_layout(figure, *args, **kwargs):
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        width, height = figure.bbox.width, figure.bbox.height
        texts = [item for item in figure.findobj(Text) if item.get_visible() and item.get_text().strip()]
        for text in texts:
            bbox = text.get_window_extent(renderer)
            assert bbox.x0 >= 0.05 * width and bbox.x1 <= 0.95 * width, text.get_text()
            assert bbox.y0 >= 0.05 * height and bbox.y1 <= 0.95 * height, text.get_text()
        labels = figure.axes[0].get_xticklabels()
        boxes = [label.get_window_extent(renderer) for label in labels if label.get_visible()]
        assert len(boxes) == 3
        assert all(left.x1 < right.x0 for left, right in zip(boxes, boxes[1:]))
        assert any(series.source in text.get_text().replace("\n", "") for text in figure.texts)
        return original(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", check_layout)
    destination = tmp_path / "vertical.png"
    MatplotlibChartRenderer().render(dataset, scene, destination, vertical=True)
    height, width = mpl_image.imread(destination).shape[:2]
    assert width / height == pytest.approx(9 / 16, abs=0.001)


def test_non_metric_scene_renders_narration_card_not_fallback_chart(tmp_path, monkeypatch):
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    series = MetricSeries(
        key="prices", label="Prices", unit="index", frequency="monthly", source="fixture",
        observations=[Observation(observed_at=date(2026, 1, 1), value=100)],
    )
    dataset = DatasetSummary(niche="economics", title="Prices", source="fixture", series=[series], metrics=[])
    scene = ScriptScene(
        title="What this means", narration="The index tracks broad changes, not individual dollar costs.",
    )
    monkeypatch.setattr(Axes, "plot", lambda *args, **kwargs: pytest.fail("Unexpected fallback chart"))
    original = Figure.savefig

    def capture(figure, *args, **kwargs):
        displayed = " ".join(text.get_text().replace("\n", " ") for text in figure.texts)
        assert scene.title in displayed and scene.narration in displayed
        return original(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    MatplotlibChartRenderer().render(dataset, scene, tmp_path / "card.png", vertical=True)


@pytest.mark.parametrize("frequency", ["monthly", "weekly"])
def test_vertical_comparison_fits_titles_sources_and_date_labels(tmp_path, monkeypatch, frequency):
    from matplotlib.figure import Figure

    observations = [
        Observation(observed_at=date(2025 + index // 12, index % 12 + 1, 1), value=900 + index)
        for index in range(13)
    ]
    series = [
        MetricSeries(key=f"measure_{index}", label=f"Measure {index}: tuition and childcare price index",
                     unit="index 1982-1984=100", frequency=frequency,
                     source=f"https://example.org/data/series-{index}", observations=observations)
        for index in range(4)
    ]
    dataset = DatasetSummary(niche="economics", title="Prices", source="fixture", series=series, metrics=[])
    scene = ScriptScene(
        title="Comparison of Consumer Prices and Household Economic Measures", narration="Details.",
        chart_view="comparison", comparison_metrics=[item.key for item in series],
    )
    original = Figure.savefig

    def check_layout(figure, *args, **kwargs):
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        width, height = figure.bbox.width, figure.bbox.height
        texts = [text for text in figure.texts if text.get_text().strip()]
        for text in texts:
            bbox = text.get_window_extent(renderer)
            assert 0.05 * width <= bbox.x0 < bbox.x1 <= 0.95 * width
            assert 0.05 * height <= bbox.y0 < bbox.y1 <= 0.95 * height
        for axis in figure.axes:
            labels = [label.get_window_extent(renderer) for label in axis.get_xticklabels() if label.get_visible()]
            assert len(labels) == 3
            assert all(left.x1 < right.x0 for left, right in zip(labels, labels[1:]))
            assert all(not label.overlaps(text.get_window_extent(renderer)) for label in labels for text in texts)
        return original(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", check_layout)
    MatplotlibChartRenderer().render(dataset, scene, tmp_path / "comparison.png", vertical=True)


def test_vertical_stat_card_keeps_long_values_within_frame(tmp_path, monkeypatch):
    from matplotlib.figure import Figure

    series = MetricSeries(
        key="prices", label="Prices", unit="index 1982-1984=100", frequency="monthly",
        source="https://example.org/data", observations=[Observation(observed_at=date(2026, 1, 1), value=935.58)],
    )
    dataset = DatasetSummary(niche="economics", title="Prices", source=series.source, series=[series],
                             metrics=[], chart_style="stat_card")
    original = Figure.savefig

    def check_layout(figure, *args, **kwargs):
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        for text in figure.texts:
            bbox = text.get_window_extent(renderer)
            assert 0.05 * figure.bbox.width <= bbox.x0 < bbox.x1 <= 0.95 * figure.bbox.width
            assert 0.05 * figure.bbox.height <= bbox.y0 < bbox.y1 <= 0.95 * figure.bbox.height
        assert any("935.58" in text.get_text() for text in figure.texts)
        return original(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", check_layout)
    MatplotlibChartRenderer().render(
        dataset, ScriptScene(title="Prices", narration="Prices increased.", metric_key="prices"),
        tmp_path / "stat.png", vertical=True,
    )


def test_stat_card_with_multiple_observations_renders_trend_and_exact_diesel_value(tmp_path, monkeypatch):
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    series = MetricSeries(
        key="diesel", label="Diesel", unit="USD per gallon", frequency="weekly",
        source="https://fred.stlouisfed.org/series/GASDESW",
        observations=[Observation(observed_at=date(2026, 12, 7), value=5.286),
                      Observation(observed_at=date(2026, 12, 14), value=5.015)],
    )
    dataset = DatasetSummary(niche="economics", title="Diesel", source=series.source,
                             series=[series], metrics=[], chart_style="stat_card")
    plotted = []
    original_plot = Axes.plot
    def capture_plot(axis, x, y, *args, **kwargs):
        plotted.append(list(y))
        return original_plot(axis, x, y, *args, **kwargs)
    monkeypatch.setattr(Axes, "plot", capture_plot)
    renderer = MatplotlibChartRenderer()
    renderer.render(dataset, ScriptScene(title="Trend", narration="Diesel fell.", metric_key="diesel"),
                    tmp_path / "trend.png", vertical=True)
    assert plotted == [[5.286, 5.015]]
    captured = []
    original_save = Figure.savefig
    def capture_text(figure, *args, **kwargs):
        captured.extend(item.get_text() for item in figure.texts)
        return original_save(figure, *args, **kwargs)
    monkeypatch.setattr(Figure, "savefig", capture_text)
    single = dataset.model_copy(update={"series": [series.model_copy(update={
        "observations": series.observations[-1:],
    })]})
    renderer.render(single, ScriptScene(title="Price", narration="The price.", metric_key="diesel"),
                    tmp_path / "card.png", vertical=True)
    assert any("5.015 USD per gallon" in " ".join(text.split()) for text in captured)


def test_quarterly_fred_dates_use_quarter_labels():
    renderer = MatplotlibChartRenderer()
    series = MetricSeries(key="imports", label="Imports", unit="USD", frequency="quarterly",
                          source="https://fred.stlouisfed.org/series/IMPGS",
                          observations=[Observation(observed_at=date(2026, 7, 1), value=5)])
    assert renderer._date_labels([date(2026, 7, 1)], renderer._date_frequency(series)) == ["Q3 2026"]
    sec = series.model_copy(update={"source": "https://sec.gov", "observations": [
        Observation(observed_at=date(2026, 7, 31), value=5),
    ]})
    assert renderer._date_frequency(sec) == "irregular"


def test_full_chart_places_narrated_average_and_changes_outside_plot(tmp_path, monkeypatch):
    from matplotlib.figure import Figure

    observations = [Observation(observed_at=date(2026, 12, 7), value=5.286),
                    Observation(observed_at=date(2026, 12, 14), value=5.015)]
    series = MetricSeries(key="diesel", label="Diesel", unit="USD per gallon", frequency="weekly",
                          source="https://fred.stlouisfed.org/series/GASDESW", observations=observations)
    summary = MetricSummary(
        series_key=series.key, label=series.label, unit=series.unit, latest_value=5.015,
        latest_date=date(2026, 12, 14), minimum=5.015, maximum=5.286, average=5.1505,
        observation_count=2, quarter_over_quarter_pct=-20.21,
    )
    dataset = DatasetSummary(niche="economics", title="Diesel", source=series.source,
                             series=[series], metrics=[summary], chart_style="stat_card")
    scene = ScriptScene(title="Changes", metric_key="diesel",
                        narration="The average was 5.1505 and prices fell 20.21 percent quarter over quarter.")
    original = Figure.savefig

    def check_layout(figure, *args, **kwargs):
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        details = next(text for text in figure.texts if "Quarterly change" in text.get_text())
        assert "Average" in details.get_text()
        assert "-20.21%" in details.get_text()
        assert not details.get_window_extent(renderer).overlaps(figure.axes[0].get_window_extent(renderer))
        return original(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", check_layout)
    MatplotlibChartRenderer().render(dataset, scene, tmp_path / "chart.png", vertical=True)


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


def test_compact_overlay_plots_window_and_narrated_full_period_average(tmp_path, monkeypatch):
    from matplotlib.axes import Axes

    observations = [
        Observation(observed_at=date(2025, 1, 1), value=10),
        Observation(observed_at=date(2025, 2, 1), value=20),
        Observation(observed_at=date(2025, 3, 1), value=30),
        Observation(observed_at=date(2025, 4, 1), value=40),
    ]
    series = MetricSeries(key="cpi", label="Consumer Price Index", unit="index",
                          frequency="monthly", source="https://example.org/cpi", observations=observations)
    summary = MetricSummary(
        series_key="cpi", label=series.label, unit=series.unit, latest_value=40,
        latest_date=date(2025, 4, 1), minimum=10, maximum=40, average=25, observation_count=4,
    )
    dataset = DatasetSummary(niche="economics", title="CPI", source="fixture", series=[series],
                             metrics=[summary], chart_style="stat_card")
    scene = ScriptScene(
        title="Recent CPI", narration="The full-period average was 25.00 on the index.",
        metric_key="cpi", visual_start=date(2025, 3, 1),
    )
    plots, averages, legend_labels, tick_labels = [], [], [], []
    original_plot, original_hline, original_legend = Axes.plot, Axes.axhline, Axes.legend
    original_ticks = Axes.set_xticks

    def capture_plot(axis, dates, values, *args, **kwargs):
        plots.append((list(dates), list(values)))
        return original_plot(axis, dates, values, *args, **kwargs)

    def capture_hline(axis, value, *args, **kwargs):
        averages.append(value)
        return original_hline(axis, value, *args, **kwargs)

    def capture_legend(axis, *args, **kwargs):
        legend_labels.extend(kwargs.get("labels", []))
        return original_legend(axis, *args, **kwargs)

    def capture_ticks(axis, ticks, labels=None, **kwargs):
        if labels is not None:
            tick_labels.extend(labels)
        return original_ticks(axis, ticks, labels, **kwargs)

    monkeypatch.setattr(Axes, "plot", capture_plot)
    monkeypatch.setattr(Axes, "axhline", capture_hline)
    monkeypatch.setattr(Axes, "legend", capture_legend)
    monkeypatch.setattr(Axes, "set_xticks", capture_ticks)
    destination = tmp_path / "compact.png"
    MatplotlibChartRenderer().render(dataset, scene, destination, vertical=True, compact=True)

    assert plots[0] == ([date(2025, 3, 1), date(2025, 4, 1)], [30, 40])
    assert averages == [25]
    assert legend_labels == ["Average 2025-01 to 2025-04: 25.00"]
    assert tick_labels == ["Mar 2025", "Apr 2025"]
    assert destination.read_bytes().startswith(b"\x89PNG")
    height, width = mpl_image.imread(destination).shape[:2]
    assert width / height > 1.8

    averages.clear()
    other_scene = scene.model_copy(update={"narration": "The average was 22.00."})
    MatplotlibChartRenderer().render(dataset, other_scene, tmp_path / "no-average.png", compact=True)
    assert averages == []
    bad_summary = summary.model_copy(update={"average": 25.1})
    bad_dataset = dataset.model_copy(update={"metrics": [bad_summary]})
    bad_scene = scene.model_copy(update={"narration": "The average was 25.1."})
    with pytest.raises(ValueError, match="Average does not match observations"):
        MatplotlibChartRenderer().render(bad_dataset, bad_scene, tmp_path / "invalid.png", compact=True)


def test_compact_overlay_shows_single_value_and_keeps_comparisons_separate(tmp_path, monkeypatch):
    from matplotlib.axes import Axes

    series = [
        MetricSeries(key=key, label=key, unit=unit, frequency="annual", source="fixture",
                     observations=[Observation(observed_at=date(2025, 1, 1), value=value)])
        for key, unit, value in [("price", "USD", 20), ("rate", "%", 4)]
    ]
    dataset = DatasetSummary(niche="economics", title="Data", source="fixture", series=series, metrics=[])
    seen = []
    original = Axes.text

    def capture(axis, x, y, text, *args, **kwargs):
        seen.append(text)
        return original(axis, x, y, text, *args, **kwargs)

    monkeypatch.setattr(Axes, "text", capture)
    scene = ScriptScene(title="Comparison", narration="Price and rate.", chart_view="comparison",
                        comparison_metrics=["price", "rate"])
    MatplotlibChartRenderer().render(dataset, scene, tmp_path / "comparison.png", compact=True)
    assert "$20.00" in seen
    assert "4.00%" in seen
    assert seen.count("2025-01-01") == 2
    assert MatplotlibChartRenderer._compact_value(44_200_000_000, "USD") == "~$44.2B"


@pytest.mark.parametrize("comparison", [False, True])
def test_compact_overlay_has_translucent_background_and_opaque_chart_elements(tmp_path, comparison):
    series = [
        MetricSeries(
            key=key, label=key, unit="index", frequency="annual", source="fixture",
            observations=[Observation(observed_at=date(2024, 1, 1), value=10),
                          Observation(observed_at=date(2025, 1, 1), value=20)],
        )
        for key in ("first", "second")
    ]
    dataset = DatasetSummary(niche="economics", title="Data", source="fixture", series=series, metrics=[])
    scene = ScriptScene(
        title="Data", narration="Details.", metric_key="first",
        chart_view="comparison" if comparison else "series",
        comparison_metrics=["first", "second"] if comparison else [],
    )
    compact = tmp_path / "compact.png"
    regular = tmp_path / "regular.png"
    renderer = MatplotlibChartRenderer()
    renderer.render(dataset, scene, compact, compact=True)
    renderer.render(dataset, scene, regular)

    alpha = mpl_image.imread(compact)[:, :, 3]
    assert 0.4 < alpha[0, 0] < 0.8
    assert np.mean(np.isclose(alpha, alpha[0, 0], atol=0.01)) > 0.5
    assert alpha.max() > 0.99
    assert np.all(mpl_image.imread(regular)[:, :, 3] == 1)


def test_compact_callouts_match_narrated_sourced_values_and_window():
    series = MetricSeries(
        key="cpi", label="CPI", unit="index", frequency="monthly", source="fixture",
        observations=[Observation(observed_at=date(2026, 8, 1), value=334),
                      Observation(observed_at=date(2026, 11, 1), value=337)],
    )
    summary = MetricSummary(
        series_key="cpi", label="CPI", unit="index", latest_value=337,
        latest_date=date(2026, 11, 1), minimum=334, maximum=337, average=335.5,
        observation_count=2, quarter_over_quarter_pct=0.9173048, year_over_year_pct=3.732507,
    )
    anomaly = AnomalySignal(
        series_key="cpi", latest_date=date(2026, 11, 1), previous_date=date(2025, 11, 1),
        latest_value=337, previous_value=325, change=3.732507, change_unit="percent",
        percentile=0.6166666667, baseline_count=60,
    )
    dataset = DatasetSummary(niche="economics", title="CPI", source="fixture",
                             series=[series], metrics=[summary], anomaly=anomaly)
    scene = ScriptScene(
        title="November", metric_key="cpi",
        narration=("November eased, leaving a 0.92 percent quarterly gain, while the annual rise "
                   "sits at the 61.7th percentile across 60 prior changes."),
    )
    assert MatplotlibChartRenderer._narrated_callouts(dataset, scene, series) == [
        "Quarterly change: +0.92%", "Change percentile: 61.7 (60 prior)",
    ]
    equal_summary = summary.model_copy(update={"year_over_year_pct": summary.quarter_over_quarter_pct})
    equal_dataset = dataset.model_copy(update={"metrics": [equal_summary]})
    assert MatplotlibChartRenderer._narrated_callouts(equal_dataset, scene, series) == [
        "Quarterly change: +0.92%", "Change percentile: 61.7 (60 prior)",
    ]
    assert MatplotlibChartRenderer._narrated_callouts(
        dataset, scene.model_copy(update={"visual_end": date(2026, 10, 1)}), series,
    ) == []
    assert MatplotlibChartRenderer._narrated_callouts(
        dataset, scene.model_copy(update={"narration": "A 0.50 percent quarterly gain."}), series,
    ) == []


def test_compact_reference_preserves_negative_average():
    series = MetricSeries(
        key="loss", label="Loss", unit="USD", frequency="annual", source="fixture",
        observations=[Observation(observed_at=date(2024, 1, 1), value=-2),
                      Observation(observed_at=date(2025, 1, 1), value=-1)],
    )
    summary = MetricSummary(
        series_key="loss", label="Loss", unit="USD", latest_value=-1,
        latest_date=date(2025, 1, 1), minimum=-2, maximum=-1, average=-1.5, observation_count=2,
    )
    dataset = DatasetSummary(niche="tech_sec", title="Loss", source="fixture",
                             series=[series], metrics=[summary])
    scene = ScriptScene(title="Loss", narration="The average was -1.5 dollars.", metric_key="loss")
    assert MatplotlibChartRenderer._narrated_average(dataset, scene, series) == (
        -1.5, date(2024, 1, 1), date(2025, 1, 1), 1,
    )
