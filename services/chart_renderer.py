import math
import re
from datetime import date
from pathlib import Path
from textwrap import fill, shorten
from urllib.parse import urlsplit

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from core.interfaces import ChartRenderer as ChartRendererInterface
from core.models import DatasetSummary, MetricSeries, ScriptScene

_AVERAGE_VALUE = re.compile(
    r"\b(?:average|averaging)\b[^\d.!?+-]{0,40}([+-]?\d[\d,]*(?:\.\d+)?)", re.IGNORECASE,
)
_PERCENT_VALUE = re.compile(r"(?<![\w.])([+-]?\d[\d,]*(?:\.\d+)?)\s*(?:%|percent\b)", re.IGNORECASE)
_PERCENTILE_VALUE = re.compile(
    r"(?<![\w.])([+-]?\d[\d,]*(?:\.\d+)?)\s*(?:st|nd|rd|th)?\s+percentile\b", re.IGNORECASE,
)


class MatplotlibChartRenderer(ChartRendererInterface):
    _colors = {
        "economics": ("#00E5FF", "#FF4081"),
        "tech_sec": ("#00E676", "#FFAB00"),
        "science_space": ("#82AAFF", "#FFD166"),
    }

    def render(
        self,
        dataset: DatasetSummary,
        scene: ScriptScene,
        destination: Path,
        *,
        vertical: bool = False,
        compact: bool = False,
    ) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        accent, secondary = self._colors.get(dataset.niche, ("#00E5FF", "#FF4081"))
        if dataset.palette_index % 2:
            accent, secondary = secondary, accent
        if compact:
            return self._render_compact(dataset, scene, destination, accent, secondary)
        if scene.chart_view == "comparison":
            return self._render_comparison(dataset, scene, destination, vertical, accent, secondary)
        if scene.metric_key is None:
            return self._render_text_card(scene, destination, vertical, accent)
        full_series = self._select_series(dataset, scene)
        series = self._window_series(full_series, scene)
        figure_size = (6, 6 * 16 / 9) if vertical else (12, 6.75)
        figure, axis = plt.subplots(figsize=figure_size, dpi=160)
        figure.patch.set_facecolor("#0D1117")
        axis.set_facecolor("#0D1117")

        dates = [observation.observed_at for observation in series.observations]
        values = np.asarray(
            [observation.value for observation in series.observations],
            dtype="float64",
        )
        source_text = f"Source: {series.source}"
        series_title = series.label
        y_axis_label = series.unit
        value_label = None
        if dataset.chart_style == "stat_card" and len(values) == 1:
            axis.axis("off")
            self._fit_text(figure, self._format_value(float(values[-1]), series.unit),
                           (0.17, 0.64, 0.74, 0.16), fontsize=32, color=accent, weight="bold")
            last_date = (self._date_labels([dates[-1]], "quarterly")[0]
                         if self._date_frequency(series) == "quarterly" else str(dates[-1]))
            self._fit_text(figure, f"Last shown: {last_date}",
                           (0.17, 0.42, 0.74, 0.06), fontsize=12, color="#C9D1D9")
        elif dataset.chart_style == "bar_comparison":
            other = next(
                (item for item in dataset.series
                 if item.key != series.key and item.unit == series.unit),
                None,
            )
            if other is None:
                axis.bar([day.isoformat() for day in dates[-6:]], values[-6:], color=accent)
                self._set_category_dates(axis, dates[-6:], self._date_frequency(series))
            else:
                other = self._window_series(other, scene, allow_empty=True)
            if other is not None and other.observations:
                latest = max(other.observations, key=lambda item: item.observed_at)
                axis.bar(
                    [
                        f"{shorten(series.label, 22, placeholder='...')}\n"
                        f"{self._period_label(series, dates[-1])}",
                        f"{shorten(other.label, 22, placeholder='...')}\n"
                        f"{self._period_label(other, latest.observed_at)}",
                    ],
                    [float(values[-1]), latest.value],
                    color=[accent, secondary],
                )
                y_axis_label = series.unit
                series_title += f" / {other.label}"
                source_text += f"  |  {other.source}"
            elif other is not None:
                axis.bar([day.isoformat() for day in dates[-6:]], values[-6:], color=accent)
                self._set_category_dates(axis, dates[-6:], self._date_frequency(series))
        else:
            axis.plot(dates, values, color=accent, linewidth=3, label=series.label)
            if dataset.chart_style == "dual_axis":
                other = next(
                    (item for item in dataset.series if item.key != series.key), None
                )
                if other is None:
                    raise ValueError("A dual-axis chart requires two distinct series.")
                other = self._window_series(other, scene, allow_empty=True)
                if other.observations:
                    secondary_axis = axis.twinx()
                    secondary_axis.plot(
                        [item.observed_at for item in other.observations],
                        [item.value for item in other.observations],
                        color=secondary,
                        linewidth=2,
                    )
                    secondary_axis.set_ylabel(other.unit, color=secondary)
                    secondary_axis.tick_params(colors=secondary)
                    series_title += f" / {other.label}"
                    source_text += f"  |  {other.source}"
            else:
                axis.fill_between(dates, values, np.nanmin(values), color=accent, alpha=0.12)
            axis.scatter(dates[-1], values[-1], color=secondary, s=90, zorder=5)
            value_label = self._format_value(float(values[-1]), series.unit)
            if series.unit not in ("USD", "%", "people", "planets", "USD per gallon"):
                value_label = f"{float(values[-1]):,.2f}"
            self._set_date_ticks(axis, dates, self._date_frequency(series))
        details = []
        if len(values) > 1:
            reference = self._narrated_average(dataset, scene, full_series)
            if reference is not None:
                average, start, end, precision = reference
                axis.axhline(average, color="#FFD166", linestyle="--", linewidth=1.5)
                details.append(
                    f"Average ({self._period_label(full_series, start)} to "
                    f"{self._period_label(full_series, end)}): {average:,.{precision}f}"
                )
            details.extend(self._narrated_callouts(dataset, scene, full_series))
        if details:
            self._fit_text(figure, " | ".join(details), (0.08, 0.72, 0.84, 0.065),
                           fontsize=8, color="#FFD166")
        axis.set_ylabel(y_axis_label, color=accent, fontsize=9)
        axis.tick_params(colors="#C9D1D9", labelsize=8)
        axis.grid(axis="y", color="#30363D", linewidth=0.8, alpha=0.8)
        for spine in axis.spines.values():
            spine.set_color("#30363D")
        figure.subplots_adjust(left=0.17, right=0.84 if dataset.chart_style == "dual_axis" else 0.92,
                               bottom=0.19, top=0.64 if details else 0.72)
        self._fit_text(figure, scene.title, (0.08, 0.93, 0.84, 0.09), fontsize=18,
                       color="white", weight="bold")
        self._fit_text(figure, series_title, (0.08, 0.83, 0.84, 0.06), fontsize=10, color="#C9D1D9")
        if value_label is not None:
            self._fit_text(figure, f"Last shown: {value_label}", (0.08, 0.755, 0.84, 0.03),
                           fontsize=10, color=secondary, weight="bold")
        self._fit_text(figure, source_text, (0.08, 0.12, 0.84, 0.06), fontsize=8, color="#C9D1D9")
        figure.savefig(destination, facecolor=figure.get_facecolor())
        plt.close(figure)
        return destination

    @staticmethod
    def _fit_text(figure, text: str, bounds: tuple[float, float, float, float], *,
                  fontsize: int, color: str, weight: str = "normal") -> None:
        x, top, width, height = bounds
        artist = figure.text(x, top, "", va="top", ha="left", color=color, fontweight=weight)
        renderer = figure.canvas.get_renderer()
        max_width = figure.bbox.width * width
        max_height = figure.bbox.height * height
        for size in range(fontsize, 5, -1):
            artist.set_fontsize(size)
            max_chars = max(6, int(figure.get_figwidth() * 72 * width / (size * 0.5)))
            for chars in range(max_chars, 5, -1):
                artist.set_text(fill(text, chars))
                box = artist.get_window_extent(renderer)
                if box.width <= max_width and box.height <= max_height:
                    return
                if box.height > max_height:
                    break
        raise ValueError("Text does not fit in the chart layout.")

    @staticmethod
    def _set_date_ticks(axis, dates: list[date], frequency: str) -> None:
        unique = sorted(set(dates))
        indices = sorted({0, len(unique) // 2, len(unique) - 1})
        selected = [unique[index] for index in indices]
        axis.set_xticks(selected, MatplotlibChartRenderer._date_labels(selected, frequency))

    @staticmethod
    def _date_labels(selected: list[date], frequency: str) -> list[str]:
        if frequency == "annual":
            return [day.strftime("%Y") for day in selected]
        if frequency == "quarterly":
            return [f"Q{(day.month - 1) // 3 + 1} {day.year}" for day in selected]
        if frequency in ("weekly", "irregular") or len({(day.year, day.month) for day in selected}) < len(selected):
            return [day.strftime("%d %b\n%Y") for day in selected]
        return [day.strftime("%b %Y") for day in selected]

    @staticmethod
    def _date_frequency(series: MetricSeries) -> str:
        if (series.frequency == "quarterly" and "fred.stlouisfed.org" in series.source
                and all(item.observed_at.day == 1 and item.observed_at.month in (1, 4, 7, 10)
                        for item in series.observations)):
            return "quarterly"
        return "irregular" if series.frequency == "quarterly" else series.frequency

    @classmethod
    def _period_label(cls, series: MetricSeries, day: date) -> str:
        if cls._date_frequency(series) == "quarterly":
            return cls._date_labels([day], "quarterly")[0]
        return str(day)

    @staticmethod
    def _set_category_dates(axis, dates: list[date], frequency: str) -> None:
        indices = sorted({0, len(dates) // 2, len(dates) - 1})
        selected = [dates[index] for index in indices]
        axis.set_xticks(indices, MatplotlibChartRenderer._date_labels(selected, frequency))

    def _render_text_card(
        self, scene: ScriptScene, destination: Path, vertical: bool, accent: str,
    ) -> Path:
        figure = plt.figure(figsize=(6, 6 * 16 / 9) if vertical else (12, 6.75), dpi=160)
        figure.patch.set_facecolor("#0D1117")
        self._fit_text(figure, scene.title, (0.1, 0.88, 0.8, 0.15),
                       fontsize=24, color=accent, weight="bold")
        self._fit_text(figure, scene.narration, (0.1, 0.68, 0.8, 0.52),
                       fontsize=20, color="white")
        figure.savefig(destination, facecolor=figure.get_facecolor())
        plt.close(figure)
        return destination

    def _render_compact(
        self, dataset: DatasetSummary, scene: ScriptScene, destination: Path,
        accent: str, secondary: str,
    ) -> Path:
        if scene.chart_view == "comparison":
            keys = scene.comparison_metrics or [item.key for item in dataset.series[:4]]
            if len(keys) < 2:
                raise ValueError("A comparison scene requires at least two series.")
            by_key = {item.key: item for item in dataset.series}
            missing = [key for key in keys if key not in by_key]
            if missing:
                raise ValueError(f"Unknown comparison metrics: {', '.join(missing)}")
            full_series = [by_key[key] for key in keys]
        else:
            full_series = [self._select_series(dataset, scene)]

        selected = [self._window_series(item, scene) for item in full_series]
        reference = self._narrated_average(dataset, scene, full_series[0]) if len(selected) == 1 else None
        reference_period = ""
        if reference is not None:
            _, start, end, _ = reference
            reference_period = (f"{self._period_label(full_series[0], start)} to "
                                f"{self._period_label(full_series[0], end)}"
                                if self._date_frequency(full_series[0]) == "quarterly"
                                else f"{start:%Y-%m} to {end:%Y-%m}")
        callouts = self._narrated_callouts(dataset, scene, full_series[0]) if len(selected) == 1 else []
        columns = min(2, len(selected))
        rows = (len(selected) + columns - 1) // columns
        figure_size = (12, 9) if rows > 1 else (12, 6.5)
        figure, axes = plt.subplots(rows, columns, squeeze=False, figsize=figure_size, dpi=160)
        figure.patch.set_facecolor((13 / 255, 17 / 255, 23 / 255, 0.65))
        figure.suptitle(fill(scene.title, 52), color="white", fontsize=26, y=0.98)
        label_size = 24 if len(selected) == 1 else 21
        for index, axis in enumerate(axes.flat):
            axis.set_facecolor("none")
            if index >= len(selected):
                axis.axis("off")
                continue
            series = selected[index]
            dates = [item.observed_at for item in series.observations]
            values = [item.value for item in series.observations]
            color = accent if index % 2 == 0 else secondary
            axis.set_title(
                fill(f"{series.label} ({series.unit})", 38 if len(selected) == 1 else 22),
                color="white", fontsize=label_size,
            )
            if len(values) == 1:
                axis.axis("off")
                axis.text(0.5, 0.55, self._compact_value(values[0], series.unit),
                          transform=axis.transAxes, ha="center", va="center",
                          color=color, fontsize=34, fontweight="bold")
                axis.text(0.5, 0.25, self._period_label(series, dates[0]), transform=axis.transAxes,
                          ha="center", color="#C9D1D9", fontsize=label_size)
                if reference is not None:
                    average, _, _, precision = reference
                    axis.text(
                        0.5, 0.05, f"Average {reference_period}: {average:,.{precision}f}",
                        transform=axis.transAxes, ha="center", color="#FFD166", fontsize=label_size - 2,
                    )
            else:
                axis.plot(dates, values, color=color, linewidth=3)
                axis.scatter([dates[0], dates[-1]], [values[0], values[-1]],
                             color=secondary, s=60, zorder=5)
                for day, value, alignment in (
                    (dates[0], values[0], "left"), (dates[-1], values[-1], "right"),
                ):
                    axis.annotate(
                        self._compact_value(value, series.unit), (day, value),
                        xytext=(0, 9), textcoords="offset points", ha=alignment,
                        color="white", fontsize=label_size - 1, fontweight="bold",
                    )
                if reference is not None:
                    average, _, _, precision = reference
                    line = axis.axhline(average, color="#FFD166", linestyle="--", linewidth=2)
                    axis.legend(
                        handles=[line],
                        labels=[f"Average {reference_period}: {average:,.{precision}f}"],
                        loc="lower center", fontsize=label_size - 2, facecolor="#0D1117",
                        edgecolor="#58616B", labelcolor="white", framealpha=0.75,
                    )
                tick_dates = [dates[0], dates[-1]]
                if len(selected) == 1 and len(dates) > 2 and dates[0] != dates[-1]:
                    middle = dates[len(dates) // 2]
                    fraction = (middle - dates[0]).days / (dates[-1] - dates[0]).days
                    if 0.25 <= fraction <= 0.75:
                        tick_dates.insert(1, middle)
                if self._date_frequency(series) == "quarterly":
                    labels = self._date_labels(tick_dates, "quarterly")
                elif dates[0].year == dates[-1].year and dates[0].month == dates[-1].month:
                    date_format = "%d %b %Y"
                elif series.frequency == "annual":
                    date_format = "%Y"
                else:
                    date_format = "%b %Y"
                if self._date_frequency(series) != "quarterly":
                    labels = [day.strftime(date_format) for day in tick_dates]
                axis.set_xticks(tick_dates, labels)
                axis.yaxis.set_major_locator(MaxNLocator(nbins=4))
                axis.margins(x=0.12, y=0.25)
                axis.tick_params(colors="#C9D1D9", labelsize=label_size - 2)
                axis.yaxis.get_offset_text().set_color("#C9D1D9")
                axis.yaxis.get_offset_text().set_fontsize(label_size - 2)
                axis.grid(axis="y", color="#30363D", linewidth=0.8, alpha=0.8)
                for spine in axis.spines.values():
                    spine.set_color("#30363D")
        sources = list(dict.fromkeys(urlsplit(item.source).netloc or item.source for item in full_series))
        if callouts:
            figure.text(0.04, 0.095, fill(" | ".join(callouts), 64), color="#FFD166", fontsize=22)
        figure.text(0.04, 0.035, fill("Source: " + " | ".join(sources), 120),
                    color="#C9D1D9", fontsize=20)
        figure.subplots_adjust(left=0.09, right=0.97, bottom=0.23 if callouts else 0.17, top=0.79,
                               hspace=0.7, wspace=0.32)
        figure.savefig(destination, facecolor=figure.get_facecolor())
        plt.close(figure)
        return destination

    @staticmethod
    def _compact_value(value: float, unit: str) -> str:
        if unit == "USD":
            for threshold, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M")):
                if abs(value) >= threshold:
                    rounded = f"{abs(value) / threshold:,.3f}".rstrip("0").rstrip(".")
                    return f"~{'-' if value < 0 else ''}${rounded}{suffix}"
            return f"{'-' if value < 0 else ''}${abs(value):,.2f}"
        if unit == "%":
            return f"{value:,.2f}%"
        return f"{value:,.3f}".rstrip("0").rstrip(".")

    @staticmethod
    def _matching_precision(text: str, value: float) -> int | None:
        number = text.replace(",", "")
        precision = min(6, len(number.partition(".")[2]))
        if math.isfinite(value) and float(number) == float(f"{value:.{precision}f}"):
            return precision
        return None

    @classmethod
    def _narrated_callouts(
        cls, dataset: DatasetSummary, scene: ScriptScene, series: MetricSeries,
    ) -> list[str]:
        summary = next((item for item in dataset.metrics if item.series_key == series.key), None)
        if summary is None or (
            (scene.visual_start is not None and summary.latest_date < scene.visual_start)
            or (scene.visual_end is not None and summary.latest_date > scene.visual_end)
        ):
            return []
        text = scene.narration
        result = []
        metrics = (
            (r"\b(?:quarter\w*|qoq)\b", "Quarterly", summary.quarter_over_quarter_pct),
            (r"\b(?:year\w*|annual\w*|yoy)\b", "Year-over-year", summary.year_over_year_pct),
        )
        for match in _PERCENT_VALUE.finditer(text):
            candidates = []
            for pattern, label, value in metrics:
                if value is None:
                    continue
                number = match.group(1)
                precision = cls._matching_precision(
                    number, value if number.startswith(("+", "-")) else abs(value),
                )
                if precision is None:
                    continue
                distances = [
                    max(0, match.start() - marker.end(), marker.start() - match.end())
                    for marker in re.finditer(pattern, text, re.IGNORECASE)
                ]
                if distances and min(distances) <= 55:
                    candidates.append((min(distances), label, value, precision))
            candidates.sort()
            if candidates and (len(candidates) == 1 or candidates[0][0] < candidates[1][0]):
                _, label, value, precision = candidates[0]
                callout = f"{label} change: {value:+,.{precision}f}%"
                if callout not in result:
                    result.append(callout)
        anomaly = dataset.anomaly
        if anomaly is not None and anomaly.series_key == series.key and anomaly.latest_date == summary.latest_date:
            for match in _PERCENTILE_VALUE.finditer(text):
                precision = cls._matching_precision(match.group(1), anomaly.percentile * 100)
                if precision is not None:
                    result.append(
                        f"Change percentile: {anomaly.percentile * 100:,.{precision}f} "
                        f"({anomaly.baseline_count} prior)"
                    )
                    break
        return result

    @classmethod
    def _narrated_average(
        cls, dataset: DatasetSummary, scene: ScriptScene, series: MetricSeries,
    ) -> tuple[float, date, date, int] | None:
        summary = next((item for item in dataset.metrics if item.series_key == series.key), None)
        if summary is None or not series.observations or not math.isfinite(summary.average):
            return None
        for match in _AVERAGE_VALUE.finditer(scene.narration):
            precision = cls._matching_precision(match.group(1), summary.average)
            if precision is not None:
                if summary.observation_count != len(series.observations):
                    raise ValueError(f"Average observation count does not match series {series.key}.")
                mean = math.fsum(item.value for item in series.observations) / len(series.observations)
                if not math.isclose(mean, summary.average, rel_tol=1e-10, abs_tol=1e-9):
                    raise ValueError(f"Average does not match observations for series {series.key}.")
                dates = [item.observed_at for item in series.observations]
                return summary.average, min(dates), max(dates), precision
        return None

    @staticmethod
    def _window_series(series: MetricSeries, scene: ScriptScene, *, allow_empty: bool = False) -> MetricSeries:
        observations = [
            item for item in sorted(series.observations, key=lambda item: item.observed_at)
            if (scene.visual_start is None or item.observed_at >= scene.visual_start)
            and (scene.visual_end is None or item.observed_at <= scene.visual_end)
        ]
        if not observations and not allow_empty:
            raise ValueError(f"No observations for {series.key} in the scene's visual range.")
        return series.model_copy(update={"observations": observations})

    def _render_comparison(
        self, dataset: DatasetSummary, scene: ScriptScene, destination: Path,
        vertical: bool, accent: str, secondary: str,
    ) -> Path:
        keys = scene.comparison_metrics or [item.key for item in dataset.series[:4]]
        if len(keys) < 2:
            raise ValueError("A comparison scene requires at least two series.")
        by_key = {item.key: item for item in dataset.series}
        missing = [key for key in keys if key not in by_key]
        if missing:
            raise ValueError(f"Unknown comparison metrics: {', '.join(missing)}")
        series = [self._window_series(by_key[key], scene) for key in keys]
        columns = 1 if vertical else 2
        rows = (len(series) + columns - 1) // columns
        figure, axes = plt.subplots(
            rows, columns, squeeze=False, figsize=(6, 6 * 16 / 9) if vertical else (12, 6.75), dpi=160,
        )
        figure.patch.set_facecolor("#0D1117")
        self._fit_text(figure, scene.title, (0.08, 0.93, 0.84, 0.08),
                       fontsize=18, color="white", weight="bold")
        row_height = 0.62 / rows
        gap = 0.12 if columns > 1 else 0
        column_width = (0.74 - gap) / columns
        for index, axis in enumerate(axes.flat):
            axis.set_facecolor("#0D1117")
            if index >= len(series):
                axis.axis("off")
                continue
            item = series[index]
            row, column = divmod(index, columns)
            row_top = 0.82 - row * row_height
            header_height = min(0.055, row_height * 0.28)
            left = 0.17 + column * (column_width + gap)
            bottom = row_top - row_height + 0.04
            axis.set_position([left, bottom, column_width, row_height - header_height - 0.048])
            dates = [obs.observed_at for obs in item.observations]
            values = [obs.value for obs in item.observations]
            color = accent if index % 2 == 0 else secondary
            axis.plot(dates, values, color=color, linewidth=2)
            axis.scatter(dates[-1], values[-1], color=color, s=35)
            self._fit_text(figure, f"{item.label} ({item.unit})",
                           (left, row_top, column_width, header_height - 0.004),
                           fontsize=9, color="white")
            self._set_date_ticks(axis, dates, self._date_frequency(item))
            axis.yaxis.set_major_locator(MaxNLocator(nbins=3))
            axis.tick_params(colors="#C9D1D9", labelsize=7)
            axis.grid(axis="y", color="#30363D", alpha=0.8)
            for spine in axis.spines.values():
                spine.set_color("#30363D")
        sources = " | ".join(dict.fromkeys(item.source for item in series))
        self._fit_text(figure, f"Sources: {sources}", (0.08, 0.14, 0.84, 0.075),
                       fontsize=8, color="#C9D1D9")
        figure.savefig(destination, facecolor=figure.get_facecolor())
        plt.close(figure)
        return destination

    @staticmethod
    def _select_series(
        dataset: DatasetSummary,
        scene: ScriptScene,
    ) -> MetricSeries:
        if scene.metric_key is None:
            return dataset.series[0]
        for series in dataset.series:
            if series.key == scene.metric_key:
                return series
        raise ValueError(
            f"Scene '{scene.title}' references unknown metric "
            f"'{scene.metric_key}'."
        )

    @staticmethod
    def _format_value(value: float, unit: str) -> str:
        if unit == "USD":
            return f"${value:,.0f}"
        if unit == "%":
            return f"{value:.2f}%"
        if unit in ("people", "planets"):
            return f"{value:,.0f} {unit}"
        if unit == "USD per gallon":
            return f"{value:,.3f} {unit}"
        return f"{value:,.2f} {unit}"
