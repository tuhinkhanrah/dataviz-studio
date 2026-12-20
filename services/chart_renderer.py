from pathlib import Path
from textwrap import fill

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from core.interfaces import ChartRenderer as ChartRendererInterface
from core.models import DatasetSummary, MetricSeries, ScriptScene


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
    ) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        accent, secondary = self._colors.get(dataset.niche, ("#00E5FF", "#FF4081"))
        if dataset.palette_index % 2:
            accent, secondary = secondary, accent
        if scene.chart_view == "comparison":
            return self._render_comparison(dataset, scene, destination, vertical, accent, secondary)
        series = self._window_series(self._select_series(dataset, scene), scene)
        figure_size = (6, 10) if vertical else (12, 6.75)
        figure, axis = plt.subplots(figsize=figure_size, dpi=160)
        figure.patch.set_facecolor("#0D1117")
        axis.set_facecolor("#0D1117")

        dates = [observation.observed_at for observation in series.observations]
        values = np.asarray(
            [observation.value for observation in series.observations],
            dtype="float64",
        )
        source_text = f"{series.label}  |  Source: {series.source}"
        y_axis_label = f"{series.label} ({series.unit})"
        if dataset.chart_style == "stat_card":
            axis.axis("off")
            axis.text(
                0.5, 0.6, self._format_value(float(values[-1]), series.unit),
                transform=axis.transAxes, ha="center", va="center",
                color=accent, fontsize=32, fontweight="bold",
            )
            axis.text(
                0.5, 0.4, f"Last shown: {dates[-1]}",
                transform=axis.transAxes, ha="center", color="#C9D1D9", fontsize=12,
            )
        elif dataset.chart_style == "bar_comparison":
            other = next(
                (item for item in dataset.series
                 if item.key != series.key and item.unit == series.unit),
                None,
            )
            if other is None:
                axis.bar([day.isoformat() for day in dates[-6:]], values[-6:], color=accent)
                axis.tick_params(axis="x", labelrotation=30)
            else:
                other = self._window_series(other, scene, allow_empty=True)
            if other is not None and other.observations:
                latest = max(other.observations, key=lambda item: item.observed_at)
                axis.bar(
                    [
                        f"{fill(series.label, 20)}\n{dates[-1]}",
                        f"{fill(other.label, 20)}\n{latest.observed_at}",
                    ],
                    [float(values[-1]), latest.value],
                    color=[accent, secondary],
                )
                y_axis_label = series.unit
                source_text += f"  |  {other.label}: {other.source}"
            elif other is not None:
                axis.bar([day.isoformat() for day in dates[-6:]], values[-6:], color=accent)
                axis.tick_params(axis="x", labelrotation=30)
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
                    secondary_axis.set_ylabel(f"{other.label} ({other.unit})", color=secondary)
                    secondary_axis.tick_params(colors=secondary)
                    source_text += f"  |  {other.label}: {other.source}"
            else:
                axis.fill_between(dates, values, np.nanmin(values), color=accent, alpha=0.12)
            axis.scatter(dates[-1], values[-1], color=secondary, s=90, zorder=5)
            axis.annotate(
                self._format_value(float(values[-1]), series.unit),
                (dates[-1], values[-1]),
                xytext=(10, 10),
                textcoords="offset points",
                color=secondary,
                fontsize=12,
                fontweight="bold",
            )
        axis.set_title(scene.title, color="white", fontsize=20, loc="left", pad=20)
        axis.set_ylabel(y_axis_label, color=accent)
        axis.tick_params(colors="#C9D1D9", labelsize=9)
        axis.grid(axis="y", color="#30363D", linewidth=0.8, alpha=0.8)
        for spine in axis.spines.values():
            spine.set_color("#30363D")
        figure.text(
            0.06,
            0.04,
            source_text,
            color="#8B949E",
            fontsize=8,
        )
        figure.tight_layout(rect=(0.04, 0.08, 0.98, 0.96))
        figure.savefig(destination, facecolor=figure.get_facecolor())
        plt.close(figure)
        return destination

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
            rows, columns, squeeze=False, figsize=(6, 10) if vertical else (12, 6.75), dpi=160,
        )
        figure.patch.set_facecolor("#0D1117")
        figure.suptitle(scene.title, color="white", fontsize=16)
        for index, axis in enumerate(axes.flat):
            axis.set_facecolor("#0D1117")
            if index >= len(series):
                axis.axis("off")
                continue
            item = series[index]
            dates = [obs.observed_at for obs in item.observations]
            values = [obs.value for obs in item.observations]
            color = accent if index % 2 == 0 else secondary
            axis.plot(dates, values, color=color, linewidth=2)
            axis.scatter(dates[-1], values[-1], color=color, s=35)
            axis.set_title(fill(item.label, 32), color="white", fontsize=10)
            axis.set_ylabel(item.unit, color=color, fontsize=9)
            axis.tick_params(colors="#C9D1D9", labelsize=7)
            axis.grid(axis="y", color="#30363D", alpha=0.8)
            for spine in axis.spines.values():
                spine.set_color("#30363D")
        sources = " | ".join(f"{item.label}: {item.source}" for item in series)
        figure.text(0.04, 0.02, fill(sources, 150 if not vertical else 70), color="#8B949E", fontsize=6)
        figure.tight_layout(rect=(0.03, 0.10, 0.97, 0.94))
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
        return f"{value:,.2f} {unit}"
