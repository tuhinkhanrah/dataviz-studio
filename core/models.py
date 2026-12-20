from datetime import date, datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


Frequency = Literal["weekly", "monthly", "quarterly", "annual", "irregular"]
VideoFormat = Literal["all", "long", "short"]
ChartMode = Literal["chart-only", "split", "ai-generated", "timed-overlay"]
ChartStyle = Literal["line", "bar_comparison", "dual_axis", "stat_card"]


class Topic(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    title: str
    angle: str
    datasets: tuple[str, ...]
    companies: tuple[str, ...] = ()
    timeframe_years: int | None = Field(default=None, gt=0)
    base_id: str | None = None


class AnomalySignal(BaseModel):
    series_key: str
    latest_date: date
    previous_date: date
    latest_value: float
    previous_value: float
    change: float
    change_unit: Literal["percent", "percentage points"]
    percentile: float = Field(ge=0, le=1)
    baseline_count: int = Field(ge=3)
    is_52_week_high: bool | None = None
    is_52_week_low: bool | None = None


class Observation(BaseModel):
    model_config = ConfigDict(frozen=True)

    observed_at: date
    value: float = Field(allow_inf_nan=False)
    period_start: date | None = None
    form: str | None = None
    filed_at: date | None = None


class MetricSeries(BaseModel):
    key: str
    label: str
    unit: str
    frequency: Frequency
    observations: list[Observation]
    source: str


class MetricSummary(BaseModel):
    series_key: str
    label: str
    unit: str
    latest_value: float
    latest_date: date
    minimum: float
    maximum: float
    average: float
    observation_count: int
    quarter_over_quarter_pct: float | None = None
    year_over_year_pct: float | None = None


class DatasetSummary(BaseModel):
    niche: str
    title: str
    source: str
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    series: list[MetricSeries]
    metrics: list[MetricSummary]
    topic_id: str | None = None
    recent_titles: list[str] = Field(default_factory=list)
    chart_style: ChartStyle = "line"
    palette_index: int = 0
    timeframe_years: int | None = Field(default=None, gt=0)
    anomaly: AnomalySignal | None = None


class ScriptScene(BaseModel):
    title: str = Field(min_length=1, max_length=120)
    narration: str = Field(min_length=1)
    metric_key: str | None = None
    visual_notes: str = ""
    impact_score: float = Field(default=5.0, ge=0, le=10)
    is_short_highlight: bool = False
    chart_view: Literal["series", "comparison"] = "series"
    comparison_metrics: list[str] = Field(default_factory=list, max_length=4)
    visual_start: date | None = None
    visual_end: date | None = None

    @model_validator(mode="after")
    def validate_visual_range(self) -> "ScriptScene":
        if self.visual_start and self.visual_end and self.visual_start > self.visual_end:
            raise ValueError("Visual start must not be after visual end.")
        if len(set(self.comparison_metrics)) != len(self.comparison_metrics):
            raise ValueError("Comparison metrics must be distinct.")
        return self


class ScriptBlueprint(BaseModel):
    title: str = Field(min_length=1, max_length=120)
    hook: str = Field(min_length=1)
    scenes: list[ScriptScene] = Field(min_length=1, max_length=30)

    @property
    def short_scene_index(self) -> int:
        for index, scene in enumerate(self.scenes):
            if scene.is_short_highlight:
                return index
        return max(
            range(len(self.scenes)),
            key=lambda index: self.scenes[index].impact_score,
        )


class ChartCue(BaseModel):
    scene_index: int = Field(ge=0, strict=True)
    start_sentence: int = Field(ge=0, strict=True)
    end_sentence: int = Field(ge=0, strict=True)
    position: Literal["top", "center", "bottom"]


class StoryContext(BaseModel):
    niche: str
    topic_id: str
    title: str
    source_url: str
    source_text: str
    source_title: str | None = None
    recent_titles: list[str] = Field(default_factory=list)
    guidance: str | None = None
    wikidata_id: str | None = None
    country_ids: list[str] = Field(default_factory=list)
    region: str | None = None
    decade: int | None = None
    culture: str | None = None
    length_profile: Literal["standard", "source_based"] = "standard"
    story_kind: Literal["general", "nature"] = "general"
