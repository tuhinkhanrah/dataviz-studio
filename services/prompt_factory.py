import json
from pathlib import Path
from string import Template

from core.models import DatasetSummary, ScriptBlueprint, ScriptScene, StoryContext, VideoFormat
from core.niche_policy import behavior_for
from niches.food_content import FOOD_VISUAL_DIRECTION
from services.story_duration import story_word_bounds, validate_story_durations

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


class PromptFactory:
    @staticmethod
    def _render(name: str, **values: str) -> str:
        path = PROMPTS_DIR / f"{name}.md"
        try:
            template = Template(path.read_text(encoding="utf-8"))
            if not template.is_valid() or set(template.get_identifiers()) != set(values):
                raise ValueError("Template placeholders do not match the required inputs.")
            prompt = template.substitute(values).strip()
            if not prompt:
                raise ValueError("Prompt template is empty.")
            return prompt
        except (OSError, KeyError, ValueError) as error:
            raise ValueError(f"Invalid prompt template {path}: {error}") from error

    @staticmethod
    def build_continuity_visual_review_prompt(visual_direction: str) -> str:
        return PromptFactory._render("continuity_visual_review") + "\n" + visual_direction

    @staticmethod
    def build_continuity_source_review_prompt(source_and_script: str) -> str:
        return PromptFactory._render("continuity_source_review") + "\n" + source_and_script

    @staticmethod
    def build_scene_image_prompt(visual_direction: str) -> str:
        return PromptFactory._render("scene_image") + "\n" + visual_direction

    @staticmethod
    def build_data_wording_retry(error: str, *, omit_percentile: bool = False) -> str:
        prompt = PromptFactory._render("data_wording_retry", validation_error=error)
        if omit_percentile:
            prompt += "\n" + PromptFactory._render("data_wording_retry_no_percentile")
        return prompt

    @staticmethod
    def build_story_image_direction(story: StoryContext, scene: ScriptScene) -> str:
        return json.dumps({
            "subject": story.title, "region": story.region, "culture": story.culture,
            "narration_context": scene.narration, "visual_context": scene.visual_notes,
        }, ensure_ascii=True)

    @classmethod
    def _format_instructions(cls, kind: str, video_format: VideoFormat) -> str:
        if video_format == "short":
            return cls._render(f"{kind}_short")
        instructions = cls._render(f"{kind}_long")
        if video_format == "all":
            instructions += " " + cls._render(f"{kind}_highlight")
        return instructions

    @staticmethod
    def build_script_prompt(
        dataset: DatasetSummary, persona: str, video_format: VideoFormat = "all", *,
        include_anomaly_percentile: bool = True,
    ) -> str:
        signal = dataset.anomaly
        anomaly = signal.model_dump(mode="json") if signal is not None else None
        if signal is not None and anomaly is not None:
            if include_anomaly_percentile:
                anomaly["change_magnitude_percentile"] = round(signal.percentile * 100, 2)
            del anomaly["percentile"]
            frequency = next(
                (series.frequency for series in dataset.series if series.key == signal.series_key),
                None,
            )
            if frequency in ("monthly", "quarterly", "annual"):
                anomaly["is_12_month_high"] = anomaly.pop("is_52_week_high")
                anomaly["is_12_month_low"] = anomaly.pop("is_52_week_low")
        compact_dataset = {
            "niche": dataset.niche,
            "title": dataset.title,
            "source": dataset.source,
            "timeframe_years": dataset.timeframe_years,
            "anomaly": anomaly,
            "metrics": [
                metric.model_dump(mode="json")
                for metric in dataset.metrics
            ],
            "series": [
                {
                    "key": series.key,
                    "label": series.label,
                    "unit": series.unit,
                    "frequency": series.frequency,
                    "available_from": min(item.observed_at for item in series.observations).isoformat(),
                    "available_through": max(item.observed_at for item in series.observations).isoformat(),
                    "recent_observations": [
                        {
                            **observation.model_dump(mode="json"),
                            **({"reporting_quarter": (
                                f"Q{(observation.observed_at.month - 1) // 3 + 1} "
                                f"{observation.observed_at.year}"
                            )} if series.frequency == "quarterly"
                                  and "fred.stlouisfed.org" in series.source
                                  and observation.observed_at.day == 1
                                  and observation.observed_at.month in (1, 4, 7, 10) else {}),
                        }
                        for observation in series.observations[-8:]
                    ],
                    "source": series.source,
                }
                for series in dataset.series
            ],
        }
        return PromptFactory._render(
            "data_script", persona=persona, title=dataset.title,
            recent_titles=json.dumps(dataset.recent_titles, ensure_ascii=True),
            format_instructions=(
                PromptFactory._format_instructions("data", video_format) + " "
                + PromptFactory._render("subscription", niche=dataset.niche)
            ),
            dataset=json.dumps(compact_dataset, indent=2, ensure_ascii=True),
        )

    @staticmethod
    def build_short_rewrite_prompt(blueprint: ScriptBlueprint, duration: float) -> str:
        scenes = [
            {"title": scene.title, "narration": scene.narration, "visual_notes": scene.visual_notes}
            for scene in blueprint.scenes
        ]
        return PromptFactory._render(
            "data_short_rewrite", duration=f"{duration:.1f}",
            scenes=json.dumps(scenes, ensure_ascii=True),
        )

    @staticmethod
    def build_story_duration_feedback(
        words: int, measured_seconds: float, target_words: int, target_seconds: float,
    ) -> str:
        return PromptFactory._render(
            "story_duration_feedback", words=str(words), measured_seconds=f"{measured_seconds:.2f}",
            target_words=str(target_words), target_seconds=f"{target_seconds:.1f}",
        )

    @staticmethod
    def build_story_word_count_feedback(
        words: int, minimum: int, maximum: int, preferred_minimum: int, preferred_maximum: int,
    ) -> str:
        return PromptFactory._render(
            "story_word_count_feedback", words=str(words), minimum=str(minimum), maximum=str(maximum),
            preferred_minimum=str(preferred_minimum), preferred_maximum=str(preferred_maximum),
        )

    @staticmethod
    def build_story_prompt(
        story: StoryContext, persona: str, video_format: VideoFormat, *,
        short_duration: int | None = None, long_duration: int | None = None,
        estimated_short_words: int | None = None,
        time_lapse: bool = False,
    ) -> str:
        validate_story_durations(video_format, short_duration, long_duration)
        target = short_duration if video_format == "short" else long_duration
        if estimated_short_words is not None:
            if video_format != "short" or estimated_short_words < 1:
                raise ValueError("A positive measured word target requires a Short.")
            instructions = PromptFactory._render(
                "story_duration_retry", words=str(estimated_short_words),
                scene_instructions=(
                    "Create 5 to 6 scenes." if short_duration is None
                    else "Choose as many scenes as the supported story needs."
                ),
            )
        elif target is not None:
            minimum, maximum = story_word_bounds(target, short=video_format == "short")
            instructions = PromptFactory._render(
                "story_duration", seconds=str(target), min_words=str(minimum), max_words=str(maximum),
            )
        elif story.length_profile == "source_based" and video_format != "short":
            instructions = PromptFactory._render("story_source_based_long")
        else:
            instructions = PromptFactory._render("story_short" if video_format == "short" else "story_long")
        if behavior_for(story.niche) == "city_timeline":
            instructions = instructions.replace("Create 5 to 6 scenes", "Create 8 to 12 scenes")
            instructions += " " + PromptFactory._render("city_time_machine_story")
        if time_lapse:
            instructions += " " + PromptFactory._render("story_time_lapse")
        if video_format == "all":
            if short_duration is None:
                instructions += " " + PromptFactory._render("story_highlight")
            else:
                minimum, maximum = story_word_bounds(short_duration, short=True)
                instructions += " " + PromptFactory._render(
                    "story_duration_highlight", seconds=str(short_duration),
                    min_words=str(minimum), max_words=str(maximum),
                )
        instructions += " " + PromptFactory._render("subscription", niche=story.niche)
        metadata = {"region": story.region, "culture": story.culture}
        if story.decade is not None:
            metadata["decade"] = str(story.decade)
        if story.source_title is not None:
            metadata["source_title"] = story.source_title
        template = ("nostalgia_story" if behavior_for(story.niche) == "nostalgia" else
                    "nature_story" if story.story_kind == "nature" else "story_script")
        return PromptFactory._render(
            template, persona=persona,
            format_instructions=instructions,
            guidance=story.guidance or "", recent_titles=json.dumps(story.recent_titles),
            topic_metadata=json.dumps(metadata),
            title=story.title, source_url=story.source_url, source_text=story.source_text,
        )

    @staticmethod
    def build_data_visual_prompt(dataset: DatasetSummary, scene: ScriptScene) -> str:
        return PromptFactory._render(
            "data_visual", topic=dataset.title, scene=scene.title,
            visual_context=scene.visual_notes or scene.title,
        )

    @staticmethod
    def add_chart_overlay_direction(prompt: str, position: str) -> str:
        return prompt + " " + PromptFactory._render("data_chart_overlay_visual", position=position)

    @staticmethod
    def chart_series_keys(dataset: DatasetSummary, scene: ScriptScene) -> list[str]:
        if scene.metric_key is None and scene.chart_view != "comparison":
            return []
        if scene.chart_view == "comparison":
            return scene.comparison_metrics or [item.key for item in dataset.series[:4]]
        if scene.metric_key is None:
            raise ValueError("A series chart requires a selected metric.")
        keys = [scene.metric_key]
        if dataset.chart_style in ("bar_comparison", "dual_axis"):
            primary = next(item for item in dataset.series if item.key == scene.metric_key)
            other = next((
                item for item in dataset.series
                if item.key != primary.key
                and (dataset.chart_style == "dual_axis" or item.unit == primary.unit)
            ), None)
            if other is not None and any(
                (scene.visual_start is None or obs.observed_at >= scene.visual_start)
                and (scene.visual_end is None or obs.observed_at <= scene.visual_end)
                for obs in other.observations
            ):
                keys = [*keys, other.key]
        return keys

    @staticmethod
    def build_data_chart_visual_prompt(dataset: DatasetSummary, scene: ScriptScene) -> str:
        keys = PromptFactory.chart_series_keys(dataset, scene)
        if not keys:
            return PromptFactory.build_data_visual_prompt(dataset, scene)
        selected = []
        for series in dataset.series:
            if series.key not in keys:
                continue
            observations = [
                item for item in sorted(series.observations, key=lambda item: item.observed_at)
                if (scene.visual_start is None or item.observed_at >= scene.visual_start)
                and (scene.visual_end is None or item.observed_at <= scene.visual_end)
            ]
            if len(observations) > 80:
                observations = [observations[i * (len(observations) - 1) // 79] for i in range(80)]
            selected.append({
                "label": series.label, "unit": series.unit, "source": series.source,
                "observations": [item.model_dump(mode="json") for item in observations],
            })
        return PromptFactory._render(
            "data_chart_visual", topic=dataset.title, scene=scene.title,
            visual_context=scene.visual_notes or scene.title,
            chart_style="comparison panels" if scene.chart_view == "comparison" else dataset.chart_style,
            chart_data=json.dumps(selected, ensure_ascii=True),
        )

    @staticmethod
    def build_chart_cue_prompt(dataset: DatasetSummary, scenes: list[dict[str, object]]) -> str:
        return PromptFactory._render(
            "data_chart_cues", dataset_title=dataset.title,
            series=json.dumps([
                {"key": item.key, "label": item.label, "unit": item.unit}
                for item in dataset.series
            ], ensure_ascii=True),
            scenes=json.dumps(scenes, ensure_ascii=True),
        )

    @staticmethod
    def build_native_video_prompt(visual: str, narration: str) -> str:
        return PromptFactory._render("native_video", visual=visual, narration=narration)

    @staticmethod
    def build_storyboard_characters_prompt(blueprint: ScriptBlueprint) -> str:
        scenes = [
            {"index": index, "title": scene.title, "narration": scene.narration,
             "visual_notes": scene.visual_notes}
            for index, scene in enumerate(blueprint.scenes)
        ]
        return PromptFactory._render("storyboard_characters", scenes=json.dumps(scenes))

    @staticmethod
    def build_video_continuation_prompt(prompt: str) -> str:
        return PromptFactory._render("video_continuation") + " " + prompt

    @staticmethod
    def build_video_reference_prompt(prompt: str) -> str:
        return PromptFactory._render("video_reference") + " " + prompt

    @staticmethod
    def build_story_visual_prompt(story: StoryContext, scene: ScriptScene) -> str:
        if story.story_kind == "nature":
            return PromptFactory._render(
                "nature_visual", topic=story.title, visual_context=scene.visual_notes,
            )
        prompt = PromptFactory._render("story_visual", visual_context=scene.visual_notes)
        if behavior_for(story.niche) == "food_history":
            prompt += " " + FOOD_VISUAL_DIRECTION
        return prompt
