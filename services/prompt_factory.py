import json
from pathlib import Path
from string import Template

from core.models import DatasetSummary, ScriptBlueprint, ScriptScene, StoryContext, VideoFormat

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
        dataset: DatasetSummary, persona: str, video_format: VideoFormat = "all"
    ) -> str:
        compact_dataset = {
            "niche": dataset.niche,
            "title": dataset.title,
            "source": dataset.source,
            "timeframe_years": dataset.timeframe_years,
            "anomaly": dataset.anomaly.model_dump(mode="json") if dataset.anomaly else None,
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
                        observation.model_dump(mode="json")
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
            format_instructions=PromptFactory._format_instructions("data", video_format),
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
    def build_story_prompt(story: StoryContext, persona: str, video_format: VideoFormat) -> str:
        if story.length_profile == "source_based" and video_format != "short":
            instructions = PromptFactory._render("story_source_based_long")
            if video_format == "all":
                instructions += " " + PromptFactory._render("story_highlight")
        else:
            instructions = PromptFactory._format_instructions("story", video_format)
        metadata = {"region": story.region, "culture": story.culture}
        if story.decade is not None:
            metadata["decade"] = str(story.decade)
        if story.source_title is not None:
            metadata["source_title"] = story.source_title
        template = ("nostalgia_story" if story.niche == "nostalgia" else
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
    def build_native_video_prompt(visual: str, narration: str) -> str:
        return PromptFactory._render("native_video", visual=visual, narration=narration)

    @staticmethod
    def build_story_visual_prompt(story: StoryContext, scene: ScriptScene) -> str:
        if story.story_kind == "nature":
            return PromptFactory._render(
                "nature_visual", topic=story.title, visual_context=scene.visual_notes,
            )
        return PromptFactory._render("story_visual", visual_context=scene.visual_notes)
