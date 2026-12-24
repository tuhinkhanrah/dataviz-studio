from pathlib import Path

from core.models import DatasetSummary, ScriptBlueprint, StoryContext


def run_metadata(directory: Path, niche: str) -> tuple[str, str]:
    blueprint = ScriptBlueprint.model_validate_json(
        (directory / "script_blueprint.json").read_text(encoding="utf-8")
    )
    if (directory / "story_context.json").exists():
        story = StoryContext.model_validate_json(
            (directory / "story_context.json").read_text(encoding="utf-8")
        )
        if story.niche != niche:
            raise ValueError("Saved run niche does not match the selected YouTube channel.")
        if story.niche == "science_space" and story.source_url.startswith("https://science.nasa.gov/"):
            sources = f"- NASA Science, {story.source_title or story.title}: {story.source_url}"
        else:
            sources = (
                f"- Wikipedia contributors, {story.source_title or story.title}: {story.source_url}\n"
                "Wikipedia content is available under CC BY-SA: "
                "https://creativecommons.org/licenses/by-sa/4.0/"
            )
    else:
        dataset = DatasetSummary.model_validate_json(
            (directory / "dataset_summary.json").read_text(encoding="utf-8")
        )
        if dataset.niche != niche:
            raise ValueError("Saved run niche does not match the selected YouTube channel.")
        sources = "\n".join(f"- {series.label}: {series.source}" for series in dataset.series)
    return blueprint.title, f"{blueprint.hook}\n\nSources:\n{sources}"
