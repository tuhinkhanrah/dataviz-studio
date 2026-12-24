import json
from datetime import datetime, timezone
from pathlib import Path

from google import genai
from google.genai import types
from pydantic import BaseModel, ConfigDict, Field, model_validator

from config.settings import Settings
from core.models import ScriptBlueprint
from core.niche_policy import behavior_for
from niches.food_content import validate_food_blueprint
from niches.story_niche import StoryNiche
from niches.story_rotation import StoryRotation
from services.gemini_schema import response_schema
from services.prompt_factory import PromptFactory
from services.script_generator import GeminiScriptGenerator
from services.storyboard import CharacterReference, CharacterSheet, StoryboardPlan, StoryboardRenderer, prepare


class PlannedCharacter(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z][a-z0-9_-]{0,63}$")
    description: str = Field(min_length=1, max_length=2000)
    scene_indices: list[int] = Field(min_length=1)


class CharacterRoster(BaseModel):
    model_config = ConfigDict(extra="forbid")

    characters: list[PlannedCharacter] = Field(max_length=2)

    @model_validator(mode="after")
    def unique_characters(self) -> "CharacterRoster":
        ids = [character.id for character in self.characters]
        if len(set(ids)) != len(ids):
            raise ValueError("Character IDs must be unique.")
        return self


def plan_characters(blueprint: ScriptBlueprint, settings: Settings, client=None) -> CharacterRoster:
    client = client or genai.Client(api_key=settings.require_gemini_api_key())
    response = client.models.generate_content(
        model=settings.gemini_model,
        contents=PromptFactory.build_storyboard_characters_prompt(blueprint),
        config=types.GenerateContentConfig(
            response_mime_type="application/json", response_schema=response_schema(CharacterRoster),
        ),
    )
    parsed = getattr(response, "parsed", None)
    roster = CharacterRoster.model_validate(parsed) if parsed is not None else CharacterRoster.model_validate_json(response.text)
    for character in roster.characters:
        if (not character.description.strip() or len(set(character.scene_indices)) != len(character.scene_indices)
                or any(index < 0 or index >= len(blueprint.scenes) for index in character.scene_indices)):
            raise ValueError("Character planner returned invalid descriptions or scene indices.")
    return roster


class AutomatedStoryboardPipeline:
    def __init__(self, niche: StoryNiche, settings: Settings, *, writer=None, client=None,
                 audio=None, assembler=None, renderer=None):
        self.niche = niche
        self.settings = settings
        self.writer = writer
        self.client = client
        self.audio = audio
        self.assembler = assembler
        self.renderer = renderer or StoryboardRenderer(settings, assembler=assembler)

    def run(
        self, *, max_video_clips: int, max_character_images: int = 0,
        allow_character_images: bool = False,
    ) -> dict[str, Path]:
        if max_video_clips < 1:
            raise ValueError("A positive video clip limit is required.")
        if not allow_character_images or max_character_images < 1:
            raise ValueError("Automated storyboards require paid-character-images permission and a positive limit.")
        if self.settings.video_provider != "gemini" or self.settings.gemini_video_model != "gemini-omni-1.2-flash":
            raise ValueError("Automated character references require Gemini Omni 1.2 Flash.")
        rotation = StoryRotation(self.settings.state_dir, self.niche.name)
        with rotation.locked():
            topic, researched = self.niche.research_topic(rotation, self.niche.category_topic_ids(None))
            story = researched.model_copy(update={
                "recent_titles": [entry.title for entry in rotation.history.entries[-5:]],
            })
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            run = Path(self.settings.output_base_dir) / self.niche.name / timestamp
            run.mkdir(parents=True, exist_ok=False)
            (run / "story_context.json").write_text(story.model_dump_json(indent=2), encoding="utf-8")
            pending = run / "script.pending"
            pending.touch(exist_ok=False)
            blueprint = (self.writer or GeminiScriptGenerator(self.settings)).generate_story(story, self.niche.persona, "long")
            if any(not scene.visual_notes.strip() for scene in blueprint.scenes):
                raise ValueError("Each story scene must describe its visual.")
            if behavior_for(self.niche.name) == "food_history":
                validate_food_blueprint(blueprint)
            script = run / "script_blueprint.json"
            script.write_text(blueprint.model_dump_json(indent=2), encoding="utf-8")
            pending.unlink()
            pending = run / "characters.pending"
            pending.touch(exist_ok=False)
            roster = plan_characters(blueprint, self.settings, self.client)
            (run / "character_roster.json").write_text(roster.model_dump_json(indent=2), encoding="utf-8")
            pending.unlink()
            sheet_path = run / "characters.json"
            sheet_path.write_text('{"characters":[]}', encoding="utf-8")
            output = run
            plan_path = prepare(script, sheet_path, output, self.niche.name, self.settings,
                                audio_engine=self.audio, assembler=self.assembler, existing_output=True)
            plan = StoryboardPlan.model_validate_json(plan_path.read_text(encoding="utf-8"))
            if len(plan.shots) > max_video_clips:
                raise ValueError(
                    f"Storyboard needs {len(plan.shots)} video clips; "
                    f"the total exceeds max_video_clips={max_video_clips}."
                )
            if len(roster.characters) > max_character_images:
                raise ValueError(
                    f"Storyboard needs {len(roster.characters)} character images; "
                    f"the total exceeds max_character_images={max_character_images}."
                )
            for shot in plan.shots:
                if round(shot.end * self.settings.video_fps) <= round(shot.start * self.settings.video_fps):
                    raise ValueError("A storyboard shot is shorter than one video frame.")
            characters = [CharacterReference(id=item.id, description=item.description)
                          for item in roster.characters]
            data = plan.model_dump(mode="json")
            data["characters"] = CharacterSheet(characters=characters).model_dump(mode="json")
            for shot in data["shots"]:
                shot["characters"] = [item.id for item in roster.characters if shot["scene_index"] in item.scene_indices]
            plan = StoryboardPlan.model_validate(data)
            plan_path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
            (output / "characters.json").write_text(plan.characters.model_dump_json(indent=2), encoding="utf-8")
            (output / "run_metadata.json").write_text(json.dumps({
                "video_format": "long", "audio_mode": "tts", "storyboard": True,
                "video_clips": len(plan.shots), "tts_voice": plan.voice,
            }, indent=2), encoding="utf-8")
            outputs = self.renderer.render(
                output, max_videos=max_video_clips, allow_video=True,
                max_character_images=max_character_images, allow_character_images=allow_character_images,
            )
            rotation.record(topic, blueprint.title)
            return outputs
