import json
import os
import tempfile
from pathlib import Path
from typing import Any, Literal

from google import genai
from google.genai import types
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from config.settings import Settings
from core.models import ScriptBlueprint
from services.gemini_schema import response_schema
from services.prompt_factory import PromptFactory


class VisualEntity(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    description: str = Field(min_length=1, max_length=1000)

    @field_validator("description")
    @classmethod
    def description_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Visual entity description must not be blank.")
        return value


class ContinuityScene(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scene_index: int = Field(ge=0, strict=True)
    action: str = Field(min_length=1, max_length=1000)
    setting: str = Field(min_length=1, max_length=1000)
    lighting: str = Field(min_length=1, max_length=1000)
    camera: str = Field(min_length=1, max_length=1000)
    entities: list[str] = Field(max_length=20)
    reference_mode: Literal["continue", "reset"]

    @field_validator("action", "setting", "lighting", "camera")
    @classmethod
    def direction_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Visual direction must not be blank.")
        return value


class ContinuitySheet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    visual_style: str = Field(min_length=1, max_length=2000)
    entities: list[VisualEntity] = Field(max_length=20)
    scenes: list[ContinuityScene] = Field(min_length=1, max_length=30)

    @model_validator(mode="after")
    def validate_references(self) -> "ContinuitySheet":
        if not self.visual_style.strip():
            raise ValueError("Visual style must not be blank.")
        ids = [entity.id for entity in self.entities]
        if len(set(ids)) != len(ids):
            raise ValueError("Visual entity IDs must be unique.")
        if [scene.scene_index for scene in self.scenes] != list(range(len(self.scenes))):
            raise ValueError("Continuity scenes must be ordered and contiguous.")
        if self.scenes[0].reference_mode != "reset":
            raise ValueError("The first continuity scene must reset its reference.")
        for scene in self.scenes:
            if len(set(scene.entities)) != len(scene.entities) or not set(scene.entities) <= set(ids):
                raise ValueError("Continuity scene has unknown or duplicate entities.")
        return self

    def visual_prompts(self, prompts: list[str]) -> list[str]:
        if len(prompts) != len(self.scenes):
            raise ValueError("Continuity sheet must have one scene per visual prompt.")
        descriptions = {entity.id: entity.description for entity in self.entities}
        result = []
        for prompt, scene in zip(prompts, self.scenes):
            entities = "; ".join(descriptions[entity] for entity in scene.entities) or "None specified"
            result.append(
                f"{prompt}\n\nContinuity direction for this scene:\n"
                f"Visual style: {self.visual_style}\n"
                f"Subjects: {entities}\n"
                f"Action: {scene.action}\nSetting: {scene.setting}\n"
                f"Lighting: {scene.lighting}\nCamera: {scene.camera}"
            )
        return result


def prepare_continuity_sheet(
    settings: Settings, blueprint: ScriptBlueprint, output_dir: Path, *, client: Any | None = None,
) -> ContinuitySheet:
    path = output_dir / "continuity_sheet.json"
    pending = output_dir / "continuity_sheet.pending"
    if pending.exists():
        raise ValueError(f"Continuity planning may have been billed; inspect {pending} before retrying.")
    script = blueprint.model_dump(mode="json")
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(saved, dict) or saved.get("blueprint") != script:
            raise ValueError("Saved continuity sheet does not match the script.")
        if "sheet" not in saved:
            raise ValueError("Saved continuity sheet is incomplete.")
        sheet = ContinuitySheet.model_validate(saved["sheet"])
    else:
        if (output_dir / "continuous_visuals").exists():
            raise ValueError("Cannot resume continuous video without its saved continuity sheet.")
        output_dir.mkdir(parents=True, exist_ok=True)
        prompt = PromptFactory._render("continuity_sheet", blueprint=json.dumps(script, ensure_ascii=True))
        client = client or genai.Client(api_key=settings.require_gemini_api_key())
        pending.touch(exist_ok=False)
        response = client.models.generate_content(
            model=settings.gemini_model, contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=response_schema(ContinuitySheet),
            ),
        )
        parsed = getattr(response, "parsed", None)
        if parsed is not None:
            sheet = ContinuitySheet.model_validate(parsed)
        else:
            text = getattr(response, "text", None)
            if not text:
                raise ValueError("Gemini returned an empty continuity sheet.")
            sheet = ContinuitySheet.model_validate_json(text)
        if len(sheet.scenes) != len(blueprint.scenes):
            raise ValueError("Continuity sheet must have one scene per script scene.")
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output_dir, delete=False) as file:
                temporary = Path(file.name)
                json.dump({"blueprint": script, "sheet": sheet.model_dump(mode="json")}, file, indent=2)
                file.flush()
                os.fsync(file.fileno())
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        pending.unlink()
    if len(sheet.scenes) != len(blueprint.scenes):
        raise ValueError("Continuity sheet must have one scene per script scene.")
    return sheet
