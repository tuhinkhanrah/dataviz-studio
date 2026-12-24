import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Literal

from google import genai
from google.genai import types
from pydantic import BaseModel, ConfigDict, Field, model_validator

from config.settings import Settings
from core.models import DatasetSummary, ScriptBlueprint, StoryContext
from services.gemini_schema import response_schema
from services.paid_request import PaidRequestGuard
from services.prompt_factory import PromptFactory


class ContinuityVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verdict: Literal["pass", "fail", "uncertain"]
    issues: list[str] = Field(max_length=10)

    @model_validator(mode="after")
    def valid_issues(self) -> "ContinuityVerdict":
        if any(not issue.strip() or len(issue) > 1000 for issue in self.issues):
            raise ValueError("Continuity review issues must be nonblank and concise.")
        if self.verdict != "pass" and not self.issues:
            raise ValueError("A failed or uncertain continuity review must explain why.")
        if self.verdict == "pass" and self.issues:
            raise ValueError("A passing continuity review cannot contain issues.")
        return self


class ContinuityReviewer:
    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self.settings = settings
        self.client = client

    @staticmethod
    def reject_saved_failure(report: Path) -> None:
        if not report.exists():
            return
        saved = json.loads(report.read_text(encoding="utf-8"))
        if not isinstance(saved, dict):
            raise ValueError(f"Invalid saved continuity review: {report}.")
        verdict = ContinuityVerdict.model_validate(saved.get("review"))
        if verdict.verdict != "pass":
            raise ValueError(f"Continuity review is {verdict.verdict}; inspect {report} before proceeding.")

    def review(
        self, clip: Path, prompt: str, start_frame: Path, end_frame: Path,
        reference: Path | None = None,
    ) -> None:
        frames = [("Start of segment", start_frame), ("End of segment", end_frame)]
        if reference is not None:
            frames.insert(0, ("Prior continuity reference", reference))
        review_prompt = PromptFactory.build_continuity_visual_review_prompt(prompt)
        fingerprint = hashlib.sha256()
        with clip.open("rb") as file:
            clip_digest = hashlib.file_digest(file, "sha256").digest()
        for data in (
            self.settings.gemini_model.encode(), review_prompt.encode(), clip_digest,
            *(data for label, path in frames for data in (label.encode(), path.read_bytes())),
        ):
            fingerprint.update(len(data).to_bytes(8, "big"))
            fingerprint.update(data)
        digest = fingerprint.hexdigest()
        contents: list[str | types.Part] = [review_prompt]
        for label, path in frames:
            contents.extend([label, types.Part.from_bytes(data=path.read_bytes(), mime_type="image/jpeg")])
        self._review(
            clip.with_suffix(".qa.json"), clip.with_suffix(".qa.pending"), digest, contents,
        )

    @staticmethod
    def check_source_review(output_dir: Path) -> None:
        PaidRequestGuard(output_dir / "source_fact_review.pending").ensure_clear()
        ContinuityReviewer.reject_saved_failure(output_dir / "source_fact_review.json")

    def review_facts(
        self, source: DatasetSummary | StoryContext, blueprint: ScriptBlueprint, output_dir: Path,
    ) -> None:
        data = json.dumps({
            "source": source.model_dump(mode="json"),
            "script": blueprint.model_dump(mode="json"),
        }, ensure_ascii=True, sort_keys=True)
        prompt = PromptFactory.build_continuity_source_review_prompt(data)
        digest = hashlib.sha256((self.settings.gemini_model + "\n" + prompt).encode()).hexdigest()
        self._review(
            output_dir / "source_fact_review.json", output_dir / "source_fact_review.pending", digest, [prompt],
        )

    def _review(
        self, report: Path, marker: Path, digest: str, contents: list[str | types.Part],
    ) -> None:
        guard = PaidRequestGuard(marker)
        guard.ensure_clear()
        if report.exists():
            saved = json.loads(report.read_text(encoding="utf-8"))
            if not isinstance(saved, dict) or saved.get("input_sha256") != digest:
                raise ValueError(f"Saved continuity review does not match its inputs: {report}.")
            verdict = ContinuityVerdict.model_validate(saved.get("review"))
        else:
            if self.client is None:
                self.client = genai.Client(api_key=self.settings.require_gemini_api_key())
            guard.begin({"input_sha256": digest})
            response = self.client.models.generate_content(
                model=self.settings.gemini_model, contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=response_schema(ContinuityVerdict),
                ),
            )
            parsed = getattr(response, "parsed", None)
            if parsed is not None:
                verdict = ContinuityVerdict.model_validate(parsed)
            else:
                text = getattr(response, "text", None)
                if not text:
                    raise ValueError("Gemini returned an empty continuity review.")
                verdict = ContinuityVerdict.model_validate_json(text)
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=report.parent, delete=False) as file:
                    temporary = Path(file.name)
                    json.dump({"input_sha256": digest, "review": verdict.model_dump(mode="json")}, file, indent=2)
                    file.flush()
                    os.fsync(file.fileno())
                temporary.replace(report)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
            guard.complete()
        if verdict.verdict != "pass":
            raise ValueError(f"Continuity review is {verdict.verdict}; inspect {report} before proceeding.")
