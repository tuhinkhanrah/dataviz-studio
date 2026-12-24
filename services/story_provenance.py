import hashlib
import json
from pathlib import Path

from services.atomic_file import atomic_write


def file_sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


class StoryProvenance:
    @staticmethod
    def inputs(output_dir: Path) -> dict[str, str]:
        return {
            "script": file_sha256(output_dir / "script_blueprint.json"),
            "source": file_sha256(output_dir / "story_context.json"),
        }

    @staticmethod
    def bind_narration(
        output_dir: Path, audio: list[Path], timings: list[Path] | None,
    ) -> None:
        path = output_dir / "narration_provenance.json"
        data = {
            "version": 1, "inputs": StoryProvenance.inputs(output_dir),
            "audio": [file_sha256(item) for item in audio],
            "timings": [file_sha256(item) for item in timings or []],
        }
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != data:
                raise ValueError("Saved narration, timing, script or source does not match this run.")
            return
        if any((output_dir / name).exists() for name in (
            "scene_images", "image_story", "hybrid_visuals", "visuals", "continuous_visuals",
        )):
            raise ValueError("Cannot resume paid visuals without saved narration provenance.")
        atomic_write(path, json.dumps(data, indent=2).encode("utf-8"))
