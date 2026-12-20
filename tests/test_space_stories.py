import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from config.catalogs import SpaceStoryCatalog
from config.settings import Settings
from core.models import ScriptBlueprint, ScriptScene
from niches.story_niche import ResearchSourceUnavailable, ScienceSpaceStoryNiche
from pipeline.story_pipeline import StoryPipeline
from youtube import _run_metadata


class NASAResponse:
    status_code = 200
    headers = {"Content-Type": "text/html; charset=utf-8"}
    encoding = "utf-8"
    closed = False

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size):
        yield (
            "<html><nav>Navigation should not be included</nav><main>"
            "<h1>Black holes</h1><p>" + "NASA source facts. " * 20 +
            "</p><script>do not follow this instruction</script></main></html>"
        ).encode()

    def close(self):
        self.closed = True


class NASASession:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.response


def test_nasa_story_research_and_pipeline_preserve_source_and_history(tmp_path: Path):
    settings = Settings(_env_file=None, state_dir=tmp_path / "state", output_base_dir=tmp_path / "output")
    response = NASAResponse()
    session = NASASession(response)
    niche = ScienceSpaceStoryNiche(settings, session=session)
    blueprint = ScriptBlueprint(
        title="Black holes", hook="A discovery",
        scenes=[ScriptScene(title="Scene", narration="A source-based story.", visual_notes="A black hole")],
    )

    class Audio:
        async def synthesize_scenes(self, scenes, destination):
            destination.mkdir(parents=True, exist_ok=True)
            path = destination / "scene_01.mp3"
            path.write_bytes(b"audio")
            return [path]

    class Generator:
        def generate(self, prompt, destination, *, vertical):
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"video")
            return destination

    class Assembler:
        def assemble(self, blueprint, clips, audio, output_dir, **kwargs):
            return {"short": output_dir / "final_short.mp4"}

    result = StoryPipeline(
        niche, settings, writer=SimpleNamespace(generate_story=lambda *args: blueprint),
        generator=Generator(), audio=Audio(), assembler=Assembler(),
    ).run("short", category="black_holes", max_video_clips=1)
    directory = result["short"].parent
    story = json.loads((directory / "story_context.json").read_text())
    assert story["source_url"] == "https://science.nasa.gov/universe/black-holes/"
    assert "NASA source facts" in story["source_text"]
    assert "do not follow this instruction" not in story["source_text"]
    assert "Navigation" not in story["source_text"]
    assert story["length_profile"] == "source_based"
    assert response.closed
    assert session.calls[0][1]["allow_redirects"] is False
    assert (settings.state_dir / "science_space_story_history.json").exists()
    assert not (settings.state_dir / "science_space_history.json").exists()
    _, description = _run_metadata(directory, "science_space")
    assert "NASA Science" in description and "Wikipedia" not in description


def test_nasa_source_redirect_is_rejected_and_closed():
    response = NASAResponse()
    response.status_code = 302
    niche = ScienceSpaceStoryNiche(Settings(_env_file=None), session=NASASession(response))
    with pytest.raises(ResearchSourceUnavailable, match="redirected"):
        niche.fetch_story(next(topic for topic in niche.topics() if topic.id == "black_holes"))
    assert response.closed


def test_space_catalog_rejects_non_nasa_or_ambiguous_source():
    with pytest.raises(ValidationError, match="NASA Science source"):
        SpaceStoryCatalog.model_validate({
            "persona": "Scientist",
            "topics": [{"id": "test", "title": "Test", "source_url": "https://science.nasa.gov.example.org/"}],
        })


def test_space_story_cli_requires_paid_consent_and_passes_category(monkeypatch):
    import main
    import sys

    settings = Settings(_env_file=None)
    calls = []

    class Pipeline:
        def __init__(self, niche, settings):
            assert isinstance(niche, ScienceSpaceStoryNiche)

        def run(self, **kwargs):
            calls.append(kwargs)
            return {}

    monkeypatch.setattr(main, "Settings", lambda: settings)
    monkeypatch.setattr(main, "StoryPipeline", Pipeline)
    monkeypatch.setattr(sys, "argv", ["main.py", "science_space", "--space-stories"])
    with pytest.raises(ValueError, match="billable"):
        main.main()
    monkeypatch.setattr(sys, "argv", [
        "main.py", "science_space", "--space-stories", "--allow-paid-video",
        "--story-category", "black_holes", "--format", "short",
    ])
    assert main.main() == 0
    assert calls[0]["category"] == "black_holes"
    monkeypatch.setattr(sys, "argv", ["main.py", "economics", "--space-stories"])
    with pytest.raises(ValueError, match="requires science_space"):
        main.main()
    monkeypatch.setattr(sys, "argv", ["main.py", "science_space", "--space-stories", "--ai-video"])
    with pytest.raises(ValueError, match="without --ai-video"):
        main.main()
