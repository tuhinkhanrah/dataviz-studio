import base64
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import httpx2
from google import genai
from google.genai import types

from config.settings import Settings
from config.catalogs import StoryCatalog, StoryCatalogFragment, load_catalog
from core.models import ScriptBlueprint, ScriptScene, StoryContext, Topic
from niches.factory import NicheFactory
from niches.story_niche import StoryNiche
from niches.story_rotation import StoryRotation
from pipeline.story_pipeline import StoryPipeline
from services.story_upload import upload_story_outputs
from services.native_video import NativeVideo
from services.continuous_video import ContinuousVideo
from services.prompt_factory import PromptFactory
from services.video_assembler import FFmpegVideoAssembler
from services.video_generator import GeminiVideoGenerator, VideoGeneratorFactory
from youtube import _run_metadata


@pytest.mark.parametrize("name", ["mythology", "world_history", "city_history"])
def test_story_niches_have_distinct_catalogs(name):
    niche = NicheFactory.create(name, Settings(_env_file=None))
    assert isinstance(niche, StoryNiche)
    assert len({topic.id for topic in niche.topics()}) == len(niche.topics()) >= 2


def test_rotation_does_not_repeat_before_pool_exhaustion_and_persists(tmp_path):
    topics = [Topic(id=str(i), title=str(i), angle=str(i), datasets=(str(i),)) for i in range(3)]
    selected = []
    for _ in range(3):
        rotation = StoryRotation(tmp_path, "mythology")
        with rotation.locked():
            topic = rotation.select(topics)
            selected.append(topic.id)
            rotation.record(topic, "title")
    assert len(set(selected)) == 3
    with StoryRotation(tmp_path, "mythology").locked() as rotation:
        assert len(rotation.available(topics)) == 3
        chosen = rotation.select(topics)
        rotation.record(chosen, "next cycle")
        assert chosen.id not in {item.id for item in rotation.available(topics)}


def test_category_selection_respects_the_global_no_repeat_cycle(tmp_path):
    topics = [Topic(id=str(i), title=str(i), angle=str(i), datasets=(str(i),)) for i in range(3)]
    with StoryRotation(tmp_path, "mythology").locked() as rotation:
        rotation.record(topics[0], "first")
        selected = rotation.select(topics, allowed_ids={"0", "1"})
        assert selected.id == "1"
        rotation.record(selected, "second")
        with pytest.raises(RuntimeError, match="current global cycle"):
            rotation.select(topics, allowed_ids={"0", "1"})
        rotation.record(rotation.select(topics), "third")
        assert rotation.select(topics, allowed_ids={"0", "1"}).id in {"0", "1"}


def test_ineligible_topics_are_skipped_in_all_selection_paths(tmp_path, monkeypatch):
    catalog = StoryCatalog.model_validate({
        "persona": "Narrator",
        "topics": [
            {"id": "disabled", "title": "Disabled", "eligible": False, "categories": ["group", "disabled_only"]},
            {"id": "first", "title": "First", "categories": ["group"]},
            {"id": "second", "title": "Second", "categories": ["group"]},
        ],
    })
    monkeypatch.setattr("niches.story_niche.load_story_catalog", lambda name: catalog)

    class Niche(StoryNiche):
        name = "test"

    niche = Niche(Settings(_env_file=None), session=SimpleNamespace())
    assert {topic.id for topic in niche.topics()} == {"first", "second"}
    assert niche.category_topic_ids("group") == {"first", "second"}
    with pytest.raises(ValueError, match="No eligible topics"):
        niche.category_topic_ids("disabled_only")
    disabled = Topic(id="disabled", title="Disabled", angle="disabled", datasets=("disabled",))
    with pytest.raises(ValueError, match="Unknown story topic"):
        niche.fetch_story(disabled)
    with StoryRotation(tmp_path, "test").locked() as rotation:
        rotation.record(disabled, "previously generated")
        selected = rotation.select(niche.topics(), allowed_ids=niche.category_topic_ids("group"))
        rotation.record(selected, "first eligible")
        assert rotation.select(niche.topics()).id != selected.id
        assert rotation.history.entries[0].topic_id == "disabled"


def test_all_ineligible_topics_fail_before_selection(monkeypatch):
    catalog = StoryCatalog.model_validate({
        "persona": "Narrator", "topics": [
            {"id": "disabled", "title": "Disabled", "eligible": False},
        ],
    })
    monkeypatch.setattr("niches.story_niche.load_story_catalog", lambda name: catalog)

    class Niche(StoryNiche):
        name = "test"

    with pytest.raises(ValueError, match="No eligible story topics"):
        Niche(Settings(_env_file=None), session=SimpleNamespace()).category_topic_ids(None)


def test_history_catalog_ineligible_figures_are_excluded_from_all_selection():
    fragment = load_catalog("indian_history_figures", StoryCatalogFragment)
    ineligible = {topic.id for topic in fragment.topics if not topic.eligible}
    assert len(ineligible) == 150
    niche = NicheFactory.create("world_history", Settings(_env_file=None))
    merged_ineligible = {topic.id for topic in niche._catalog.topics if not topic.eligible}
    assert len(merged_ineligible) == 150
    assert merged_ineligible.isdisjoint(topic.id for topic in niche.topics())
    assert len(niche.category_topic_ids("indian_history_figures")) == len(fragment.topics) - 150


def test_resume_rejects_a_topic_that_became_ineligible(tmp_path, monkeypatch):
    catalog = StoryCatalog.model_validate({
        "persona": "Narrator", "topics": [
            {"id": "disabled", "title": "Disabled", "eligible": False, "categories": ["group"]},
            {"id": "enabled", "title": "Enabled", "categories": ["group"]},
        ],
    })
    monkeypatch.setattr("niches.story_niche.load_story_catalog", lambda name: catalog)

    class Niche(StoryNiche):
        name = "test"

    settings = Settings(_env_file=None, state_dir=tmp_path / "state")
    niche = Niche(settings, session=SimpleNamespace())
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    story = StoryContext(
        niche="test", topic_id="disabled", title="Disabled",
        source_url="https://example.org", source_text="Reference",
    )
    blueprint = ScriptBlueprint(
        title="Story", hook="Hook", scenes=[ScriptScene(title="Scene", narration="Words")],
    )
    (run_dir / "story_context.json").write_text(story.model_dump_json(), encoding="utf-8")
    (run_dir / "script_blueprint.json").write_text(blueprint.model_dump_json(), encoding="utf-8")
    (run_dir / "run_metadata.json").write_text(
        json.dumps({"video_format": "long", "history_revision": 0, "category": "group"}),
        encoding="utf-8",
    )
    pipeline = StoryPipeline(niche, settings, audio=SimpleNamespace(), assembler=SimpleNamespace())
    with pytest.raises(ValueError, match="Saved story topic is no longer available"):
        pipeline.run("long", resume_dir=run_dir, category="group")


def test_story_category_resume_uses_the_same_filter(tmp_path):
    settings = Settings(_env_file=None, output_base_dir=tmp_path / "out", state_dir=tmp_path / "state")
    niche = NicheFactory.create("mythology", settings)
    chosen = niche.topics()[0]
    niche.category_topic_ids = lambda category: {chosen.id} if category == "test_category" else None
    niche.fetch_story = lambda topic: StoryContext(
        niche=niche.name, topic_id=topic.id, title=topic.title,
        source_url="https://example.org", source_text="Reference text",
    )
    blueprint = ScriptBlueprint(
        title="A story", hook="Hook",
        scenes=[ScriptScene(title="Scene", narration="Words", visual_notes="Visual")],
    )
    pipeline = StoryPipeline(
        niche, settings, writer=SimpleNamespace(generate_story=lambda *args: blueprint),
        generator=SimpleNamespace(generate=lambda *args, **kwargs: None),
        audio=SimpleNamespace(), assembler=SimpleNamespace(),
    )
    with pytest.raises(ValueError, match="exceeding the limit"):
        pipeline.run("all", category="test_category", max_video_clips=1)
    run_dir = next((settings.output_base_dir / niche.name).iterdir())
    with pytest.raises(ValueError, match="category does not match"):
        pipeline.run("all", resume_dir=run_dir, category=None)


def test_source_based_story_passes_flexible_duration_to_assembler(tmp_path):
    settings = Settings(_env_file=None, output_base_dir=tmp_path / "out", state_dir=tmp_path / "state")
    niche = NicheFactory.create("mythology", settings)
    chosen = niche.topics()[0]
    niche.category_topic_ids = lambda category: {chosen.id}
    niche.fetch_story = lambda topic: StoryContext(
        niche=niche.name, topic_id=topic.id, title=topic.title,
        source_url="https://example.org", source_text="Reference text", length_profile="source_based",
    )
    blueprint = ScriptBlueprint(
        title="A story", hook="Hook",
        scenes=[ScriptScene(title="Scene", narration="Words", visual_notes="Visual")],
    )
    calls = []

    class Audio:
        async def synthesize_scenes(self, scenes, destination):
            destination.mkdir(parents=True)
            path = destination / "scene_01.mp3"
            path.write_bytes(b"audio")
            return [path]

    class Generator:
        def generate(self, prompt, destination, *, vertical):
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"clip")
            return destination

    class Assembler:
        def assemble(self, blueprint, clips, audio, output_dir, **kwargs):
            calls.append(kwargs)
            return {"video": output_dir / "final_longform.mp4"}

    pipeline = StoryPipeline(
        niche, settings, writer=SimpleNamespace(generate_story=lambda *args: blueprint),
        generator=Generator(), audio=Audio(), assembler=Assembler(),
    )
    pipeline.run("long", category="test", max_video_clips=1)
    assert calls[0]["flexible_duration"] is True


def test_native_video_segments_preserve_script_and_reuse_paid_clips(tmp_path, monkeypatch):
    settings = Settings(_env_file=None, gemini_video_duration_seconds=15)
    monkeypatch.setattr("services.video_assembler.shutil.which", lambda name: name)
    assembler = FFmpegVideoAssembler(settings)
    validated = []
    monkeypatch.setattr(assembler, "validate_native_clip", lambda path: validated.append(path.name))
    assembled = []
    monkeypatch.setattr(
        assembler, "assemble_native",
        lambda scenes, clips, highlights, short_clips, output_dir, video_format, **kwargs:
        assembled.append((scenes, clips)) or {"short": output_dir / "final_short.mp4"},
    )
    class Generator:
        def __init__(self):
            self.calls = []
            self.fail = True

        def generate(self, prompt, destination, *, vertical):
            self.calls.append((prompt, destination.name, vertical))
            if len(self.calls) == 2 and self.fail:
                self.fail = False
                raise RuntimeError("interrupted")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"clip")
            return destination

    generator = Generator()
    native = NativeVideo(settings, assembler, generator)
    blueprint = ScriptBlueprint(
        title="Story", hook="Hook", scenes=[
            ScriptScene(title="One", narration=" ".join(f"first{i}" for i in range(50))),
            ScriptScene(title="Two", narration=" ".join(f"second{i}" for i in range(56))),
        ],
    )
    visuals = ["First visual", "Second visual"]
    with pytest.raises(ValueError, match="exceeding the limit"):
        native.run(blueprint, visuals, tmp_path, "short", 2)
    assert not generator.calls
    with pytest.raises(RuntimeError, match="interrupted"):
        native.run(blueprint, visuals, tmp_path, "short", 3)
    assert (tmp_path / "native_video_plan.json").is_file()
    assert len(generator.calls) == 2
    outputs = native.run(blueprint, visuals, tmp_path, "short", 3)

    assert outputs["short"] == tmp_path / "final_short.mp4"
    assert [call[1] for call in generator.calls] == [
        "scene_001.mp4", "scene_002.mp4", "scene_002.mp4", "scene_003.mp4",
    ]
    assert all(call[2] for call in generator.calls)
    assert "First visual" in generator.calls[0][0]
    assert "First visual" in generator.calls[2][0] and "Second visual" in generator.calls[2][0]
    assert "first0" in generator.calls[0][0]
    assert " ".join(scene.narration for scene in assembled[0][0]) == " ".join(
        scene.narration for scene in blueprint.scenes
    )
    assert "scene_001.mp4" in validated
    with pytest.raises(ValueError, match="does not match"):
        native.run(blueprint, ["Changed visual", visuals[1]], tmp_path, "short", 3)
    assert len(generator.calls) == 4


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
    reason="FFmpeg is required for native clip validation",
)
def test_native_video_stops_before_more_requests_if_clip_lacks_audio(tmp_path):
    settings = Settings(_env_file=None)
    assembler = FFmpegVideoAssembler(settings)
    silent = tmp_path / "silent.mp4"
    subprocess.run(
        [assembler.ffmpeg, "-v", "error", "-f", "lavfi", "-i",
         "color=black:s=32x32:r=10:d=1", "-an", "-c:v", "libx264", str(silent)],
        check=True,
    )
    calls = []

    class Generator:
        def generate(self, prompt, destination, *, vertical):
            calls.append(destination)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(silent, destination)
            return destination

    blueprint = ScriptBlueprint(
        title="Story", hook="Hook",
        scenes=[ScriptScene(title="Scene", narration=" ".join(["word"] * 110))],
    )
    with pytest.raises(ValueError, match="lacks video or native audio"):
        NativeVideo(settings, assembler, Generator()).run(
            blueprint, ["A scene"], tmp_path / "output", "short", 5,
        )
    assert len(calls) == 1


def test_native_plan_rejects_impossible_duration_before_generation(tmp_path, monkeypatch):
    settings = Settings(_env_file=None)
    monkeypatch.setattr("services.video_assembler.shutil.which", lambda name: name)
    assembler = FFmpegVideoAssembler(settings)
    blueprint = ScriptBlueprint(
        title="Story", hook="Hook",
        scenes=[ScriptScene(title="Scene", narration=" ".join(["word"] * 40))],
    )
    generator = SimpleNamespace(
        generate=lambda *args, **kwargs: pytest.fail("No video should be generated"),
    )
    with pytest.raises(ValueError, match="Planned native Short duration is 20"):
        NativeVideo(settings, assembler, generator).run(
            blueprint, ["A scene"], tmp_path, "short", 31,
        )
    assert not (tmp_path / "native_video_plan.json").exists()


def test_native_long_form_preflights_and_assembles_all_segments(tmp_path, monkeypatch):
    settings = Settings(_env_file=None)
    monkeypatch.setattr("services.video_assembler.shutil.which", lambda name: name)
    assembler = FFmpegVideoAssembler(settings)
    monkeypatch.setattr(assembler, "validate_native_clip", lambda path: None)
    assembled = []
    monkeypatch.setattr(
        assembler, "assemble_native",
        lambda scenes, clips, *args, **kwargs:
        assembled.append((scenes, clips)) or {"video": tmp_path / "final_longform.mp4"},
    )
    calls = []

    class Generator:
        def generate(self, prompt, destination, *, vertical):
            calls.append(vertical)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"clip")
            return destination

    blueprint = ScriptBlueprint(
        title="Story", hook="Hook",
        scenes=[ScriptScene(title=f"Scene {i}", narration=" ".join(["word"] * 54))
                for i in range(25)],
    )
    native = NativeVideo(settings, assembler, Generator())
    with pytest.raises(ValueError, match="exceeding the limit"):
        native.run(blueprint, ["Visual"] * 25, tmp_path, "long", 53)
    assert not calls
    result = native.run(blueprint, ["Visual"] * 25, tmp_path, "long", 54)

    assert result["video"] == tmp_path / "final_longform.mp4"
    assert len(calls) == len(assembled[0][0]) == len(assembled[0][1]) == 54
    assert not any(calls)


def test_native_all_counts_separate_vertical_highlight_clips(tmp_path, monkeypatch):
    settings = Settings(_env_file=None)
    monkeypatch.setattr("services.video_assembler.shutil.which", lambda name: name)
    assembler = FFmpegVideoAssembler(settings)
    monkeypatch.setattr(assembler, "validate_native_clip", lambda path: None)
    assembled = []
    monkeypatch.setattr(
        assembler, "assemble_native",
        lambda scenes, clips, highlights, short_clips, *args, **kwargs:
        assembled.append((scenes, clips, highlights, short_clips)) or {},
    )
    orientations = []

    class Generator:
        def generate(self, prompt, destination, *, vertical):
            orientations.append(vertical)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"clip")
            return destination

    blueprint = ScriptBlueprint(
        title="Story", hook="Hook",
        scenes=[ScriptScene(title=f"Scene {i}", narration=" ".join([f"word{i}"] * 54),
                            is_short_highlight=i == 1) for i in range(25)],
    )
    native = NativeVideo(settings, assembler, Generator())
    with pytest.raises(ValueError, match="exceeding the limit"):
        native.run(blueprint, ["Visual"] * 25, tmp_path, "all", 56)
    assert not orientations
    native.run(blueprint, ["Visual"] * 25, tmp_path, "all", 57)

    assert orientations == [False] * 54 + [True] * 3
    assert len(assembled[0][1]) == 54 and len(assembled[0][3]) == 3
    assert " ".join(scene.narration for scene in assembled[0][2]) == blueprint.scenes[1].narration


def test_story_native_audio_skips_tts_and_preserves_resume_mode(tmp_path, monkeypatch):
    monkeypatch.setattr("services.video_assembler.shutil.which", lambda name: name)
    settings = Settings(_env_file=None, output_base_dir=tmp_path / "out", state_dir=tmp_path / "state")
    niche = NicheFactory.create("mythology", settings)
    chosen = niche.topics()[0]
    niche.fetch_story = lambda topic: StoryContext(
        niche=niche.name, topic_id=topic.id, title=topic.title,
        source_url="https://example.org", source_text="Reference text", length_profile="source_based",
    )
    blueprint = ScriptBlueprint(
        title="Story", hook="Hook",
        scenes=[ScriptScene(title="Scene", narration=" ".join(["Narrated"] * 110), visual_notes="Visual")],
    )
    assembler = FFmpegVideoAssembler(settings)
    monkeypatch.setattr(assembler, "validate_native_clip", lambda path: None)
    monkeypatch.setattr(
        assembler, "assemble_native",
        lambda *args, **kwargs: {"short": args[4] / "final_short.mp4"},
    )
    class Generator:
        def __init__(self):
            self.calls = []

        def generate(self, prompt, destination, *, vertical):
            self.calls.append(destination.name)
            if len(self.calls) == 2:
                raise RuntimeError("interrupted native request")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"clip")
            return destination

    class Audio:
        async def synthesize_scenes(self, *args, **kwargs):
            raise AssertionError("Native audio must not use TTS")

    generator = Generator()
    pipeline = StoryPipeline(
        niche, settings, writer=SimpleNamespace(generate_story=lambda *args: blueprint),
        generator=generator, audio=Audio(), assembler=assembler,
    )
    with pytest.raises(RuntimeError, match="interrupted native request"):
        pipeline.run("short", native_audio=True)
    output_dir = next((settings.output_base_dir / niche.name).iterdir())
    assert json.loads((output_dir / "run_metadata.json").read_text())["audio_mode"] == "native"
    assert not (output_dir / "audio").exists()
    with pytest.raises(ValueError, match="audio mode"):
        pipeline.run("short", resume_dir=output_dir)
    result = pipeline.run("short", native_audio=True, resume_dir=output_dir)
    assert result["short"].parent == output_dir
    assert generator.calls[:3] == ["scene_001.mp4", "scene_002.mp4", "scene_002.mp4"]


def test_story_category_cli_passes_filter_and_rejects_unknown(monkeypatch):
    import main
    import sys

    settings = Settings(_env_file=None)
    niche = NicheFactory.create("mythology", settings)
    calls = []

    class Pipeline:
        def __init__(self, niche, settings):
            pass

        def run(self, **kwargs):
            calls.append(kwargs)
            return {}

    monkeypatch.setattr(main, "Settings", lambda: settings)
    monkeypatch.setattr(main.NicheFactory, "create", lambda name, config: niche)
    monkeypatch.setattr(main, "StoryPipeline", Pipeline)
    monkeypatch.setattr(sys, "argv", [
        "main.py", "mythology", "--allow-paid-video", "--story-category", "not_a_category",
    ])
    with pytest.raises(ValueError, match="Unknown category"):
        main.main()
    assert not calls
    niche.category_topic_ids = lambda category: {"example"}
    monkeypatch.setattr(sys, "argv", [
        "main.py", "mythology", "--allow-paid-video", "--story-category", "test_category",
    ])
    assert main.main() == 0
    assert calls[0]["category"] == "test_category"


def test_data_niche_rejects_story_category(monkeypatch):
    import main
    import sys

    from tests.test_pipeline import FixtureNiche

    monkeypatch.setattr(main, "Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr(main.NicheFactory, "create", lambda name, config: FixtureNiche())
    monkeypatch.setattr(sys, "argv", ["main.py", "economics", "--story-category", "indian_subcontinent"])
    with pytest.raises(ValueError, match="storytelling niches only"):
        main.main()


def test_story_research_validates_source_and_escapes_title():
    class Session:
        def get(self, url, **kwargs):
            assert kwargs["params"]["titles"] == "Amaterasu"
            return SimpleNamespace(
                raise_for_status=lambda: None,
                json=lambda: {"query": {"pages": [{"title": "Amaterasu", "extract": "a" * 250}]}},
            )
    niche = NicheFactory.create("mythology", Settings(_env_file=None))
    niche._session = Session()
    story = niche.fetch_story(niche.topics()[0])
    assert story.source_url == "https://en.wikipedia.org/wiki/Amaterasu"
    assert len(story.source_text) == 250


@pytest.mark.parametrize(
    ("name", "example", "emphasis"),
    [
        ("world_land_animals", "Tiger", "defenses"),
        ("world_aquatic_animals", "Blue whale", "camouflage"),
        ("world_trees", "Ficus benghalensis", "roots"),
        ("world_birds", "Indian peafowl", "courtship"),
        ("world_flowers", "Nelumbo nucifera", "scents"),
    ],
)
def test_nature_channels_use_catalogs_wikipedia_and_source_based_prompts(name, example, emphasis):
    class Session:
        def get(self, url, **kwargs):
            assert url == "https://en.wikipedia.org/w/api.php"
            assert kwargs["params"]["titles"] == example
            text = (
                "Introduction. " * 30 + "\n== Taxonomy ==\n" + "Taxonomy. " * 4000
                + "\n== Habitat ==\nFound in a sourced habitat.\n"
                + "\n== Life cycle ==\nA sourced reproductive cycle.\n"
                + "\n== References ==\nBibliography"
            )
            return SimpleNamespace(
                raise_for_status=lambda: None,
                json=lambda: {"query": {"pages": [{"title": example, "extract": text}]}},
            )

    niche = NicheFactory.create(name, Settings(_env_file=None))
    assert len(niche.topics()) >= 40
    niche._session = Session()
    topic = next(topic for topic in niche.topics() if topic.title == example)
    story = niche.fetch_story(topic)
    assert story.story_kind == "nature" and story.length_profile == "source_based"
    assert story.source_url.startswith("https://en.wikipedia.org/wiki/")
    assert len(story.source_text) <= 30000
    assert "Found in a sourced habitat." in story.source_text
    assert "A sourced reproductive cycle." in story.source_text
    assert "Bibliography" not in story.source_text
    for video_format in ("short", "long"):
        prompt = PromptFactory.build_story_prompt(story, niche.persona, video_format)
        assert "based ONLY on the" in prompt
        assert "life cycle or reproduction" in prompt
        assert emphasis in prompt
        assert "lead with a distinctive or surprising" in prompt
        assert "without evidence" in prompt
        assert "never invent one for a hook" in prompt
        if video_format == "long":
            assert "make the story shorter" in prompt
    visual = PromptFactory.build_story_visual_prompt(
        story, ScriptScene(title="Scene", narration="Words", visual_notes="Sourced habitat"),
    )
    assert example in visual and "Sourced habitat" in visual
    assert "photorealistic" in visual and "not actual wildlife footage" in visual


def test_nature_research_reserves_space_for_later_relevant_sections():
    niche = NicheFactory.create("world_trees", Settings(_env_file=None))
    headings = [
        "Description", "Morphology", "Anatomy", "Habitat", "Distribution", "Range",
        "Ecology", "Biology", "Behavior", "Life cycle", "Reproduction", "Conservation",
    ]
    text = "Introduction.\n" + "".join(
        f"== {heading} ==\nmarker_{index} " + "Detail. " * 800 + "\n"
        for index, heading in enumerate(headings)
    )
    selected = niche._prepare_research(text, "Example")
    assert len(selected) <= 30000
    assert all(f"marker_{index}" in selected for index in range(len(headings)))


def test_nature_research_preserves_unusual_trait_sections_after_long_taxonomy():
    niche = NicheFactory.create("world_trees", Settings(_env_file=None))
    text = (
        "Introduction.\n== Taxonomy ==\n" + "Taxonomy. " * 4000
        + "\n== Communication ==\ncommunication_marker\n"
        + "\n== Defence ==\ndefence_marker\n"
        + "\n== Root structures ==\nroot_marker\n"
    )
    selected = niche._prepare_research(text, "Example")
    assert len(selected) <= 30000
    assert all(marker in selected for marker in ("communication_marker", "defence_marker", "root_marker"))


def test_nature_catalog_duration_default_allows_topic_override(monkeypatch):
    catalog = StoryCatalog.model_validate({
        "persona": "Narrator", "length_profile": "source_based", "topics": [
            {"id": "default", "title": "Default"},
            {"id": "override", "title": "Override", "length_profile": "standard"},
        ],
    })
    monkeypatch.setattr("niches.story_niche.load_story_catalog", lambda name: catalog)

    class Session:
        def get(self, url, **kwargs):
            return SimpleNamespace(
                raise_for_status=lambda: None,
                json=lambda: {"query": {"pages": [
                    {"title": kwargs["params"]["titles"], "extract": "Reference. " * 30},
                ]}},
            )

    niche = NicheFactory.create("world_trees", Settings(_env_file=None))
    niche._session = Session()
    topics = {topic.id: topic for topic in niche.topics()}
    assert niche.fetch_story(topics["default"]).length_profile == "source_based"
    assert niche.fetch_story(topics["override"]).length_profile == "standard"


@pytest.mark.parametrize(
    "name",
    ["world_land_animals", "world_aquatic_animals", "world_trees",
     "world_birds", "world_flowers"],
)
def test_nature_channels_generate_illustrative_video_with_source_based_duration(tmp_path, name):
    settings = Settings(_env_file=None, output_base_dir=tmp_path / "out", state_dir=tmp_path / "state")
    niche = NicheFactory.create(name, settings)
    niche.fetch_story = lambda topic: StoryContext(
        niche=name, topic_id=topic.id, title=topic.title,
        source_url="https://en.wikipedia.org/wiki/Test", source_text="Reference",
        story_kind="nature", length_profile="source_based",
    )
    blueprint = ScriptBlueprint(
        title="Nature", hook="Hook",
        scenes=[ScriptScene(title="Scene", narration="Words", visual_notes="Sourced habitat")],
    )
    calls = []

    class Audio:
        async def synthesize_scenes(self, scenes, destination):
            destination.mkdir(parents=True, exist_ok=True)
            path = destination / "scene_01.mp3"
            path.write_bytes(b"audio")
            return [path]

    class Generator:
        def generate(self, prompt, destination, *, vertical):
            calls.append((prompt, vertical))
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"video")
            return destination

    class Assembler:
        def assemble(self, blueprint, clips, audio, output_dir, **kwargs):
            assert kwargs["flexible_duration"] is True
            return {"video": output_dir / "final_longform.mp4"}

    result = StoryPipeline(
        niche, settings, writer=SimpleNamespace(generate_story=lambda *args: blueprint),
        generator=Generator(), audio=Audio(), assembler=Assembler(),
    ).run("long", max_video_clips=1)
    assert "photorealistic" in calls[0][0]
    assert "Sourced habitat" in calls[0][0]
    assert not calls[0][1]
    assert (result["video"].parent / "visual_prompts.json").is_file()
    assert (settings.state_dir / f"{name}_story_history.json").is_file()


def test_story_continuous_mode_resumes_with_timed_narration(tmp_path, monkeypatch):
    settings = Settings(_env_file=None, output_base_dir=tmp_path / "out", state_dir=tmp_path / "state")
    niche = NicheFactory.create("mythology", settings)
    niche.fetch_story = lambda topic: StoryContext(
        niche=niche.name, topic_id=topic.id, title=topic.title,
        source_url="https://example.org", source_text="Reference",
    )
    blueprint = ScriptBlueprint(
        title="Story", hook="Hook",
        scenes=[ScriptScene(title="Scene", narration="Spoken words.", visual_notes="Visual")],
    )

    class Audio:
        async def synthesize_scenes_timed(self, scenes, destination):
            destination.mkdir(parents=True, exist_ok=True)
            audio, timing = destination / "scene_01.mp3", destination / "scene_01.boundaries.jsonl"
            audio.write_bytes(b"audio")
            timing.write_text(json.dumps({
                "type": "SentenceBoundary", "offset": 0, "duration": 10_000_000, "text": "Spoken words.",
            }), encoding="utf-8")
            return [audio], [timing]

    calls = []
    class Renderer:
        def __init__(self, *args):
            pass

        def render(self, prompts, audio, output_dir, video_format, short_index, max_clips):
            calls.append(prompts)
            if len(calls) == 1:
                raise RuntimeError("interrupted")
            return [output_dir / "visual.mp4"], None

    monkeypatch.setattr("pipeline.story_pipeline.ContinuousVideo", Renderer)
    monkeypatch.setattr("services.video_assembler.shutil.which", lambda name: name)
    assembler = FFmpegVideoAssembler(settings)
    monkeypatch.setattr(assembler, "validate_narration", lambda *args, **kwargs: ([50], None))
    monkeypatch.setattr(assembler, "_media_duration", lambda path: 50)
    received = []
    def assemble(*args, **kwargs):
        received.append(kwargs)
        return {"short": args[3] / "final_short.mp4"}
    monkeypatch.setattr(assembler, "assemble", assemble)
    pipeline = StoryPipeline(
        niche, settings, writer=SimpleNamespace(generate_story=lambda *args: blueprint),
        audio=Audio(), assembler=assembler,
    )
    with pytest.raises(RuntimeError, match="interrupted"):
        pipeline.run("short", continuous_video=True)
    output_dir = next((settings.output_base_dir / niche.name).iterdir())
    with pytest.raises(ValueError, match="continuity mode"):
        pipeline.run("short", resume_dir=output_dir)
    prompts_path = output_dir / "visual_prompts.json"
    original_prompts = prompts_path.read_text(encoding="utf-8")
    prompts_path.write_text(json.dumps(["Changed prompt"]), encoding="utf-8")
    with pytest.raises(ValueError, match="visual prompts do not match"):
        pipeline.run("short", continuous_video=True, resume_dir=output_dir)
    prompts_path.write_text(original_prompts, encoding="utf-8")
    pipeline.run("short", continuous_video=True, resume_dir=output_dir)
    assert received[0]["tts_timings"] == [output_dir / "audio" / "scene_01.boundaries.jsonl"]
    assert len(calls) == 2
    assert calls[0] == calls[1] and "photorealistic" in calls[0][0]


def test_nature_resume_rejects_changed_visual_prompts_before_generation(tmp_path):
    settings = Settings(_env_file=None, output_base_dir=tmp_path / "out", state_dir=tmp_path / "state")
    niche = NicheFactory.create("world_birds", settings)
    niche.fetch_story = lambda topic: StoryContext(
        niche=niche.name, topic_id=topic.id, title=topic.title,
        source_url="https://en.wikipedia.org/wiki/Test", source_text="Reference",
        story_kind="nature", length_profile="source_based",
    )
    blueprint = ScriptBlueprint(
        title="Bird", hook="Hook",
        scenes=[ScriptScene(title="Scene", narration="Words", visual_notes="Original")],
    )
    class Audio:
        async def synthesize_scenes(self, scenes, destination):
            destination.mkdir(parents=True, exist_ok=True)
            path = destination / "scene_01.mp3"
            path.write_bytes(b"audio")
            return [path]

    class Generator:
        def generate(self, *args, **kwargs):
            raise RuntimeError("interrupted")

    pipeline = StoryPipeline(
        niche, settings, writer=SimpleNamespace(generate_story=lambda *args: blueprint),
        generator=Generator(), audio=Audio(), assembler=SimpleNamespace(),
    )
    with pytest.raises(RuntimeError, match="interrupted"):
        pipeline.run("long", max_video_clips=1)
    output_dir = next((settings.output_base_dir / niche.name).iterdir())
    settings.gemini_video_model = "another-model"
    with pytest.raises(ValueError, match="provider settings"):
        pipeline.run("long", resume_dir=output_dir, max_video_clips=1)
    settings.gemini_video_model = "gemini-omni-1.2-flash"
    prompts = output_dir / "visual_prompts.json"
    prompts.write_text(json.dumps(["Changed prompt"]), encoding="utf-8")
    with pytest.raises(ValueError, match="visual prompts do not match"):
        pipeline.run("long", resume_dir=output_dir, max_video_clips=1)


def test_nature_native_audio_receives_photorealistic_prompt(tmp_path, monkeypatch):
    settings = Settings(_env_file=None, output_base_dir=tmp_path / "out", state_dir=tmp_path / "state")
    niche = NicheFactory.create("world_aquatic_animals", settings)
    niche.fetch_story = lambda topic: StoryContext(
        niche=niche.name, topic_id=topic.id, title=topic.title,
        source_url="https://en.wikipedia.org/wiki/Test", source_text="Reference",
        story_kind="nature", length_profile="source_based",
    )
    blueprint = ScriptBlueprint(
        title="Ocean", hook="Hook",
        scenes=[ScriptScene(title="Scene", narration="Words", visual_notes="Sourced habitat")],
    )
    monkeypatch.setattr("services.video_assembler.shutil.which", lambda name: name)
    assembler = FFmpegVideoAssembler(settings)
    captured = []

    class Native:
        def __init__(self, settings, assembler, generator):
            pass

        def run(self, blueprint, visuals, output_dir, video_format, max_video_clips, **kwargs):
            captured.extend(visuals)
            assert kwargs["flexible_duration"] is True
            return {"video": output_dir / "final_longform.mp4"}

    class Audio:
        async def synthesize_scenes(self, *args, **kwargs):
            raise AssertionError("Native audio must not use TTS")

    monkeypatch.setattr("pipeline.story_pipeline.NativeVideo", Native)
    StoryPipeline(
        niche, settings, writer=SimpleNamespace(generate_story=lambda *args: blueprint),
        audio=Audio(), assembler=assembler,
    ).run("long", native_audio=True)
    assert "photorealistic" in captured[0] and "Sourced habitat" in captured[0]


@pytest.mark.parametrize(
    "name",
    ["world_land_animals", "world_aquatic_animals", "world_trees",
     "world_birds", "world_flowers"],
)
def test_nature_channels_have_independent_youtube_configuration(name):
    settings = Settings(_env_file=None, **{f"youtube_{name}_channel_id": f"{name}-channel"})
    assert settings.require_youtube_channel_id(name) == f"{name}-channel"


def test_gemini_video_request_and_invalid_response(tmp_path):
    content = b"\x00\x00\x00\x18ftypisom" + b"test"
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(output_video=SimpleNamespace(data=base64.b64encode(content).decode()))

    client = SimpleNamespace(interactions=SimpleNamespace(create=create))
    generator = GeminiVideoGenerator(Settings(_env_file=None), client)
    path = generator.generate("A scene", tmp_path / "out.mp4", vertical=True)
    assert path.read_bytes() == content
    assert calls[0]["response_format"] == {"type": "video", "duration": "10s", "aspect_ratio": "9:16"}
    client.interactions.create = lambda **kwargs: SimpleNamespace(output_video=SimpleNamespace(data="bad!"))
    with pytest.raises(RuntimeError, match="invalid video data"):
        generator.generate("A scene", tmp_path / "bad.mp4", vertical=False)
    assert not (tmp_path / "bad.mp4").exists()
    with pytest.raises(ValueError, match="Unknown video provider"):
        VideoGeneratorFactory.create(Settings(_env_file=None, video_provider="unknown"))


def test_gemini_video_adapter_with_real_sdk_and_mock_http_transport(tmp_path, monkeypatch):
    content = b"\x00\x00\x00\x18ftypisomtest"
    requests = []

    def handle(request):
        requests.append((request.url.path, json.loads(request.content)))
        return httpx2.Response(200, json={
            "id": "test", "object": "interaction", "status": "completed",
            "model": "gemini-omni-1.2-flash",
            "steps": [{"type": "model_output", "content": [{
                "type": "video", "mime_type": "video/mp4",
                "data": base64.b64encode(content).decode(),
            }]}],
        })

    real_client = genai.Client

    def create_client(*, api_key, http_options):
        assert http_options == {"api_version": "v1beta"}
        return real_client(
            api_key=api_key,
            http_options=types.HttpOptions(
                **http_options, client_args={"transport": httpx2.MockTransport(handle)},
            ),
        )

    monkeypatch.setattr(genai, "Client", create_client)
    generator = GeminiVideoGenerator(Settings(_env_file=None, gemini_api_key="fixture"))
    assert generator.generate("Scene", tmp_path / "scene.mp4", vertical=False).read_bytes() == content
    assert requests[0][0] == "/v1beta/interactions"
    assert requests[0][1]["response_format"] == {"type": "video", "aspect_ratio": "16:9", "duration": "10s"}
    assert generator.generate_continuation(
        "Continue the scene", tmp_path / "extension.mp4",
        vertical=False, previous_interaction_id="previous-id",
    ) == "test"
    assert requests[1][1]["previous_interaction_id"] == "previous-id"
    reference = tmp_path / "reference.jpg"
    reference.write_bytes(b"fixture")
    generator.generate_continuation(
        "Next scene", tmp_path / "next.mp4", vertical=False, reference_image=reference,
    )
    assert requests[2][1]["input"][0]["content"][0]["mime_type"] == "image/jpeg"


def test_continuous_video_chains_extensions_limits_requests_and_resumes(tmp_path):
    class Generator(GeminiVideoGenerator):
        def __init__(self):
            self.calls = []

        def generate_continuation(
            self, prompt, destination, *, vertical, previous_interaction_id=None, reference_image=None,
            max_output_seconds=None,
        ):
            self.calls.append((prompt, vertical, previous_interaction_id, reference_image))
            turn = int(destination.stem.rsplit("_", 1)[-1])
            destination.write_text(str(turn * 10), encoding="utf-8")
            return f"interaction-{len(self.calls)}"

    class Assembler:
        ffmpeg = "ffmpeg"

        @staticmethod
        def _media_duration(path):
            return float(path.read_text(encoding="utf-8"))

        @staticmethod
        def _concat_escape(path):
            return str(path)

        @staticmethod
        def _run(command):
            Path(command[-1]).write_text("50", encoding="utf-8")

    audio = tmp_path / "audio.mp3"
    audio.write_text("45", encoding="utf-8")
    generator = Generator()
    renderer = ContinuousVideo(Settings(_env_file=None), Assembler(), generator)
    with pytest.raises(ValueError, match="exceeding the limit"):
        renderer.render(["A scene"], [audio], tmp_path, "long", 0, 4)
    assert not generator.calls
    result, short = renderer.render(["A scene"], [audio], tmp_path, "long", 0, 5)
    assert len(result) == 1 and short is None
    assert [call[2] for call in generator.calls] == [
        None, "interaction-1", "interaction-2", None, "interaction-4",
    ]
    assert generator.calls[0][0] == "A scene"
    assert generator.calls[1][0] == (
        "Extend the previous video smoothly from its final frame. "
        "Preserve the subject, environment, lighting, and camera style. Continue this scene: A scene"
    )
    assert generator.calls[3][3].name == "scene_001_001_03.jpg"
    assert renderer.render(["A scene"], [audio], tmp_path, "long", 0, 5) == (result, None)
    assert len(generator.calls) == 5
    clip = tmp_path / "continuous_visuals" / "scene_001_001_02.mp4"
    state = clip.with_suffix(".json")
    clip_data, state_data = clip.read_bytes(), state.read_bytes()
    clip.unlink()
    state.unlink()
    with pytest.raises(ValueError, match="missing preceding turn"):
        renderer.render(["A scene"], [audio], tmp_path, "long", 0, 5)
    clip.write_bytes(clip_data)
    state.write_bytes(state_data)
    state.unlink()
    with pytest.raises(ValueError, match="Incomplete saved video"):
        renderer.render(["A scene"], [audio], tmp_path, "long", 0, 5)
    assert len(generator.calls) == 5


def test_gemini_continuation_passes_previous_interaction(tmp_path):
    content = b"\x00\x00\x00\x18ftypisomtest"
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            id="next-id", output_video=SimpleNamespace(data=base64.b64encode(content).decode()),
        )

    generator = GeminiVideoGenerator(
        Settings(_env_file=None), SimpleNamespace(interactions=SimpleNamespace(create=create)),
    )
    assert generator.generate_continuation(
        "Continue", tmp_path / "next.mp4", vertical=False, previous_interaction_id="prior-id",
    ) == "next-id"
    assert calls[0]["previous_interaction_id"] == "prior-id"
    reference = tmp_path / "frame.jpg"
    reference.write_bytes(b"fixture image")
    generator.generate_continuation(
        "New scene", tmp_path / "new.mp4", vertical=False, reference_image=reference,
    )
    assert calls[1]["input"][0] == {
        "type": "image", "data": base64.b64encode(b"fixture image").decode(), "mime_type": "image/jpeg",
    }
    assert calls[1]["input"][1]["text"] == (
        "Use the reference image as a visual anchor for style and setting, "
        "adapting it naturally to this new scene: New scene"
    )


def test_continuous_video_does_not_retry_an_ambiguous_request(tmp_path):
    class Generator(GeminiVideoGenerator):
        def __init__(self):
            self.calls = 0

        def generate_continuation(self, *args, **kwargs):
            self.calls += 1
            raise RuntimeError("response lost")

    class Assembler:
        @staticmethod
        def _media_duration(path):
            return 5.0

    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"audio")
    generator = Generator()
    renderer = ContinuousVideo(Settings(_env_file=None), Assembler(), generator)
    with pytest.raises(RuntimeError, match="response lost"):
        renderer.render(["A scene"], [audio], tmp_path, "long", 0, 1)
    with pytest.raises(ValueError, match="may have been billed"):
        renderer.render(["A scene"], [audio], tmp_path, "long", 0, 1)
    assert generator.calls == 1


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
def test_continuous_video_combines_sequences_without_losing_duration(tmp_path):
    settings = Settings(_env_file=None)
    assembler = FFmpegVideoAssembler(settings)
    groups = []
    for index, color in enumerate(("red", "blue")):
        path = tmp_path / f"group{index}.mp4"
        subprocess.run([
            assembler.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", f"color=c={color}:s=64x64:r=10:d=1",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
        ], check=True)
        groups.append(path)
    result = ContinuousVideo(settings, assembler, None)._combine(groups, tmp_path / "combined.mp4")
    assert assembler._media_duration(result) == pytest.approx(2, abs=0.15)
    one = ContinuousVideo(settings, assembler, None)._combine(
        [groups[0]], tmp_path / "single.mp4", target_seconds=0.7,
    )
    assert assembler._media_duration(one) == pytest.approx(1, abs=0.15)
    frame = ContinuousVideo(settings, assembler, None)._reference_frame(groups[0])
    assert frame.read_bytes().startswith(b"\xff\xd8")


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
def test_continuous_video_and_tts_assemble_with_mock_gemini(tmp_path):
    settings = Settings(_env_file=None, gemini_video_duration_seconds=3)
    assembler = FFmpegVideoAssembler(settings)
    sources = [tmp_path / "source.mp4", tmp_path / "extended.mp4"]
    audio = tmp_path / "audio.wav"
    for source, seconds in zip(sources, (3, 6)):
        subprocess.run([
            assembler.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", f"color=c=red:s=64x64:r=10:d={seconds}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source),
        ], check=True)
    subprocess.run([
        assembler.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=5.2", str(audio),
    ], check=True)
    timing = tmp_path / "timing.jsonl"
    timing.write_text(json.dumps({
        "type": "SentenceBoundary", "offset": 0, "duration": 10_000_000, "text": "Spoken words.",
    }), encoding="utf-8")
    calls = []
    def create(**kwargs):
        calls.append(kwargs)
        video_data = base64.b64encode(sources[len(calls) - 1].read_bytes()).decode()
        return SimpleNamespace(id=f"fixture-{len(calls)}", output_video=SimpleNamespace(data=video_data))
    client = SimpleNamespace(interactions=SimpleNamespace(create=create))
    renderer = ContinuousVideo(settings, assembler, GeminiVideoGenerator(settings, client))
    clips, short = renderer.render(["A red scene"], [audio], tmp_path, "long", 0, 2)
    assert calls[1]["previous_interaction_id"] == "fixture-1"
    assert assembler._media_duration(clips[0]) == pytest.approx(6, abs=0.15)
    blueprint = ScriptBlueprint(
        title="Test", hook="Hook", scenes=[ScriptScene(title="Scene", narration="Spoken words.")],
    )
    outputs = assembler.assemble(
        blueprint, clips, [audio], tmp_path, video_format="long",
        short_image=short, flexible_duration=True, tts_timings=[timing],
    )
    assert 5.1 <= assembler._media_duration(outputs["video"]) <= 5.4
    assert "Spoken words." in outputs["subtitles"].read_text(encoding="utf-8")


def test_story_pipeline_saves_niche_voice_and_rejects_changed_resume(tmp_path, monkeypatch):
    config = tmp_path / "voices.yaml"
    config.write_text("voices:\n  mythology: en-US-GuyNeural\n", encoding="utf-8")
    settings = Settings(
        _env_file=None, output_base_dir=tmp_path / "out", state_dir=tmp_path / "state",
        voice_config_file=config,
    )
    niche = NicheFactory.create("mythology", settings)
    niche.fetch_story = lambda topic: StoryContext(
        niche=niche.name, topic_id=topic.id, title=topic.title,
        source_url="https://example.org/source", source_text="Reference text",
    )
    blueprint = ScriptBlueprint(
        title="Story", hook="Hook",
        scenes=[ScriptScene(title="Scene", narration="Words", visual_notes="Visual")],
    )
    calls = []

    async def synthesize(engine, scenes, destination):
        calls.append(engine.voice)
        destination.mkdir(parents=True, exist_ok=True)
        audio = destination / "scene_01.mp3"
        audio.write_bytes(b"audio")
        return [audio]

    monkeypatch.setattr("services.audio_engine.EdgeSpeechSynthesizer.synthesize_scenes", synthesize)

    class Generator:
        fail = True

        def generate(self, prompt, destination, *, vertical):
            if self.fail:
                self.fail = False
                raise RuntimeError("interrupted")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"video")

    class Assembler:
        def assemble(self, blueprint, clips, audio, output_dir, **kwargs):
            return {"short": output_dir / "final_short.mp4"}

    generator = Generator()

    def pipeline():
        return StoryPipeline(
            niche, settings, writer=SimpleNamespace(generate_story=lambda *args: blueprint),
            generator=generator, assembler=Assembler(),
        )

    with pytest.raises(RuntimeError, match="interrupted"):
        pipeline().run("short")
    run_dir = next((settings.output_base_dir / niche.name).iterdir())
    assert json.loads((run_dir / "run_metadata.json").read_text())["tts_voice"] == "en-US-GuyNeural"
    assert calls == ["en-US-GuyNeural"]
    config.write_text("voices:\n  mythology: en-US-JennyNeural\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Resume TTS voice"):
        pipeline().run("short", resume_dir=run_dir)
    config.write_text("voices:\n  mythology: en-US-GuyNeural\n", encoding="utf-8")
    pipeline().run("short", resume_dir=run_dir)
    assert calls == ["en-US-GuyNeural"]


@pytest.mark.parametrize("legacy", [False, True])
def test_failed_story_generation_resumes_without_regenerating_existing_clips(tmp_path, legacy):
    settings = Settings(_env_file=None, output_base_dir=tmp_path / "out", state_dir=tmp_path / "state")
    niche = NicheFactory.create("mythology", settings)
    niche.fetch_story = lambda topic: StoryContext(
        niche=niche.name, topic_id=topic.id, title=topic.title,
        source_url="https://example.org/source", source_text="Reference text",
    )
    blueprint = ScriptBlueprint(
        title="A story", hook="A hook",
        scenes=[ScriptScene(title=f"Scene {i}", narration="Words", visual_notes=f"Visual {i}") for i in range(5)],
    )
    writer = SimpleNamespace(generate_story=lambda *args: blueprint)

    class Audio:
        async def synthesize_scenes(self, scenes, destination):
            destination.mkdir(parents=True, exist_ok=True)
            paths = [destination / f"scene_{i:02d}.mp3" for i in range(1, len(scenes) + 1)]
            for path in paths:
                path.write_bytes(b"audio")
            return paths

    class Generator:
        calls = []
        prompts = []
        fail = True
        def generate(self, prompt, destination, *, vertical):
            self.calls.append((destination.name, vertical))
            self.prompts.append(prompt)
            if destination.name == "scene_02.mp4" and self.fail:
                self.fail = False
                raise RuntimeError("interrupted")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"video")
            return destination

    class Assembler:
        def assemble(self, blueprint, clips, audio, output_dir, **kwargs):
            assert all(p.is_file() for p in clips + audio)
            result = output_dir / "final_short.mp4"
            result.write_bytes(b"final")
            return {"short": result}

    generator = Generator()
    pipeline = StoryPipeline(niche, settings, writer=writer, generator=generator, audio=Audio(), assembler=Assembler())
    with pytest.raises(ValueError, match="exceeding the limit"):
        pipeline.run("short", max_video_clips=4)
    assert generator.calls == []
    run_dir = next((settings.output_base_dir / niche.name).iterdir())
    if legacy:
        metadata_path = run_dir / "run_metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata.pop("visual_prompt_style")
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        (run_dir / "visual_prompts.json").unlink()
    with pytest.raises(RuntimeError, match="interrupted"):
        pipeline.run("short", resume_dir=run_dir, max_video_clips=5)
    if legacy:
        assert generator.prompts[0] == "Visual 0"
    else:
        assert "photorealistic" in generator.prompts[0]
    assert not (settings.state_dir / "mythology_story_history.json").exists()
    outputs = pipeline.run("short", resume_dir=run_dir)
    assert outputs["short"].is_file()
    assert generator.calls.count(("scene_01.mp4", True)) == 1
    assert len(json.loads((settings.state_dir / "mythology_story_history.json").read_text())["entries"]) == 1
    with pytest.raises(ValueError, match="history changed"):
        pipeline.run("short", resume_dir=run_dir)


def test_story_upload_is_private_disclosed_and_never_automatically_retried(tmp_path):
    story = StoryContext(niche="mythology", topic_id="x", title="Example",
                         source_url="https://example.org", source_text="facts")
    blueprint = ScriptBlueprint(title="Title", hook="Hook", scenes=[ScriptScene(title="s", narration="n")])
    (tmp_path / "story_context.json").write_text(story.model_dump_json())
    (tmp_path / "script_blueprint.json").write_text(blueprint.model_dump_json())
    video = tmp_path / "final_short.mp4"
    video.write_bytes(b"video")
    calls = []
    publisher = SimpleNamespace(create_video=lambda path, metadata: calls.append(metadata) or {"id": "abc"})
    assert upload_story_outputs(publisher, "mythology", {"short": video}) == {"short": "abc"}
    assert calls[0].privacy == "private" and calls[0].synthetic_media is True
    assert "https://example.org" in _run_metadata(tmp_path, "mythology")[1]
    with pytest.raises(RuntimeError, match="previous upload"):
        upload_story_outputs(publisher, "mythology", {"short": video})
    assert len(calls) == 1
    with pytest.raises(ValueError, match="niche"):
        _run_metadata(tmp_path, "city_history")


def test_failed_upload_retains_marker_to_prevent_automatic_duplicates(tmp_path):
    story = StoryContext(niche="mythology", topic_id="x", title="Example",
                         source_url="https://example.org", source_text="facts")
    blueprint = ScriptBlueprint(title="Title", hook="Hook", scenes=[ScriptScene(title="s", narration="n")])
    (tmp_path / "story_context.json").write_text(story.model_dump_json())
    (tmp_path / "script_blueprint.json").write_text(blueprint.model_dump_json())
    video = tmp_path / "final_short.mp4"
    video.write_bytes(b"video")

    def interrupted(*args):
        raise OSError("connection dropped")

    publisher = SimpleNamespace(create_video=interrupted)
    with pytest.raises(RuntimeError, match="outcome.*uncertain"):
        upload_story_outputs(publisher, "mythology", {"short": video})
    assert json.loads((tmp_path / "youtube_upload_short.json").read_text())["status"] == "in_progress"
    with pytest.raises(RuntimeError, match="previous upload"):
        upload_story_outputs(publisher, "mythology", {"short": video})


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
def test_video_scene_loops_and_uses_narration_not_generated_audio(tmp_path):
    source = tmp_path / "source.mp4"
    audio = tmp_path / "narration.wav"
    output = tmp_path / "output.mp4"
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "color=c=blue:s=160x90:r=10:d=0.5",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=0.5",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(source),
    ], check=True)
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "sine=frequency=880:duration=2", str(audio),
    ], check=True)
    assembler = FFmpegVideoAssembler(Settings(_env_file=None, video_fps=10))
    assembler._create_scene_clip(source, audio, output, width=160, height=90, max_duration=2.1)
    assert 1.9 <= assembler._media_duration(output) <= 2.2
    result = subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(output),
        "-f", "f32le", "-ac", "1", "-ar", "8000", "-",
    ], check=True, stdout=subprocess.PIPE)
    samples = np.frombuffer(result.stdout, dtype=np.float32)
    frequency = np.fft.rfftfreq(len(samples), 1 / 8000)[np.argmax(abs(np.fft.rfft(samples)))]
    assert frequency == pytest.approx(880, abs=2)
