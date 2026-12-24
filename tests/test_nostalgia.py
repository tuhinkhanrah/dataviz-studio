from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import requests

from cli import generate as main
from config.settings import Settings
from core.models import ScriptBlueprint, ScriptScene, Topic
from niches.factory import NicheFactory
from niches.nostalgia_niche import (
    DECADES, MAX_FULL_ARTICLES, MAX_RESEARCH_ARTICLES, REGIONS, NostalgiaNiche,
)
from niches.story_niche import ResearchSourceUnavailable
from niches.story_rotation import StoryRotation
from pipeline.story_pipeline import StoryPipeline
from services.prompt_factory import PromptFactory
from services.run_metadata import run_metadata as _run_metadata


def _niche(text: str, *, missing: bool = False) -> NostalgiaNiche:
    page = {"title": "Breakfast cereal", "extract": text}
    if missing:
        page["missing"] = True
    response = SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"query": {"pages": [page]}})
    session = SimpleNamespace(get=Mock(return_value=response))
    return NostalgiaNiche(Settings(_env_file=None), session=session)


def test_catalog_combinations_and_filters_are_stable():
    niche = NostalgiaNiche(Settings(_env_file=None))
    topics = niche.topics()
    assert len(topics) == len({topic.id for topic in topics}) == 1200
    assert len({topic.title for topic in topics}) == 1200
    assert set(DECADES) == {1950, 1960, 1970, 1980, 1990}
    assert set(REGIONS) == {"us", "uk_ireland", "continental_europe"}
    for decade in DECADES:
        assert len(niche.category_topic_ids(f"decade_{decade}s")) == 240
    for region in REGIONS:
        assert len(niche.category_topic_ids(f"region_{region}")) == 400
    for category in (
        "childhood", "food", "shops", "celebrations", "home",
        "school", "media", "travel", "crafts", "community",
    ):
        assert len(niche.category_topic_ids(category)) == 120
    assert NicheFactory.create("nostalgia", Settings(_env_file=None)).topics() == topics
    with pytest.raises(ValueError, match="Unknown category"):
        niche.category_topic_ids("not_a_category")


def test_research_uses_article_title_and_preserves_assignment_and_attribution(tmp_path):
    niche = _niche("In the 1970s, breakfast cereal in the United States changed. " + "Details. " * 30)
    topic = next(t for t in niche.topics() if t.id == "breakfast_cereal_1970s_us")
    story = niche.fetch_story(topic)
    assert niche._session.get.call_args.kwargs["params"]["titles"] == "Breakfast cereal"
    assert story.title == topic.title and story.source_title == "Breakfast cereal"
    assert story.source_url == "https://en.wikipedia.org/wiki/Breakfast_cereal"
    assert story.region == "the United States" and story.decade == 1970
    prompt = PromptFactory.build_story_prompt(story, niche.persona, "long")
    assert "metadata are research hints, not evidence" in prompt
    assert "do not generalize" in prompt
    assert '"decade": "1970"' in prompt
    blueprint = ScriptBlueprint(
        title="A title", hook="A hook", scenes=[ScriptScene(title="Scene", narration="Words")]
    )
    (tmp_path / "story_context.json").write_text(story.model_dump_json(), encoding="utf-8")
    (tmp_path / "script_blueprint.json").write_text(blueprint.model_dump_json(), encoding="utf-8")
    _, description = _run_metadata(tmp_path, "nostalgia")
    assert "Wikipedia contributors, Breakfast cereal:" in description
    assert story.source_url in description


@pytest.mark.parametrize(("region", "place", "year"), [
    ("us", "U.S.", 1956),
    ("uk_ireland", "Britain", 1967),
    ("continental_europe", "Germany", 1983),
])
def test_source_checks_cover_each_region_and_year_within_decade(region, place, year):
    niche = _niche(f"In {year}, breakfast cereal in {place} changed. " + "Details. " * 30)
    decade = year // 10 * 10
    story = niche.fetch_story(niche._topics[f"breakfast_cereal_{decade}s_{region}"])
    assert story.decade == decade and story.region == REGIONS[region][0]


@pytest.mark.parametrize("text", [
    "In the United States, breakfast cereal was popular. " + "Details. " * 30,
    "In the 1970s, breakfast cereal was popular. " + "Details. " * 30,
    "In the 1970s, cereal was popular. " + "Details. " * 120 + "In the United States, later.",
])
def test_irrelevant_research_fails_before_script_or_video_generation(text, tmp_path):
    niche = _niche(text)
    niche._topics = {"breakfast_cereal_1970s_us": niche._topics["breakfast_cereal_1970s_us"]}
    writer, generator = Mock(), Mock()
    pipeline = StoryPipeline(
        niche, Settings(_env_file=None, state_dir=tmp_path), writer=writer, generator=generator,
    )
    with pytest.raises(ResearchSourceUnavailable, match="No sufficiently relevant"):
        pipeline.run("short")
    writer.generate_story.assert_not_called()
    generator.generate.assert_not_called()
    assert not (tmp_path / "nostalgia_story_history.json").exists()


def test_research_retries_only_unavailable_candidates_and_respects_history(tmp_path, monkeypatch):
    niche = _niche("In the 1970s, breakfast cereal in the United States changed. " + "Details. " * 30)
    one = niche._topics["breakfast_cereal_1970s_us"]
    two = niche._topics["diner_1970s_us"]
    used = niche._topics["bakery_1970s_us"]
    niche._topics = {t.id: t for t in (used, one, two)}
    original = niche._story_from_reference
    calls = []

    def make_story(topic, title, text):
        calls.append(topic.id)
        if topic == one:
            raise ResearchSourceUnavailable("not enough evidence")
        return original(topic, title, text)

    monkeypatch.setattr(niche, "_story_from_reference", make_story)
    monkeypatch.setattr(niche, "_fetch_references", lambda titles: {
        title: (title, "In the 1970s, life in the United States changed. " + "Details. " * 30)
        for title in titles
    })
    monkeypatch.setattr(niche, "_fetch_reference", lambda title: (
        title, "In the 1970s, life in the United States changed. " + "Details. " * 30,
    ))
    monkeypatch.setattr("niches.nostalgia_niche.random.SystemRandom.shuffle", lambda self, items: None)
    with StoryRotation(tmp_path, "nostalgia").locked() as rotation:
        rotation.record(used, "Previous")
        selected, story = niche.research_topic(rotation, {one.id, two.id, used.id})
        assert selected == two and story.topic_id == two.id
        assert calls == [one.id, two.id, two.id]


def test_full_article_fallback_can_find_evidence_absent_from_introduction(tmp_path, monkeypatch):
    niche = _niche("unused " * 50)
    topic = niche._topics["diner_1970s_us"]
    niche._topics = {topic.id: topic}
    monkeypatch.setattr(niche, "_fetch_references", lambda titles: {
        "Diner": ("Diner", "A restaurant. " * 30),
    })
    monkeypatch.setattr(niche, "_fetch_reference", lambda title: (
        title, "In the United States in the 1970s, diners served meals. " + "Details. " * 30,
    ))
    with StoryRotation(tmp_path, "nostalgia").locked() as rotation:
        selected, story = niche.research_topic(rotation, None)
    assert selected == topic and story.source_title == "Diner"


def test_research_attempts_are_bounded_and_network_errors_are_not_hidden(tmp_path, monkeypatch):
    niche = NostalgiaNiche(Settings(_env_file=None))
    fetch = Mock(return_value={})
    monkeypatch.setattr(niche, "_fetch_references", fetch)
    full_fetch = Mock(return_value=("Article", "No relevant details. " * 20))
    monkeypatch.setattr(niche, "_fetch_reference", full_fetch)
    with StoryRotation(tmp_path, "nostalgia").locked() as rotation:
        with pytest.raises(ResearchSourceUnavailable, match="20 introductions and 3 full articles"):
            niche.research_topic(rotation, None)
        assert fetch.call_count == 1
        assert len(fetch.call_args.args[0]) == MAX_RESEARCH_ARTICLES
        assert full_fetch.call_count == MAX_FULL_ARTICLES
        fetch.reset_mock(side_effect=True)
        fetch.side_effect = requests.HTTPError("rate limited")
        with pytest.raises(requests.HTTPError, match="rate limited"):
            niche.research_topic(rotation, None)
        assert fetch.call_count == 1


def test_batch_research_resolves_redirects_and_skips_missing_sources():
    niche = _niche("unused " * 50)
    text = "In the 1970s in Britain, milk deliveries changed. " + "Details. " * 30
    niche._session.get.return_value.json = lambda: {"query": {
        "redirects": [{"from": "Milkman", "to": "Milk delivery"}],
        "pages": [
            {"title": "Milk delivery", "extract": text},
            {"title": "Missing article", "missing": True},
        ],
    }}
    references = niche._fetch_references(["Milkman", "Missing article"])
    assert references == {"Milkman": ("Milk delivery", text)}
    assert niche._session.get.call_args.kwargs["params"]["exlimit"] == MAX_RESEARCH_ARTICLES
    assert niche._session.get.call_args.kwargs["params"]["exintro"] == 1


def test_private_upload_configuration_and_paid_cli_gate(monkeypatch):
    settings = Settings(_env_file=None, youtube_nostalgia_channel_id="channel")
    assert settings.require_youtube_channel_id("nostalgia") == "channel"
    assert main.build_parser().parse_args(["nostalgia", "--story-category", "region_us"]).niche == "nostalgia"
    monkeypatch.setattr(main, "Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr("sys.argv", ["cli.generate", "nostalgia"])
    with pytest.raises(ValueError, match="billable"):
        main.main()


def test_pipeline_saves_source_and_rotation_after_successful_mocked_video(tmp_path):
    settings = Settings(_env_file=None, state_dir=tmp_path / "state", output_base_dir=tmp_path / "out")
    niche = _niche("In the 1970s, breakfast cereal in the United States changed. " + "Details. " * 30)
    topic = niche._topics["breakfast_cereal_1970s_us"]
    niche._topics = {topic.id: topic}
    blueprint = ScriptBlueprint(
        title="A breakfast story", hook="A hook",
        scenes=[ScriptScene(title="Scene", narration="Words", visual_notes="A reconstructed kitchen")],
    )
    writer = Mock()
    writer.generate_story.return_value = blueprint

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

    class Assembler:
        def assemble(self, blueprint, clips, audio, output_dir, **kwargs):
            assert kwargs["flexible_duration"] is True
            result = output_dir / "final_longform.mp4"
            result.write_bytes(b"video")
            return {"video": result}

    output = StoryPipeline(
        niche, settings, writer=writer, generator=Generator(), audio=Audio(), assembler=Assembler(),
    ).run("long", max_video_clips=1)
    run_dir = output["video"].parent
    story = writer.generate_story.call_args.args[0]
    assert story.topic_id == topic.id and story.source_title == "Breakfast cereal"
    assert (run_dir / "story_context.json").is_file()
    with StoryRotation(settings.state_dir, "nostalgia").locked() as rotation:
        assert [entry.topic_id for entry in rotation.history.entries] == [topic.id]


def test_unknown_topic_is_not_fetched():
    niche = _niche("unused " * 50)
    with pytest.raises(ValueError, match="Unknown story topic"):
        niche.fetch_story(Topic(id="fake", title="Fake", angle="", datasets=()))
    niche._session.get.assert_not_called()
