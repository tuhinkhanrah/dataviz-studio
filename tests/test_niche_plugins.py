import os
import subprocess
import sys
from pathlib import Path

import yaml
import pytest


ROOT = Path(__file__).resolve().parents[1]


def test_timeline_questions_are_configured_per_niche():
    from core.niche_policy import get_plugin

    assert get_plugin("city_time_machine").timeline_question == "Guess the city"
    assert get_plugin("port_time_machine").timeline_question == "Guess the port"
    civilization = get_plugin("civilizations_through_time")
    assert civilization.timeline_question == "Guess the civilization"
    assert civilization.time_lapse


@pytest.mark.parametrize("question", ["", "  ", " padded ", "line\nbreak", "x" * 101])
def test_invalid_timeline_questions_are_rejected(question):
    from config.niche_plugins import NichePlugin

    source = ROOT / "config" / "custom_niches" / "example.yaml.example"
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    config["timeline_question"] = question
    with pytest.raises(ValueError, match="timeline_question"):
        NichePlugin.model_validate(config)


def test_custom_timeline_question_is_loaded(tmp_path, monkeypatch):
    from config.niche_plugins import load_plugins

    source = ROOT / "config" / "custom_niches" / "example.yaml.example"
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    config.update(time_lapse=True, timeline_question="Which building?")
    (tmp_path / "architecture.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setenv("YT_STUDIO_NICHES_DIR", str(tmp_path))
    assert load_plugins()["architecture"].timeline_question == "Which building?"


def test_existing_niches_use_plugin_publishing_metadata():
    from core.niche_policy import PLUGINS
    from services.video_hashtags import append_video_hashtags
    from services.youtube_categories import YouTubeCategories
    from cli import youtube

    manifests = {path.stem for path in (ROOT / "config/builtin_niches").glob("*.yaml")}
    assert manifests
    assert manifests <= PLUGINS.keys()
    for name in manifests:
        plugin = PLUGINS[name]
        assert YouTubeCategories().category_for(name) == plugin.category_id
        assert youtube._channel_description(name) == plugin.description
        assert youtube._channel_keywords(name) == plugin.keywords
        assert append_video_hashtags(name, "", "").split() == plugin.hashtags


@pytest.mark.parametrize("mode", ["video", "images", "hybrid"])
def test_existing_plugins_accept_each_visual_mode(mode):
    from config.schedule import ScheduleJob
    from niches.factory import NicheFactory

    for name in NicheFactory.names():
        job = ScheduleJob(id="job", niche=name, days=["mon"], time="12:00",
                          motion=False, visual_mode=mode)
        assert job.visual_mode == mode


def test_civilizations_catalog_has_historical_and_living_topics():
    from config.settings import Settings
    from niches.factory import NicheFactory

    niche = NicheFactory.create("civilizations_through_time", Settings(_env_file=None))
    assert {"indus_valley", "ancient_egypt", "maya_civilization", "mali_empire"} <= (
        niche.category_topic_ids("historical")
    )
    assert {"maya_peoples", "maori", "yoruba", "tamils"} <= niche.category_topic_ids("living_cultures")


@pytest.mark.parametrize(("topic_id", "region"), [
    ("kerma", "africa"),
    ("cucuteni_trypillia", "europe"),
    ("elam", "asia"),
    ("adena", "north_america"),
    ("nazca", "south_america"),
    ("lapita", "oceania"),
])
def test_ancient_civilizations_are_selectable_by_region_and_history(topic_id, region):
    from config.settings import Settings
    from niches.factory import NicheFactory

    niche = NicheFactory.create("civilizations_through_time", Settings(_env_file=None))
    assert topic_id in niche.category_topic_ids(region)
    assert topic_id in niche.category_topic_ids("historical")
    assert topic_id not in niche.category_topic_ids("living_cultures")


def test_port_catalog_filters_port_types_and_regions():
    from config.settings import Settings
    from niches.factory import NicheFactory

    niche = NicheFactory.create("port_time_machine", Settings(_env_file=None))
    for category, expected in (
        ("river_ports", {"kolkata", "manaus", "hamburg"}),
        ("sea_ports", {"hamburg", "singapore", "piraeus"}),
        ("ocean_ports", {"chennai", "durban", "auckland"}),
        ("historical_ports", {"lothal", "muziris", "berenice", "ostia", "kilwa_kisiwani"}),
        ("medieval_ports", {"kilwa_kisiwani", "quanzhou", "sunda_kelapa"}),
        ("ruined_ports", {"lothal", "heracleion", "adulis", "ephesus", "arikamedu"}),
        ("india", {"kolkata", "haldia", "mumbai", "chennai", "kochi", "kandla", "poombuhar"}),
        ("south_america", {"manaus", "rosario", "montevideo"}),
        ("oceania", {"auckland", "fremantle", "wellington"}),
    ):
        assert expected <= niche.category_topic_ids(category)


def test_ruined_port_guidance_reaches_story_prompt(monkeypatch):
    from config.settings import Settings
    from niches.factory import NicheFactory
    from services.prompt_factory import PromptFactory

    niche = NicheFactory.create("port_time_machine", Settings(_env_file=None))
    topic = next(topic for topic in niche.topics() if topic.id == "kilwa_kisiwani")
    monkeypatch.setattr(niche, "_fetch_reference", lambda _: (
        topic.title, "The medieval island port has archaeological remains and a present-day community.",
    ))
    story = niche.fetch_story(topic)
    prompt = PromptFactory.build_story_prompt(story, niche.persona, "short")
    assert "Distinguish archaeological remains from any present-day settlement" in story.guidance
    assert story.guidance in prompt


@pytest.mark.parametrize(("video_format", "options", "profile"), [
    ("short", {}, "standard"),
    ("short", {"short_duration": 60}, "standard"),
    ("short", {"short_duration": 60, "estimated_short_words": 110}, "standard"),
    ("long", {}, "standard"),
    ("long", {}, "source_based"),
    ("all", {}, "standard"),
])
def test_port_prompt_requests_chronological_clues_and_final_reveal(video_format, options, profile):
    from config.settings import Settings
    from core.models import StoryContext
    from niches.factory import NicheFactory
    from services.prompt_factory import PromptFactory

    niche = NicheFactory.create("port_time_machine", Settings(_env_file=None))
    story = StoryContext(
        niche=niche.name, topic_id="kolkata", title="Port of Kolkata",
        source_url="https://example.org", source_text="A historical reference.",
        length_profile=profile,
    )
    prompt = PromptFactory.build_story_prompt(story, niche.persona, video_format, **options)
    assert "Guess the Port" in prompt
    assert "in chronological order" in prompt
    assert "reveal its name in the final scene" in prompt
    assert "do not imply that an abandoned or ancient port still operates" in prompt
    assert "unless the persona explicitly requests a guessing format" in prompt


@pytest.mark.parametrize(("mode", "consent"), [
    ("video", ["--allow-paid-video"]),
    ("images", ["--allow-paid-images"]),
    ("hybrid", ["--allow-paid-images", "--allow-paid-video"]),
])
def test_port_cli_routes_all_visual_modes_without_paid_requests(mode, consent, monkeypatch):
    from unittest.mock import MagicMock
    from cli import generate
    from config.settings import Settings

    pipeline = MagicMock()
    pipeline.run.return_value = {}
    monkeypatch.setattr(generate, "Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr(generate, "StoryPipeline", lambda *args: pipeline)
    monkeypatch.setattr("sys.argv", [
        "cli.generate", "port_time_machine", "--format", "short",
        "--visual-mode", mode, "--story-category", "river_ports", *consent,
    ])
    assert generate.main() == 0
    assert pipeline.run.call_args.kwargs.get("visual_mode", "video") == mode
    assert pipeline.run.call_args.kwargs["category"] == "river_ports"


def test_port_schedule_example_is_disabled():
    schedule = yaml.safe_load((ROOT / "config/schedule.example.yaml").read_text(encoding="utf-8"))
    job = next(item for item in schedule["jobs"] if item["niche"] == "port_time_machine")
    assert job["enabled"] is False


@pytest.mark.parametrize(("video_format", "options", "profile"), [
    ("short", {}, "standard"),
    ("short", {"short_duration": 60}, "standard"),
    ("short", {"short_duration": 60, "estimated_short_words": 110}, "standard"),
    ("long", {}, "standard"),
    ("long", {}, "source_based"),
    ("all", {}, "standard"),
])
def test_civilizations_prompt_requests_a_guess_and_final_reveal(video_format, options, profile):
    from config.settings import Settings
    from core.models import StoryContext
    from niches.factory import NicheFactory
    from services.prompt_factory import PromptFactory

    niche = NicheFactory.create("civilizations_through_time", Settings(_env_file=None))
    story = StoryContext(
        niche=niche.name, topic_id="ancient_egypt", title="Ancient Egypt",
        source_url="https://example.org", source_text="A historical reference.",
        length_profile=profile,
    )
    prompt = PromptFactory.build_story_prompt(story, niche.persona, video_format, **options)
    assert "Guess the Civilization" in prompt
    assert "provide clues without naming the answer until the final scene" in prompt
    assert "do not imply that a living people disappeared" in prompt
    assert "unless the persona explicitly requests a guessing format" in prompt
    if video_format == "all":
        assert "Do not withhold the answer for suspense unless" in prompt


@pytest.mark.parametrize(("mode", "consent"), [
    ("video", ["--allow-paid-video"]),
    ("images", ["--allow-paid-images"]),
    ("hybrid", ["--allow-paid-images", "--allow-paid-video"]),
])
def test_civilizations_cli_routes_all_visual_modes_without_paid_requests(mode, consent, monkeypatch):
    from unittest.mock import MagicMock
    from cli import generate
    from config.settings import Settings

    pipeline = MagicMock()
    pipeline.run.return_value = {}
    monkeypatch.setattr(generate, "Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr(generate, "StoryPipeline", lambda *args: pipeline)
    monkeypatch.setattr("sys.argv", [
        "cli.generate", "civilizations_through_time", "--format", "short",
        "--visual-mode", mode, *consent,
    ])
    assert generate.main() == 0
    assert pipeline.run.call_args.kwargs.get("visual_mode", "video") == mode


def test_single_file_niche_is_discovered_and_routed_in_every_mode(tmp_path):
    config = {
        "voice": "en-US-AndrewNeural", "channel_id": "UCexample",
        "category_id": "27", "description": "Architecture history.",
        "keywords": ["architecture", "history"],
        "hashtags": ["#Architecture", "#History", "#Buildings"],
        "catalog": {
            "persona": "A careful narrator.",
            "topics": [{"id": "tower", "title": "Eiffel Tower", "categories": ["landmarks"]}],
        },
    }
    (tmp_path / "architecture.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    script = """
import sys
from unittest.mock import MagicMock
from cli import generate as main, youtube
from config.schedule import ScheduleJob
from config.settings import Settings
from niches.factory import NicheFactory
from services.video_hashtags import append_video_hashtags
from services.youtube_categories import YouTubeCategories

settings = Settings(_env_file=None)
assert "architecture" in NicheFactory.names()
niche = NicheFactory.create("architecture", settings)
assert niche.name == "architecture" and niche.topics()[0].title == "Eiffel Tower"
assert niche.category_topic_ids("landmarks") == {"tower"}
assert settings.voice_for_niche("architecture") == "en-US-AndrewNeural"
assert settings.require_youtube_channel_id("architecture") == "UCexample"
assert YouTubeCategories().category_for("architecture") == "27"
assert append_video_hashtags("architecture", "", "").split()[0] == "#Architecture"
assert youtube._channel_keywords("architecture") == ["architecture", "history"]
assert youtube._channel_description("architecture") == "Architecture history."
pipeline = MagicMock()
pipeline.run.return_value = {}
main.StoryPipeline = lambda *args: pipeline
main.Settings = lambda: settings
for mode in ("video", "images", "hybrid"):
    assert ScheduleJob(id="job", niche="architecture", days=["mon"], time="12:00",
                       motion=False, visual_mode=mode).visual_mode == mode
    sys.argv = ["cli.generate", "architecture", "--format", "short", "--visual-mode", mode]
    if mode != "images":
        sys.argv.append("--allow-paid-video")
    if mode != "video":
        sys.argv.append("--allow-paid-images")
    assert main.main() == 0
assert pipeline.run.call_count == 3
"""
    environment = {**os.environ, "YT_STUDIO_NICHES_DIR": str(tmp_path)}
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=ROOT, env=environment,
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr


def test_custom_channel_id_mapping_supports_dotenv_and_environment(tmp_path):
    source = ROOT / "config" / "custom_niches" / "example.yaml.example"
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    config["channel_id"] = "manifest-channel"
    (tmp_path / "architecture.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    env_file = tmp_path / "settings.env"
    env_file.write_text('YOUTUBE_CHANNEL_IDS=\'{"architecture":"dotenv-channel"}\'\n', encoding="utf-8")
    script = """
import os
import sys
from config.settings import Settings

assert Settings(_env_file=None).require_youtube_channel_id("architecture") == "manifest-channel"
assert Settings(_env_file=sys.argv[1]).require_youtube_channel_id("architecture") == "dotenv-channel"
os.environ["YOUTUBE_CHANNEL_IDS"] = '{"architecture":"environment-channel"}'
assert Settings(_env_file=sys.argv[1]).require_youtube_channel_id("architecture") == "environment-channel"
"""
    environment = {**os.environ, "YT_STUDIO_NICHES_DIR": str(tmp_path)}
    environment.pop("YOUTUBE_CHANNEL_IDS", None)
    result = subprocess.run(
        [sys.executable, "-c", script, str(env_file)], cwd=ROOT, env=environment,
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr


def test_legacy_channel_id_takes_precedence_over_mapping():
    from config.settings import Settings

    settings = Settings(
        _env_file=None, youtube_channel_ids={"economics": "mapping-channel"},
        youtube_economics_channel_id="legacy-channel",
    )
    assert settings.require_youtube_channel_id("economics") == "legacy-channel"


@pytest.mark.parametrize("mapping", [
    {"Bad-name": "channel"},
    {"architecture": ""},
    {"architecture": " channel "},
])
def test_invalid_channel_id_mappings_fail_validation(mapping):
    from config.settings import Settings

    with pytest.raises(ValueError, match="YouTube channel IDs"):
        Settings(_env_file=None, youtube_channel_ids=mapping)


def test_invalid_plugin_fails_at_startup(tmp_path):
    (tmp_path / "economics.yaml").write_text("voice: broken", encoding="utf-8")
    environment = {**os.environ, "YT_STUDIO_NICHES_DIR": str(tmp_path)}
    result = subprocess.run(
        [sys.executable, "-c", "from niches.factory import NicheFactory"],
        cwd=ROOT, env=environment, capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "Invalid niche plugin" in result.stderr


@pytest.mark.parametrize(("change", "message"), [
    ("duplicate_category", "duplicate key 'category_id'"),
    ("duplicate_topic", "duplicate key 'tag'"),
    ("invalid_category", "category_id"),
    ("invalid_hashtags", "hashtags"),
])
def test_invalid_manifest_is_rejected(tmp_path, monkeypatch, change, message):
    from config.niche_plugins import load_plugins

    source = ROOT / "config" / "custom_niches" / "example.yaml.example"
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    if change == "invalid_category":
        config["category_id"] = 27
    elif change == "invalid_hashtags":
        config["hashtags"] = ["#bad tag", "#Two", "#Three"]
    text = yaml.safe_dump(config)
    if change == "duplicate_category":
        text += 'category_id: "22"\n'
    elif change == "duplicate_topic":
        text += "hashtag_topics:\n  - tag: '#One'\n    tag: '#Two'\n    terms: [test]\n"
    path = tmp_path / "architecture.yaml"
    path.write_text(text, encoding="utf-8")
    monkeypatch.setenv("YT_STUDIO_NICHES_DIR", str(tmp_path))

    with pytest.raises(ValueError, match=message) as error:
        load_plugins()
    assert str(path) in str(error.value)


def test_plugin_cannot_replace_builtin_niche(tmp_path):
    source = ROOT / "config" / "custom_niches" / "example.yaml.example"
    (tmp_path / "economics.yaml").write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    environment = {**os.environ, "YT_STUDIO_NICHES_DIR": str(tmp_path)}
    result = subprocess.run(
        [sys.executable, "-c", "from niches.factory import NicheFactory"],
        cwd=ROOT, env=environment, capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "cannot replace built-in niches" in result.stderr


def test_specialized_plugin_behaviors_follow_configuration(tmp_path):
    source = ROOT / "config" / "custom_niches" / "example.yaml.example"
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    config["behavior"] = "city_timeline"
    (tmp_path / "custom_city.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    config["behavior"] = "food_history"
    (tmp_path / "custom_food.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    script = """
from types import SimpleNamespace
from config.settings import Settings
from core.models import StoryContext
from niches.factory import NicheFactory
from niches.story_niche import CityTimeMachineNiche, FoodHistoryNiche, ResearchSourceUnavailable
from pipeline.story_pipeline import StoryPipeline
from services.prompt_factory import PromptFactory

settings = Settings(_env_file=None)
city = NicheFactory.create("custom_city", settings)
food = NicheFactory.create("custom_food", settings)
assert isinstance(city, CityTimeMachineNiche) and isinstance(food, FoodHistoryNiche)
story = StoryContext(niche="custom_city", topic_id="tower", title="City",
                     source_url="https://example.org", source_text="A reference.")
prompt = PromptFactory.build_story_prompt(story, "A narrator", "short")
assert "8 to 12 chronological scenes" in prompt
pipeline = StoryPipeline(city, settings, audio=SimpleNamespace(), assembler=SimpleNamespace())
try:
    pipeline.run("long", visual_mode="images", allow_paid_images=True)
except ValueError as error:
    assert "City Time Machine" in str(error)
else:
    raise AssertionError("City timeline restrictions were not applied")
try:
    food._prepare_research("This dish contains beef.", "Dish")
except ResearchSourceUnavailable:
    pass
else:
    raise AssertionError("Food source restriction was not applied")
"""
    environment = {**os.environ, "YT_STUDIO_NICHES_DIR": str(tmp_path)}
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=ROOT, env=environment,
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr


def test_adding_a_plugin_does_not_require_updating_registry_or_schedule_tests(tmp_path):
    source = ROOT / "config" / "custom_niches" / "example.yaml.example"
    (tmp_path / "architecture.yaml").write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    environment = {**os.environ, "YT_STUDIO_NICHES_DIR": str(tmp_path)}
    result = subprocess.run([
        sys.executable, "-m", "pytest", "-q",
        "tests/test_niche_factory.py::test_story_policy_matches_registered_story_niches",
        "tests/test_schedule.py::test_example_jobs_use_registered_niches_and_are_disabled",
    ], cwd=ROOT, env=environment, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(("adapter", "builtin"), [
    ("fred", "economics"), ("sec", "tech_sec"), ("space", "science_space"),
])
def test_existing_data_adapters_are_configurable_without_python(tmp_path, adapter, builtin):
    catalog = yaml.safe_load((ROOT / "config" / "niches" / f"{builtin}.yaml").read_text(encoding="utf-8"))
    catalog["title"] = "A custom data channel"
    config = {
        "adapter": adapter, "voice": "en-US-AndrewNeural", "channel_id": "UCexample",
        "category_id": "27", "description": "A data channel.",
        "keywords": ["data", "history"], "hashtags": ["#Data", "#History", "#Charts"],
        "catalog": catalog,
    }
    (tmp_path / "custom_data.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    script = """
import sys
from unittest.mock import MagicMock
from cli import generate as main
from config.schedule import ScheduleJob
from config.settings import Settings
from core.niche_policy import DATA_NICHES, STORY_NICHES, PLUGINS
from core.models import Observation
from datetime import date
from niches.factory import NicheFactory
from niches.story_niche import StoryNiche

settings = Settings(_env_file=None, fred_api_key="fixture")
niche = NicheFactory.create("custom_data", settings)
assert niche.name == "custom_data" and niche.title == "A custom data channel"
assert niche.topics() and not isinstance(niche, StoryNiche)
assert "custom_data" in DATA_NICHES and "custom_data" not in STORY_NICHES
if PLUGINS["custom_data"].adapter == "fred":
    niche._fetch_series = lambda *args: [Observation(observed_at=date.today(), value=3.0)]
    dataset = niche.fetch_dataset(niche.topics()[0])
    assert dataset.niche == "custom_data" and dataset.title == "A custom data channel"
pipeline = MagicMock()
pipeline.run.return_value = {}
main.VideoPipeline = lambda *args: pipeline
main.Settings = lambda: settings
for mode in ("video", "images", "hybrid"):
    assert ScheduleJob(id="job", niche="custom_data", days=["mon"], time="12:00",
                       motion=False, visual_mode=mode).visual_mode == mode
    sys.argv = ["cli.generate", "custom_data", "--format", "short", "--visual-mode", mode]
    if mode != "images":
        sys.argv.append("--allow-paid-video")
    if mode != "video":
        sys.argv.append("--allow-paid-images")
    assert main.main() == 0
assert pipeline.run.call_count == 3
"""
    environment = {**os.environ, "YT_STUDIO_NICHES_DIR": str(tmp_path)}
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=ROOT, env=environment,
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
