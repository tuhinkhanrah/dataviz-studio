import pytest
from config.settings import Settings
from core.niche_policy import STORY_NICHES, SUPPORTED_NICHES
from niches.factory import NicheFactory
from niches.science_space_niche import ScienceSpaceNiche
from niches.story_niche import StoryNiche
from niches.tech_sec_niche import TechSECNiche
from config.schedule import ScheduleJob
from services.youtube_categories import YouTubeCategories


def test_factory_constructs_registered_niches() -> None:
    niche = NicheFactory.create("tech_sec", Settings(_env_file=None))

    assert isinstance(niche, TechSECNiche)
    assert set(NicheFactory.names()) >= {
        "economics", "tech_sec", "science_space",
        "mythology", "world_history", "city_history", "city_time_machine", "nostalgia",
        "world_land_animals", "world_aquatic_animals", "world_trees",
        "world_birds", "world_flowers", "world_insects", "engineering", "business_history", "food_history",
    }
    assert isinstance(NicheFactory.create("science_space", Settings(_env_file=None)), ScienceSpaceNiche)


def test_factory_reports_unknown_niche() -> None:
    with pytest.raises(ValueError, match="Unknown niche"):
        NicheFactory.create("unknown", Settings(_env_file=None))
    with pytest.raises(ValueError, match="Unknown YouTube niche"):
        YouTubeCategories().category_for("unknown")


def test_unusual_insect_category_filters_catalog_topics() -> None:
    niche = NicheFactory.create("world_insects", Settings(_env_file=None))
    assert isinstance(niche, StoryNiche)
    beetles = niche.category_topic_ids("beetles")
    assert beetles is not None
    assert "giraffe_weevil" in beetles and "orchid_mantis" not in beetles
    with pytest.raises(ValueError, match="Unknown category"):
        niche.category_topic_ids("spiders")


def test_story_policy_matches_registered_story_niches() -> None:
    settings = Settings(_env_file=None)
    assert SUPPORTED_NICHES == set(NicheFactory.names())
    for name in SUPPORTED_NICHES:
        assert ScheduleJob(id="check", niche=name, days=["mon"], time="12:00",
                           motion=False).niche == name
    assert STORY_NICHES == {
        name for name in NicheFactory.names()
        if isinstance(NicheFactory.create(name, settings), StoryNiche)
    }


def test_removed_american_history_niche_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown niche 'american_history'"):
        NicheFactory.create("american_history", Settings(_env_file=None))
