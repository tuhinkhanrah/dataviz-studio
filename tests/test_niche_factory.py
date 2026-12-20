import pytest

from config.settings import Settings
from niches.factory import NicheFactory
from niches.science_space_niche import ScienceSpaceNiche
from niches.tech_sec_niche import TechSECNiche


def test_factory_constructs_registered_niches() -> None:
    niche = NicheFactory.create("tech_sec", Settings(_env_file=None))

    assert isinstance(niche, TechSECNiche)
    assert set(NicheFactory.names()) == {
        "economics", "tech_sec", "science_space",
        "mythology", "world_history", "city_history", "nostalgia",
        "world_land_animals", "world_aquatic_animals", "world_trees",
        "world_birds", "world_flowers",
    }
    assert isinstance(NicheFactory.create("science_space", Settings(_env_file=None)), ScienceSpaceNiche)


def test_factory_reports_unknown_niche() -> None:
    with pytest.raises(ValueError, match="Unknown niche"):
        NicheFactory.create("unknown", Settings(_env_file=None))


def test_removed_american_history_niche_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown niche 'american_history'"):
        NicheFactory.create("american_history", Settings(_env_file=None))
