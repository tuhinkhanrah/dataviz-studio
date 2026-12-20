from collections.abc import Callable

from config.settings import Settings
from core.interfaces import Niche
from niches.economics_niche import EconomicsNiche
from niches.nostalgia_niche import NostalgiaNiche
from niches.science_space_niche import ScienceSpaceNiche
from niches.story_niche import (
    CityHistoryNiche, MythologyNiche, StoryNiche, WorldAquaticAnimalsNiche,
    WorldBirdsNiche, WorldFlowersNiche, WorldHistoryNiche, WorldLandAnimalsNiche,
    WorldTreesNiche,
)
from niches.tech_sec_niche import TechSECNiche


class NicheFactory:
    _factories: dict[str, Callable[[Settings], Niche | StoryNiche]] = {
        EconomicsNiche.name: EconomicsNiche,
        TechSECNiche.name: TechSECNiche,
        ScienceSpaceNiche.name: ScienceSpaceNiche,
        MythologyNiche.name: MythologyNiche,
        WorldHistoryNiche.name: WorldHistoryNiche,
        CityHistoryNiche.name: CityHistoryNiche,
        NostalgiaNiche.name: NostalgiaNiche,
        WorldLandAnimalsNiche.name: WorldLandAnimalsNiche,
        WorldAquaticAnimalsNiche.name: WorldAquaticAnimalsNiche,
        WorldTreesNiche.name: WorldTreesNiche,
        WorldBirdsNiche.name: WorldBirdsNiche,
        WorldFlowersNiche.name: WorldFlowersNiche,
    }

    @classmethod
    def names(cls) -> tuple[str, ...]:
        return tuple(cls._factories)

    @classmethod
    def create(cls, name: str, settings: Settings) -> Niche | StoryNiche:
        try:
            factory = cls._factories[name]
        except KeyError as error:
            choices = ", ".join(cls.names())
            raise ValueError(
                f"Unknown niche '{name}'. Choose one of: {choices}."
            ) from error
        return factory(settings)
