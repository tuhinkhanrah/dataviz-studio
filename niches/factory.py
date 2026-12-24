from config.catalogs import EconomicsCatalog, SpaceCatalog, StoryCatalog, TechCatalog, load_catalog
from config.settings import Settings
from core.interfaces import Niche
from core.niche_policy import PLUGINS
from niches.economics_niche import EconomicsNiche
from niches.nostalgia_niche import NostalgiaNiche
from niches.science_space_niche import ScienceSpaceNiche
from niches.story_niche import (
    CityHistoryNiche, CityTimeMachineNiche, FoodHistoryNiche, NatureNiche, StoryNiche,
)
from niches.tech_sec_niche import TechSECNiche


class NicheFactory:
    _story_behaviors: dict[str, type[StoryNiche]] = {
        "standard": StoryNiche,
        "nature": NatureNiche,
        "nostalgia": NostalgiaNiche,
        "city_history": CityHistoryNiche,
        "city_timeline": CityTimeMachineNiche,
        "food_history": FoodHistoryNiche,
    }

    @classmethod
    def names(cls) -> tuple[str, ...]:
        return tuple(PLUGINS)

    @classmethod
    def create(cls, name: str, settings: Settings) -> Niche | StoryNiche:
        if name not in PLUGINS:
            choices = ", ".join(cls.names())
            raise ValueError(f"Unknown niche '{name}'. Choose one of: {choices}.")
        plugin = PLUGINS[name]
        if plugin.adapter == "story":
            catalog = plugin.catalog
            if catalog is not None and not isinstance(catalog, StoryCatalog):
                raise ValueError(f"Invalid story catalog for {name}.")
            return cls._story_behaviors[plugin.behavior](
                settings, name=name, catalog=catalog, catalog_ref=plugin.catalog_ref,
            )
        catalog = plugin.catalog
        if plugin.catalog_ref is not None:
            model = {"fred": EconomicsCatalog, "sec": TechCatalog, "space": SpaceCatalog}[plugin.adapter]
            catalog = load_catalog(plugin.catalog_ref, model)
        if isinstance(catalog, EconomicsCatalog):
            return EconomicsNiche(settings, catalog=catalog, name=name)
        elif isinstance(catalog, TechCatalog):
            return TechSECNiche(settings, catalog=catalog, name=name)
        elif isinstance(catalog, SpaceCatalog):
            return ScienceSpaceNiche(settings, catalog=catalog, name=name)
        else:
            raise ValueError(f"Unsupported niche catalog for {name}.")
