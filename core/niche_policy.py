from config.niche_plugins import NichePlugin, load_plugins

PLUGINS = load_plugins()
STORY_NICHES = frozenset(name for name, plugin in PLUGINS.items() if plugin.adapter == "story")
DATA_NICHES = frozenset(name for name, plugin in PLUGINS.items() if plugin.adapter != "story")
SUPPORTED_NICHES = STORY_NICHES | DATA_NICHES


def get_plugin(niche: str) -> NichePlugin:
    try:
        return PLUGINS[niche]
    except KeyError as error:
        raise ValueError(f"Unknown YouTube niche: {niche}.") from error


def behavior_for(niche: str) -> str:
    plugin = PLUGINS.get(niche)
    return plugin.behavior if plugin is not None else "standard"
