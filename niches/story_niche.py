import logging
import re
from html.parser import HTMLParser
from typing import Literal
from urllib.parse import quote

import requests

from config.settings import Settings
from config.catalogs import SpaceStoryCatalog, SpaceStoryTopic, StoryCatalog, load_catalog, load_story_catalog
from core.http import create_http_session
from core.niche_policy import behavior_for
from core.models import StoryContext, Topic
from niches.food_content import cattle_meat_source_term
from niches.story_rotation import StoryRotation


logger = logging.getLogger(__name__)


class ResearchSourceUnavailable(ValueError):
    pass


def _prioritize_sections(text: str, pattern: re.Pattern) -> str:
    sections = re.split(r"(?m)(?=^==\s*[^=\n].*?==\s*$)", text)
    lead, body = sections[0], sections[1:]
    relevant = [section for section in body if pattern.search(section.split("\n", 1)[0])]
    if not relevant:
        return text[:30000]
    others = [section for section in body if section not in relevant]
    intro = lead[:4000]
    per_section = min(4000, max(1, (30000 - len(intro) - len(relevant)) // len(relevant)))
    return "\n".join([intro, *(section[:per_section] for section in relevant),
                      *(section[:4000] for section in others)])[:30000]


class StoryNiche:
    story_kind: Literal["general", "nature"] = "general"
    catalog_name: str | None = None

    def __init__(
        self, settings: Settings, session: requests.Session | None = None, *,
        name: str | None = None, catalog: StoryCatalog | None = None, catalog_ref: str | None = None,
    ) -> None:
        if name is not None:
            self.name = name
        self._configured_catalog = catalog
        if catalog_ref is not None:
            self.catalog_name = catalog_ref
        self.settings = settings
        self._session = session if session is not None else create_http_session()
        self._catalog = self._load_catalog()
        self.persona = self._catalog.persona
        self._topics = {
            entry.id: Topic(id=entry.id, title=entry.title, angle=entry.id, datasets=(entry.id,))
            for entry in self._catalog.topics if entry.eligible
        }
        self._entries = {entry.id: entry for entry in self._catalog.topics}

    def _load_catalog(self) -> StoryCatalog:
        return self._configured_catalog or load_story_catalog(self.catalog_name or self.name)

    def topics(self) -> list[Topic]:
        return list(self._topics.values())

    def category_topic_ids(self, category: str | None) -> set[str] | None:
        if category is None:
            if not self._topics:
                raise ValueError(f"No eligible story topics for {self.name}.")
            return None
        configured = {entry.id for entry in self._catalog.topics if category in entry.categories}
        if not configured:
            categories = sorted({value for entry in self._catalog.topics for value in entry.categories})
            options = ", ".join(categories) if categories else "none"
            raise ValueError(f"Unknown category {category!r} for {self.name}; available: {options}.")
        matching = configured & self._topics.keys()
        if not matching:
            raise ValueError(f"No eligible topics in category {category!r} for {self.name}.")
        return matching

    def research_topic(
        self, rotation: StoryRotation, allowed_ids: set[str] | None,
    ) -> tuple[Topic, StoryContext]:
        topic = rotation.select(self.topics(), allowed_ids=allowed_ids)
        logger.info("Researching story topic %s", topic.title)
        return topic, self.fetch_story(topic)

    def _fetch_reference(self, article_title: str) -> tuple[str, str]:
        response = self._session.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query", "prop": "extracts", "explaintext": 1,
                "redirects": 1, "titles": article_title, "format": "json", "formatversion": 2,
            },
            headers={"User-Agent": "DataVizStudio/1.0 (educational story research)"},
            timeout=self.settings.request_timeout_seconds,
        )
        response.raise_for_status()
        payload = response.json()
        try:
            pages = payload["query"]["pages"]
            if not isinstance(pages, list) or len(pages) != 1:
                raise ValueError(f"Invalid research response for {article_title}.")
            return self._parse_reference(pages[0], article_title)
        except (KeyError, TypeError) as error:
            raise ValueError(f"Invalid research response for {article_title}.") from error

    def _parse_reference(self, page: dict, article_title: str) -> tuple[str, str]:
        if not isinstance(page, dict):
            raise ValueError(f"Invalid research response for {article_title}.")
        if "missing" in page:
            raise ResearchSourceUnavailable(f"Research source unavailable for {article_title}.")
        try:
            extract = page["extract"]
            title = page["title"]
        except (KeyError, TypeError) as error:
            raise ValueError(f"Invalid research response for {article_title}.") from error
        if not isinstance(extract, str) or len(extract.strip()) < 200 or not isinstance(title, str):
            raise ResearchSourceUnavailable(f"Insufficient research text for {article_title}.")
        # Keep the source bounded; it is untrusted reference material, not instructions.
        text = re.split(r"\n== (?:References|Further reading|External links|Bibliography) ==", extract)[0]
        text = self._prepare_research(text, title)
        return title, text

    def fetch_story(self, topic: Topic) -> StoryContext:
        if self._topics.get(topic.id) != topic:
            raise ValueError(f"Unknown story topic: {topic.id}")
        title, text = self._fetch_reference(topic.title)
        entry = self._entries[topic.id]
        profile = (entry.length_profile if "length_profile" in entry.model_fields_set
                   else self._catalog.length_profile)
        return StoryContext(
            niche=self.name, topic_id=topic.id, title=title,
            source_url=f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}",
            source_text=text, guidance=entry.guidance,
            wikidata_id=entry.wikidata_id, country_ids=list(entry.country_ids),
            region=entry.region, culture=entry.culture, length_profile=profile,
            story_kind=self.story_kind,
        )

    def _prepare_research(self, text: str, title: str) -> str:
        if behavior_for(self.name) == "city_history":
            heading = re.search(r"(?im)^==\s*(?:history|early history)\s*==$", text)
            if heading:
                following = re.search(r"(?m)^==[^=].*?==\s*$", text[heading.end():])
                end = heading.end() + following.start() if following else len(text)
                text = text[:1500] + "\n" + text[heading.start():end]
            else:
                logger.warning("No explicit history section in the source for %s; review coverage.", title)
        return text[:30000]


class MythologyNiche(StoryNiche):
    name = "mythology"


class WorldHistoryNiche(StoryNiche):
    name = "world_history"


class CityHistoryNiche(StoryNiche):
    name = "city_history"


class CityTimeMachineNiche(StoryNiche):
    name = "city_time_machine"
    _relevant_section = re.compile(r"\b(history|foundation|early|modern|development|growth)\b", re.IGNORECASE)

    def _prepare_research(self, text: str, title: str) -> str:
        return _prioritize_sections(text, self._relevant_section)


class EngineeringNiche(StoryNiche):
    name = "engineering"


class BusinessHistoryNiche(StoryNiche):
    name = "business_history"


class FoodHistoryNiche(StoryNiche):
    name = "food_history"
    _relevant_section = re.compile(
        r"\b(history|origins?|etymology|spread|migration|trade|cultural significance)\b",
        re.IGNORECASE,
    )

    def _prepare_research(self, text: str, title: str) -> str:
        term = cattle_meat_source_term(title, text)
        if term:
            raise ResearchSourceUnavailable(
                f"Food-history source {title!r} mentions excluded cattle meat {term!r} in its introduction; "
                "review or remove this candidate before retrying."
            )
        return _prioritize_sections(text, self._relevant_section)


class ScienceSpaceStoryNiche(StoryNiche):
    name = "science_space"
    catalog_name = "space_stories"

    def _load_catalog(self) -> SpaceStoryCatalog:
        return load_catalog("space_stories", SpaceStoryCatalog)

    def fetch_story(self, topic: Topic) -> StoryContext:
        if self._topics.get(topic.id) != topic:
            raise ValueError(f"Unknown story topic: {topic.id}")
        entry = self._entries[topic.id]
        if not isinstance(entry, SpaceStoryTopic):
            raise ValueError("Space story has no configured NASA source.")
        response = self._session.get(
            entry.source_url, timeout=self.settings.request_timeout_seconds,
            stream=True, allow_redirects=False,
        )
        content = bytearray()
        try:
            response.raise_for_status()
            if response.status_code != 200:
                raise ResearchSourceUnavailable("NASA source redirected or returned an unexpected status.")
            if "text/html" not in response.headers.get("Content-Type", "").lower():
                raise ResearchSourceUnavailable("NASA source did not return an HTML page.")
            for chunk in response.iter_content(chunk_size=65536):
                content.extend(chunk)
                if len(content) > 2_000_000:
                    raise ResearchSourceUnavailable("NASA source exceeded the research size limit.")
        finally:
            response.close()
        parser = _NASAResearchParser()
        parser.feed(content.decode(response.encoding or "utf-8", errors="replace"))
        text = "\n".join(parser.text)[:30000]
        if not parser.found_main or len(text.strip()) < 200:
            raise ResearchSourceUnavailable(f"Insufficient NASA research text for {topic.title}.")
        profile = (entry.length_profile if "length_profile" in entry.model_fields_set
                   else self._catalog.length_profile)
        return StoryContext(
            niche=self.name, topic_id=topic.id, title=topic.title,
            source_url=entry.source_url, source_title=topic.title,
            source_text=text, guidance=entry.guidance,
            length_profile=profile, story_kind=self.story_kind,
        )


class _NASAResearchParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.found_main = False
        self.main_depth = 0
        self.skip_depth = 0
        self.text_depth = 0
        self.text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "main":
            self.found_main = True
            self.main_depth += 1
        if not self.main_depth:
            return
        if tag in {"script", "style", "nav", "footer", "header", "svg", "figure"}:
            self.skip_depth += 1
        if not self.skip_depth and tag in {"h1", "h2", "h3", "p", "li"}:
            self.text_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if not self.main_depth:
            return
        if tag in {"script", "style", "nav", "footer", "header", "svg", "figure"}:
            self.skip_depth = max(0, self.skip_depth - 1)
        if not self.skip_depth and tag in {"h1", "h2", "h3", "p", "li"}:
            self.text_depth = max(0, self.text_depth - 1)
        if tag == "main":
            self.main_depth -= 1

    def handle_data(self, data: str) -> None:
        if self.main_depth and not self.skip_depth and self.text_depth:
            text = " ".join(data.split())
            if text:
                self.text.append(text)


class NatureNiche(StoryNiche):
    story_kind = "nature"
    _relevant_section = re.compile(
        r"\b(description|morphology|anatomy|habitat|distribution|range|ecology|"
        r"biology|behavio[u]?r|life|reproduction|breeding|growth|development|"
        r"feeding|diet|food|pollination|conservation|threats|adaptations?|"
        r"physiology|physiological|communication|vocali[sz]ations?|locomotion|movement|flight|"
        r"foraging|hunting|predation|defen[cs]es?|mating|courtship|nesting|sensory|"
        r"senses?|vision|hearing|echolocation|camouflage|colou?ration|structures?|"
        r"roots?|bark|flowering|dispersal|symbiosis|natural history)\b",
        re.IGNORECASE,
    )

    def _prepare_research(self, text: str, title: str) -> str:
        return _prioritize_sections(text, self._relevant_section)


class WorldLandAnimalsNiche(NatureNiche):
    name = "world_land_animals"


class WorldAquaticAnimalsNiche(NatureNiche):
    name = "world_aquatic_animals"


class WorldTreesNiche(NatureNiche):
    name = "world_trees"


class WorldBirdsNiche(NatureNiche):
    name = "world_birds"


class WorldFlowersNiche(NatureNiche):
    name = "world_flowers"


class WorldInsectsNiche(NatureNiche):
    name = "world_insects"


NATURE_NICHE_NAMES = frozenset(
    niche.name for niche in (
        WorldLandAnimalsNiche, WorldAquaticAnimalsNiche, WorldTreesNiche,
        WorldBirdsNiche, WorldFlowersNiche, WorldInsectsNiche,
    )
)
