import logging
import random
import re
from urllib.parse import quote

import requests

from config.settings import Settings
from config.catalogs import StoryCatalog
from core.models import StoryContext, Topic
from niches.story_niche import ResearchSourceUnavailable, StoryNiche
from niches.story_rotation import StoryRotation

logger = logging.getLogger(__name__)

DECADES = (1950, 1960, 1970, 1980, 1990)
REGIONS = {
    "us": ("the United States", ("United States", "American", "U.S.", "USA")),
    "uk_ireland": (
        "the UK and Ireland",
        ("United Kingdom", "Britain", "British", "England", "English", "Scotland",
         "Scottish", "Wales", "Welsh", "Ireland", "Irish"),
    ),
    "continental_europe": (
        "continental Europe",
        ("France", "French", "Germany", "German", "Italy", "Italian", "Spain",
         "Spanish", "Netherlands", "Dutch", "Portugal", "Portuguese", "Belgium",
         "Belgian", "Denmark", "Danish", "Sweden", "Swedish", "Norway", "Norwegian",
         "Finland", "Finnish", "Austria", "Austrian", "Switzerland", "Swiss"),
    ),
}
MAX_RESEARCH_ARTICLES = 20
MAX_FULL_ARTICLES = 3


class NostalgiaNiche(StoryNiche):
    name = "nostalgia"

    def __init__(
        self, settings: Settings, session: requests.Session | None = None, *,
        name: str | None = None, catalog: StoryCatalog | None = None, catalog_ref: str | None = None,
    ) -> None:
        super().__init__(settings, session, name=name, catalog=catalog, catalog_ref=catalog_ref)
        originals = self._topics
        self._topics = {}
        self._combinations: dict[str, tuple[str, int, str]] = {}
        self._categories: dict[str, set[str]] = {}
        for original in originals.values():
            entry = self._entries[original.id]
            for decade in DECADES:
                for region_id, (region, _) in REGIONS.items():
                    topic_id = f"{original.id}_{decade}s_{region_id}"
                    if topic_id in self._topics:
                        raise ValueError(f"Duplicate nostalgia topic ID: {topic_id}")
                    topic = Topic(
                        id=topic_id, title=f"{original.title} in {region} in the {decade}s",
                        angle=original.id, datasets=(original.id,),
                    )
                    self._topics[topic_id] = topic
                    self._combinations[topic_id] = (original.id, decade, region_id)
                    for category in (*entry.categories, f"decade_{decade}s", f"region_{region_id}"):
                        self._categories.setdefault(category, set()).add(topic_id)

    def category_topic_ids(self, category: str | None) -> set[str] | None:
        if category is None:
            if not self._topics:
                raise ValueError("No eligible story topics for nostalgia.")
            return None
        if category not in self._categories:
            raise ValueError(
                f"Unknown category {category!r} for nostalgia; available: "
                f"{', '.join(sorted(self._categories))}."
            )
        return set(self._categories[category])

    def fetch_story(self, topic: Topic) -> StoryContext:
        if self._topics.get(topic.id) != topic:
            raise ValueError(f"Unknown story topic: {topic.id}")
        source_id, _, _ = self._combinations[topic.id]
        entry = self._entries[source_id]
        title, text = self._fetch_reference(entry.title)
        return self._story_from_reference(topic, title, text)

    def _story_from_reference(self, topic: Topic, title: str, text: str) -> StoryContext:
        source_id, decade, region_id = self._combinations[topic.id]
        entry = self._entries[source_id]
        region, terms = REGIONS[region_id]
        years = re.compile(rf"\b{decade // 10}\d(?:s|'s)?\b", re.IGNORECASE)
        geography = re.compile(
            r"(?<!\w)(?:" + "|".join(re.escape(term) for term in terms) + r")(?!\w)",
            re.IGNORECASE,
        )
        if not any(
            geography.search(text[max(0, match.start() - 400):match.end() + 400])
            for match in years.finditer(text)
        ):
            raise ResearchSourceUnavailable(
                f"No nearby {decade}s and {region} references in the source for {entry.title}."
            )
        return StoryContext(
            niche=self.name, topic_id=topic.id, title=topic.title, source_title=title,
            source_url=f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}",
            source_text=text, guidance=entry.guidance, region=region, decade=decade,
            length_profile="source_based", story_kind=self.story_kind,
        )

    def _fetch_references(self, article_titles: list[str]) -> dict[str, tuple[str, str]]:
        response = self._session.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query", "prop": "extracts", "explaintext": 1,
                "exlimit": MAX_RESEARCH_ARTICLES, "exintro": 1, "redirects": 1,
                "titles": "|".join(article_titles), "format": "json", "formatversion": 2,
            },
            headers={"User-Agent": "DataVizStudio/1.0 (educational story research)"},
            timeout=self.settings.request_timeout_seconds,
        )
        response.raise_for_status()
        try:
            query = response.json()["query"]
            pages = query["pages"]
            if not isinstance(pages, list):
                raise ValueError("Invalid batch research response.")
            by_title = {page["title"]: page for page in pages}
            if len(by_title) != len(pages):
                raise ValueError("Duplicate titles in batch research response.")
            aliases = {
                item["from"]: item["to"]
                for item in (*query.get("normalized", []), *query.get("redirects", []))
            }
        except (KeyError, TypeError) as error:
            raise ValueError("Invalid batch research response.") from error

        references = {}
        for requested in article_titles:
            resolved = requested
            visited = set()
            while resolved in aliases:
                if resolved in visited:
                    raise ValueError(f"Research source redirect cycle for {requested}.")
                visited.add(resolved)
                resolved = aliases[resolved]
            if resolved not in by_title:
                raise ValueError(f"Missing research response for {requested}.")
            try:
                references[requested] = self._parse_reference(by_title[resolved], requested)
            except ResearchSourceUnavailable as error:
                logger.warning("Skipping unavailable nostalgia source: %s", error)
        return references

    def research_topic(
        self, rotation: StoryRotation, allowed_ids: set[str] | None,
    ) -> tuple[Topic, StoryContext]:
        candidates = rotation.available(self.topics())
        if allowed_ids is not None:
            candidates = [topic for topic in candidates if topic.id in allowed_ids]
            if not candidates:
                raise RuntimeError(
                    "No unused topics remain in this category during the current global cycle. "
                    "Generate other topics before this category can repeat."
                )
        random.SystemRandom().shuffle(candidates)
        source_ids = list(dict.fromkeys(self._combinations[topic.id][0] for topic in candidates))
        source_ids = source_ids[:MAX_RESEARCH_ARTICLES]
        titles = [self._entries[source_id].title for source_id in source_ids]
        logger.info("Researching introductions for up to %d nostalgia source articles", len(titles))
        references = self._fetch_references(titles)
        source_set = set(source_ids)
        skipped = 0
        full_references: dict[str, tuple[str, str] | None] = {}

        def full_reference(source_id: str) -> tuple[str, str] | None:
            if source_id not in full_references:
                if len(full_references) >= MAX_FULL_ARTICLES:
                    return None
                try:
                    full_references[source_id] = self._fetch_reference(self._entries[source_id].title)
                except ResearchSourceUnavailable as error:
                    logger.warning("Skipping unavailable nostalgia source: %s", error)
                    full_references[source_id] = None
            return full_references[source_id]

        for topic in candidates:
            source_id = self._combinations[topic.id][0]
            if source_id not in source_set or self._entries[source_id].title not in references:
                continue
            title, text = references[self._entries[source_id].title]
            try:
                self._story_from_reference(topic, title, text)
            except ResearchSourceUnavailable:
                skipped += 1
                continue
            reference = full_reference(source_id)
            if reference is not None:
                try:
                    story = self._story_from_reference(topic, *reference)
                except ResearchSourceUnavailable:
                    skipped += 1
                    continue
                logger.info("Selected researched nostalgia topic %s", topic.title)
                return topic, story

        for source_id in source_ids:
            reference = full_reference(source_id)
            if reference is None:
                continue
            for topic in candidates:
                if self._combinations[topic.id][0] != source_id:
                    continue
                try:
                    story = self._story_from_reference(topic, *reference)
                except ResearchSourceUnavailable:
                    skipped += 1
                    continue
                logger.info("Selected researched nostalgia topic %s", topic.title)
                return topic, story
        logger.warning("Skipped %d nostalgia candidates without nearby period/region evidence", skipped)
        raise ResearchSourceUnavailable(
            f"No sufficiently relevant nostalgia source found in {len(titles)} introductions "
            f"and {len(full_references)} full articles. "
            "Try again or select another category; no video was generated."
        )
