from functools import lru_cache
from pathlib import Path
import re
from typing import Literal, TypeVar
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.models import Frequency

CATALOG_DIR = Path(__file__).resolve().parent / "niches"
Model = TypeVar("Model", bound=BaseModel)


class CatalogModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NicheInfo(CatalogModel):
    title: str = Field(min_length=1)
    source: str = Field(min_length=1)
    persona: str = Field(min_length=1)

    @model_validator(mode="after")
    def nonblank(self) -> "NicheInfo":
        if not all(value.strip() for value in (self.title, self.source, self.persona)):
            raise ValueError("Niche title, source and persona cannot be blank.")
        return self


class EconomicsCatalog(NicheInfo):
    series_definitions: tuple[tuple[str, str, str, str, Frequency], ...]
    comparisons: tuple[tuple[str, str, tuple[str, ...]], ...]

    @model_validator(mode="after")
    def validate_series(self) -> "EconomicsCatalog":
        keys = [item[0] for item in self.series_definitions]
        if len(keys) < 4 or len(keys) != len(set(keys)):
            raise ValueError("Economics requires at least four distinct series.")
        comparison_ids = [item[0] for item in self.comparisons]
        if (len(comparison_ids) != len(set(comparison_ids)) or set(keys) & set(comparison_ids)
                or any(not datasets or set(datasets) - set(keys)
                       for _, _, datasets in self.comparisons)):
            raise ValueError("Economics comparisons must have distinct IDs and known series.")
        return self


class TechCatalog(NicheInfo):
    companies: dict[str, tuple[str, str]]
    tickers: tuple[str, ...]
    metrics: dict[str, tuple[str, tuple[str, ...]]]
    derived_metrics: dict[str, tuple[str, str, str, Literal["difference", "percent"]]] = Field(default_factory=dict)
    topic_specs: tuple[tuple[str, str, tuple[str, ...], Frequency], ...]
    comparisons: tuple[tuple[str, str], ...]
    comparison_specs: tuple[tuple[str, str, tuple[str, ...], Frequency], ...] = ()

    @model_validator(mode="after")
    def validate_tech(self) -> "TechCatalog":
        if (not self.tickers or len(set(self.tickers)) != len(self.tickers)
                or any(not name or len(cik) != 10 or not cik.isdigit()
                       for name, cik in self.companies.values())):
            raise ValueError("SEC tickers must be distinct and CIKs must have ten digits.")
        metric_keys = self.metrics.keys() | self.derived_metrics.keys()
        if (not self.metrics or not self.topic_specs
                or any(not tags for _, tags in self.metrics.values())
                or self.metrics.keys() & self.derived_metrics.keys()
                or any(first not in self.metrics or second not in self.metrics
                       for _, first, second, _ in self.derived_metrics.values())
                or any(not metrics or set(metrics) - metric_keys
                       for _, _, metrics, _ in (*self.topic_specs, *self.comparison_specs))
                or any(first not in self.tickers or second not in self.tickers
                       for first, second in self.comparisons)):
            raise ValueError("SEC topics must reference configured tickers and metrics.")
        return self


class SpaceCatalog(NicheInfo):
    methods: dict[str, tuple[str, str | None]]

    @model_validator(mode="after")
    def validate_methods(self) -> "SpaceCatalog":
        if "all" not in self.methods or self.methods["all"][1] is not None:
            raise ValueError("Space catalog requires an unfiltered 'all' method.")
        return self


class StoryTopic(CatalogModel):
    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    wikidata_id: str | None = Field(default=None, pattern=r"^Q[1-9][0-9]*$")
    country_ids: tuple[str, ...] = ()
    region: str | None = None
    culture: str | None = None
    guidance: str | None = None
    categories: tuple[str, ...] = ()
    death_year: int | None = None
    length_profile: Literal["standard", "source_based"] = "standard"
    eligible: bool = True

    @model_validator(mode="after")
    def valid_values(self) -> "StoryTopic":
        if not self.id.strip() or not self.title.strip():
            raise ValueError("Story topic IDs and titles cannot be blank.")
        if any(not item.startswith("Q") or not item[1:].isdigit() or item[1] == "0"
               for item in self.country_ids):
            raise ValueError("Country IDs must be Wikidata Q identifiers.")
        if (len(set(self.categories)) != len(self.categories)
                or any(not re.fullmatch(r"[a-z][a-z0-9_]*", item)
                       for item in self.categories)):
            raise ValueError("Categories must be distinct lowercase identifiers.")
        return self


class StoryCatalogFragment(CatalogModel):
    topics: tuple[StoryTopic, ...] = Field(min_length=1)
    latest_death_year: int | None = None
    length_profile: Literal["standard", "source_based"] = "standard"
    categories: tuple[str, ...] = ()
    region: str | None = None

    @model_validator(mode="after")
    def unique_topics(self) -> "StoryCatalogFragment":
        ids = [topic.id for topic in self.topics]
        titles = [topic.title.casefold() for topic in self.topics]
        qids = [topic.wikidata_id for topic in self.topics if topic.wikidata_id]
        if (len(set(ids)) != len(ids) or len(set(titles)) != len(titles)
                or len(set(qids)) != len(qids)):
            raise ValueError("Story topic IDs, titles and Wikidata IDs must be unique.")
        if (len(set(self.categories)) != len(self.categories)
                or any(not re.fullmatch(r"[a-z][a-z0-9_]*", item)
                       for item in self.categories)):
            raise ValueError("Categories must be distinct lowercase identifiers.")
        if self.latest_death_year is not None and any(
            topic.death_year is None or topic.death_year > self.latest_death_year
            for topic in self.topics
        ):
            raise ValueError("Every topic must have a death year within the catalog's historical cutoff.")
        return self


class StoryCatalog(StoryCatalogFragment):
    persona: str = Field(min_length=1)
    includes: tuple[str, ...] = ()

    @model_validator(mode="after")
    def valid_catalog(self) -> "StoryCatalog":
        if not self.persona.strip():
            raise ValueError("Story persona must be nonempty.")
        if (len(set(self.includes)) != len(self.includes)
                or any(not re.fullmatch(r"[a-z][a-z0-9_]*", name) for name in self.includes)):
            raise ValueError("Story catalog includes must be distinct lowercase identifiers.")
        return self


class SpaceStoryTopic(StoryTopic):
    source_url: str

    @model_validator(mode="after")
    def valid_source(self) -> "SpaceStoryTopic":
        url = urlsplit(self.source_url)
        if (url.scheme != "https" or url.netloc != "science.nasa.gov"
                or not url.path.startswith("/") or url.query or url.fragment):
            raise ValueError("Space stories require an HTTPS NASA Science source URL.")
        return self


class SpaceStoryCatalog(StoryCatalog):
    topics: tuple[SpaceStoryTopic, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def no_includes(self) -> "SpaceStoryCatalog":
        if self.includes:
            raise ValueError("Space story catalogs do not support includes.")
        return self


@lru_cache(maxsize=None)
def load_catalog(name: str, model: type[Model]) -> Model:
    if not name or not name.replace("_", "").isalnum():
        raise ValueError(f"Invalid catalog name: {name!r}")
    path = CATALOG_DIR / f"{name}.yaml"
    try:
        with path.open(encoding="utf-8") as file:
            data = yaml.load(file, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
        return model.model_validate(data)
    except (OSError, yaml.YAMLError, ValueError) as error:
        raise ValueError(f"Invalid niche catalog {path}: {error}") from error


def merge_story_catalogs(
    catalog: StoryCatalog, fragments: list[StoryCatalogFragment],
) -> StoryCatalog:
    data = catalog.model_dump(mode="json", exclude_none=True)
    topics = data["topics"]
    by_id = {topic["id"]: index for index, topic in enumerate(topics)}
    by_title = {topic["title"].casefold(): index for index, topic in enumerate(topics)}
    by_qid = {topic["wikidata_id"]: index for index, topic in enumerate(topics)
              if topic.get("wikidata_id")}
    for fragment in fragments:
        for extra in fragment.topics:
            length_profile = (
                extra.length_profile if extra.length_profile != "standard"
                else fragment.length_profile
            )
            categories = list(dict.fromkeys([*extra.categories, *fragment.categories]))
            matches = {
                index for index in (
                    by_id.get(extra.id), by_title.get(extra.title.casefold()),
                    by_qid.get(extra.wikidata_id) if extra.wikidata_id else None,
                ) if index is not None
            }
            if len(matches) > 1:
                raise ValueError(f"Conflicting story catalog identities for {extra.title!r}.")
            if not matches:
                index = len(topics)
                item = extra.model_dump(mode="json", exclude_none=True)
                item["length_profile"] = length_profile
                item["categories"] = categories
                if not item.get("region") and fragment.region:
                    item["region"] = fragment.region
                topics.append(item)
            else:
                index = matches.pop()
                existing = topics[index]
                if (existing.get("wikidata_id") and extra.wikidata_id
                        and existing["wikidata_id"] != extra.wikidata_id):
                    raise ValueError(f"Conflicting Wikidata IDs for {extra.title!r}.")
                if (existing["title"].casefold() != extra.title.casefold()
                        and not (extra.wikidata_id and existing.get("wikidata_id") == extra.wikidata_id)):
                    raise ValueError(f"Conflicting story titles for ID {extra.id!r}.")
                if (fragment.latest_death_year is not None and existing.get("death_year") is not None
                        and existing["death_year"] > fragment.latest_death_year):
                    raise ValueError(f"Conflicting historical cutoff for {extra.title!r}.")
                for key in ("wikidata_id", "region", "culture", "guidance", "death_year"):
                    if existing.get(key) is None and getattr(extra, key) is not None:
                        existing[key] = getattr(extra, key)
                if length_profile == "source_based":
                    existing["length_profile"] = length_profile
                existing["eligible"] = existing["eligible"] and extra.eligible
                if not existing.get("region") and fragment.region:
                    existing["region"] = fragment.region
                existing["categories"] = list(dict.fromkeys(existing["categories"] + categories))
            by_id[extra.id] = index
            by_title[extra.title.casefold()] = index
            if extra.wikidata_id:
                by_qid[extra.wikidata_id] = index
    return StoryCatalog.model_validate(data)


def load_story_catalog(name: str) -> StoryCatalog:
    catalog = load_catalog(name, StoryCatalog)
    if not catalog.includes:
        return catalog
    if name in catalog.includes:
        raise ValueError(f"Story catalog {name!r} cannot include itself.")
    fragments = [load_catalog(include, StoryCatalogFragment) for include in catalog.includes]
    return merge_story_catalogs(catalog, fragments)
