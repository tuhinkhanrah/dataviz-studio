import argparse
import logging
import os
import re
import tempfile
import time
from pathlib import Path
from urllib.parse import quote, unquote, urlencode, urlsplit

import requests
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from config.catalogs import CATALOG_DIR, StoryCatalog
from core.http import create_http_session

logger = logging.getLogger(__name__)
ENDPOINT = "https://query.wikidata.org/sparql"
WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "DataVizStudio/1.0 (educational research)"
QID = re.compile(r"Q[1-9][0-9]*\Z")
ARTICLE_URL_SAFE = "/()!$&'*,;=:@"


class SourceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    queries: list[str] = Field(default_factory=list)
    taxon_roots: list[str] = Field(default_factory=list)
    exclude_taxon_roots: list[str] = Field(default_factory=list)
    tree_categories: list[str] = Field(default_factory=list)
    resolve_existing: bool = False
    exclude_titles: list[str] = Field(default_factory=list)
    exclude_prefixes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_sources(self) -> "SourceConfig":
        if not (self.queries or self.taxon_roots or self.tree_categories):
            raise ValueError("At least one source query, taxon root, or tree category is required.")
        if any(not QID.fullmatch(root) for root in self.taxon_roots + self.exclude_taxon_roots):
            raise ValueError("Taxon roots must be Wikidata Q identifiers.")
        if any(not category.startswith("Category:Trees of ") for category in self.tree_categories):
            raise ValueError("Tree categories must be Wikipedia 'Trees of' categories.")
        return self


def _read_sources() -> dict[str, SourceConfig]:
    path = CATALOG_DIR / "story_sources.yaml"
    with path.open(encoding="utf-8") as file:
        raw = yaml.load(file, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid story source configuration: {path}")
    if any(not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", name)
           for name in raw):
        raise ValueError(f"Invalid niche name in story source configuration: {path}")
    return {name: SourceConfig.model_validate(value) for name, value in raw.items()}


def _query_rows(session: requests.Session, query: str) -> list[dict]:
    response = session.get(
        ENDPOINT, params={"query": query, "format": "json"},
        headers={"User-Agent": USER_AGENT}, timeout=120,
    )
    response.raise_for_status()
    try:
        bindings = response.json()["results"]["bindings"]
    except (KeyError, TypeError) as error:
        raise ValueError("Invalid Wikidata query response.") from error
    if not isinstance(bindings, list):
        raise ValueError("Invalid Wikidata query result list.")
    return bindings


def _taxon_query(root: str) -> str:
    return (
        "SELECT ?item ?article WHERE { "
        f"?item wdt:P105 wd:Q7432; wdt:P171* wd:{root}. "
        "?article schema:about ?item; schema:isPartOf <https://en.wikipedia.org/>. }"
    )


def _wikipedia_query(session: requests.Session, params: dict) -> dict:
    time.sleep(1)
    response = session.get(
        WIKIPEDIA_API, params={"action": "query", "format": "json", "formatversion": 2, **params},
        headers={"User-Agent": USER_AGENT}, timeout=120,
    )
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict) or "error" in data or not isinstance(data.get("query"), dict):
        raise ValueError("Invalid Wikipedia API response.")
    return data


def _tree_rows(session: requests.Session, categories: list[str]) -> list[dict]:
    titles: set[str] = set()
    for category in categories:
        continuation: str | None = None
        category_count = 0
        while True:
            params = {"list": "categorymembers", "cmtitle": category,
                      "cmtype": "page", "cmnamespace": 0, "cmlimit": 500}
            if continuation:
                params["cmcontinue"] = continuation
            data = _wikipedia_query(session, params)
            members = data["query"].get("categorymembers")
            if not isinstance(members, list):
                raise ValueError(f"Invalid Wikipedia category response for {category}.")
            for member in members:
                if not isinstance(member, dict) or not isinstance(member.get("title"), str):
                    raise ValueError(f"Invalid Wikipedia category member for {category}.")
                titles.add(member["title"])
                category_count += 1
            continuation_data = data.get("continue")
            if continuation_data is None:
                break
            if not isinstance(continuation_data, dict) or not isinstance(
                continuation_data.get("cmcontinue"), str,
            ):
                raise ValueError(f"Invalid Wikipedia continuation for {category}.")
            continuation = continuation_data["cmcontinue"]
        if not category_count:
            logger.warning("Tree category %s contained no direct article pages.", category)
        logger.info("Read tree category %s; %d distinct page titles so far.", category, len(titles))
    sorted_titles = sorted(titles)
    rows = []
    articles: list[str] = []

    def article_query(batch: list[str]) -> str:
        return (
            "SELECT ?item ?article WHERE { "
            f"VALUES ?article {{ {' '.join(batch)} }} "
            "?article schema:about ?item; schema:isPartOf <https://en.wikipedia.org/>. "
            "?item wdt:P105 wd:Q7432. }"
        )

    for title in sorted_titles:
        article = f"<https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'), safe=ARTICLE_URL_SAFE)}>"
        candidate = article_query([*articles, article])
        url_length = len(ENDPOINT) + 1 + len(urlencode({"query": candidate, "format": "json"}))
        if url_length > 6000:
            if not articles:
                raise ValueError(f"Wikipedia article title is too long to query: {title!r}.")
            rows.extend(_query_rows(session, article_query(articles)))
            articles = [article]
            single = article_query(articles)
            if len(ENDPOINT) + 1 + len(urlencode({"query": single, "format": "json"})) > 6000:
                raise ValueError(f"Wikipedia article title is too long to query: {title!r}.")
        else:
            articles.append(article)
    if articles:
        rows.extend(_query_rows(session, article_query(articles)))
    if len(rows) < len(titles):
        logger.info(
            "Skipped %d category pages without a canonical species-ranked Wikidata article.",
            len(titles) - len(rows),
        )
    if not rows:
        raise ValueError("Tree categories returned no species; existing catalog was not changed.")
    return rows


def fetch_rows(session: requests.Session, source: SourceConfig) -> list[dict]:
    rows = []
    for query in source.queries:
        rows.extend(_query_rows(session, query))
    for root in source.taxon_roots:
        result = _query_rows(session, _taxon_query(root))
        logger.info("Taxon root %s returned %d rows.", root, len(result))
        if not result:
            raise ValueError(f"Taxon root {root} returned no topics; existing catalog was not changed.")
        rows.extend(result)
    if source.tree_categories:
        rows.extend(_tree_rows(session, source.tree_categories))
    excluded = set()
    for root in source.exclude_taxon_roots:
        result = _query_rows(session, _taxon_query(root))
        logger.info("Excluded taxon root %s returned %d rows.", root, len(result))
        if not result:
            raise ValueError(f"Excluded taxon root {root} returned no topics; existing catalog was not changed.")
        excluded.update(row["item"]["value"] for row in result)
    if excluded:
        rows = [row for row in rows if row["item"]["value"] not in excluded]
    if not rows:
        raise ValueError("Wikidata returned no topics; existing catalog was not changed.")
    return rows


def resolve_existing_ids(session: requests.Session, catalog: StoryCatalog) -> StoryCatalog:
    data = catalog.model_dump(mode="json", exclude_none=True, exclude_unset=True)
    topics = data["topics"]
    unresolved = [topic for topic in topics if not topic.get("wikidata_id")]
    known_ids = {topic["wikidata_id"]: topic["id"] for topic in topics if topic.get("wikidata_id")}
    for start in range(0, len(unresolved), 50):
        batch = unresolved[start:start + 50]
        result = _wikipedia_query(session, {
            "prop": "pageprops", "ppprop": "wikibase_item", "redirects": 1,
            "titles": "|".join(topic["title"] for topic in batch),
        })
        query = result["query"]
        pages = query.get("pages")
        if not isinstance(pages, list):
            raise ValueError("Invalid Wikipedia page properties response.")
        redirects = {}
        for entry in query.get("normalized", []) + query.get("redirects", []):
            if not isinstance(entry, dict) or not all(isinstance(entry.get(k), str) for k in ("from", "to")):
                raise ValueError("Invalid Wikipedia redirect response.")
            redirects[entry["from"]] = entry["to"]
        by_title = {page["title"]: page for page in pages if isinstance(page, dict) and "title" in page}
        for topic in batch:
            title = topic["title"]
            seen = set()
            while title in redirects:
                if title in seen:
                    raise ValueError(f"Redirect loop for {topic['title']!r}.")
                seen.add(title)
                title = redirects[title]
            page = by_title.get(title, {})
            qid = page.get("pageprops", {}).get("wikibase_item")
            if not isinstance(qid, str) or not QID.fullmatch(qid):
                raise ValueError(f"Cannot resolve a Wikidata ID for existing topic {topic['title']!r}.")
            if qid in known_ids:
                raise ValueError(
                    f"Existing topics {known_ids[qid]!r} and {topic['id']!r} resolve to {qid}."
                )
            topic["wikidata_id"] = qid
            known_ids[qid] = topic["id"]
    return StoryCatalog.model_validate(data)


def merge_topics(catalog: StoryCatalog, source: SourceConfig, rows: list[dict]) -> StoryCatalog:
    data = catalog.model_dump(mode="json", exclude_none=True, exclude_unset=True)
    topics = data["topics"]
    by_id = {item["id"] for item in topics}
    by_qid = {item["wikidata_id"]: item for item in topics if item.get("wikidata_id")}
    by_title = {item["title"].casefold(): item for item in topics}
    added = []
    invalid_countries = 0
    for row in rows:
        try:
            entity = row["item"]["value"]
            article = row["article"]["value"]
            if not isinstance(entity, str) or not isinstance(article, str):
                raise ValueError("Wikidata item and article must be strings.")
            if not entity.startswith("http://www.wikidata.org/entity/"):
                raise ValueError(f"Invalid Wikidata entity URL: {entity}")
            qid = entity.rsplit("/", 1)[-1]
            parsed = urlsplit(article)
            if (not QID.fullmatch(qid) or parsed.scheme != "https"
                    or parsed.netloc != "en.wikipedia.org"
                    or not parsed.path.startswith("/wiki/") or parsed.query or parsed.fragment):
                raise ValueError("Wikidata returned an invalid item or Wikipedia article URL.")
            title = unquote(parsed.path.removeprefix("/wiki/")).replace("_", " ")
            if not title.strip():
                raise ValueError("Wikidata returned an empty article title.")
            if title in source.exclude_titles or any(title.startswith(p) for p in source.exclude_prefixes):
                continue
            item = by_qid.get(qid) or by_title.get(title.casefold())
            if item is None:
                topic_id = f"wikidata_{qid.lower()}"
                if topic_id in by_id:
                    raise ValueError(f"Wikidata topic ID collides with existing ID: {topic_id}")
                item = {"id": topic_id, "title": title, "wikidata_id": qid}
                added.append(item)
                by_id.add(topic_id)
                by_title[title.casefold()] = item
            elif item.get("wikidata_id") not in (None, qid):
                raise ValueError(f"Conflicting Wikidata IDs for article {title!r}.")
            else:
                item["wikidata_id"] = qid
            by_qid[qid] = item
            if "country" in row:
                country = row["country"]["value"].rsplit("/", 1)[-1]
                if QID.fullmatch(country):
                    country_ids = item.setdefault("country_ids", [])
                    if country not in country_ids:
                        country_ids.append(country)
                        country_ids.sort()
                else:
                    invalid_countries += 1
        except (KeyError, TypeError, AttributeError) as error:
            raise ValueError("Invalid Wikidata topic row.") from error
    if invalid_countries:
        logger.warning("Skipped %d non-entity country values from Wikidata.", invalid_countries)
    added.sort(key=lambda item: (item["title"].casefold(), item["id"]))
    data["topics"] = topics + added
    return StoryCatalog.model_validate(data)


def _write_catalog(path: Path, catalog: StoryCatalog) -> None:
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False,
        ) as file:
            temporary = Path(file.name)
            os.fchmod(file.fileno(), path.stat().st_mode & 0o777)
            yaml.dump(
                catalog.model_dump(mode="json", exclude_none=True, exclude_unset=True),
                file, Dumper=getattr(yaml, "CSafeDumper", yaml.SafeDumper),
                sort_keys=False, allow_unicode=True, width=100,
            )
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> int:
    sources = _read_sources()
    parser = argparse.ArgumentParser(description="Merge public Wikidata topics into story catalogs.")
    parser.add_argument("--niche", choices=tuple(sources), required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    path = CATALOG_DIR / f"{args.niche}.yaml"
    with path.open(encoding="utf-8") as file:
        catalog = StoryCatalog.model_validate(
            yaml.load(file, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
        )
    source = sources[args.niche]
    session = create_http_session()
    if source.resolve_existing:
        catalog = resolve_existing_ids(session, catalog)
    updated = merge_topics(catalog, source, fetch_rows(session, source))
    _write_catalog(path, updated)
    logger.info("Catalog %s: %d topics (%+d).", args.niche, len(updated.topics),
                len(updated.topics) - len(catalog.topics))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
