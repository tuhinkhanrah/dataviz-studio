from pathlib import Path
from urllib.parse import urlencode

import pytest
import yaml
from pydantic import ValidationError

from config.catalogs import (
    StoryCatalog, StoryCatalogFragment, load_catalog, load_story_catalog, merge_story_catalogs,
)
from core.models import Topic
from niches.food_content import cattle_meat_term
from niches.refresh_story_catalogs import (
    SourceConfig, _tree_rows, _write_catalog, fetch_rows, merge_topics, resolve_existing_ids,
)
from niches.story_rotation import StoryRotation
from services.prompt_factory import PromptFactory


def test_global_catalogs_have_broad_representative_coverage():
    cases = {
        "mythology": (200, {"Greek mythology", "Japanese mythology", "Yoruba mythology"}),
        "world_history": (500, {"History of India", "History of China", "History of Brazil"}),
        "city_history": (10000, {"Kolkata", "Accra", "Tokyo", "Quito"}),
    }
    for name, (minimum, expected) in cases.items():
        catalog = load_catalog(name, StoryCatalog)
        assert len(catalog.topics) >= minimum
        assert expected <= {entry.title for entry in catalog.topics}
    cities = load_catalog("city_history", StoryCatalog)
    assert len({country for entry in cities.topics for country in entry.country_ids}) >= 100


def test_food_history_catalog_covers_global_research_leads():
    topics = load_catalog("food_history", StoryCatalog).topics
    assert len(topics) >= 1800
    for category, title in (
        ("africa", "Berbere"), ("asia", "Pad thai"), ("middle_east", "Tabbouleh"),
        ("europe", "Spanish omelette"), ("americas", "Acarajé"), ("oceania", "Kālua"),
        ("ingredients", "Cinnamon"),
    ):
        assert any(topic.title == title and category in topic.categories for topic in topics)
    assert all(cattle_meat_term(topic.title) is None for topic in topics)
    assert {"kitfo", "biltong", "bulgogi", "lomo_saltado", "hamburger"}.isdisjoint(
        topic.id for topic in topics
    )
    assert {"mofongo", "pizza", "butter_chicken", "lassi", "cheese"} <= {
        topic.id for topic in topics
    }


@pytest.mark.parametrize(("name", "minimum", "title", "qid"), [
    ("engineering", 1847, "Howrah Bridge", "Q739641"),
    ("business_history", 2461, "Midway Games", "Q149947"),
])
def test_new_catalogs_have_unique_research_candidates(name, minimum, title, qid):
    topics = load_catalog(name, StoryCatalog).topics
    assert len(topics) >= minimum
    assert len({topic.id for topic in topics}) == len(topics)
    assert len({topic.wikidata_id for topic in topics}) == len(topics)
    assert any(topic.title == title and topic.wikidata_id == qid for topic in topics)


@pytest.mark.parametrize(
    ("name", "minimum", "legacy_id", "title", "qid"),
    [
        ("world_land_animals", 100000, "tiger", "Hirola", "Q623439"),
        ("world_aquatic_animals", 20000, "blue_whale", "Vampire squid", "Q2509902"),
        ("world_trees", 4000, "banyan", "Adansonia grandidieri", "Q311325"),
        ("world_birds", 10000, "indian_peafowl", "Black-fronted piping guan", "Q944945"),
        ("world_flowers", 30000, "sacred_lotus", "Brassia keiliana", "Q4678322"),
    ],
)
def test_nature_catalogs_preserve_ids_and_include_rare_species(name, minimum, legacy_id, title, qid):
    catalog = load_catalog(name, StoryCatalog)
    assert len(catalog.topics) >= minimum
    assert any(topic.id == legacy_id for topic in catalog.topics)
    assert any(topic.title == title and topic.wikidata_id == qid for topic in catalog.topics)


def test_unusual_insect_catalog_has_distinct_researchable_categories():
    catalog = load_catalog("world_insects", StoryCatalog)
    assert catalog.length_profile == "source_based"
    assert len(catalog.topics) >= 40
    by_id = {topic.id: topic for topic in catalog.topics}
    for topic_id, title, category in (
        ("orchid_mantis", "Hymenopus coronatus", "mantises"),
        ("giraffe_weevil", "Giraffe weevil", "beetles"),
        ("glasswing_butterfly", "Greta oto", "moths_butterflies"),
        ("brazilian_treehopper", "Bocydium globulare", "true_bugs"),
        ("saharan_silver_ant", "Saharan silver ant", "ants_bees_wasps"),
        ("indian_giant_water_bug", "Lethocerus indicus", "aquatic_insects"),
    ):
        assert by_id[topic_id].title == title
        assert category in by_id[topic_id].categories
    assert all(topic.wikidata_id and topic.categories for topic in catalog.topics)


def test_story_rotation_preserves_legacy_history_after_catalog_expands(tmp_path):
    old = Topic(id="istanbul", title="History of Istanbul", angle="istanbul", datasets=("istanbul",))
    new = Topic(id="wikidata_q60", title="New York City", angle="wikidata_q60", datasets=("wikidata_q60",))
    with StoryRotation(tmp_path, "city_history").locked() as rotation:
        rotation.record(old, "old video")
    with StoryRotation(tmp_path, "city_history").locked() as rotation:
        assert rotation.available([old, new]) == [new]


def test_indian_subcontinent_category_covers_specific_and_rare_subjects():
    cases = {
        "world_history": (
            300,
            {"Vedic period", "Mohenjo-daro", "Harappa", "Maurya Empire",
             "Chutia kingdom", "Nidhanpur copperplate inscription"},
        ),
        "mythology": (
            300,
            {"Vedic mythology", "Sanamahism", "Meitei mythology",
             "Marang Buru", "Bathouism"},
        ),
    }
    for name, (minimum, expected) in cases.items():
        topics = [topic for topic in load_catalog(name, StoryCatalog).topics
                  if "indian_subcontinent" in topic.categories]
        assert len(topics) >= minimum
        assert expected <= {topic.title for topic in topics}


def test_character_fragment_preserves_existing_ids_and_combines_categories(tmp_path):
    base = StoryCatalog.model_validate({
        "persona": "Narrator",
        "topics": [
            {"id": "legacy", "title": "Ashoka", "wikidata_id": "Q8589",
             "categories": ["indian_subcontinent"], "guidance": "Original guidance"},
        ],
    })
    fragment = StoryCatalogFragment.model_validate({
        "latest_death_year": 1599,
        "length_profile": "source_based",
        "categories": ["indian_history_figures"],
        "region": "Indian subcontinent",
        "topics": [
            {"id": "wikidata_q8589", "title": "Ashoka", "wikidata_id": "Q8589",
             "death_year": -232},
            {"id": "new", "title": "Scholar", "death_year": 1500},
        ],
    })
    merged = merge_story_catalogs(base, [fragment])
    assert [topic.id for topic in merged.topics] == ["legacy", "new"]
    assert merged.topics[0].guidance == "Original guidance"
    assert merged.topics[0].categories == ("indian_subcontinent", "indian_history_figures")
    assert all(topic.length_profile == "source_based" for topic in merged.topics)
    assert all(topic.region == "Indian subcontinent" for topic in merged.topics)
    assert base.topics[0].categories == ("indian_subcontinent",)
    with StoryRotation(tmp_path, "world_history").locked() as rotation:
        old = Topic(id="legacy", title="Ashoka", angle="legacy", datasets=("legacy",))
        new = Topic(id="new", title="Scholar", angle="new", datasets=("new",))
        rotation.record(old, "previous video")
        assert rotation.select([old, new], allowed_ids={"legacy", "new"}) == new


@pytest.mark.parametrize("year", [None, 1600, 1948])
def test_historical_fragment_rejects_missing_or_modern_death_dates(year):
    with pytest.raises(ValidationError, match="historical cutoff"):
        StoryCatalogFragment.model_validate({
            "latest_death_year": 1599,
            "topics": [{"id": "person", "title": "Person", "death_year": year}],
        })


def test_character_fragment_rejects_conflicting_identities():
    base = StoryCatalog.model_validate({
        "persona": "Narrator", "topics": [
            {"id": "first", "title": "First", "wikidata_id": "Q1"},
            {"id": "second", "title": "Second", "wikidata_id": "Q2"},
        ],
    })
    fragment = StoryCatalogFragment.model_validate({
        "topics": [{"id": "first", "title": "Second", "wikidata_id": "Q2"}],
    })
    with pytest.raises(ValueError, match="Conflicting story catalog identities"):
        merge_story_catalogs(base, [fragment])


@pytest.mark.parametrize(("base_eligible", "fragment_eligible"), [
    (True, False), (False, True), (False, False),
])
def test_character_fragment_cannot_reenable_an_ineligible_existing_topic(
    base_eligible, fragment_eligible,
):
    base = StoryCatalog.model_validate({
        "persona": "Narrator", "topics": [
            {"id": "legacy", "title": "Figure", "wikidata_id": "Q1", "eligible": base_eligible},
        ],
    })
    fragment = StoryCatalogFragment.model_validate({
        "topics": [
            {"id": "new", "title": "Figure", "wikidata_id": "Q1", "eligible": fragment_eligible},
        ],
    })
    merged = merge_story_catalogs(base, [fragment])
    assert merged.topics[0].id == "legacy"
    assert merged.topics[0].eligible is False


def test_character_catalogs_include_figures_and_exclude_modern_history():
    cases = (
        ("world_history", "indian_history_figures",
         {"Ashoka", "Chandragupta Maurya", "Rajaraja I", "Maharana Pratap"}, 550),
        ("mythology", "indian_mythology_figures",
         {"Rama", "Krishna", "Draupadi", "Lainingthou Sanamahi", "Marang Buru", "Rishabhanatha"}, 700),
    )
    for niche, category, expected, minimum in cases:
        fragment = load_catalog(category, StoryCatalogFragment)
        catalog = load_story_catalog(niche)
        figures = [topic for topic in catalog.topics if category in topic.categories]
        assert len(figures) >= minimum
        qids = {topic.wikidata_id for topic in figures if topic.wikidata_id}
        titles = {topic.title.casefold() for topic in figures}
        assert all(
            topic.wikidata_id in qids if topic.wikidata_id else topic.title.casefold() in titles
            for topic in fragment.topics
        )
        assert expected <= {topic.title for topic in figures}
        assert all(topic.length_profile == "source_based" for topic in figures)
        assert all("indian_subcontinent" in topic.categories for topic in figures)
        if niche == "world_history":
            assert fragment.latest_death_year == 1599
            assert all(topic.death_year is not None and topic.death_year < 1600 for topic in figures)
            assert {"Mahatma Gandhi", "Jawaharlal Nehru", "Shivaji"}.isdisjoint(
                topic.title for topic in figures
            )
        base = load_catalog(niche, StoryCatalog)
        for original in base.topics:
            if original.title in expected:
                assert next(topic.id for topic in figures if topic.title == original.title) == original.id


def test_refresh_preserves_legacy_ids_guidance_and_merges_countries(tmp_path):
    catalog = StoryCatalog.model_validate({
        "persona": "Narrator",
        "topics": [{
            "id": "kyoto", "title": "History of Kyoto", "wikidata_id": "Q34600",
            "guidance": "Focus on evidence.", "region": "East Asia",
            "categories": ["local_history"], "eligible": False,
        }],
    })
    source = SourceConfig(queries=["query"], exclude_titles=["Excluded"])
    rows = [
        {"item": {"value": "http://www.wikidata.org/entity/Q34600"},
         "article": {"value": "https://en.wikipedia.org/wiki/Kyoto"},
         "country": {"value": "http://www.wikidata.org/entity/Q17"}},
        {"item": {"value": "http://www.wikidata.org/entity/Q60"},
         "article": {"value": "https://en.wikipedia.org/wiki/New_York_City"}},
        {"item": {"value": "http://www.wikidata.org/entity/Q60"},
         "article": {"value": "https://en.wikipedia.org/wiki/New_York_City"}},
        {"item": {"value": "http://www.wikidata.org/entity/Q12"},
         "article": {"value": "https://en.wikipedia.org/wiki/Excluded"}},
    ]
    merged = merge_topics(catalog, source, rows)
    assert len(merged.topics) == 2
    assert merged.topics[0].id == "kyoto"
    assert merged.topics[0].guidance == "Focus on evidence."
    assert merged.topics[0].region == "East Asia"
    assert merged.topics[0].categories == ("local_history",)
    assert merged.topics[0].eligible is False
    assert merged.topics[0].country_ids == ("Q17",)
    assert merged.topics[1].id == "wikidata_q60"
    assert merge_topics(merged, source, rows) == merged
    path = tmp_path / "catalog.yaml"
    path.write_text("original")
    path.chmod(0o640)
    _write_catalog(path, merged)
    assert path.stat().st_mode & 0o777 == 0o640
    assert StoryCatalog.model_validate(yaml.safe_load(path.read_text())) == merged
    assert list(tmp_path.iterdir()) == [path]


def test_refresh_resolves_legacy_redirects_and_preserves_rotation_ids(monkeypatch):
    from niches import refresh_story_catalogs as refresh

    catalog = StoryCatalog.model_validate({
        "persona": "Narrator", "topics": [
            {"id": "legacy", "title": "Gray wolf", "guidance": "Keep this."},
        ],
    })
    monkeypatch.setattr(refresh, "_wikipedia_query", lambda *args: {"query": {
        "redirects": [{"from": "Gray wolf", "to": "Wolf"}],
        "pages": [{"title": "Wolf", "pageprops": {"wikibase_item": "Q18498"}}],
    }})
    linked = resolve_existing_ids(None, catalog)
    row = {"item": {"value": "http://www.wikidata.org/entity/Q18498"},
           "article": {"value": "https://en.wikipedia.org/wiki/Wolf"}}
    merged = merge_topics(linked, SourceConfig(taxon_roots=["Q7377"]), [row])
    assert len(merged.topics) == 1
    assert (merged.topics[0].id, merged.topics[0].title, merged.topics[0].guidance) == (
        "legacy", "Gray wolf", "Keep this.",
    )
    assert merged.topics[0].wikidata_id == "Q18498"
    assert catalog.topics[0].wikidata_id is None


def test_refresh_rejects_duplicate_legacy_identities(monkeypatch):
    from niches import refresh_story_catalogs as refresh

    catalog = StoryCatalog.model_validate({
        "persona": "Narrator", "topics": [
            {"id": "first", "title": "Wolf"},
            {"id": "second", "title": "Gray wolf"},
        ],
    })
    monkeypatch.setattr(refresh, "_wikipedia_query", lambda *args: {"query": {
        "redirects": [{"from": "Gray wolf", "to": "Wolf"}],
        "pages": [{"title": "Wolf", "pageprops": {"wikibase_item": "Q18498"}}],
    }})
    with pytest.raises(ValueError, match="resolve to Q18498"):
        resolve_existing_ids(None, catalog)


def test_refresh_preserves_explicit_and_inherited_length_profiles(monkeypatch, tmp_path):
    from niches import refresh_story_catalogs as refresh

    catalog = StoryCatalog.model_validate({
        "persona": "Narrator", "length_profile": "source_based", "topics": [
            {"id": "explicit", "title": "Wolf", "length_profile": "standard"},
            {"id": "inherited", "title": "Fox"},
        ],
    })
    monkeypatch.setattr(refresh, "_wikipedia_query", lambda *args: {"query": {"pages": [
        {"title": "Wolf", "pageprops": {"wikibase_item": "Q1"}},
        {"title": "Fox", "pageprops": {"wikibase_item": "Q2"}},
    ]}})
    resolved = resolve_existing_ids(None, catalog)
    row = {"item": {"value": "http://www.wikidata.org/entity/Q3"},
           "article": {"value": "https://en.wikipedia.org/wiki/Bear"}}
    merged = merge_topics(resolved, SourceConfig(taxon_roots=["Q7377"]), [row])
    path = tmp_path / "catalog.yaml"
    path.touch()
    _write_catalog(path, merged)
    saved = StoryCatalog.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    assert saved.length_profile == "source_based"
    assert saved.topics[0].length_profile == "standard"
    assert "length_profile" in saved.topics[0].model_fields_set
    assert all("length_profile" not in topic.model_fields_set for topic in saved.topics[1:])


def test_taxon_refresh_excludes_aquatic_clades_and_rejects_empty_roots(monkeypatch):
    from niches import refresh_story_catalogs as refresh

    land = {"item": {"value": "http://www.wikidata.org/entity/Q1"},
            "article": {"value": "https://en.wikipedia.org/wiki/Land"}}
    aquatic = {"item": {"value": "http://www.wikidata.org/entity/Q2"},
               "article": {"value": "https://en.wikipedia.org/wiki/Aquatic"}}
    monkeypatch.setattr(
        refresh, "_query_rows", lambda session, query: [aquatic] if "wd:Q160" in query else [land, aquatic],
    )
    source = SourceConfig(taxon_roots=["Q7377"], exclude_taxon_roots=["Q160"])
    assert fetch_rows(None, source) == [land]
    monkeypatch.setattr(refresh, "_query_rows", lambda *args: [])
    with pytest.raises(ValueError, match="returned no topics"):
        fetch_rows(None, source)


def test_tree_refresh_paginates_and_filters_to_species(monkeypatch):
    from niches import refresh_story_catalogs as refresh

    requests = []
    def wikipedia(session, params):
        requests.append(params)
        if "cmcontinue" not in params:
            return {"query": {"categorymembers": [{"title": "Tree one"}]},
                    "continue": {"cmcontinue": "next"}}
        return {"query": {"categorymembers": [{"title": "Tree two"}]}}

    queries = []
    def wikidata(session, query):
        queries.append(query)
        return [{"item": {"value": "http://www.wikidata.org/entity/Q1"},
                 "article": {"value": "https://en.wikipedia.org/wiki/Tree_one"}}]

    monkeypatch.setattr(refresh, "_wikipedia_query", wikipedia)
    monkeypatch.setattr(refresh, "_query_rows", wikidata)
    rows = _tree_rows(None, ["Category:Trees of Asia"])
    assert len(rows) == 1 and rows[0]["item"]["value"].endswith("Q1")
    assert requests[1]["cmcontinue"] == "next"
    assert "https://en.wikipedia.org/wiki/Tree_one" in queries[0]
    assert "https://en.wikipedia.org/wiki/Tree_two" in queries[0]
    assert "wdt:P105 wd:Q7432" in queries[0]


def test_tree_refresh_rejects_empty_species_results(monkeypatch):
    from niches import refresh_story_catalogs as refresh

    monkeypatch.setattr(refresh, "_wikipedia_query", lambda *args: {
        "query": {"categorymembers": [{"title": "Tree one"}]},
    })
    monkeypatch.setattr(refresh, "_query_rows", lambda *args: [])
    with pytest.raises(ValueError, match="Tree categories returned no species"):
        _tree_rows(None, ["Category:Trees of Asia"])


def test_tree_refresh_limits_encoded_wikidata_request_length(monkeypatch):
    from niches import refresh_story_catalogs as refresh

    titles = [f"Tree {index:03d} " + "x" * 100 for index in range(100)]
    monkeypatch.setattr(refresh, "_wikipedia_query", lambda *args: {
        "query": {"categorymembers": [{"title": title} for title in titles]},
    })
    queries = []
    def query(session, text):
        queries.append(text)
        return [{"item": {"value": "http://www.wikidata.org/entity/Q1"},
                 "article": {"value": "https://en.wikipedia.org/wiki/Tree"}}]

    monkeypatch.setattr(refresh, "_query_rows", query)
    _tree_rows(None, ["Category:Trees of Asia"])
    assert len(queries) > 1
    assert all(len(refresh.ENDPOINT) + 1 + len(urlencode({"query": q, "format": "json"})) <= 6000
               for q in queries)
    assert all(sum(title.replace(" ", "_") in q for q in queries) == 1 for title in titles)


def test_catalogs_reject_duplicates_and_untrusted_import_urls():
    with pytest.raises(ValidationError, match="unique"):
        StoryCatalog.model_validate({
            "persona": "Narrator", "topics": [
                {"id": "a", "title": "One"}, {"id": "a", "title": "Two"},
            ],
        })
    with pytest.raises(ValidationError, match="Categories"):
        StoryCatalog.model_validate({
            "persona": "Narrator", "topics": [
                {"id": "a", "title": "One", "categories": ["not valid"]},
            ],
        })
    catalog = StoryCatalog.model_validate({"persona": "Narrator", "topics": [{"id": "a", "title": "A"}]})
    row = {"item": {"value": "http://www.wikidata.org/entity/Q42"},
           "article": {"value": "https://example.com/wiki/Wrong"}}
    with pytest.raises(ValueError, match="invalid item or Wikipedia"):
        merge_topics(catalog, SourceConfig(queries=["query"]), [row])


def test_prompt_templates_validate_placeholders_without_expanding_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    import services.prompt_factory as module

    monkeypatch.setattr(module, "PROMPTS_DIR", tmp_path)
    path = tmp_path / "sample.md"
    path.write_text("Topic: $topic", encoding="utf-8")
    assert PromptFactory._render("sample", topic="A $other title") == "Topic: A $other title"
    path.write_text("No placeholder", encoding="utf-8")
    with pytest.raises(ValueError, match="placeholders"):
        PromptFactory._render("sample", topic="A")


def test_video_prompt_directions_are_editable_templates(tmp_path, monkeypatch):
    import services.prompt_factory as module

    monkeypatch.setattr(module, "PROMPTS_DIR", tmp_path)
    (tmp_path / "data_chart_overlay_visual.md").write_text("Keep $position clear.", encoding="utf-8")
    (tmp_path / "video_continuation.md").write_text("Extend:", encoding="utf-8")
    (tmp_path / "video_reference.md").write_text("Anchor:", encoding="utf-8")
    scene = "Scene costs $5.  "
    assert PromptFactory.add_chart_overlay_direction(scene, "bottom") == scene + " Keep bottom clear."
    assert PromptFactory.build_video_continuation_prompt(scene) == "Extend: " + scene
    assert PromptFactory.build_video_reference_prompt(scene) == "Anchor: " + scene
    (tmp_path / "data_chart_overlay_visual.md").write_text("No position.", encoding="utf-8")
    with pytest.raises(ValueError, match="placeholders"):
        PromptFactory.add_chart_overlay_direction(scene, "top")


def test_city_research_prioritizes_history_section():
    from types import SimpleNamespace
    from config.settings import Settings
    from niches.story_niche import CityHistoryNiche

    extract = "Introduction. " * 200 + "\n== History ==\nThe city was founded long ago.\n== Geography ==\nOther details."
    response = SimpleNamespace(
        raise_for_status=lambda: None,
        json=lambda: {"query": {"pages": [{"title": "History of Istanbul", "extract": extract}]}},
    )
    niche = CityHistoryNiche(Settings(_env_file=None), session=SimpleNamespace(get=lambda *args, **kwargs: response))
    story = niche.fetch_story(niche.topics()[0])
    assert "The city was founded long ago." in story.source_text
    assert "Other details." not in story.source_text
