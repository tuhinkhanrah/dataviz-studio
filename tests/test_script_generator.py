from datetime import date
import json
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from google import genai
from google.genai import errors, types

try:
    import httpx2 as http_client
except ImportError:
    import httpx as http_client

from config.settings import Settings
from core.models import (
    AnomalySignal,
    DatasetSummary,
    MetricSeries,
    Observation,
    ScriptBlueprint,
    ScriptScene,
    StoryContext,
)
from services.script_generator import GeminiScriptGenerator, normalize_monthly_extremes, validate_data_wording
from services.prompt_factory import PromptFactory
from services.video_generator import GeminiVideoGenerator


def test_ai_chart_prompt_uses_selected_window_and_source_data():
    dataset = DatasetSummary(
        niche="economics", title="Prices", source="fixture", metrics=[],
        series=[MetricSeries(
            key="price", label="Price index", unit="index", frequency="annual", source="Example",
            observations=[
                Observation(observed_at=date(2023, 1, 1), value=10),
                Observation(observed_at=date(2024, 1, 1), value=12),
            ],
        )],
    )
    scene = ScriptScene(
        title="Prices", narration="Prices increased.", metric_key="price",
        visual_start=date(2024, 1, 1),
    )
    prompt = PromptFactory.build_data_chart_visual_prompt(dataset, scene)
    assert '"observed_at": "2024-01-01"' in prompt
    assert '"value": 12.0' in prompt
    assert '"observed_at": "2023-01-01"' not in prompt
    assert '"source": "Example"' in prompt
    assert "Do not show any text" not in prompt
    no_chart = scene.model_copy(update={"metric_key": None})
    assert "Do not show any text" in PromptFactory.build_data_chart_visual_prompt(dataset, no_chart)


def test_ai_chart_prompt_includes_secondary_series_used_by_chart():
    dataset = DatasetSummary(niche="economics", title="Prices", source="fixture", metrics=[],
        chart_style="dual_axis", series=[
            MetricSeries(key=key, label=key, unit=unit, frequency="annual", source="Example",
                         observations=[Observation(observed_at=date(2024, 1, 1), value=value)])
            for key, unit, value in [("price", "index", 12), ("rate", "%", 4)]
        ])
    scene = ScriptScene(title="Prices", narration="Prices and rates.", metric_key="price")
    prompt = PromptFactory.build_data_chart_visual_prompt(dataset, scene)
    assert '"label": "price"' in prompt and '"label": "rate"' in prompt
    assert "dual_axis" in prompt
    assert PromptFactory.chart_series_keys(dataset, scene) == ["price", "rate"]


def test_chart_cue_selection_requests_sentence_ranges():
    class Models:
        def generate_content(self, **kwargs):
            self.request = kwargs
            return SimpleNamespace(parsed={"cues": [{
                "scene_index": 0, "start_sentence": 1, "end_sentence": 1, "position": "top",
            }]})

    models = Models()
    generator = GeminiScriptGenerator(Settings(_env_file=None), client=SimpleNamespace(models=models))
    dataset = DatasetSummary(niche="economics", title="Prices", source="fixture", series=[], metrics=[])
    blueprint = ScriptBlueprint(title="Video", hook="Hook", scenes=[
        ScriptScene(title="Prices", narration="Hello. Prices rose.", metric_key="price"),
    ])
    cues = generator.select_chart_cues(dataset, blueprint, [["Hello.", "Prices rose."]])
    assert cues[0].start_sentence == 1 and cues[0].position == "top"
    assert "Prices rose." in models.request["contents"]
    assert "scene_index" in models.request["config"].response_schema["properties"]["cues"]["items"]["required"]


class FixtureModels:
    def __init__(self) -> None:
        self.request = None

    def generate_content(self, **kwargs):
        self.request = kwargs
        return SimpleNamespace(
            parsed={
                "title": "Housing data",
                "hook": "What changed?",
                "scenes": [
                    {
                        "title": f"Home prices {index + 1}",
                        "narration": ("What changed? " if index in (0, 24) else "") + (
                            "Prices moved over time and the available data shows "
                            "a measured change across the observed period. "
                        ) * 3 + "This is important context for the current market.",
                        "metric_key": "home_price",
                        "visual_notes": "Show the trend.",
                        "impact_score": 8,
                        "is_short_highlight": index == 24,
                    }
                    for index in range(25)
                ],
            }
        )


@pytest.mark.parametrize(
    ("video_key", "expected_video_key"),
    [(None, "fixture-script"), ("", "fixture-script"), ("fixture-video", "fixture-video")],
)
def test_gemini_script_and_video_clients_select_independent_keys(monkeypatch, video_key, expected_video_key):
    calls = []
    def create_client(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace()

    monkeypatch.setattr(genai, "Client", create_client)
    settings = Settings(
        _env_file=None, gemini_api_key="fixture-script", gemini_video_api_key=video_key,
    )
    GeminiScriptGenerator(settings)
    GeminiVideoGenerator(settings)
    assert calls == [
        {"api_key": "fixture-script"},
        {"api_key": expected_video_key, "http_options": {"api_version": "v1beta"}},
    ]


def test_gemini_video_key_works_without_script_key_and_rejects_placeholder(monkeypatch):
    calls = []
    monkeypatch.setattr(genai, "Client", lambda **kwargs: calls.append(kwargs))
    settings = Settings(_env_file=None, gemini_api_key=None, gemini_video_api_key="fixture-video")
    GeminiVideoGenerator(settings)
    assert calls[0]["api_key"] == "fixture-video"
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiScriptGenerator(settings)
    invalid = Settings(
        _env_file=None, gemini_api_key="fixture-script", gemini_video_api_key="your_video_key_here",
    )
    with pytest.raises(ValueError, match="GEMINI_VIDEO_API_KEY"):
        GeminiVideoGenerator(invalid)
    missing = Settings(_env_file=None, gemini_api_key=None, gemini_video_api_key=None)
    with pytest.raises(ValueError, match="GEMINI_VIDEO_API_KEY or GEMINI_API_KEY"):
        GeminiVideoGenerator(missing)
    assert len(calls) == 1


def test_gemini_separate_keys_load_from_environment(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fixture-script")
    monkeypatch.setenv("GEMINI_VIDEO_API_KEY", "fixture-video")
    settings = Settings(_env_file=None)
    assert settings.require_gemini_api_key() == "fixture-script"
    assert settings.require_gemini_video_api_key() == "fixture-video"


@pytest.mark.parametrize(
    ("model_override", "expected_model"),
    [(None, "gemini-4-hydrogen"), ("custom-model", "custom-model")],
)
def test_gemini_generator_requests_and_validates_structured_output(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    model_override: str | None,
    expected_model: str,
) -> None:
    if model_override is None:
        monkeypatch.delenv("GEMINI_MODEL", raising=False)
    else:
        monkeypatch.setenv("GEMINI_MODEL", model_override)
    models = FixtureModels()
    dataset = DatasetSummary(
        niche="economics",
        title="Housing data",
        source="fixture",
        series=[
            MetricSeries(
                key="home_price",
                label="Median home price",
                unit="USD",
                frequency="quarterly",
                source="fixture",
                observations=[
                    Observation(observed_at=date(2025, 3, 31), value=400_000)
                ],
            )
        ],
        metrics=[],
    )
    generator = GeminiScriptGenerator(
        Settings(_env_file=None),
        client=SimpleNamespace(models=models),
    )

    with caplog.at_level(logging.INFO):
        script = generator.generate(dataset, "A careful analyst.")

    assert isinstance(script, ScriptBlueprint)
    assert script.scenes[0].metric_key == "home_price"
    assert models.request["model"] == expected_model
    assert models.request["config"].response_mime_type == "application/json"
    assert f"Requesting script from Gemini model '{expected_model}'" in caplog.text
    assert "Script length: 25 scenes" in caplog.text
    assert "Prices moved over time" not in caplog.text


def test_gemini_request_uses_simple_schema_and_validates_response() -> None:
    scene = {
        "title": "Discovery history",
        "narration": "What changed? " + "word " * 20 + "Answer.",
        "metric_key": "discoveries",
        "visual_start": "2023-01-01",
        "visual_end": "2025-12-31",
    }
    payload = {"title": "Planets", "hook": "A discovery", "scenes": [scene] * 5}
    received = []

    def handle(request: http_client.Request) -> http_client.Response:
        body = json.loads(request.content)
        received.append(body)
        return http_client.Response(200, json={
            "candidates": [{
                "content": {"role": "model", "parts": [{"text": json.dumps(payload)}]},
                "finishReason": "STOP",
            }],
        })

    client = genai.Client(
        api_key="fixture-key",
        http_options=types.HttpOptions(client_args={"transport": http_client.MockTransport(handle)}),
    )
    generator = GeminiScriptGenerator(Settings(_env_file=None), client=client)
    dataset = DatasetSummary(niche="science_space", title="Planets", source="fixture", series=[], metrics=[])

    blueprint = generator.generate(dataset, "Analyst", "short")

    assert blueprint.scenes[0].visual_start == date(2023, 1, 1)
    assert blueprint.scenes[0].visual_end == date(2025, 12, 31)
    schema = received[0]["generationConfig"]["responseSchema"]
    scenes = schema["properties"]["scenes"]
    assert "maxItems" not in scenes and "minItems" not in scenes
    fields = scenes["items"]["properties"]
    assert "maxItems" not in fields["comparison_metrics"]
    assert "format" not in fields["visual_start"]
    assert "minimum" not in fields["impact_score"] and "maximum" not in fields["impact_score"]
    assert {"chart_view", "comparison_metrics", "visual_start", "visual_end"} <= fields.keys()


@pytest.mark.parametrize("model", ["gemini-omni-1.2-flash", "models/gemini-omni-1.1-flash"])
def test_video_only_model_is_rejected_for_scripts_without_calling_api(model):
    models = FixtureModels()
    with pytest.raises(ValueError, match="GEMINI_MODEL must be a text model"):
        GeminiScriptGenerator(
            Settings(_env_file=None, gemini_model=model), client=SimpleNamespace(models=models),
        )
    assert models.request is None


def test_script_generator_explains_interactions_only_api_error():
    original = errors.ClientError(400, {
        "error": {"code": 400, "status": "INVALID_ARGUMENT",
                  "message": "This model only supports Interactions API."},
    })
    def generate_content(**kwargs):
        raise original

    generator = GeminiScriptGenerator(
        Settings(_env_file=None, gemini_model="unknown-interactions-model"),
        client=SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)),
    )
    with pytest.raises(ValueError, match="GEMINI_VIDEO_MODEL separately") as error:
        generator._generate_prompt("fixture", "short")
    assert error.value.__cause__ is original


def test_script_generator_propagates_unrelated_client_errors():
    original = errors.ClientError(400, {
        "error": {"code": 400, "status": "INVALID_ARGUMENT", "message": "Invalid schema."},
    })
    def generate_content(**kwargs):
        raise original

    generator = GeminiScriptGenerator(
        Settings(_env_file=None), client=SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)),
    )
    with pytest.raises(errors.ClientError) as error:
        generator._generate_prompt("fixture", "short")
    assert error.value is original


def test_simplified_remote_schema_still_validates_response_locally() -> None:
    scene = {"title": "Scene", "narration": "word " * 22, "impact_score": 15}
    models = SimpleNamespace(generate_content=lambda **kwargs: SimpleNamespace(
        parsed={"title": "Title", "hook": "Hook", "scenes": [scene] * 5},
    ))
    generator = GeminiScriptGenerator(Settings(_env_file=None), client=SimpleNamespace(models=models))
    dataset = DatasetSummary(niche="science_space", title="Planets", source="fixture", series=[], metrics=[])

    with pytest.raises(ValueError, match="impact_score"):
        generator.generate(dataset, "Analyst", "short")


@pytest.mark.parametrize(
    ("video_format", "scene_count", "word_count", "highlights", "error"),
    [
        ("short", 5, 110, 0, None),
        ("short", 6, 125, 0, None),
        ("short", 4, 120, 0, "scenes"),
        ("short", 5, 90, 0, None),
        ("short", 5, 84, 0, "spoken words"),
        ("short", 6, 126, 0, "spoken words"),
        ("long", 25, 1350, 0, None),
        ("all", 30, 1495, 1, None),
        ("all", 30, 1496, 1, "spoken words"),
        ("all", 25, 1400, 0, "exactly one"),
        ("all", 25, 1400, 2, "exactly one"),
    ],
)
def test_format_specific_script_constraints(
    video_format, scene_count, word_count, highlights, error
) -> None:
    quotient, remainder = divmod(word_count, scene_count)
    scenes = [
        {
            "title": f"Scene {index}",
            "narration": " ".join(
                ["What?" if position == 0 and (
                    index == 0 or (video_format == "all" and index == scene_count - 1)
                ) else "answer." if position == quotient + (index < remainder) - 1
                 else "word"
                 for position in range(quotient + (index < remainder))]
            ),
            "is_short_highlight": index >= scene_count - highlights,
        }
        for index in range(scene_count)
    ]
    models = SimpleNamespace(
        generate_content=lambda **kwargs: SimpleNamespace(
            parsed={"title": "Title", "hook": "Hook", "scenes": scenes}
        )
    )
    generator = GeminiScriptGenerator(
        Settings(_env_file=None), client=SimpleNamespace(models=models)
    )
    dataset = DatasetSummary(niche="test", title="Test", source="fixture", series=[], metrics=[])

    if error:
        with pytest.raises(ValueError, match=error):
            generator.generate(dataset, "Analyst", video_format)
    else:
        blueprint = generator.generate(dataset, "Analyst", video_format)
        assert len(blueprint.scenes) == scene_count


@pytest.mark.parametrize(
    ("narrations", "error"),
    [
        (["Sales reached 100 dollars."], None),
        (["Sales reached 101 dollars."], "numeric value"),
        (["  "], "empty scenes"),
        (["One.", "Two."], "one entry per scene"),
    ],
)
def test_short_rewrite_preserves_scene_metadata_and_checks_response(narrations, error):
    models = SimpleNamespace(generate_content=lambda **kwargs: SimpleNamespace(
        parsed={"narrations": narrations},
    ))
    generator = GeminiScriptGenerator(
        Settings(_env_file=None), client=SimpleNamespace(models=models),
    )
    blueprint = ScriptBlueprint.model_validate({
        "title": "Sales", "hook": "A peak", "scenes": [{
            "title": "Sales", "narration": "Sales reached 100 dollars in 2026.",
            "metric_key": "sales", "visual_notes": "Show sales.",
        }],
    })
    if error:
        with pytest.raises(ValueError, match=error):
            generator.shorten_short(blueprint, 72.6)
    else:
        result = generator.shorten_short(blueprint, 72.6)
        assert result.scenes[0].narration == narrations[0]
        assert result.scenes[0].metric_key == "sales"
        assert blueprint.scenes[0].narration.endswith("2026.")


def test_short_rewrite_uses_markdown_template(tmp_path, monkeypatch):
    template = tmp_path / "data_short_rewrite.md"
    template.write_text("Custom $duration seconds: $scenes", encoding="utf-8")
    monkeypatch.setattr("services.prompt_factory.PROMPTS_DIR", tmp_path)
    requests = []

    def generate_content(**kwargs):
        requests.append(kwargs)
        return SimpleNamespace(parsed={"narrations": ["Sales reached $100."]})

    generator = GeminiScriptGenerator(
        Settings(_env_file=None),
        client=SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)),
    )
    blueprint = ScriptBlueprint.model_validate({
        "title": "Sales", "hook": "A peak", "scenes": [{
            "title": "Sales", "narration": "Sales reached $100 in 2026.",
            "visual_notes": "Show sales.",
        }],
    })

    generator.shorten_short(blueprint, 72.6)

    assert requests[0]["contents"].startswith("Custom 72.6 seconds: ")
    assert json.loads(requests[0]["contents"].split(": ", 1)[1]) == [{
        "title": "Sales", "narration": "Sales reached $100 in 2026.",
        "visual_notes": "Show sales.",
    }]


def test_character_story_accepts_source_based_length_without_changing_standard_policy() -> None:
    models = SimpleNamespace(generate_content=lambda **kwargs: SimpleNamespace(
        parsed={"title": "Title", "hook": "Hook", "scenes": [
            {"title": "Scene", "narration": "What happened? A brief supported account."},
        ]},
    ))
    generator = GeminiScriptGenerator(Settings(_env_file=None), client=SimpleNamespace(models=models))
    story = StoryContext(
        niche="world_history", topic_id="person", title="Person",
        source_url="https://en.wikipedia.org/wiki/Person", source_text="Reference",
        length_profile="source_based",
    )
    prompt = PromptFactory.build_story_prompt(story, "Narrator", "long")
    assert "make the story shorter" in prompt
    assert len(generator.generate_story(story, "Narrator", "long").scenes) == 1
    with pytest.raises(ValueError, match="expected 25 to 30"):
        generator.generate_story(story.model_copy(update={"length_profile": "standard"}), "Narrator", "long")
    with pytest.raises(ValueError, match="exactly one"):
        generator.generate_story(story, "Narrator", "all")
    models.generate_content = lambda **kwargs: SimpleNamespace(
        parsed={"title": "Title", "hook": "Hook", "scenes": [
            {"title": "Scene", "narration": "   "},
        ]},
    )
    with pytest.raises(ValueError, match="must contain narration"):
        generator.generate_story(story, "Narrator", "long")


@pytest.mark.parametrize("story_kind", ["general", "nature"])
@pytest.mark.parametrize("length_profile", ["standard", "source_based"])
def test_story_prompts_include_format_specific_narrative_guidance(story_kind, length_profile) -> None:
    story = StoryContext(
        niche="world_history", topic_id="topic", title="Topic",
        source_url="https://example.org", source_text="Reference",
        story_kind=story_kind, length_profile=length_profile,
    )

    short_prompt = PromptFactory.build_story_prompt(story, "Narrator", "short")
    long_prompt = PromptFactory.build_story_prompt(story, "Narrator", "long")
    all_prompt = PromptFactory.build_story_prompt(story, "Narrator", "all")

    assert "Open the first scene's narration" in short_prompt
    assert "statement answering the opening question" in short_prompt
    assert "Begin the first scene's narration with a question" in long_prompt
    assert "statement answering the opening question" in long_prompt
    assert "same question as the long video's first spoken sentence" not in long_prompt
    assert "same question as the long video's first spoken sentence" in all_prompt
    assert "Do not invent facts." in all_prompt
    assert "Do not withhold the answer for suspense" in all_prompt


def test_prompt_includes_recent_titles_and_selected_topic() -> None:
    dataset = DatasetSummary(
        niche="economics", title="Housing and wages", source="fixture",
        series=[], metrics=[], recent_titles=["Last video", "Earlier video"],
    )

    prompt = PromptFactory.build_script_prompt(dataset, "Analyst")

    assert "Focus on this topic: Housing and wages" in prompt
    assert '["Last video", "Earlier video"]' in prompt
    assert "Do not reuse the hook, framing, or topic" in prompt


def test_data_short_prompt_includes_evidence_based_opening_and_ending() -> None:
    dataset = DatasetSummary(
        niche="economics", title="Rates", source="fixture", series=[], metrics=[],
    )

    short_prompt = PromptFactory.build_script_prompt(dataset, "Analyst", "short")
    long_prompt = PromptFactory.build_script_prompt(dataset, "Analyst", "long")

    assert "Open the first scene's narration" in short_prompt
    assert "present the key finding early" in short_prompt
    assert "statement answering the opening question" in short_prompt
    assert "Do not withhold the answer for suspense" in short_prompt
    assert "Begin the first scene's narration with a question" in long_prompt


@pytest.mark.parametrize("video_format", ["short", "long", "all"])
@pytest.mark.parametrize("niche", ["economics", "tech_sec", "science_space"])
def test_data_scripts_end_with_niche_subscription_invitation(niche, video_format) -> None:
    dataset = DatasetSummary(niche=niche, title="Data", source="fixture", series=[], metrics=[])
    scene_count = 5 if video_format == "short" else 25
    words = 22 if video_format == "short" else 55
    scenes = [
        {"title": f"Scene {index}", "narration": (
            ("What changed? " if index == 0 or (video_format == "all" and index == scene_count - 1) else "")
            + "word " * words + "Answer."
        ), "is_short_highlight": video_format == "all" and index == scene_count - 1}
        for index in range(scene_count)
    ]
    models = SimpleNamespace(generate_content=lambda **kwargs: SimpleNamespace(
        parsed={"title": "Title", "hook": "Hook", "scenes": scenes},
    ))
    generator = GeminiScriptGenerator(Settings(_env_file=None), client=SimpleNamespace(models=models))

    script = generator.generate(dataset, "Analyst", video_format)

    expected = {
        "economics": "Like and subscribe for more economic insights.",
        "tech_sec": "Like and subscribe for more company insights.",
        "science_space": "Like and subscribe for more space discoveries.",
    }[niche]
    assert script.scenes[-1].narration.endswith(expected)
    assert all("subscribe for more" not in scene.narration for scene in script.scenes[:-1])
    if video_format == "all":
        assert script.short_scene_index == len(script.scenes) - 1
        assert script.scenes[-1].narration.startswith("What changed?")


@pytest.mark.parametrize("video_format", ["short", "long", "all"])
@pytest.mark.parametrize(
    ("niche", "story_kind"),
    [
        ("science_space", "general"),
        ("nostalgia", "general"),
        ("mythology", "general"),
        ("world_history", "general"),
        ("city_history", "general"),
        ("engineering", "general"),
        ("business_history", "general"),
        ("food_history", "general"),
        ("world_land_animals", "nature"),
        ("world_aquatic_animals", "nature"),
        ("world_trees", "nature"),
        ("world_birds", "nature"),
        ("world_flowers", "nature"),
        ("world_insects", "nature"),
    ],
)
def test_story_scripts_end_with_niche_subscription_invitation(niche, story_kind, video_format) -> None:
    story = StoryContext(
        niche=niche, topic_id="topic", title="Topic",
        source_url="https://example.org", source_text="Reference", story_kind=story_kind,
        length_profile="source_based",
    )

    scene_count = 5 if video_format == "short" else 2
    scenes = [
        {"title": f"Scene {index}", "narration": (
            ("What happened? " if index == 0 or (video_format == "all" and index == scene_count - 1) else "")
            + "word " * 22 + "Answer."
        ), "is_short_highlight": video_format == "all" and index == scene_count - 1}
        for index in range(scene_count)
    ]
    models = SimpleNamespace(generate_content=lambda **kwargs: SimpleNamespace(
        parsed={"title": "Title", "hook": "Hook", "scenes": scenes},
    ))
    generator = GeminiScriptGenerator(Settings(_env_file=None), client=SimpleNamespace(models=models))

    script = generator.generate_story(story, "Narrator", video_format)

    assert "Like and subscribe for more" in script.scenes[-1].narration
    assert script.scenes[-1].narration.endswith(".")
    assert all("subscribe for more" not in scene.narration for scene in script.scenes[:-1])
    if video_format == "all":
        assert script.short_scene_index == len(script.scenes) - 1
        assert script.scenes[-1].narration.startswith("What happened?")


def test_data_short_rewrite_preserves_application_subscription_invitation() -> None:
    blueprint = ScriptBlueprint.model_validate({
        "title": "Title", "hook": "Hook",
        "scenes": [{
            "title": "Conclusion",
            "narration": "A supported conclusion. Subscribe for more economic insights.",
        }],
    })
    requests = []

    def generate_content(**kwargs):
        requests.append(kwargs)
        return SimpleNamespace(parsed={"narrations": ["A shorter conclusion."]})

    generator = GeminiScriptGenerator(
        Settings(_env_file=None), client=SimpleNamespace(
            models=SimpleNamespace(generate_content=generate_content),
        ),
    )
    rewritten = generator.shorten_short(blueprint, 65)

    assert "Subscribe for more economic insights." not in requests[0]["contents"]
    assert rewritten.scenes[-1].narration == "A shorter conclusion. Subscribe for more economic insights."
    assert blueprint.scenes[-1].narration == "A supported conclusion. Subscribe for more economic insights."


@pytest.mark.parametrize(
    ("narrations", "highlight", "error"),
    [
        (["The data rose.", "What changed? It rose."], 1, "first spoken sentence"),
        (["The data rose. What changed?", "What changed? It rose."], 1, "first spoken sentence"),
        (["What changed? It rose.", "What changed?"], 1, "answer statement"),
        (["What changed? It rose.", "What changed? ..."], 1, "answer statement"),
        (["What changed? It rose.", "What changed? It rose."], 0, "final scene must be"),
        (["What changed? It rose.", "Why? It rose."], 1, "same question"),
        (["What changed? It rose.", "What changed? It rose. Subscribe for more."], 1, "own like-and-subscribe"),
        (["What changed in the U.S.? It rose.", "What changed in the U.S.? It rose."], 1, None),
    ],
)
def test_all_format_requires_one_final_question_answer_highlight(narrations, highlight, error):
    models = SimpleNamespace(generate_content=lambda **kwargs: SimpleNamespace(parsed={
        "title": "Title", "hook": "Hook", "scenes": [
            {"title": f"Scene {index}", "narration": narration, "is_short_highlight": index == highlight}
            for index, narration in enumerate(narrations)
        ],
    }))
    generator = GeminiScriptGenerator(Settings(_env_file=None), client=SimpleNamespace(models=models))
    if error:
        with pytest.raises(ValueError, match=error):
            generator._generate_prompt("fixture", "all", source_based=True, niche="world_history")
    else:
        result = generator._generate_prompt("fixture", "all", source_based=True, niche="world_history")
        assert result.scenes[-1].narration.endswith("Like and subscribe for more stories from history.")
        assert "subscribe" not in result.scenes[0].narration


@pytest.mark.parametrize(
    ("rewritten", "error"),
    [
        ("What changed? Sales rose.", None),
        ("Sales rose.", "first spoken sentence"),
        ("What changed? Why?", "answer statement"),
        ("Why did sales rise? Sales rose.", "preserve the opening question"),
        ("What changed? Sales rose. Like and subscribe for more.", "own like-and-subscribe"),
    ],
)
def test_new_short_rewrite_preserves_question_answer_and_invitation(rewritten, error):
    invitation = "Like and subscribe for more economic insights."
    blueprint = ScriptBlueprint.model_validate({
        "title": "Sales", "hook": "What changed?", "scenes": [{
            "title": "Sales", "narration": f"What changed? Sales rose over time. {invitation}",
        }],
    })
    requests = []

    def generate_content(**kwargs):
        requests.append(kwargs)
        return SimpleNamespace(parsed={"narrations": [rewritten]})

    generator = GeminiScriptGenerator(
        Settings(_env_file=None), client=SimpleNamespace(
            models=SimpleNamespace(generate_content=generate_content),
        ),
    )
    if error:
        with pytest.raises(ValueError, match=error):
            generator.shorten_short(blueprint, 65)
    else:
        result = generator.shorten_short(blueprint, 65)
        assert invitation not in requests[0]["contents"]
        assert result.scenes[0].narration == f"{rewritten} {invitation}"
        assert blueprint.scenes[0].narration.endswith(f"Sales rose over time. {invitation}")


def test_single_scene_highlight_receives_only_one_subscription_invitation() -> None:
    story = StoryContext(
        niche="world_history", topic_id="topic", title="Topic",
        source_url="https://example.org", source_text="Reference", length_profile="source_based",
    )
    models = SimpleNamespace(generate_content=lambda **kwargs: SimpleNamespace(
        parsed={"title": "Title", "hook": "Hook", "scenes": [{
            "title": "Scene", "narration": "What happened? A supported conclusion.",
            "is_short_highlight": True,
        }]},
    ))
    generator = GeminiScriptGenerator(Settings(_env_file=None), client=SimpleNamespace(models=models))

    script = generator.generate_story(story, "Narrator", "all")

    assert script.scenes[0].narration.count("Like and subscribe") == 1


@pytest.mark.parametrize("niche", ["economics", "tech_sec", "science_space"])
@pytest.mark.parametrize("video_format", ["short", "long"])
def test_data_prompt_encourages_relevant_stories_without_unsupported_claims(
    niche, video_format,
) -> None:
    dataset = DatasetSummary(niche=niche, title="Data", source="fixture", series=[], metrics=[])
    prompt = PromptFactory.build_script_prompt(dataset, "Analyst", video_format)
    assert f'"niche": "{niche}"' in prompt
    assert "an opening question" in prompt
    assert "Write a specific, engaging title of at most 100 characters" in prompt
    assert "Do not invent costs, personal outcomes, causes, predictions" in prompt
    assert "do not promise a publishing frequency" in prompt


def test_prompt_includes_timeframe_and_anomaly_evidence() -> None:
    signal = AnomalySignal(
        series_key="rate", latest_date=date(2026, 1, 8), previous_date=date(2026, 1, 1),
        latest_value=5, previous_value=4, change=1, change_unit="percentage points",
        percentile=0.9, baseline_count=20, is_52_week_high=True,
    )
    dataset = DatasetSummary(
        niche="economics", title="Rates", source="fixture", series=[], metrics=[],
        timeframe_years=5, anomaly=signal,
    )
    prompt = PromptFactory.build_script_prompt(dataset, "Analyst")
    assert '"timeframe_years": 5' in prompt
    assert '"series_key": "rate"' in prompt
    assert '"change_magnitude_percentile": 90.0' in prompt
    assert '"percentile": 0.9' not in prompt
    assert '"is_52_week_high": true' in prompt
    assert "not a prediction or evidence of causation" in prompt


def test_data_wording_rejects_fraction_and_ambiguous_percentile() -> None:
    signal = AnomalySignal(
        series_key="rate", latest_date=date(2026, 12, 14), previous_date=date(2026, 12, 7),
        latest_value=5.015, previous_value=5.286, change=-5.13, change_unit="percent",
        percentile=0.9, baseline_count=60,
    )
    dataset = DatasetSummary(niche="economics", title="Diesel", source="fixture",
                             series=[], metrics=[], anomaly=signal)
    def script(text):
        return ScriptBlueprint(title="Diesel", hook="Diesel prices", scenes=[
            ScriptScene(title="Changes", narration=text),
        ])

    with pytest.raises(ValueError, match="does not match"):
        validate_data_wording(dataset, script("The absolute change ranks at the 0.9 percentile."))
    with pytest.raises(ValueError, match="absolute change magnitude"):
        validate_data_wording(dataset, script("The drop ranks at the 90th percentile."))
    with pytest.raises(ValueError, match="absolute change magnitude"):
        validate_data_wording(dataset, script("The drop is in the 90th percentile. The absolute price fell."))
    validate_data_wording(dataset, script("The magnitude of the change ranks at the 90th percentile."))


@pytest.mark.parametrize("second_valid", [True, False])
def test_data_generation_retries_invalid_wording_once(monkeypatch, caplog, second_valid) -> None:
    signal = AnomalySignal(
        series_key="rate", latest_date=date(2026, 12, 14), previous_date=date(2026, 12, 7),
        latest_value=5, previous_value=4, change=1, change_unit="percent",
        percentile=0.9, baseline_count=60,
    )
    dataset = DatasetSummary(niche="economics", title="Rates", source="fixture",
                             series=[], metrics=[], anomaly=signal)
    invalid = ScriptBlueprint(title="Rates", hook="What changed?", scenes=[
        ScriptScene(title="Changes", narration="The change ranks at the 90th percentile."),
    ])
    valid = invalid.model_copy(update={"scenes": [
        invalid.scenes[0].model_copy(update={
            "narration": "The rates changed over the observed period.",
        }),
    ]})
    generator = GeminiScriptGenerator(Settings(_env_file=None), client=SimpleNamespace())
    generate = MagicMock(side_effect=[invalid, valid if second_valid else invalid])
    monkeypatch.setattr(generator, "_generate_prompt", generate)

    if second_valid:
        assert generator.generate(dataset, "Analyst", "short") == valid
    else:
        with pytest.raises(ValueError, match="remains invalid after one retry.*absolute change magnitude"):
            generator.generate(dataset, "Analyst", "short")
    assert generate.call_count == 2
    assert "absolute change magnitude" in generate.call_args_list[1].args[0]
    assert '"change_magnitude_percentile":' not in generate.call_args_list[1].args[0]
    assert "Do not mention percentiles" in generate.call_args_list[1].args[0]
    assert "additional text generation charges may apply" in caplog.text


def test_data_generation_does_not_retry_other_errors(monkeypatch) -> None:
    dataset = DatasetSummary(niche="economics", title="Rates", source="fixture", series=[], metrics=[])
    generator = GeminiScriptGenerator(Settings(_env_file=None), client=SimpleNamespace())
    generate = MagicMock(side_effect=RuntimeError("provider unavailable"))
    monkeypatch.setattr(generator, "_generate_prompt", generate)
    with pytest.raises(RuntimeError, match="provider unavailable"):
        generator.generate(dataset, "Analyst", "short")
    generate.assert_called_once()


def test_data_wording_retry_uses_the_same_dataset_with_gemini_response() -> None:
    signal = AnomalySignal(
        series_key="rate", latest_date=date(2026, 12, 14), previous_date=date(2026, 12, 7),
        latest_value=5, previous_value=4, change=1, change_unit="percent",
        percentile=0.9, baseline_count=60,
    )
    dataset = DatasetSummary(niche="economics", title="Rates", source="fixture",
                             series=[], metrics=[], anomaly=signal)
    scenes = [{
        "title": f"Scene {index}",
        "narration": ("What changed? " if index == 0 else "") + (
            "The observed data shows a change across the recorded period, "
            "and the supplied evidence provides useful context for this trend. "
        ),
    } for index in range(5)]
    scenes[1]["narration"] += "The change ranks at the 90th percentile."
    corrected = [dict(scene) for scene in scenes]
    corrected[1]["narration"] = corrected[1]["narration"].replace(
        "The change ranks at the 90th percentile.", "The reported change provides context.",
    )
    models = SimpleNamespace(generate_content=MagicMock(side_effect=[
        SimpleNamespace(parsed={"title": "Rates", "hook": "Rates", "scenes": scenes}),
        SimpleNamespace(parsed={"title": "Rates", "hook": "Rates", "scenes": corrected}),
    ]))
    generator = GeminiScriptGenerator(Settings(_env_file=None), client=SimpleNamespace(models=models))

    blueprint = generator.generate(dataset, "Analyst", "short")

    assert "percentile" not in blueprint.scenes[1].narration
    assert models.generate_content.call_count == 2
    retry_prompt = models.generate_content.call_args_list[1].kwargs["contents"]
    assert '"change_magnitude_percentile":' not in retry_prompt
    assert '"latest_value": 5.0' in retry_prompt
    assert "Do not mention percentiles" in retry_prompt
    assert "absolute change magnitude" in retry_prompt


@pytest.mark.parametrize(("field", "expected"), [
    ("title", "title"), ("hook", "hook"),
    ("scene_title", "scenes[0].title"), ("narration", "scenes[0].narration"),
    ("visual_notes", "scenes[0].visual_notes"),
])
def test_invalid_percentile_error_identifies_script_field(field, expected) -> None:
    signal = AnomalySignal(
        series_key="rate", latest_date=date(2026, 12, 14), previous_date=date(2026, 12, 7),
        latest_value=5, previous_value=4, change=1, change_unit="percent",
        percentile=0.9, baseline_count=60,
    )
    dataset = DatasetSummary(niche="economics", title="Rates", source="fixture",
                             series=[], metrics=[], anomaly=signal)
    claim = "The change ranks at the 90th percentile."
    scene = {"title": "Rates", "narration": "Rates changed.", "visual_notes": ""}
    if field in ("scene_title", "narration", "visual_notes"):
        scene["title" if field == "scene_title" else field] = claim
    blueprint = ScriptBlueprint(
        title=claim if field == "title" else "Rates",
        hook=claim if field == "hook" else "Rates changed.",
        scenes=[ScriptScene(**scene)],
    )
    with pytest.raises(ValueError) as error:
        validate_data_wording(dataset, blueprint)
    assert str(error.value).startswith(f"{expected}:")


def test_quarterly_fred_script_rejects_months_without_changing_other_series() -> None:
    series = MetricSeries(key="imports", label="Imports", unit="USD", frequency="quarterly",
                          source="https://fred.stlouisfed.org/series/IMPGS",
                          observations=[Observation(observed_at=date(2026, 7, 1), value=5)])
    dataset = DatasetSummary(niche="economics", title="Imports", source="fixture",
                             series=[series], metrics=[])
    blueprint = ScriptBlueprint(title="Imports", hook="Imports rose.", scenes=[
        ScriptScene(title="Imports", narration="Imports rose in July 2026.", metric_key="imports"),
    ])
    with pytest.raises(ValueError, match="quarters, not months"):
        validate_data_wording(dataset, blueprint)
    fixed = blueprint.model_copy(update={"scenes": [
        blueprint.scenes[0].model_copy(update={"narration": "Imports rose in the third quarter of 2026."}),
    ]})
    validate_data_wording(dataset, fixed)
    weekly = series.model_copy(update={"frequency": "weekly"})
    validate_data_wording(dataset.model_copy(update={"series": [weekly]}), blueprint)


def test_quarterly_wording_retry_keeps_anomaly_percentile(monkeypatch) -> None:
    signal = AnomalySignal(
        series_key="imports", latest_date=date(2026, 7, 1), previous_date=date(2026, 4, 1),
        latest_value=5, previous_value=4, change=1, change_unit="percent",
        percentile=0.9, baseline_count=20,
    )
    series = MetricSeries(key="imports", label="Imports", unit="USD", frequency="quarterly",
                          source="https://fred.stlouisfed.org/series/IMPGS",
                          observations=[Observation(observed_at=date(2026, 7, 1), value=5)])
    dataset = DatasetSummary(niche="economics", title="Imports", source="fixture",
                             series=[series], metrics=[], anomaly=signal)
    invalid = ScriptBlueprint(title="Imports", hook="Imports rose.", scenes=[
        ScriptScene(title="Imports", narration="Imports rose in July.", metric_key="imports"),
    ])
    valid = invalid.model_copy(update={"scenes": [
        invalid.scenes[0].model_copy(update={"narration": "Imports rose in the third quarter."}),
    ]})
    generator = GeminiScriptGenerator(Settings(_env_file=None), client=SimpleNamespace())
    generate = MagicMock(side_effect=[invalid, valid])
    monkeypatch.setattr(generator, "_generate_prompt", generate)

    assert generator.generate(dataset, "Analyst", "short") == valid
    retry_prompt = generate.call_args_list[1].args[0]
    assert '"change_magnitude_percentile": 90.0' in retry_prompt
    assert "Do not mention percentiles" not in retry_prompt


def test_monthly_anomaly_uses_month_wording_without_changing_weekly_series() -> None:
    signal = AnomalySignal(
        series_key="cpi", latest_date=date(2026, 11, 1), previous_date=date(2025, 11, 1),
        latest_value=110, previous_value=100, change=10, change_unit="percent",
        percentile=0.9, baseline_count=20, is_52_week_high=True,
    )
    monthly = MetricSeries(
        key="cpi", label="CPI", unit="index", frequency="monthly", source="fixture",
        observations=[Observation(observed_at=date(2026, 11, 1), value=110)],
    )
    dataset = DatasetSummary(
        niche="economics", title="CPI", source="fixture", series=[monthly], metrics=[], anomaly=signal,
    )
    blueprint = ScriptBlueprint(
        title="52-week high", hook="A 52-week high.", scenes=[
            ScriptScene(title="52-week high", narration="A 52-week high.", metric_key="cpi"),
            ScriptScene(title="Conclusion", narration="The 52\u2011week high is notable."),
        ],
    )
    normalized = normalize_monthly_extremes(dataset, blueprint)
    assert normalized.title == "12-month high"
    assert normalized.scenes[1].narration == "The 12-month high is notable."
    assert blueprint.title == "52-week high"
    prompt = PromptFactory.build_script_prompt(dataset, "Analyst")
    assert '"is_12_month_high": true' in prompt
    assert '"is_52_week_high"' not in prompt
    weekly = monthly.model_copy(update={"frequency": "weekly"})
    assert normalize_monthly_extremes(dataset.model_copy(update={"series": [weekly]}), blueprint) == blueprint


def test_mixed_frequency_wording_only_changes_the_monthly_scene() -> None:
    series = [
        MetricSeries(key=key, label=key, unit="index", frequency=frequency, source="fixture",
                     observations=[Observation(observed_at=date(2026, 1, 1), value=1)])
        for key, frequency in (("monthly", "monthly"), ("weekly", "weekly"))
    ]
    dataset = DatasetSummary(niche="economics", title="Mixed", source="fixture", series=series, metrics=[])
    blueprint = ScriptBlueprint(title="Data", hook="Data", scenes=[
        ScriptScene(title="Monthly", narration="A 52-week high.", metric_key="monthly"),
        ScriptScene(title="Weekly", narration="A 52-week high.", metric_key="weekly"),
    ])
    result = normalize_monthly_extremes(dataset, blueprint)
    assert result.scenes[0].narration == "A 12-month high."
    assert result.scenes[1].narration == "A 52-week high."
    trailing = blueprint.model_copy(update={"scenes": [
        blueprint.scenes[0].model_copy(update={"narration": "The highest reading in the past 52 weeks."}),
    ]})
    assert normalize_monthly_extremes(dataset, trailing).scenes[0].narration == (
        "The highest reading in the past 12 months."
    )
