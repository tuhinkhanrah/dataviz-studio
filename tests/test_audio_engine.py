import asyncio
import json
import logging
from pathlib import Path

import pytest

from config.settings import Settings
from core.models import ScriptScene
from services.audio_engine import EdgeSpeechSynthesizer, _speech_text, prepare_narration, validate_resume_voice


def test_prepare_narration_reuses_only_complete_saved_audio(tmp_path):
    class Engine:
        def __init__(self):
            self.calls = 0

        async def synthesize_scenes(self, scenes, destination):
            self.calls += 1
            destination.mkdir(exist_ok=True)
            paths = [destination / f"scene_{index:02d}.mp3" for index in range(1, len(scenes) + 1)]
            for path in paths:
                path.write_bytes(b"audio")
            return paths

    engine = Engine()
    scenes = [ScriptScene(title="One", narration="One"), ScriptScene(title="Two", narration="Two")]
    first, timings = asyncio.run(prepare_narration(engine, scenes, tmp_path, timed=False, reuse_existing=True))
    assert timings is None and engine.calls == 1
    assert asyncio.run(prepare_narration(engine, scenes, tmp_path, timed=False, reuse_existing=True))[0] == first
    assert engine.calls == 1
    first[1].unlink()
    asyncio.run(prepare_narration(engine, scenes, tmp_path, timed=False, reuse_existing=True))
    assert engine.calls == 2
    asyncio.run(prepare_narration(engine, scenes, tmp_path, timed=False, reuse_existing=False))
    assert engine.calls == 3


@pytest.mark.parametrize("saved", ["continuous_visuals", "scene_images", "image_story", "hybrid_visuals"])
def test_prepare_narration_never_recreates_missing_timing_after_visual_planning(tmp_path, saved):
    (tmp_path / saved).mkdir()
    scenes = [ScriptScene(title="One", narration="One")]
    with pytest.raises(ValueError, match="missing narration or timing files"):
        asyncio.run(prepare_narration(object(), scenes, tmp_path, timed=True, reuse_existing=True))


def test_prepare_narration_does_not_replace_partial_provenance_bound_audio(tmp_path):
    audio = tmp_path / "audio"
    audio.mkdir()
    existing = audio / "scene_01.mp3"
    existing.write_bytes(b"saved audio")
    (tmp_path / "narration_provenance.json").write_text("{}")
    scenes = [ScriptScene(title="One", narration="One"), ScriptScene(title="Two", narration="Two")]
    with pytest.raises(ValueError, match="missing audio"):
        asyncio.run(prepare_narration(object(), scenes, tmp_path, timed=False, reuse_existing=True))
    assert existing.read_bytes() == b"saved audio"


def test_configured_niche_voices_and_default_fallback() -> None:
    settings = Settings(_env_file=None, default_voice="en-US-FallbackNeural")
    expected = {
        "economics": "en-US-ChristopherNeural", "tech_sec": "en-US-AndrewNeural",
        "science_space": "en-US-EmmaNeural", "nostalgia": "en-US-JennyNeural",
        "mythology": "en-US-GuyNeural", "world_history": "en-US-SteffanNeural",
        "city_history": "en-US-BrianNeural", "world_land_animals": "en-US-AvaNeural",
        "world_aquatic_animals": "en-US-AvaNeural", "world_trees": "en-US-JennyNeural",
        "world_birds": "en-US-EmmaNeural", "world_flowers": "en-US-JennyNeural",
        "world_insects": "en-US-AvaNeural",
    }
    assert {name: settings.voice_for_niche(name) for name in expected} == expected
    assert settings.voice_for_niche("unconfigured") == "en-US-FallbackNeural"
    assert EdgeSpeechSynthesizer(settings).voice == "en-US-FallbackNeural"


@pytest.mark.parametrize("contents", [
    "voices: [not, a, mapping]", "voices:\n  economics: '   '\n",
    "voices:\n  Bad-Niche: en-US-JennyNeural\n", "other: value\n", "voices: [\n",
])
def test_invalid_voice_config_fails_explicitly(tmp_path, contents):
    config = tmp_path / "voices.yaml"
    config.write_text(contents, encoding="utf-8")
    settings = Settings(_env_file=None, voice_config_file=config)
    with pytest.raises(ValueError, match="Invalid voice configuration"):
        settings.voice_for_niche("economics")


def test_missing_voice_config_fails_explicitly(tmp_path):
    settings = Settings(_env_file=None, voice_config_file=tmp_path / "missing.yaml")
    with pytest.raises(ValueError, match="Invalid voice configuration"):
        settings.voice_for_niche("economics")


def test_both_tts_modes_use_configured_voice(tmp_path, monkeypatch):
    received = []

    class Communicate:
        def __init__(self, text, voice):
            received.append(voice)

        async def save(self, audio, metadata=None):
            Path(audio).write_bytes(b"audio")
            if metadata is not None:
                Path(metadata).write_text('{"type":"SentenceBoundary"}\n', encoding="utf-8")

    monkeypatch.setattr("services.audio_engine.edge_tts.Communicate", Communicate)
    engine = EdgeSpeechSynthesizer(Settings(_env_file=None), "nostalgia")
    scenes = [ScriptScene(title="Scene", narration="Words")]
    asyncio.run(engine.synthesize("Words", tmp_path / "single.mp3"))
    asyncio.run(engine.synthesize_scenes_timed(scenes, tmp_path / "timed"))
    assert received == ["en-US-JennyNeural", "en-US-JennyNeural"]


def test_resume_voice_metadata_rejects_mismatch_and_handles_legacy_audio(tmp_path):
    metadata_path = tmp_path / "run_metadata.json"
    metadata_path.write_text('{"video_format":"short"}', encoding="utf-8")
    engine = EdgeSpeechSynthesizer(Settings(_env_file=None), "nostalgia")
    with pytest.raises(ValueError, match="does not match"):
        validate_resume_voice(
            engine, {"tts_voice": "en-US-AndrewNeural"}, metadata_path, tmp_path, 2,
            may_synthesize=True, timed=False,
        )
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    (audio_dir / "scene_01.mp3").write_bytes(b"old audio")
    with pytest.raises(ValueError, match="older run without saved TTS voice"):
        validate_resume_voice(engine, {}, metadata_path, tmp_path, 2, may_synthesize=True, timed=False)
    (audio_dir / "scene_02.mp3").write_bytes(b"old audio")
    validate_resume_voice(engine, {}, metadata_path, tmp_path, 2, may_synthesize=True, timed=False)
    with pytest.raises(ValueError, match="older run without saved TTS voice"):
        validate_resume_voice(engine, {}, metadata_path, tmp_path, 2, may_synthesize=True, timed=True)


def test_legacy_resume_without_audio_persists_voice_before_synthesis(tmp_path):
    metadata_path = tmp_path / "run_metadata.json"
    metadata = {"video_format": "short"}
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    engine = EdgeSpeechSynthesizer(Settings(_env_file=None), "nostalgia")
    validate_resume_voice(engine, metadata, metadata_path, tmp_path, 1, may_synthesize=True, timed=False)
    assert json.loads(metadata_path.read_text(encoding="utf-8"))["tts_voice"] == "en-US-JennyNeural"


def test_speech_text_normalizes_percentages_and_currency_without_changing_values() -> None:
    assert _speech_text("Rates: 4%, 7.15%; prices: $393,300 and $1.05.") == (
        "Rates: four percent, 7.15 percent; prices: 393,300 dollars and 1 dollar and 5 cents."
    )
    assert _speech_text("$1.2 billion, $0.01 and $1.234") == (
        "1.2 billion dollars, 1 cent and $1.234"
    )


def test_synthesizer_sends_normalized_text_to_edge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    received = []

    class Communicate:
        def __init__(self, text, voice):
            received.append(text)

        async def save(self, destination):
            Path(destination).write_bytes(b"audio")

    monkeypatch.setattr("services.audio_engine.edge_tts.Communicate", Communicate)
    asyncio.run(EdgeSpeechSynthesizer(Settings(_env_file=None)).synthesize("4%", tmp_path / "audio.mp3"))
    assert received == ["four percent"]


def test_audio_progress_tracks_completion_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    engine = EdgeSpeechSynthesizer(Settings(_env_file=None))
    scenes = [
        ScriptScene(title="One", narration="First private narration"),
        ScriptScene(title="Two", narration="Second private narration"),
    ]

    async def synthesize(text: str, destination: Path) -> Path:
        if destination.name == "scene_01.mp3":
            await asyncio.sleep(0.01)
        return destination

    monkeypatch.setattr(engine, "synthesize", synthesize)
    with caplog.at_level(logging.INFO):
        paths = asyncio.run(engine.synthesize_scenes(scenes, tmp_path))

    assert [path.name for path in paths] == ["scene_01.mp3", "scene_02.mp3"]
    assert "Narration complete: 1/2 scenes (scene 2)" in caplog.text
    assert "Narration complete: 2/2 scenes (scene 1)" in caplog.text
    assert "private narration" not in caplog.text


def test_timed_narration_saves_spoken_sentence_boundaries(tmp_path, monkeypatch):
    class Communicate:
        def __init__(self, text, voice):
            self.text = text

        async def save(self, audio, metadata):
            Path(audio).write_bytes(b"audio")
            Path(metadata).write_text(json.dumps({
                "type": "SentenceBoundary", "offset": 0, "duration": 10_000_000, "text": self.text,
            }) + "\n", encoding="utf-8")

    monkeypatch.setattr("services.audio_engine.edge_tts.Communicate", Communicate)
    scenes = [ScriptScene(title="Scene", narration="Rates are 4%.")]
    audio, timing = asyncio.run(
        EdgeSpeechSynthesizer(Settings(_env_file=None)).synthesize_scenes_timed(scenes, tmp_path)
    )
    assert audio[0].read_bytes() == b"audio"
    assert json.loads(timing[0].read_text())["text"] == "Rates are four percent."
