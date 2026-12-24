import asyncio
import json
import logging
import os
import re
import tempfile
from pathlib import Path

import edge_tts

from config.settings import Settings
from core.interfaces import SpeechSynthesizer
from core.models import ScriptScene

logger = logging.getLogger(__name__)

_SMALL_NUMBERS = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
    "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
    "sixteen", "seventeen", "eighteen", "nineteen", "twenty",
)
_PERCENT = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*%")
_DOLLARS = re.compile(
    r"(?<![\w$])\$(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d{1,2}))?"
    r"(?![\d,]|\.\d)(?:\s+(thousand|million|billion|trillion)\b)?",
    re.IGNORECASE,
)


def _speech_text(text: str) -> str:
    def percent(match: re.Match[str]) -> str:
        value = match.group(1)
        if value.isdigit() and int(value) < len(_SMALL_NUMBERS):
            value = _SMALL_NUMBERS[int(value)]
        return f"{value} percent"

    def dollars(match: re.Match[str]) -> str:
        amount, fraction, magnitude = match.groups()
        if magnitude:
            number = f"{amount}.{fraction}" if fraction is not None else amount
            return f"{number} {magnitude} dollars"
        whole = int(amount.replace(",", ""))
        cents = int((fraction or "").ljust(2, "0"))
        parts = []
        if whole or not cents:
            parts.append(f"{amount} {'dollar' if whole == 1 else 'dollars'}")
        if cents:
            parts.append(f"{cents} {'cent' if cents == 1 else 'cents'}")
        return " and ".join(parts)

    return _DOLLARS.sub(dollars, _PERCENT.sub(percent, text))


async def prepare_timed_narration(
    engine: SpeechSynthesizer, scenes: list[ScriptScene], output_dir: Path,
) -> tuple[list[Path], list[Path]]:
    audio_dir = output_dir / "audio"
    audio = [audio_dir / f"scene_{index:02d}.mp3" for index in range(1, len(scenes) + 1)]
    timings = [audio_dir / f"scene_{index:02d}.boundaries.jsonl" for index in range(1, len(scenes) + 1)]
    if all(path.is_file() for path in audio + timings):
        return audio, timings
    if any((output_dir / name).exists() for name in (
        "continuous_visuals", "scene_images", "image_story", "hybrid_visuals",
    )):
        raise ValueError("Cannot resume paid visuals with missing narration or timing files.")
    return await engine.synthesize_scenes_timed(scenes, audio_dir)


async def prepare_narration(
    engine: SpeechSynthesizer, scenes: list[ScriptScene], output_dir: Path, *,
    timed: bool, reuse_existing: bool,
) -> tuple[list[Path], list[Path] | None]:
    if timed:
        return await prepare_timed_narration(engine, scenes, output_dir)
    audio_dir = output_dir / "audio"
    audio = [audio_dir / f"scene_{index:02d}.mp3" for index in range(1, len(scenes) + 1)]
    if reuse_existing and all(path.is_file() for path in audio):
        return audio, None
    if reuse_existing and (output_dir / "narration_provenance.json").exists():
        raise ValueError("Cannot resume saved narration with missing audio files.")
    return await engine.synthesize_scenes(scenes, audio_dir), None


class EdgeSpeechSynthesizer(SpeechSynthesizer):
    def __init__(self, settings: Settings, niche: str | None = None) -> None:
        self.settings = settings
        self.niche = niche
        self._voice: str | None = None

    @property
    def voice(self) -> str:
        if self._voice is None:
            self._voice = (
                self.settings.voice_for_niche(self.niche)
                if self.niche is not None else self.settings.default_voice
            )
            if not self._voice.strip() or self._voice != self._voice.strip():
                raise ValueError("The configured Edge TTS voice cannot be blank or contain surrounding whitespace.")
        return self._voice

    async def synthesize(self, text: str, destination: Path) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        communicator = edge_tts.Communicate(_speech_text(text), self.voice)
        await communicator.save(str(destination))
        if not destination.is_file() or destination.stat().st_size == 0:
            raise RuntimeError(f"Speech synthesis produced no audio at {destination}.")
        return destination

    async def synthesize_scenes(
        self,
        scenes: list[ScriptScene],
        destination: Path,
        *,
        concurrency: int = 3,
    ) -> list[Path]:
        if concurrency < 1:
            raise ValueError("Audio synthesis concurrency must be at least one.")
        semaphore = asyncio.Semaphore(concurrency)
        completed = 0
        logger.info(
            "Starting Edge TTS with voice '%s' (concurrency %d)",
            self.voice,
            concurrency,
        )

        async def synthesize_one(index: int, scene: ScriptScene) -> Path:
            nonlocal completed
            async with semaphore:
                path = destination / f"scene_{index + 1:02d}.mp3"
                result = await self.synthesize(scene.narration, path)
                completed += 1
                logger.info(
                    "Narration complete: %d/%d scenes (scene %d)",
                    completed,
                    len(scenes),
                    index + 1,
                )
                return result

        return await asyncio.gather(
            *(synthesize_one(index, scene) for index, scene in enumerate(scenes))
        )

    async def synthesize_scenes_timed(
        self, scenes: list[ScriptScene], destination: Path,
    ) -> tuple[list[Path], list[Path]]:
        destination.mkdir(parents=True, exist_ok=True)
        semaphore = asyncio.Semaphore(3)
        logger.info("Starting timed Edge TTS with voice '%s'", self.voice)

        async def synthesize_one(index: int, scene: ScriptScene) -> tuple[Path, Path]:
            audio = destination / f"scene_{index:02d}.mp3"
            timings = destination / f"scene_{index:02d}.boundaries.jsonl"
            async with semaphore:
                with tempfile.TemporaryDirectory(prefix="timed-tts-", dir=destination) as tmp:
                    temporary_audio = Path(tmp) / "audio.mp3"
                    temporary_timings = Path(tmp) / "boundaries.jsonl"
                    communicator = edge_tts.Communicate(_speech_text(scene.narration), self.voice)
                    await communicator.save(str(temporary_audio), str(temporary_timings))
                    if (not temporary_audio.is_file() or not temporary_audio.stat().st_size
                            or not temporary_timings.is_file() or not temporary_timings.stat().st_size):
                        raise RuntimeError(f"Speech synthesis produced no audio or timings for scene {index}.")
                    temporary_audio.replace(audio)
                    temporary_timings.replace(timings)
            return audio, timings

        pairs = await asyncio.gather(*(
            synthesize_one(index, scene) for index, scene in enumerate(scenes, 1)
        ))
        return [pair[0] for pair in pairs], [pair[1] for pair in pairs]


def validate_resume_voice(
    engine: SpeechSynthesizer, metadata: dict[str, object], metadata_path: Path, output_dir: Path,
    scene_count: int, *, may_synthesize: bool, timed: bool,
) -> None:
    audio_dir = output_dir / "audio"
    audio = [audio_dir / f"scene_{index:02d}.mp3" for index in range(1, scene_count + 1)]
    timings = [audio_dir / f"scene_{index:02d}.boundaries.jsonl"
               for index in range(1, scene_count + 1)]
    needs_synthesis = may_synthesize and (
        not all(path.is_file() for path in audio)
        or (timed and not all(path.is_file() for path in timings))
    )
    if not isinstance(engine, EdgeSpeechSynthesizer):
        if "tts_voice" in metadata and needs_synthesis:
            raise ValueError("Cannot regenerate saved Edge TTS narration using a different synthesizer.")
        return
    if "tts_voice" in metadata:
        saved = metadata["tts_voice"]
        if not isinstance(saved, str) or not saved.strip():
            raise ValueError("Saved TTS voice metadata is invalid.")
        if saved != engine.voice:
            raise ValueError(
                f"Resume TTS voice does not match the saved run ({saved}); "
                "restore that voice in the configuration before resuming."
            )
        return
    if not needs_synthesis:
        logger.warning("This older run has no saved TTS voice; reusing its existing narration.")
        return
    if any(audio_dir.glob("*.mp3")) or any(audio_dir.glob("*.boundaries.jsonl")):
        raise ValueError(
            "Cannot regenerate incomplete narration from an older run without saved TTS voice metadata. "
            "Restore its missing audio and timings or start a new run."
        )
    if not metadata_path.is_file():
        raise ValueError("Cannot resume narration generation without saved run metadata.")
    metadata["tts_voice"] = engine.voice
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=metadata_path.parent, delete=False,
        ) as file:
            temporary = Path(file.name)
            json.dump(metadata, file, indent=2)
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(metadata_path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
