import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from decimal import Decimal
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from config.settings import Settings
from services.continuous_video import ContinuousVideo
from services.video_budget import VideoBudgetExceeded, reserve_video_cost, video_budget_summary
from services.video_generator import GeminiVideoGenerator


def test_budget_reservations_are_persistent_and_concurrent(tmp_path):
    def reserve(_):
        try:
            reserve_video_cost(
                tmp_path, model="test", seconds=10, price=Decimal("0.1"), limit=Decimal("1"),
            )
        except VideoBudgetExceeded:
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(reserve, range(2))) == [False, True]
    assert not reserve(0)
    summary = video_budget_summary(tmp_path, datetime.now(timezone.utc))
    assert summary["ledger_present"] is True
    assert Decimal(summary["estimated_reserved_usd"]) == Decimal("1")


def test_budget_reserves_before_request_and_retains_failed_charge(tmp_path):
    calls = []

    def fail(**kwargs):
        calls.append(kwargs)
        raise RuntimeError("request failed")

    settings = Settings(
        _env_file=None, state_dir=tmp_path, gemini_video_model="test",
        video_budget_model="test", video_price_per_second_usd="0.1",
        video_monthly_budget_usd="2",
    )
    client = SimpleNamespace(interactions=SimpleNamespace(create=fail))
    generator = GeminiVideoGenerator(settings, client)
    with pytest.raises(RuntimeError, match="request failed"):
        generator.generate("scene", tmp_path / "out.mp4", vertical=False)
    with pytest.raises(VideoBudgetExceeded):
        generator.generate_continuation(
            "scene", tmp_path / "out.mp4", vertical=False,
            previous_interaction_id="prior", max_output_seconds=20,
        )
    assert len(calls) == 1
    with pytest.raises(ValueError, match="cumulative"):
        generator.generate_continuation(
            "scene", tmp_path / "out.mp4", vertical=False, previous_interaction_id="prior",
        )
    assert len(calls) == 1


def test_budget_rejects_incomplete_or_wrong_model_configuration():
    with pytest.raises(ValidationError, match="together"):
        Settings(_env_file=None, video_monthly_budget_usd="10")
    with pytest.raises(ValidationError, match="must match"):
        Settings(_env_file=None, video_monthly_budget_usd="10",
                 video_price_per_second_usd="0.1", video_budget_model="other")


def test_image_to_video_requests_use_the_existing_video_budget(tmp_path):
    settings = Settings(
        _env_file=None, state_dir=tmp_path, gemini_video_model="test",
        video_budget_model="test", video_price_per_second_usd="0.1",
        video_monthly_budget_usd="1",
    )
    requests = []

    def create(**kwargs):
        requests.append(kwargs)
        content = base64.b64encode(b"\x00\x00\x00\x18ftypisomtest").decode()
        return SimpleNamespace(output_video=SimpleNamespace(data=content))

    image = tmp_path / "reference.png"
    image.write_bytes(b"fixture")
    generator = GeminiVideoGenerator(settings, SimpleNamespace(interactions=SimpleNamespace(create=create)))
    generator.generate_from_image("Prepared prompt", image, tmp_path / "out.mp4", vertical=False)
    with pytest.raises(VideoBudgetExceeded):
        generator.generate_from_image("Prepared prompt", image, tmp_path / "other.mp4", vertical=False)
    assert len(requests) == 1
    assert requests[0]["input"][0]["mime_type"] == "image/png"
    assert Decimal(video_budget_summary(tmp_path, datetime.now(timezone.utc))["estimated_reserved_usd"]) == 1


def test_continuous_budget_block_clears_unsubmitted_pending_marker(tmp_path):
    settings = Settings(
        _env_file=None, state_dir=tmp_path / "state", gemini_video_model="test",
        video_budget_model="test", video_price_per_second_usd="0.1",
        video_monthly_budget_usd="1.5",
    )
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        video = base64.b64encode(b"\x00\x00\x00\x18ftypisomtest").decode()
        return SimpleNamespace(id="first", output_video=SimpleNamespace(data=video))

    generator = GeminiVideoGenerator(settings, SimpleNamespace(interactions=SimpleNamespace(create=create)))

    class Assembler:
        def validate_narration(self, audio_files, video_format, *, flexible_duration=False):
            return [20.0], None

        def media_duration(self, path):
            return 20 if path.name == "audio.mp3" else 10

    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"fixture")
    renderer = ContinuousVideo(settings, Assembler(), generator)
    for _ in range(2):
        with pytest.raises(VideoBudgetExceeded):
            renderer.render(["scene"], [audio], tmp_path, "short", 0, 3)
        assert not list((tmp_path / "continuous_visuals").glob("*.pending"))
    assert len(calls) == 1
