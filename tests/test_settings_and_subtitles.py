import pytest

from config.settings import Settings
from services.video_assembler import FFmpegVideoAssembler


def test_sec_user_agent_requires_real_contact_email() -> None:
    settings = Settings(_env_file=None, sec_user_agent="DataVizStudio contact@yourdomain.com")

    with pytest.raises(ValueError, match="valid contact email"):
        settings.require_sec_user_agent()


def test_valid_sec_user_agent_is_returned() -> None:
    settings = Settings(_env_file=None, sec_user_agent="DataVizStudio dev@example.org")

    assert settings.require_sec_user_agent() == "DataVizStudio dev@example.org"


def test_subtitles_split_long_text_into_readable_lines() -> None:
    text = " ".join(["Financial data needs context"] * 8)

    chunks = FFmpegVideoAssembler._subtitle_chunks(text)

    assert len(chunks) > 1
    assert all(len(chunk) <= 84 for chunk in chunks)


def test_subtitles_balance_final_short_fragment() -> None:
    text = "That ranks at the 90th percentile across 60 prior weekly changes, extending a drop from 6.352 dollars per gallon on October 26."
    chunks = FFmpegVideoAssembler._subtitle_chunks(text, max_characters=42)
    assert " ".join(chunks) == text
    assert all(len(chunk) <= 42 for chunk in chunks)
    assert min(map(len, chunks)) >= 20


def test_srt_time_formats_milliseconds() -> None:
    assert FFmpegVideoAssembler._srt_time(61.234) == "00:01:01,234"
