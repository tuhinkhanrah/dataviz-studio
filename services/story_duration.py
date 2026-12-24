import math

from core.models import VideoFormat


def validate_story_durations(
    video_format: VideoFormat, short_duration: int | None, long_duration: int | None,
) -> None:
    if short_duration is not None and (
        isinstance(short_duration, bool) or not isinstance(short_duration, int)
        or not 1 <= short_duration <= 60
    ):
        raise ValueError("Short duration must be an integer from 1 to 60 seconds.")
    if long_duration is not None and (
        isinstance(long_duration, bool) or not isinstance(long_duration, int)
        or long_duration < 120
    ):
        raise ValueError("Long duration must be an integer of at least 120 seconds.")
    if video_format == "short" and long_duration is not None:
        raise ValueError("A long duration requires format long or all.")
    if video_format == "long" and short_duration is not None:
        raise ValueError("A Short duration requires format short or all.")
    if video_format == "all" and short_duration is not None and long_duration is not None:
        if short_duration >= long_duration:
            raise ValueError("The Short duration must be shorter than the long duration.")


def story_word_bounds(seconds: int, *, short: bool = False) -> tuple[int, int]:
    if short:
        return max(1, math.floor(seconds * 116 / 60)), max(1, math.ceil(seconds * 127 / 60))
    estimated = seconds * 135 / 60
    return max(1, math.floor(estimated * 0.8)), max(1, math.ceil(estimated * 1.2))


def validate_measured_duration(
    actual: float, target: int, *, short: bool, frame_margin: float = 0,
) -> None:
    maximum = target - frame_margin if short else target * 1.1
    if not math.isfinite(actual) or not target * 0.9 <= actual <= maximum:
        kind = "Short" if short else "Long-form"
        raise ValueError(
            f"{kind} narration is {actual:.2f} seconds; the configured target is {target} seconds. "
            f"Expected {target * 0.9:.2f} to {maximum:.2f} seconds. "
            "Start a new run with a script suited to the target or a different voice before requesting visuals."
        )
