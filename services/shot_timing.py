import math


class SentenceCutPlanner:
    def plan(
        self, durations: list[float], cues: list[tuple[float, float, str]], fps: int, *,
        target_seconds: float, max_slowdown: float,
    ) -> list[float] | None:
        if len(durations) < 2 or not cues:
            return None
        if (fps < 1 or not math.isfinite(target_seconds) or target_seconds <= 0
                or not math.isfinite(max_slowdown) or max_slowdown < 1
                or any(not math.isfinite(value) or value <= 0 for value in durations)):
            raise ValueError("Cut planning requires positive frame rate and clip durations.")
        factor = min(max_slowdown, max(1.0, target_seconds / sum(durations)))
        candidates = sorted({
            float(point) / factor
            for start, end, _ in cues for point in (start, end)
            if isinstance(point, (float, int)) and math.isfinite(point) and point >= 0
        })
        if not candidates:
            return None
        transition = max(1, round(fps * 0.25)) / fps
        elapsed = durations[0]
        cuts = []
        aligned = False
        for duration in durations[1:]:
            natural = elapsed - transition / 2
            nearby = [point for point in candidates if abs(point - natural) * factor <= 0.75]
            chosen = round(natural * fps) / fps
            if chosen <= transition / 2 or chosen + transition / 2 > elapsed:
                chosen = natural
            for point in sorted(nearby, key=lambda point: abs(point - natural)):
                last_frame = math.floor((elapsed - transition / 2) * fps)
                candidate = min(round(point * fps), last_frame) / fps
                if (candidate <= transition / 2 or candidate + transition / 2 > elapsed
                        or (cuts and candidate <= cuts[-1])
                        or abs(candidate - point) * factor > 0.75):
                    continue
                chosen = candidate
                aligned = True
                break
            if cuts and chosen <= cuts[-1]:
                return None
            cuts.append(chosen)
            elapsed = chosen + transition / 2 + duration
        return cuts if aligned else None
