import json
import os
from pathlib import Path
from typing import Any


class PaidRequestGuard:
    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def ensure_clear(self) -> None:
        if self.marker.exists():
            raise ValueError(
                f"A prior request may have been billed: {self.marker}. "
                "Inspect the saved media and provider history before removing its pending marker."
            )

    def begin(self, data: dict[str, Any] | None = None) -> None:
        self.marker.parent.mkdir(parents=True, exist_ok=True)
        try:
            with self.marker.open("x", encoding="utf-8") as file:
                json.dump(data or {}, file)
                file.flush()
                os.fsync(file.fileno())
        except FileExistsError as error:
            raise ValueError(
                f"A prior request may have been billed: {self.marker}. "
                "Inspect the saved media and provider history before removing its pending marker."
            ) from error

    def complete(self) -> None:
        self.marker.unlink()
