from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class CleanupConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["manual"] = "manual"
    retention_days: int = Field(default=7, ge=0, strict=True)


def load_cleanup_config(path: Path) -> CleanupConfig:
    return CleanupConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
