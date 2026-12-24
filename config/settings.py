import logging
from decimal import Decimal
from pathlib import Path
import re

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from core.niche_policy import PLUGINS, SUPPORTED_NICHES


logger = logging.getLogger(__name__)


class VoiceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    voices: dict[str, str]

    @model_validator(mode="after")
    def valid_voices(self) -> "VoiceConfig":
        if any(not re.fullmatch(r"[a-z][a-z0-9_]*", niche) or not voice.strip()
               or voice != voice.strip() for niche, voice in self.voices.items()):
            raise ValueError("Voice entries must have lowercase niche IDs and nonblank voice IDs.")
        return self


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    gemini_api_key: SecretStr | None = None
    gemini_video_api_key: SecretStr | None = None
    fred_api_key: SecretStr | None = None
    sec_user_agent: str | None = None
    youtube_api_key: SecretStr | None = None
    default_voice: str = "en-US-AndrewNeural"
    voice_config_file: Path = Path(__file__).resolve().parent / "voices.yaml"
    output_base_dir: Path = Path("output")
    state_dir: Path = Path("state")
    youtube_client_secrets_file: Path = Path("secrets/client_secret.json")
    youtube_token_dir: Path = Path("secrets")
    youtube_channel_ids: dict[str, str] = Field(default_factory=dict)
    youtube_economics_channel_id: str | None = None
    youtube_tech_sec_channel_id: str | None = None
    youtube_science_space_channel_id: str | None = None
    youtube_mythology_channel_id: str | None = None
    youtube_world_history_channel_id: str | None = None
    youtube_city_history_channel_id: str | None = None
    youtube_city_time_machine_channel_id: str | None = None
    youtube_engineering_channel_id: str | None = None
    youtube_business_history_channel_id: str | None = None
    youtube_food_history_channel_id: str | None = None
    youtube_nostalgia_channel_id: str | None = None
    youtube_world_land_animals_channel_id: str | None = None
    youtube_world_aquatic_animals_channel_id: str | None = None
    youtube_world_trees_channel_id: str | None = None
    youtube_world_birds_channel_id: str | None = None
    youtube_world_flowers_channel_id: str | None = None
    youtube_world_insects_channel_id: str | None = None
    gemini_model: str = "gemini-4-hydrogen"
    gemini_character_image_model: str = "gemini-3.1-flash-image"
    gemini_scene_image_model: str = "gemini-3.1-flash-image"
    video_provider: str = "gemini"
    gemini_video_model: str = "gemini-omni-1.2-flash"
    gemini_video_duration_seconds: int = Field(default=10, ge=3, le=15)
    video_monthly_budget_usd: Decimal | None = Field(default=None, gt=0, le=1000000, allow_inf_nan=False)
    video_price_per_second_usd: Decimal | None = Field(default=None, gt=0, le=1000, allow_inf_nan=False)
    video_budget_model: str | None = None
    scheduler_failure_webhook_url: SecretStr | None = None
    notifications_enabled: bool = False
    request_timeout_seconds: float = Field(default=30.0, gt=0)
    video_fps: int = Field(default=30, ge=1, le=60)
    video_motion: bool = False
    burn_captions: bool = False
    continuity_ai_qa: bool = False

    @field_validator("youtube_channel_ids")
    @classmethod
    def valid_channel_ids(cls, values: dict[str, str]) -> dict[str, str]:
        if any(not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", niche)
               or not channel.strip() or channel != channel.strip()
               for niche, channel in values.items()):
            raise ValueError("YouTube channel IDs require lowercase niche IDs and nonblank, trimmed values.")
        return values

    @model_validator(mode="after")
    def valid_video_budget(self) -> "Settings":
        values = (self.video_monthly_budget_usd, self.video_price_per_second_usd, self.video_budget_model)
        if any(value is not None for value in values):
            if any(value is None for value in values):
                raise ValueError("Set VIDEO_MONTHLY_BUDGET_USD, VIDEO_PRICE_PER_SECOND_USD and VIDEO_BUDGET_MODEL together.")
            if self.video_budget_model != self.gemini_video_model:
                raise ValueError("VIDEO_BUDGET_MODEL must match GEMINI_VIDEO_MODEL.")
        return self

    def voice_for_niche(self, niche: str) -> str:
        try:
            with self.voice_config_file.open(encoding="utf-8") as file:
                data = yaml.safe_load(file)
            voices = VoiceConfig.model_validate(data).voices
        except (OSError, yaml.YAMLError, ValidationError) as error:
            raise ValueError(f"Invalid voice configuration {self.voice_config_file}: {error}") from error
        default = (PLUGINS[niche].voice or self.default_voice) if niche in PLUGINS else self.default_voice
        voice = voices.get(niche, default)
        if not voice.strip() or voice != voice.strip():
            raise ValueError(f"Invalid voice for niche {niche!r}.")
        if niche not in voices and (niche not in PLUGINS or PLUGINS[niche].voice is None):
            logger.info("No voice configured for %s; using DEFAULT_VOICE %s", niche, voice)
        return voice

    def require_gemini_api_key(self) -> str:
        return self._require_secret(self.gemini_api_key, "GEMINI_API_KEY")

    def require_gemini_video_api_key(self) -> str:
        if self.gemini_video_api_key is not None and self.gemini_video_api_key.get_secret_value().strip():
            return self._require_secret(self.gemini_video_api_key, "GEMINI_VIDEO_API_KEY")
        if self.gemini_api_key is None or not self.gemini_api_key.get_secret_value().strip():
            raise ValueError("Set GEMINI_VIDEO_API_KEY or GEMINI_API_KEY in the environment or .env file.")
        return self.require_gemini_api_key()

    def require_fred_api_key(self) -> str:
        return self._require_secret(self.fred_api_key, "FRED_API_KEY")

    def require_youtube_api_key(self) -> str:
        return self._require_secret(self.youtube_api_key, "YOUTUBE_API_KEY")

    def require_sec_user_agent(self) -> str:
        value = (self.sec_user_agent or "").strip()
        email_match = re.search(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", value)
        if not value or email_match is None or "yourdomain.com" in value.lower():
            raise ValueError(
                "Set SEC_USER_AGENT to an application name and a valid contact "
                "email address, for example 'DataVizStudio name@example.com'."
            )
        return value

    def require_youtube_channel_id(self, niche: str) -> str:
        if niche not in SUPPORTED_NICHES:
            raise ValueError(f"Unknown YouTube niche: {niche}.")
        configured = PLUGINS[niche].channel_id if niche in PLUGINS else None
        channel_id = (
            getattr(self, f"youtube_{niche}_channel_id", None)
            or self.youtube_channel_ids.get(niche)
            or configured
            or ""
        ).strip()
        if not channel_id:
            if f"youtube_{niche}_channel_id" not in type(self).model_fields:
                raise ValueError(f"Set channel_id in the {niche} niche configuration or YOUTUBE_CHANNEL_IDS.")
            raise ValueError(
                f"Set YOUTUBE_{niche.upper()}_CHANNEL_ID, YOUTUBE_CHANNEL_IDS, "
                f"or channel_id in the {niche} niche configuration."
            )
        return channel_id

    @staticmethod
    def _require_secret(secret: SecretStr | None, name: str) -> str:
        value = secret.get_secret_value().strip() if secret is not None else ""
        if not value or value.startswith("your_") or value.endswith("_here"):
            raise ValueError(f"Set {name} in the environment or .env file.")
        return value
