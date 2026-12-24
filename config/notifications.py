import re
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class NotificationSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    smtp_host: str
    smtp_port: int = Field(default=587, ge=1, le=65535)
    smtp_security: Literal["starttls", "tls"] = "starttls"
    smtp_username: str
    smtp_password: SecretStr
    smtp_from: str
    smtp_to: str
    notification_poll_seconds: int = Field(default=60, ge=5, le=86400)
    notification_retry_seconds: int = Field(default=300, ge=5, le=86400)
    notification_publication_poll_seconds: int = Field(default=900, ge=60, le=86400)
    notification_runner_timeout_seconds: int = Field(default=180, ge=90, le=86400)

    @field_validator("smtp_host", "smtp_username", "smtp_from", "smtp_to")
    @classmethod
    def valid_text(cls, value: str) -> str:
        if not value or value != value.strip() or any(char in value for char in "\r\n"):
            raise ValueError("SMTP settings must be nonempty and contain no line breaks.")
        return value

    @field_validator("smtp_from", "smtp_to")
    @classmethod
    def valid_address(cls, value: str) -> str:
        if not re.fullmatch(r"[^\s@<>]+@[^\s@<>]+", value):
            raise ValueError("Use one SMTP email address without a display name.")
        return value

    @field_validator("smtp_password")
    @classmethod
    def valid_password(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().strip():
            raise ValueError("SMTP password must not be blank.")
        return value
