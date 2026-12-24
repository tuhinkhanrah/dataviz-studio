import re
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from core.niche_policy import DATA_NICHES, STORY_NICHES, SUPPORTED_NICHES, behavior_for, get_plugin
from services.story_duration import validate_story_durations


class StoryboardOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    allow_paid_character_images: bool = Field(default=False, strict=True)
    max_character_images: int = Field(default=0, ge=0, le=20, strict=True)


class ScheduleJob(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    enabled: bool = Field(default=False, strict=True)
    niche: str
    format: Literal["short", "long"] = "short"
    duration_seconds: int | None = Field(default=None, strict=True)
    days: list[Literal["mon", "tue", "wed", "thu", "fri", "sat", "sun"]] = Field(min_length=1)
    time: str = Field(pattern=r"^(?:[01][0-9]|2[0-3]):[0-5][0-9]$")
    timezone: str = "America/New_York"
    lead_minutes: int = Field(default=180, ge=2, le=1440, strict=True)
    min_lead_minutes: int = Field(default=30, ge=2, le=1439, strict=True)
    motion: bool = Field(default=True, strict=True)
    burn_captions: bool = Field(default=False, strict=True)
    captions: Literal["none", "draft", "published"] = "none"
    thumbnail: bool = Field(default=False, strict=True)
    processing_timeout_seconds: int = Field(default=1800, ge=1, strict=True)
    made_for_kids: bool | None = Field(default=None, strict=True)
    tags: list[str] = Field(default_factory=list)
    ai_video: bool = Field(default=False, strict=True)
    chart_mode: Literal["ai-generated", "timed-overlay"] | None = None
    space_stories: bool = Field(default=False, strict=True)
    allow_paid_video: bool = Field(default=False, strict=True)
    max_video_clips: int = Field(default=6, ge=1, strict=True)
    visual_mode: Literal["video", "images", "hybrid"] = "video"
    allow_paid_images: bool = Field(default=False, strict=True)
    max_images: int = Field(default=31, ge=1, strict=True)
    continuous_video: bool = Field(default=False, strict=True)
    continuous_video_max_slowdown: float = Field(default=1.0, ge=1.0, strict=True, allow_inf_nan=False)
    time_lapse: bool = Field(default=False, strict=True)
    audio_mode: Literal["narration", "music", "narration-music", "none"] = "narration"
    music_file: Path | None = None
    music_credit: str | None = Field(default=None, max_length=2000)
    review_required: bool = Field(default=False, strict=True)
    storyboard: StoryboardOptions | None = None

    @field_validator("niche")
    @classmethod
    def valid_niche(cls, value: str) -> str:
        if value not in SUPPORTED_NICHES:
            raise ValueError(f"Unknown niche: {value}.")
        return value

    @field_validator("time", mode="before")
    @classmethod
    def valid_time(cls, value: object) -> object:
        if not isinstance(value, str) or re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", value) is None:
            raise ValueError('Use quoted 24-hour HH:MM only, e.g. "11:58"; set days and timezone separately.')
        return value

    @field_validator("timezone")
    @classmethod
    def valid_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as error:
            raise ValueError(f"Unknown IANA time zone: {value}") from error
        return value

    @field_validator("music_credit")
    @classmethod
    def valid_music_credit(cls, value: str | None) -> str | None:
        if value is not None and (not value.strip() or value != value.strip()):
            raise ValueError("Music credit must be nonblank and trimmed.")
        return value

    @model_validator(mode="after")
    def valid_window(self) -> "ScheduleJob":
        if self.time_lapse:
            if (not get_plugin(self.niche).time_lapse or self.format != "short"
                    or self.duration_seconds is None or not 30 <= self.duration_seconds <= 60
                    or self.visual_mode != "video" or not self.continuous_video
                    or self.continuous_video_max_slowdown != 1.0 or self.motion
                    or self.storyboard is not None):
                raise ValueError("Time-lapse requires a supported niche, 30–60 second Short, continuous video, and no motion or slowdown.")
            if not self.review_required:
                raise ValueError("Time-lapse jobs require review_required: true.")
        elif self.audio_mode != "narration" or self.music_file is not None or self.music_credit is not None:
            raise ValueError("Audio modes and music settings require time_lapse: true.")
        needs_music = self.audio_mode in ("music", "narration-music")
        if needs_music != (self.music_file is not None and self.music_credit is not None):
            raise ValueError("Music modes require both music_file and music_credit; other modes require neither.")
        if not needs_music and (self.music_file is not None or self.music_credit is not None):
            raise ValueError("Music settings require a music audio mode.")
        if self.time_lapse and self.audio_mode in ("music", "none") and (
            self.burn_captions or self.captions != "none"
        ):
            raise ValueError("Time-lapse without narration cannot use narration captions.")
        if behavior_for(self.niche) == "city_timeline" and (self.format != "short" or self.storyboard is not None):
            raise ValueError("City Time Machine jobs require format: short without storyboard.")
        if self.min_lead_minutes >= self.lead_minutes:
            raise ValueError("min_lead_minutes must be less than lead_minutes.")
        if len(set(self.days)) != len(self.days):
            raise ValueError("Scheduled days must not be repeated.")
        if self.duration_seconds is not None:
            if not (self.niche in STORY_NICHES or (self.niche == "science_space" and self.space_stories)):
                raise ValueError("duration_seconds requires a storytelling niche.")
            if self.storyboard is not None:
                raise ValueError("duration_seconds is not supported by storyboard jobs.")
            validate_story_durations(
                self.format, self.duration_seconds if self.format == "short" else None,
                self.duration_seconds if self.format == "long" else None,
            )
        if self.enabled and self.visual_mode in ("video", "hybrid") and not self.allow_paid_video:
            raise ValueError("Enabled video and hybrid jobs require allow_paid_video: true.")
        if self.visual_mode in ("images", "hybrid"):
            if self.storyboard is not None or self.continuous_video or self.ai_video:
                raise ValueError("Image and hybrid modes cannot be combined with video-only settings.")
            if self.chart_mode == "ai-generated":
                raise ValueError("AI-generated charts require video mode.")
            if self.enabled and not self.allow_paid_images:
                raise ValueError("Enabled image and hybrid jobs require allow_paid_images: true.")
        if self.continuous_video and (self.storyboard is not None or self.chart_mode is not None):
            raise ValueError("continuous_video cannot be combined with storyboard or chart_mode.")
        if not self.continuous_video and self.continuous_video_max_slowdown != 1.0:
            raise ValueError("continuous_video_max_slowdown requires continuous_video: true.")
        if self.storyboard is not None:
            if self.space_stories and self.niche != "science_space":
                raise ValueError("space_stories requires science_space.")
            if not (self.niche in STORY_NICHES or (self.niche == "science_space" and self.space_stories)):
                raise ValueError("Storyboard jobs require a storytelling niche.")
            if self.format != "long" or self.motion or self.chart_mode is not None:
                raise ValueError("Storyboard jobs require format: long and motion: false.")
            if self.enabled and (not self.storyboard.allow_paid_character_images
                                 or self.storyboard.max_character_images < 1):
                raise ValueError("Enabled storyboard jobs require allow_paid_character_images: true and max_character_images.")
            return self
        if self.chart_mode is not None:
            if self.niche not in DATA_NICHES or self.space_stories:
                raise ValueError("chart_mode is supported only for data niches.")
        if self.space_stories:
            if self.niche != "science_space":
                raise ValueError("space_stories requires science_space.")
            if self.motion and self.visual_mode == "video":
                raise ValueError("Scheduled space stories require motion: false.")
        elif self.niche in STORY_NICHES:
            if self.motion and self.visual_mode == "video":
                raise ValueError("Storytelling jobs require motion: false.")
        return self


class ScheduleConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    poll_seconds: int = Field(default=900, ge=5, le=86400, strict=True)
    music_credits: dict[str, str] = Field(default_factory=dict)
    jobs: list[ScheduleJob]

    @model_validator(mode="after")
    def unique_ids(self) -> "ScheduleConfig":
        if len({job.id for job in self.jobs}) != len(self.jobs):
            raise ValueError("Schedule job IDs must be unique.")
        return self


def load_config(path: Path) -> ScheduleConfig:
    return ScheduleConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
