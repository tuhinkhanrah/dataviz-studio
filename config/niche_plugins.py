import os
import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from config.catalogs import EconomicsCatalog, SpaceCatalog, StoryCatalog, TechCatalog


class _UniqueKeyLoader(yaml.SafeLoader):
    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        self.flatten_mapping(node)
        keys = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            try:
                duplicate = key in keys
                keys.add(key)
            except TypeError as error:
                raise yaml.constructor.ConstructorError(
                    "while constructing a mapping", node.start_mark,
                    "found an unhashable key", key_node.start_mark,
                ) from error
            if duplicate:
                raise yaml.constructor.ConstructorError(
                    "while constructing a mapping", node.start_mark,
                    f"found duplicate key {key!r}", key_node.start_mark,
                )
        return super().construct_mapping(node, deep=deep)


class HashtagTopic(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tag: str = Field(pattern=r"^#[A-Za-z0-9_]+$")
    terms: list[str] = Field(min_length=1)

    @field_validator("terms")
    @classmethod
    def valid_terms(cls, values: list[str]) -> list[str]:
        if any(not value.strip() or value != value.strip() for value in values):
            raise ValueError("Hashtag terms must be nonblank and trimmed.")
        return values


class NichePlugin(BaseModel):
    model_config = ConfigDict(extra="forbid")

    adapter: Literal["story", "fred", "sec", "space"] = "story"
    behavior: Literal["standard", "nature", "nostalgia", "city_history", "city_timeline", "food_history"] = "standard"
    voice: str | None = Field(default=None, min_length=1)
    time_lapse: bool = Field(default=False, strict=True)
    timeline_question: str | None = Field(default=None, min_length=1, max_length=100)
    channel_id: str | None = None
    category_id: str = Field(pattern=r"^[1-9][0-9]*$")
    description: str = Field(min_length=1, max_length=1000)
    keywords: list[str] = Field(min_length=1)
    hashtags: list[str] = Field(min_length=3, max_length=3)
    hashtag_topics: list[HashtagTopic] = Field(default_factory=list)
    catalog: StoryCatalog | EconomicsCatalog | TechCatalog | SpaceCatalog | None = None
    catalog_ref: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9_]*$")

    @field_validator("voice", "description", "channel_id")
    @classmethod
    def nonblank(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.strip() or value != value.strip():
            raise ValueError("Values must be nonblank and trimmed.")
        return value

    @field_validator("timeline_question")
    @classmethod
    def valid_timeline_question(cls, value: str | None) -> str | None:
        if value is not None and (not value.strip() or value != value.strip() or not value.isprintable()):
            raise ValueError("Timeline question must be printable, nonblank and trimmed.")
        return value

    @field_validator("keywords")
    @classmethod
    def valid_keywords(cls, values: list[str]) -> list[str]:
        if any(not value.strip() or value != value.strip() or "," in value for value in values):
            raise ValueError("Keywords must be nonblank, trimmed and contain no commas.")
        return values

    @field_validator("hashtags")
    @classmethod
    def valid_hashtags(cls, values: list[str]) -> list[str]:
        if any(not re.fullmatch(r"#[A-Za-z0-9_]+", value) for value in values):
            raise ValueError("Hashtags must begin with # and contain only letters, digits and underscores.")
        if len({value.casefold() for value in values}) != len(values):
            raise ValueError("Hashtags must be distinct.")
        return values

    @model_validator(mode="after")
    def matching_catalog(self) -> "NichePlugin":
        if (self.catalog is None) == (self.catalog_ref is None):
            raise ValueError("Provide exactly one of catalog or catalog_ref.")
        expected = {"story": StoryCatalog, "fred": EconomicsCatalog,
                    "sec": TechCatalog, "space": SpaceCatalog}[self.adapter]
        if self.catalog is not None and not isinstance(self.catalog, expected):
            raise ValueError(f"The {self.adapter} adapter requires its matching catalog format.")
        if isinstance(self.catalog, StoryCatalog) and self.catalog.includes:
            raise ValueError("Plugin catalogs must contain their topics directly.")
        if self.adapter != "story" and self.behavior != "standard":
            raise ValueError("Specialized story behavior requires the story adapter.")
        if self.time_lapse and self.adapter != "story":
            raise ValueError("Time-lapse requires the story adapter.")
        if self.timeline_question is not None and self.adapter != "story":
            raise ValueError("Timeline questions require the story adapter.")
        return self


def _load_directory(directory: Path, *, required: bool) -> dict[str, NichePlugin]:
    if not directory.exists():
        if required:
            raise ValueError(f"Niche plugin directory does not exist: {directory}")
        return {}
    if not directory.is_dir():
        raise ValueError(f"Niche plugin directory is not a directory: {directory}")
    plugins = {}
    for path in sorted(directory.glob("*.yaml")):
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", path.stem):
            raise ValueError(f"Invalid niche plugin filename: {path.name}")
        try:
            data = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
            plugins[path.stem] = NichePlugin.model_validate(data)
        except (OSError, yaml.YAMLError, ValueError) as error:
            raise ValueError(f"Invalid niche plugin {path}: {error}") from error
    return plugins


def load_plugins() -> dict[str, NichePlugin]:
    builtins = _load_directory(Path(__file__).resolve().parent / "builtin_niches", required=True)
    configured_directory = os.environ.get("YT_STUDIO_NICHES_DIR")
    directory = Path(configured_directory or Path(__file__).resolve().parent / "custom_niches")
    custom = _load_directory(directory, required=configured_directory is not None)
    if set(builtins) & set(custom):
        raise ValueError("Custom niches cannot replace built-in niches.")
    return {**builtins, **custom}
