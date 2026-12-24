from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def is_frozen() -> bool:
    """Return True when running inside a PyInstaller frozen bundle."""
    return bool(getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"))


def resolve_bundle_dir() -> Path:
    """Resolve read-only bundled assets root (Dev repo root or PyInstaller _MEIPASS)."""
    if is_frozen():
        return Path(getattr(sys, "_MEIPASS")).resolve()
    return Path(__file__).resolve().parents[2]


def resolve_storage_dir(override: str | Path | None = None) -> Path:
    """Resolve writable runtime storage root for Dev or PyInstaller --onedir."""
    if override is not None and str(override).strip():
        return Path(override).expanduser().resolve()
    if is_frozen():
        return (Path(sys.executable).resolve().parent / "storage").resolve()
    return (resolve_bundle_dir() / "storage").resolve()


class Settings(BaseSettings):
    """Application settings with portable Dev & PyInstaller path resolution."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Storage & Database
    storage_dir_override: str | None = Field(default=None, alias="STORAGE_DIR")
    database_url: str | None = Field(default=None, alias="DATABASE_URL")

    # Auth & Server-Ready settings
    local_auth_mode: Literal["session_token", "disabled", "bearer"] = Field(
        default="session_token",
        alias="LOCAL_AUTH_MODE",
    )
    session_token: str | None = Field(default=None, alias="SESSION_TOKEN")

    # Plagiarism & Web Search
    web_search_provider: Literal["ddgs", "serper", "tavily", "disabled"] = Field(
        default="ddgs",
        alias="WEB_SEARCH_PROVIDER",
    )
    serper_api_key: str | None = Field(default=None, alias="SERPER_API_KEY")
    tavily_api_key: str | None = Field(default=None, alias="TAVILY_API_KEY")
    max_web_queries_per_1k_words: int = Field(
        default=8,
        ge=1,
        le=50,
        alias="MAX_WEB_QUERIES_PER_1K_WORDS",
    )
    max_web_queries_hard_cap: int = Field(
        default=20,
        ge=1,
        le=100,
        alias="MAX_WEB_QUERIES_HARD_CAP",
    )

    # Optional Heavy Models (gated behind .env flags for lightweight startup)
    enable_embeddings: bool = Field(default=False, alias="ENABLE_EMBEDDINGS")
    enable_perplexity: bool = Field(default=False, alias="ENABLE_PERPLEXITY")
    embedding_model_name: str = Field(
        default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        alias="EMBEDDING_MODEL_NAME",
    )

    # Safe Remote ONNX Model Update
    model_update_url: str | None = Field(default=None, alias="MODEL_UPDATE_URL")

    # Resolved runtime paths (populated automatically)
    bundle_dir: Path = Field(default_factory=resolve_bundle_dir, exclude=True)
    storage_dir: Path = Field(default_factory=resolve_storage_dir, exclude=True)

    @model_validator(mode="after")
    def _resolve_paths_and_defaults(self) -> "Settings":
        self.bundle_dir = resolve_bundle_dir()
        self.storage_dir = resolve_storage_dir(self.storage_dir_override)
        self.ensure_storage_dirs()

        if not self.database_url:
            db_path = (self.db_dir / "app.sqlite3").resolve()
            self.database_url = f"sqlite:///{db_path.as_posix()}"

        return self

    @property
    def db_dir(self) -> Path:
        return self.storage_dir / "db"

    @property
    def corpus_dir(self) -> Path:
        return self.storage_dir / "corpus"

    @property
    def models_dir(self) -> Path:
        return self.storage_dir / "models"

    @property
    def models_archive_dir(self) -> Path:
        return self.models_dir / "archive"

    @property
    def logs_dir(self) -> Path:
        return self.storage_dir / "logs"

    @property
    def frontend_dist_dir(self) -> Path:
        return self.bundle_dir / "frontend" / "dist"

    @property
    def lexicons_dir(self) -> Path:
        return self.bundle_dir / "backend" / "engines" / "lexicons"

    @property
    def seed_model_dir(self) -> Path:
        return self.bundle_dir / "backend" / "ml" / "seed_model"

    @property
    def active_model_path(self) -> Path:
        return self.models_dir / "model_active.onnx"

    @property
    def version_manifest_path(self) -> Path:
        return self.models_dir / "version.json"

    def ensure_storage_dirs(self) -> None:
        """Create required writable storage subdirectories if missing."""
        for directory in (
            self.storage_dir,
            self.db_dir,
            self.corpus_dir,
            self.models_dir,
            self.models_archive_dir,
            self.logs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()


def reset_settings_cache() -> None:
    """Clear cached Settings instance (useful for tests or env reloads)."""
    get_settings.cache_clear()
