"""Application settings (pydantic-settings, env prefix ``EDI_``)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Runtime configuration. Values come from env vars or ``backend/.env``.

    ``dataset_root`` is read-only input data and is never hardcoded.
    ``artifacts_dir`` holds every generated output; relative paths are
    resolved against the backend directory (not the CWD).
    """

    model_config = SettingsConfigDict(
        env_prefix="EDI_",
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    dataset_root: Path | None = None
    artifacts_dir: Path = Path("./artifacts")
    cors_origins: str = "http://localhost:5173"
    log_level: str = "INFO"

    # Natural-language query (SPEC 7.9). The key uses the standard SDK variable name (no EDI_ prefix) and is read
    # from the environment or backend/.env. SecretStr keeps it out of repr/logs; it is never returned by the API.
    llm_model: str = "claude-opus-5-5"
    llm_enabled: bool = True
    anthropic_api_key: SecretStr | None = Field(default=None, validation_alias="ANTHROPIC_API_KEY")

    @field_validator("anthropic_api_key", mode="before")
    @classmethod
    def _blank_key_is_none(cls, v: object) -> object:
        return None if v is None or (isinstance(v, str) and not v.strip()) else v

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm_enabled and self.anthropic_api_key is not None)

    @field_validator("artifacts_dir")
    @classmethod
    def _resolve_artifacts(cls, v: Path) -> Path:
        v = Path(v)
        return (v if v.is_absolute() else BACKEND_DIR / v).resolve()

    # ---- derived values -------------------------------------------------
    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def dataset_root_exists(self) -> bool:
        return self.dataset_root is not None and Path(self.dataset_root).is_dir()

    @property
    def catalog_dir(self) -> Path:
        return self.artifacts_dir / "catalog"

    @property
    def catalog_path(self) -> Path:
        return self.catalog_dir / "catalog_v1.parquet"

    @property
    def grouped_split_dir(self) -> Path:
        return self.artifacts_dir / "splits" / "grouped_v1"

    @property
    def cache_dir(self) -> Path:
        return self.artifacts_dir / "cache"

    @property
    def previews_dir(self) -> Path:
        return self.artifacts_dir / "previews"

    @property
    def reports_dir(self) -> Path:
        return self.artifacts_dir / "reports"


@lru_cache
def get_settings() -> Settings:
    return Settings()
