"""Environment-based configuration for the Virtual Sensor Simulator service."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class SimulatorSettings(BaseSettings):
    """Configuration loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    backend_api_url: str = "http://localhost:8000"
    sim_dataset_path: Path = Field(
        default=PROJECT_ROOT / "data" / "processed" / "test_FD001_validated.csv"
    )
    sim_subset: str = "FD001"
    sim_poll_interval_s: float = Field(default=1.0, ge=0.05, le=60.0)
    sim_max_concurrency: int = Field(default=10, ge=1, le=200)
    sim_request_timeout_s: float = Field(default=10.0, ge=0.5, le=120.0)
    sim_max_retries: int = Field(default=3, ge=0, le=10)
    sim_backoff_base_s: float = Field(default=0.25, ge=0.01, le=30.0)
    sim_backoff_max_s: float = Field(default=10.0, ge=0.1, le=120.0)
    sim_stats_log_interval_s: float = Field(default=30.0, ge=1.0, le=3600.0)
    sim_shutdown_grace_s: float = Field(default=10.0, ge=0.5, le=60.0)
    sim_log_level: str = "INFO"
    sim_api_key: str | None = None
    sim_heartbeat_path: Path | None = None

    @field_validator("sim_heartbeat_path", mode="before")
    @classmethod
    def _blank_heartbeat_to_none(cls, value: str | Path | None) -> Path | None:
        if value is None:
            return None
        cleaned = str(value).strip()
        return Path(cleaned) if cleaned else None

    @field_validator("sim_api_key", mode="before")
    @classmethod
    def _blank_api_key_to_none(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = str(value).strip()
        return cleaned if cleaned else None

    @field_validator("backend_api_url")
    @classmethod
    def _strip_trailing_slash(cls, value: str) -> str:
        return value.rstrip("/")

    @field_validator("sim_subset")
    @classmethod
    def _upper_subset(cls, value: str) -> str:
        return value.upper().strip()

    @field_validator("sim_dataset_path", mode="before")
    @classmethod
    def _resolve_dataset_path(cls, value: str | Path) -> Path:
        path = Path(value)
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


@lru_cache(maxsize=1)
def get_simulator_settings() -> SimulatorSettings:
    return SimulatorSettings()
