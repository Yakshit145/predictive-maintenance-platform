"""Environment-based configuration for the Streamlit dashboard."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class DashboardSettings(BaseSettings):
    """Dashboard configuration loaded from environment variables and optional .env."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    backend_api_url: str = "http://127.0.0.1:8000"
    dashboard_api_timeout_s: float = Field(default=10.0, ge=1.0, le=120.0)
    dashboard_assistant_timeout_s: float = Field(default=35.0, ge=5.0, le=180.0)
    dashboard_default_refresh_s: int = Field(default=3, ge=2, le=60)
    dashboard_fleet_limit: int = Field(default=500, ge=1, le=500)
    dashboard_series_limit: int = Field(default=1000, ge=100, le=1000)
    # Matches backend AUTH_ENABLED. Default True (safe); set false explicitly for unauth dev.
    dashboard_auth_enabled: bool = True

    @field_validator("backend_api_url")
    @classmethod
    def _strip_slash(cls, value: str) -> str:
        return value.rstrip("/")


@lru_cache(maxsize=1)
def get_dashboard_settings() -> DashboardSettings:
    return DashboardSettings()
