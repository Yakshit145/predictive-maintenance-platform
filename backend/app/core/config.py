"""Environment-based backend configuration using Pydantic v2 Settings."""

from __future__ import annotations

import ipaddress
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_YAML_CONFIG = PROJECT_ROOT / "configs" / "app_config.yaml"


def _load_yaml_defaults(path: Path = DEFAULT_YAML_CONFIG) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return data if isinstance(data, dict) else {}


_YAML_DEFAULTS = _load_yaml_defaults()
_ALERT_DEFAULTS = _YAML_DEFAULTS.get("alerts", {})
_DATASET_DEFAULTS = _YAML_DEFAULTS.get("dataset", {})
_PLACEHOLDER_PASSWORDS = frozenset(
    {
        "change_me_local_only",
        "change_me",
        "changeme",
        "placeholder",
        "your_password",
        "password",
    }
)
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


class Settings(BaseSettings):
    """Application settings resolved from environment variables and .env file."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # App metadata & runtime environment
    app_name: str = "Predictive Maintenance & Failure Early Warning API"
    app_version: str = "0.4.0"
    app_env: Literal["development", "production"] = "development"
    api_v1_prefix: str = "/api/v1"
    log_level: str = "INFO"
    expose_health_details: bool | None = None

    # Server, CORS & production edge hardening (explicit methods/headers matching actual API routes)
    backend_host: str = "0.0.0.0"
    backend_port: int = 8000
    dashboard_origins: str = "http://localhost:8501"
    allowed_hosts: str = "*"
    render_external_hostname: str | None = None
    enable_api_docs: bool | None = None
    trusted_proxy_cidrs: str = ""
    security_headers_enabled: bool = True
    hsts_enabled: bool = False
    cors_allow_methods: tuple[str, ...] = ("GET", "POST", "PATCH", "OPTIONS")
    cors_allow_headers: tuple[str, ...] = (
        "Content-Type",
        "X-Request-ID",
        "Authorization",
        "X-Simulator-API-Key",
    )

    # Database (PostgreSQL primary; override for local SQLite tests)
    database_url: str = Field(
        default="postgresql+psycopg://pdm_user:CHANGE_ME_LOCAL_ONLY@localhost:5432/pdm_db"
    )
    sql_echo: bool = False
    db_connect_timeout_s: int = Field(default=5, ge=1, le=60)
    db_pool_size: int = Field(default=5, ge=1, le=50)
    db_max_overflow: int = Field(default=10, ge=0, le=100)
    db_pool_recycle_s: int = Field(default=1800, ge=60, le=86400)

    # Dataset & frozen Phase 3 artifacts
    dataset_subset: str = Field(default=str(_DATASET_DEFAULTS.get("default_subset", "FD001")))
    dataset_processed_dir: Path = Field(
        default=PROJECT_ROOT / str(_DATASET_DEFAULTS.get("processed_dir", "data/processed"))
    )
    benchmark_data_dir: Path = Field(default=PROJECT_ROOT / "backend" / "app" / "data")
    artifacts_dir: Path = Field(default=PROJECT_ROOT / "artifacts")
    active_rul_version: str = "rul-FD001-v1"
    active_anomaly_version: str = "anom-FD001-v1"
    expected_rul_manifest_sha256: str | None = None
    expected_anomaly_manifest_sha256: str | None = None
    load_models_on_startup: bool = True
    anomaly_top_k_deviations: int = Field(default=5, ge=1, le=21)

    # Configurable heuristic health & alert rules
    rul_healthy_min: float = Field(default=float(_ALERT_DEFAULTS.get("rul_healthy_min", 50.0)))
    rul_warning_min: float = Field(default=float(_ALERT_DEFAULTS.get("rul_warning_min", 20.0)))
    anomaly_consecutive_required: int = Field(
        default=int(_ALERT_DEFAULTS.get("anomaly_consecutive_required", 2)),
        ge=1,
    )
    anomaly_alert_severity: Literal["info", "warning"] = Field(
        default=_ALERT_DEFAULTS.get("anomaly_alert_severity", "warning")
    )
    alert_cooldown_cycles: int = Field(
        default=int(_ALERT_DEFAULTS.get("cooldown_cycles", 0)),
        ge=0,
    )

    # Simulator defaults (stored in sessions)
    sim_default_interval_ms: int = Field(default=1000, ge=100, le=60000)

    # Phase E2 — Authentication, Sessions, RBAC, Google OAuth & Simulator Auth
    auth_enabled: bool = True
    session_secret: str | None = None
    session_secret_previous: str | None = None
    session_ttl_hours: int = Field(default=24, ge=1, le=720)
    session_cookie_name: str = "pdm_session"
    session_cookie_samesite: Literal["lax", "strict", "none"] = "lax"
    session_cookie_secure: bool | None = None
    session_cookie_path: str = "/"

    # Login rate limiting (sliding window per client IP + email key)
    login_rate_limit_attempts: int = Field(default=10, ge=1, le=200)
    login_rate_limit_window_s: int = Field(default=300, ge=10, le=3600)

    # Recruiter-friendly read-only Demo Mode (zero DB migration, HMAC-signed ephemeral token)
    demo_enabled: bool = True
    demo_session_ttl_minutes: int = Field(default=30, ge=5, le=240)
    demo_login_rate_limit_attempts: int = Field(default=15, ge=1, le=200)
    demo_login_rate_limit_window_s: int = Field(default=300, ge=10, le=3600)
    demo_assistant_rate_limit_per_min: int = Field(default=5, ge=1, le=60)
    demo_what_if_rate_limit_per_min: int = Field(default=10, ge=1, le=120)
    demo_reset_rate_limit_per_min: int = Field(default=10, ge=1, le=120)

    # Google OAuth (OIDC Authorization Code + PKCE; optional in dev)
    google_client_id: str | None = None
    google_client_secret: str | None = None
    google_redirect_uri: str | None = None
    google_allowed_redirect_uris: str = ""
    oauth_state_ttl_s: int = Field(default=600, ge=60, le=3600)

    # Dedicated Simulator service credential (SHA-256 hash preferred; raw optional for dev)
    simulator_api_key_hash: str | None = None
    simulator_api_key: str | None = None

    # Initial admin bootstrap (CLI only — never creates a default password automatically)
    bootstrap_admin_email: str | None = None
    bootstrap_admin_password: str | None = None
    bootstrap_admin_display_name: str = "Platform Administrator"

    # AI Maintenance Assistant (backend-only; disabled by default)
    assistant_enabled: bool = False
    assistant_provider: Literal["disabled", "gemini", "openai_compatible"] = "disabled"
    assistant_api_base_url: str | None = None
    assistant_api_key: str | None = None
    assistant_model: str | None = None
    # Official Google GenAI (AI Studio) env vars (preferred for assistant_provider="gemini")
    gemini_api_key: str | None = None
    gemini_model: str | None = None
    assistant_timeout_s: float = Field(default=25.0, ge=1.0, le=120.0)
    assistant_max_tokens: int = Field(default=1000, ge=64, le=4096)
    assistant_rate_limit_per_min: int = Field(default=20, ge=1, le=240)
    assistant_docs_dir: Path = Field(default=PROJECT_ROOT / "docs")
    # Phase E5.4 — Bounded in-memory conversation store limits (single Uvicorn worker)
    assistant_conversation_ttl_s: int = Field(default=3600, ge=60, le=86400)
    assistant_max_turns: int = Field(default=8, ge=1, le=30)
    assistant_max_history_chars: int = Field(default=6000, ge=500, le=24000)
    assistant_max_conversations_per_user: int = Field(default=10, ge=1, le=50)
    assistant_max_total_conversations: int = Field(default=500, ge=10, le=5000)

    @field_validator("app_env", mode="before")
    @classmethod
    def _normalize_app_env(cls, value: Any) -> str:
        env = str(value).lower().strip()
        if env not in {"development", "production"}:
            raise ValueError(
                f"Invalid app_env '{value}'. Allowed values: 'development', 'production'."
            )
        return env

    @field_validator(
        "expected_rul_manifest_sha256",
        "expected_anomaly_manifest_sha256",
        "simulator_api_key_hash",
        mode="before",
    )
    @classmethod
    def _validate_optional_sha256(cls, value: Any) -> str | None:
        if value is None:
            return None
        digest = str(value).strip().lower()
        if not digest:
            return None
        if not _SHA256_HEX_RE.match(digest):
            raise ValueError("Expected SHA-256 digest must be 64 hexadecimal characters.")
        return digest

    @field_validator(
        "session_secret",
        "session_secret_previous",
        "google_client_id",
        "google_client_secret",
        "google_redirect_uri",
        "simulator_api_key",
        "bootstrap_admin_email",
        "bootstrap_admin_password",
        "assistant_api_base_url",
        "assistant_api_key",
        "assistant_model",
        "gemini_api_key",
        "gemini_model",
        "render_external_hostname",
        mode="before",
    )
    @classmethod
    def _blank_to_none(cls, value: Any) -> str | None:
        if value is None:
            return None
        cleaned = str(value).strip()
        return cleaned if cleaned else None

    @field_validator("assistant_provider", mode="before")
    @classmethod
    def _normalize_assistant_provider(cls, value: Any) -> str:
        prov = str(value or "disabled").strip().lower()
        if prov not in {"disabled", "gemini", "openai_compatible"}:
            raise ValueError(
                f"Invalid assistant_provider '{value}'. "
                "Allowed: 'disabled', 'gemini', 'openai_compatible'."
            )
        return prov

    @field_validator("assistant_api_base_url", mode="after")
    @classmethod
    def _validate_assistant_base_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.rstrip("/")
        if not (cleaned.startswith("http://") or cleaned.startswith("https://")):
            raise ValueError("ASSISTANT_API_BASE_URL must start with http:// or https://.")
        return cleaned

    @field_validator("dataset_subset")
    @classmethod
    def _upper_subset(cls, value: str) -> str:
        return value.upper()

    @field_validator(
        "dataset_processed_dir",
        "benchmark_data_dir",
        "artifacts_dir",
        "assistant_docs_dir",
        mode="before",
    )
    @classmethod
    def _resolve_relative_path(cls, value: str | Path) -> Path:
        path = Path(value)
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()

    @field_validator("render_external_hostname", mode="after")
    @classmethod
    def _validate_render_hostname(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip().lower()
        if any(ch in cleaned for ch in ("*", "/", ":", " ")):
            raise ValueError(
                "RENDER_EXTERNAL_HOSTNAME must be a single exact hostname without scheme or port."
            )
        return cleaned

    @field_validator("trusted_proxy_cidrs", mode="before")
    @classmethod
    def _validate_trusted_proxy_cidrs(cls, value: Any) -> str:
        if value is None:
            return ""
        raw = str(value).strip()
        if not raw:
            return ""
        for entry in raw.split(","):
            token = entry.strip()
            if not token:
                continue
            try:
                ipaddress.ip_network(token, strict=False)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid TRUSTED_PROXY_CIDRS entry '{token}'. Use IP or CIDR notation."
                ) from exc
        return raw

    @field_validator("anomaly_alert_severity", mode="before")
    @classmethod
    def _validate_anomaly_severity(cls, value: Any) -> str:
        sev = str(value).lower().strip()
        if sev == "critical":
            raise ValueError(
                "anomaly_alert_severity cannot be 'critical'; only 'info' or 'warning' allowed."
            )
        if sev not in {"info", "warning"}:
            raise ValueError(
                f"Invalid anomaly_alert_severity '{value}'. Allowed: 'info', 'warning'."
            )
        return sev

    @model_validator(mode="after")
    def _validate_thresholds(self) -> Settings:
        if self.rul_warning_min < 0:
            raise ValueError("rul_warning_min must be >= 0.")
        if self.rul_warning_min >= self.rul_healthy_min:
            raise ValueError(
                f"rul_warning_min ({self.rul_warning_min}) must be strictly less than "
                f"rul_healthy_min ({self.rul_healthy_min})."
            )
        if self.app_env == "production":
            try:
                parsed_url = make_url(self.database_url)
            except ArgumentError as exc:
                raise ValueError("Invalid DATABASE_URL format for production environment.") from exc
            if parsed_url.drivername.startswith("postgresql"):
                password = parsed_url.password
                if not password or password.strip().lower() in _PLACEHOLDER_PASSWORDS:
                    raise ValueError(
                        "Production DATABASE_URL must not use an empty or placeholder password."
                    )
            if not self.auth_enabled:
                raise ValueError("AUTH_ENABLED cannot be false when APP_ENV=production.")
            if not self.session_secret or len(self.session_secret) < 32:
                raise ValueError("Production SESSION_SECRET must be set to at least 32 characters.")
            if self.session_cookie_samesite == "none" and not self.effective_cookie_secure:
                raise ValueError("SameSite=None cookies require Secure=true.")
            if "*" in self.cors_origins_list:
                raise ValueError("Production DASHBOARD_ORIGINS must not contain wildcard '*'.")
            if self.load_models_on_startup and (
                not self.expected_rul_manifest_sha256 or not self.expected_anomaly_manifest_sha256
            ):
                raise ValueError(
                    "Production startup requires EXPECTED_RUL_MANIFEST_SHA256 and "
                    "EXPECTED_ANOMALY_MANIFEST_SHA256 when LOAD_MODELS_ON_STARTUP=true."
                )
            if not self.effective_simulator_api_key_hash:
                raise ValueError(
                    "Production startup requires SIMULATOR_API_KEY_HASH (or SIMULATOR_API_KEY)."
                )
        return self

    @property
    def effective_cookie_secure(self) -> bool:
        if self.session_cookie_secure is not None:
            return self.session_cookie_secure
        return self.app_env == "production"

    @property
    def google_oauth_configured(self) -> bool:
        return bool(
            self.google_client_id and self.google_client_secret and self.google_redirect_uri
        )

    @property
    def allowed_redirect_uris_list(self) -> list[str]:
        uris = [u.strip() for u in self.google_allowed_redirect_uris.split(",") if u.strip()]
        if self.google_redirect_uri and self.google_redirect_uri not in uris:
            uris.append(self.google_redirect_uri)
        return uris

    @property
    def effective_simulator_api_key_hash(self) -> str | None:
        if self.simulator_api_key_hash:
            return self.simulator_api_key_hash
        if self.simulator_api_key:
            import hashlib

            return hashlib.sha256(self.simulator_api_key.encode("utf-8")).hexdigest()
        return None

    @property
    def effective_assistant_api_key(self) -> str | None:
        if self.assistant_provider == "gemini":
            return self.gemini_api_key or self.assistant_api_key
        return self.assistant_api_key

    @property
    def effective_assistant_model(self) -> str | None:
        if self.assistant_provider == "gemini":
            return self.gemini_model or self.assistant_model or DEFAULT_GEMINI_MODEL
        return self.assistant_model

    @property
    def effective_expose_health_details(self) -> bool:
        if self.expose_health_details is not None:
            return self.expose_health_details
        return self.app_env == "development"

    @property
    def cors_origins_list(self) -> list[str]:
        return [origin.strip() for origin in self.dashboard_origins.split(",") if origin.strip()]

    @property
    def allowed_hosts_list(self) -> list[str]:
        hosts = [host.strip() for host in self.allowed_hosts.split(",") if host.strip()]
        if self.render_external_hostname and "*" not in hosts:
            render_host = self.render_external_hostname.lower()
            if render_host not in {h.lower() for h in hosts}:
                hosts.append(render_host)
        return hosts

    @property
    def effective_enable_api_docs(self) -> bool:
        if self.enable_api_docs is not None:
            return self.enable_api_docs
        return self.app_env == "development"

    @property
    def trusted_proxy_networks(
        self,
    ) -> tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]:
        nets: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
        for entry in self.trusted_proxy_cidrs.split(","):
            token = entry.strip()
            if token:
                nets.append(ipaddress.ip_network(token, strict=False))
        return tuple(nets)

    @property
    def active_rul_artifact_dir(self) -> Path:
        return self.artifacts_dir / "rul" / self.active_rul_version

    @property
    def active_anomaly_artifact_dir(self) -> Path:
        return self.artifacts_dir / "anomaly" / self.active_anomaly_version

    @property
    def alert_config_snapshot(self) -> dict[str, Any]:
        return {
            "rul_healthy_min": self.rul_healthy_min,
            "rul_warning_min": self.rul_warning_min,
            "anomaly_consecutive_required": self.anomaly_consecutive_required,
            "anomaly_alert_severity": self.anomaly_alert_severity,
            "cooldown_cycles": self.alert_cooldown_cycles,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
