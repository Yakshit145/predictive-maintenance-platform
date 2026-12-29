"""Provider-independent LLM adapter layer for Phase E5.3 (stdlib urllib, zero new deps).

Guarantees:
- Default DisabledProvider performs ZERO network calls and never generates fake AI responses.
- OpenAICompatibleProvider sends API keys strictly in Authorization headers (never URLs/logs).
- Explicit timeouts, zero indefinite retries, strict JSON/response validation, redacted errors.
"""

from __future__ import annotations

import json
import logging
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from backend.app.core.config import Settings

logger = logging.getLogger(__name__)

_SECRET_REDACTION_RE = re.compile(r"(Bearer\s+\S+|sk-[A-Za-z0-9_-]{8,})", re.IGNORECASE)


def redact_secrets(text: str, secret: str | None = None, *, max_len: int = 400) -> str:
    """Scrub configured API keys and bearer/token patterns from error messages and logs."""
    cleaned = _SECRET_REDACTION_RE.sub("[REDACTED]", text or "")
    if secret and len(secret) >= 4:
        cleaned = cleaned.replace(secret, "[REDACTED]")
    return cleaned[:max_len]


@dataclass(frozen=True)
class LLMMessage:
    role: Literal["system", "user"]
    content: str


@dataclass(frozen=True)
class LLMCompletionResult:
    status: Literal["success", "provider_disabled", "provider_error", "configuration_error"]
    provider: str
    model: str | None
    content: str | None = None
    error_code: str | None = None
    error_message: str | None = None


class LLMProvider(Protocol):
    provider_name: str
    model_name: str | None

    def complete(
        self,
        messages: list[LLMMessage],
        *,
        max_tokens: int,
        timeout_s: float,
    ) -> LLMCompletionResult: ...


class DisabledProvider:
    """Safe default provider — performs zero network requests and never fakes AI output."""

    provider_name = "disabled"
    model_name: str | None = None

    def complete(
        self,
        messages: list[LLMMessage],
        *,
        max_tokens: int,
        timeout_s: float,
    ) -> LLMCompletionResult:
        _ = (messages, max_tokens, timeout_s)
        return LLMCompletionResult(
            status="provider_disabled",
            provider=self.provider_name,
            model=None,
            content=None,
            error_code="provider_disabled",
            error_message="No LLM provider is enabled or configured on the backend.",
        )


class ConfigurationErrorProvider:
    """Returned when provider is selected with missing/invalid required settings."""

    def __init__(self, provider_name: str, model_name: str | None, error_message: str) -> None:
        self.provider_name = provider_name
        self.model_name = model_name
        self._error_message = error_message

    def complete(
        self,
        messages: list[LLMMessage],
        *,
        max_tokens: int,
        timeout_s: float,
    ) -> LLMCompletionResult:
        _ = (messages, max_tokens, timeout_s)
        return LLMCompletionResult(
            status="configuration_error",
            provider=self.provider_name,
            model=self.model_name,
            content=None,
            error_code="configuration_error",
            error_message=self._error_message,
        )


class OpenAICompatibleProvider:
    """Calls any OpenAI-compatible /chat/completions endpoint via stdlib urllib.request."""

    provider_name = "openai_compatible"

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        default_timeout_s: float = 25.0,
        default_max_tokens: int = 1000,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.model_name = model
        self._default_timeout_s = default_timeout_s
        self._default_max_tokens = default_max_tokens

    def _endpoint_url(self) -> str:
        # Never embed credentials inside the URL.
        if self._base_url.endswith("/chat/completions"):
            return self._base_url
        return f"{self._base_url}/chat/completions"

    def complete(
        self,
        messages: list[LLMMessage],
        *,
        max_tokens: int | None = None,
        timeout_s: float | None = None,
    ) -> LLMCompletionResult:
        effective_max_tokens = min(
            int(max_tokens if max_tokens is not None else self._default_max_tokens),
            self._default_max_tokens,
        )
        effective_timeout = min(
            float(timeout_s if timeout_s is not None else self._default_timeout_s),
            self._default_timeout_s,
        )
        payload = {
            "model": self.model_name,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "max_tokens": max(1, effective_max_tokens),
            "temperature": 0.0,
        }
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }
        req = urllib.request.Request(
            url=self._endpoint_url(),
            data=body,
            headers=headers,
            method="POST",
        )
        # Single bounded request — never retry indefinitely.
        try:
            with urllib.request.urlopen(req, timeout=effective_timeout) as resp:  # noqa: S310
                raw_bytes = resp.read()
        except urllib.error.HTTPError as exc:
            status_code = int(exc.code)
            err_code = (
                "provider_auth_error"
                if status_code in (401, 403)
                else ("provider_rate_limited" if status_code == 429 else "provider_http_error")
            )
            logger.warning(
                "Assistant LLM provider returned HTTP %d",
                status_code,
                extra={"event": "assistant_provider_http_error", "status_code": status_code},
            )
            return LLMCompletionResult(
                status="provider_error",
                provider=self.provider_name,
                model=self.model_name,
                error_code=err_code,
                error_message=f"LLM provider returned HTTP {status_code}.",
            )
        except TimeoutError:
            logger.warning(
                "Assistant LLM provider request timed out",
                extra={"event": "assistant_provider_timeout"},
            )
            return LLMCompletionResult(
                status="provider_error",
                provider=self.provider_name,
                model=self.model_name,
                error_code="provider_timeout",
                error_message="LLM provider request timed out.",
            )
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                return LLMCompletionResult(
                    status="provider_error",
                    provider=self.provider_name,
                    model=self.model_name,
                    error_code="provider_timeout",
                    error_message="LLM provider request timed out.",
                )
            safe_reason = redact_secrets(str(exc.reason), self._api_key)
            logger.warning(
                "Assistant LLM provider connection failed: %s",
                safe_reason,
                extra={"event": "assistant_provider_connection_error"},
            )
            return LLMCompletionResult(
                status="provider_error",
                provider=self.provider_name,
                model=self.model_name,
                error_code="provider_connection_error",
                error_message="Could not connect to the configured LLM provider.",
            )
        except Exception as exc:
            safe_err = redact_secrets(str(exc), self._api_key)
            logger.error(
                "Unexpected assistant provider failure: %s",
                safe_err,
                extra={"event": "assistant_provider_unexpected_error"},
            )
            return LLMCompletionResult(
                status="provider_error",
                provider=self.provider_name,
                model=self.model_name,
                error_code="provider_error",
                error_message="LLM provider request failed.",
            )

        try:
            decoded: Any = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return LLMCompletionResult(
                status="provider_error",
                provider=self.provider_name,
                model=self.model_name,
                error_code="provider_invalid_json",
                error_message="LLM provider returned malformed JSON.",
            )

        if not isinstance(decoded, dict):
            return LLMCompletionResult(
                status="provider_error",
                provider=self.provider_name,
                model=self.model_name,
                error_code="provider_invalid_response",
                error_message="LLM provider returned an unexpected response structure.",
            )

        choices = decoded.get("choices")
        if not isinstance(choices, list) or not choices:
            return LLMCompletionResult(
                status="provider_error",
                provider=self.provider_name,
                model=self.model_name,
                error_code="provider_missing_content",
                error_message="LLM provider response contained no completion choices.",
            )

        first = choices[0]
        message = first.get("message") if isinstance(first, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            return LLMCompletionResult(
                status="provider_error",
                provider=self.provider_name,
                model=self.model_name,
                error_code="provider_missing_content",
                error_message="LLM provider response contained empty message content.",
            )

        return LLMCompletionResult(
            status="success",
            provider=self.provider_name,
            model=str(decoded.get("model") or self.model_name),
            content=content.strip(),
        )


def build_provider_from_settings(settings: Settings) -> LLMProvider:
    """Resolve configured provider safely without ever breaking application startup."""
    if not settings.assistant_enabled or settings.assistant_provider == "disabled":
        return DisabledProvider()

    if settings.assistant_provider == "openai_compatible":
        if not settings.assistant_api_base_url:
            return ConfigurationErrorProvider(
                "openai_compatible",
                settings.assistant_model,
                "ASSISTANT_API_BASE_URL is required when ASSISTANT_PROVIDER=openai_compatible.",
            )
        if not settings.assistant_api_key:
            return ConfigurationErrorProvider(
                "openai_compatible",
                settings.assistant_model,
                "ASSISTANT_API_KEY is required when ASSISTANT_PROVIDER=openai_compatible.",
            )
        if not settings.assistant_model:
            return ConfigurationErrorProvider(
                "openai_compatible",
                None,
                "ASSISTANT_MODEL is required when ASSISTANT_PROVIDER=openai_compatible.",
            )
        return OpenAICompatibleProvider(
            base_url=settings.assistant_api_base_url,
            api_key=settings.assistant_api_key,
            model=settings.assistant_model,
            default_timeout_s=settings.assistant_timeout_s,
            default_max_tokens=settings.assistant_max_tokens,
        )

    return ConfigurationErrorProvider(
        str(settings.assistant_provider),
        settings.assistant_model,
        f"Unsupported assistant provider '{settings.assistant_provider}'.",
    )
