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

_SECRET_REDACTION_RE = re.compile(
    r"(Bearer\s+\S+|AIza[A-Za-z0-9_-]{20,}|sk-[A-Za-z0-9_-]{8,})",
    re.IGNORECASE,
)


def redact_secrets(text: str, secret: str | None = None, *, max_len: int = 400) -> str:
    """Scrub configured API keys and bearer/token patterns from error messages and logs."""
    cleaned = _SECRET_REDACTION_RE.sub("[REDACTED]", text or "")
    if secret and len(secret) >= 4:
        cleaned = cleaned.replace(secret, "[REDACTED]")
    return cleaned[:max_len]


@dataclass(frozen=True)
class LLMToolCall:
    id: str
    name: str
    arguments_json: str
    thought_signature: bytes | None = None


@dataclass(frozen=True)
class LLMMessage:
    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    tool_calls: tuple[LLMToolCall, ...] = ()
    tool_call_id: str | None = None
    name: str | None = None


@dataclass(frozen=True)
class LLMCompletionResult:
    status: Literal["success", "provider_disabled", "provider_error", "configuration_error"]
    provider: str
    model: str | None
    content: str | None = None
    tool_calls: tuple[LLMToolCall, ...] = ()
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


class GeminiProvider:
    """Official Google GenAI (AI Studio) SDK adapter with bounded read-only function calling."""

    provider_name = "gemini"
    supports_tool_calling = True

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        default_timeout_s: float = 25.0,
        default_max_tokens: int = 1000,
        max_retry_attempts: int = 2,
        client: Any | None = None,
    ) -> None:
        self._api_key = api_key
        self.model_name = model
        self._default_timeout_s = default_timeout_s
        self._default_max_tokens = default_max_tokens
        self._max_retry_attempts = max(1, min(int(max_retry_attempts), 3))
        self._client = client

    def _get_client(self, timeout_s: float) -> Any:
        if self._client is not None:
            return self._client
        from google import genai
        from google.genai import types

        http_opts = types.HttpOptions(
            timeout=int(max(1.0, timeout_s) * 1000),
            retry_options=types.HttpRetryOptions(
                attempts=self._max_retry_attempts,
                initial_delay=0.4,
                max_delay=1.5,
                http_status_codes=[502, 503, 504],
            ),
        )
        return genai.Client(api_key=self._api_key, http_options=http_opts)

    @staticmethod
    def _serialize_contents(messages: list[LLMMessage]) -> tuple[str | None, list[Any]]:
        from google.genai import types

        system_parts: list[str] = []
        contents: list[Any] = []

        for msg in messages:
            if msg.role == "system":
                if msg.content:
                    system_parts.append(msg.content)
                continue

            if msg.role == "tool":
                try:
                    parsed = json.loads(msg.content or "{}")
                except ValueError:
                    parsed = {"raw_output": msg.content or ""}
                response_payload = parsed if isinstance(parsed, dict) else {"result": parsed}
                fr_part = types.Part.from_function_response(
                    name=msg.name or "tool",
                    response=response_payload,
                )
                # Group consecutive tool responses into a single user Content turn.
                if (
                    contents
                    and getattr(contents[-1], "role", None) == "user"
                    and contents[-1].parts
                    and getattr(contents[-1].parts[-1], "function_response", None) is not None
                ):
                    contents[-1].parts.append(fr_part)
                else:
                    contents.append(types.Content(role="user", parts=[fr_part]))
                continue

            if msg.role == "assistant":
                parts: list[Any] = []
                if msg.content:
                    parts.append(types.Part(text=msg.content))
                for tc in msg.tool_calls:
                    try:
                        parsed_args = json.loads(tc.arguments_json or "{}")
                    except ValueError:
                        parsed_args = {}
                    args_dict = parsed_args if isinstance(parsed_args, dict) else {}
                    fc_kwargs: dict[str, Any] = {
                        "function_call": types.FunctionCall(
                            name=tc.name,
                            args=args_dict,
                        )
                    }
                    if tc.thought_signature is not None:
                        fc_kwargs["thought_signature"] = tc.thought_signature
                    parts.append(types.Part(**fc_kwargs))
                if parts:
                    contents.append(types.Content(role="model", parts=parts))
                continue

            contents.append(types.Content(role="user", parts=[types.Part(text=msg.content or "")]))

        system_instruction = "\n\n".join(system_parts) if system_parts else None
        return system_instruction, contents

    @staticmethod
    def _build_tools(tool_declarations: list[dict[str, Any]] | None) -> list[Any] | None:
        if not tool_declarations:
            return None
        from google.genai import types

        decls = [
            types.FunctionDeclaration(
                name=d["name"],
                description=d.get("description", ""),
                parameters_json_schema=d.get("parameters"),
            )
            for d in tool_declarations
        ]
        return [types.Tool(function_declarations=decls)]

    def _map_api_error(self, exc: Any) -> LLMCompletionResult:
        status_code = getattr(exc, "code", None)
        api_status = str(getattr(exc, "status", "") or "").upper()
        raw_msg = redact_secrets(str(getattr(exc, "message", "") or str(exc)), self._api_key)
        lower_msg = raw_msg.lower()

        if (
            status_code in (401, 403)
            or "API_KEY_INVALID" in api_status
            or "PERMISSION_DENIED" in api_status
            or "api key not valid" in lower_msg
            or "api_key_invalid" in lower_msg
        ):
            code = "provider_auth_error"
            msg = "Gemini rejected the configured API key or permissions."
        elif status_code == 429 or "RESOURCE_EXHAUSTED" in api_status:
            is_quota = (
                "quota" in lower_msg
                or "billing" in lower_msg
                or "exceeded your current quota" in lower_msg
            )
            code = "provider_quota_exceeded" if is_quota else "provider_rate_limited"
            msg = (
                "Gemini API quota exceeded. Check Google AI Studio billing and usage limits."
                if is_quota
                else "Gemini API rate limit reached. Please retry shortly."
            )
        elif status_code == 504 or "DEADLINE_EXCEEDED" in api_status:
            code = "provider_timeout"
            msg = "Gemini API request timed out."
        elif status_code == 400 or "INVALID_ARGUMENT" in api_status:
            code = "provider_bad_request"
            msg = "Gemini rejected the request parameters."
        else:
            code = "provider_http_error"
            msg = (
                f"Gemini API returned HTTP {status_code}."
                if status_code
                else "Gemini API request failed."
            )

        logger.warning(
            "Gemini API error: %s (status=%s)",
            code,
            status_code,
            extra={"event": f"assistant_{code}", "status_code": status_code},
        )
        return LLMCompletionResult(
            status="provider_error",
            provider=self.provider_name,
            model=self.model_name,
            error_code=code,
            error_message=msg,
        )

    def complete(
        self,
        messages: list[LLMMessage],
        *,
        max_tokens: int | None = None,
        timeout_s: float | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_mode: Literal["auto", "none"] = "auto",
    ) -> LLMCompletionResult:
        import httpx
        from google.genai import errors as genai_errors
        from google.genai import types

        effective_max_tokens = max(
            1,
            min(
                int(max_tokens if max_tokens is not None else self._default_max_tokens),
                self._default_max_tokens,
            ),
        )
        effective_timeout = max(
            1.0,
            min(
                float(timeout_s if timeout_s is not None else self._default_timeout_s),
                self._default_timeout_s,
            ),
        )
        system_instruction, contents = self._serialize_contents(messages)
        config_kwargs: dict[str, Any] = {
            "max_output_tokens": effective_max_tokens,
            "temperature": 0.0,
            "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True),
            "http_options": types.HttpOptions(
                timeout=int(effective_timeout * 1000),
                retry_options=types.HttpRetryOptions(
                    attempts=self._max_retry_attempts,
                    initial_delay=0.4,
                    max_delay=1.5,
                    http_status_codes=[502, 503, 504],
                ),
            ),
        }
        if system_instruction:
            config_kwargs["system_instruction"] = system_instruction
        built_tools = self._build_tools(tools)
        if tool_mode == "none":
            config_kwargs["tool_config"] = types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(
                    mode=types.FunctionCallingConfigMode.NONE
                )
            )
        elif built_tools:
            config_kwargs["tools"] = built_tools
            config_kwargs["tool_config"] = types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(
                    mode=types.FunctionCallingConfigMode.AUTO
                )
            )

        try:
            client = self._get_client(effective_timeout)
            resp = client.models.generate_content(
                model=self.model_name,
                contents=contents,
                config=types.GenerateContentConfig(**config_kwargs),
            )
        except genai_errors.APIError as exc:
            return self._map_api_error(exc)
        except (TimeoutError, httpx.TimeoutException):
            logger.warning(
                "Gemini API request timed out",
                extra={"event": "assistant_provider_timeout"},
            )
            return LLMCompletionResult(
                status="provider_error",
                provider=self.provider_name,
                model=self.model_name,
                error_code="provider_timeout",
                error_message="Gemini API request timed out.",
            )
        except (ConnectionError, httpx.NetworkError) as exc:
            safe_reason = redact_secrets(str(exc), self._api_key)
            logger.warning(
                "Gemini API network failure: %s",
                safe_reason,
                extra={"event": "assistant_provider_connection_error"},
            )
            return LLMCompletionResult(
                status="provider_error",
                provider=self.provider_name,
                model=self.model_name,
                error_code="provider_connection_error",
                error_message="Could not connect to the Gemini API.",
            )
        except Exception as exc:
            safe_err = redact_secrets(str(exc), self._api_key)
            logger.error(
                "Unexpected Gemini provider failure: %s",
                safe_err,
                extra={"event": "assistant_provider_unexpected_error"},
            )
            return LLMCompletionResult(
                status="provider_error",
                provider=self.provider_name,
                model=self.model_name,
                error_code="provider_error",
                error_message="Gemini provider request failed.",
            )

        candidates = getattr(resp, "candidates", None) or []
        if not candidates:
            feedback = getattr(resp, "prompt_feedback", None)
            block_reason = getattr(feedback, "block_reason", None)
            if block_reason:
                return LLMCompletionResult(
                    status="provider_error",
                    provider=self.provider_name,
                    model=self.model_name,
                    error_code="provider_blocked",
                    error_message="Gemini blocked the prompt under safety policies.",
                )
            return LLMCompletionResult(
                status="provider_error",
                provider=self.provider_name,
                model=self.model_name,
                error_code="provider_missing_content",
                error_message="Gemini response contained no candidates.",
            )

        content_obj = getattr(candidates[0], "content", None)
        parts = getattr(content_obj, "parts", None) or []
        text_chunks: list[str] = []
        parsed_tool_calls: list[LLMToolCall] = []
        for idx, part in enumerate(parts, start=1):
            if getattr(part, "thought", False):
                continue
            fc = getattr(part, "function_call", None)
            if fc is not None and getattr(fc, "name", None):
                raw_args = getattr(fc, "args", None)
                args_dict = dict(raw_args) if isinstance(raw_args, dict) else {}
                tc_id = getattr(fc, "id", None) or f"gemini_call_{idx}"
                thought_sig = getattr(part, "thought_signature", None)
                parsed_tool_calls.append(
                    LLMToolCall(
                        id=str(tc_id),
                        name=str(fc.name),
                        arguments_json=json.dumps(args_dict),
                        thought_signature=(
                            thought_sig if isinstance(thought_sig, (bytes, bytearray)) else None
                        ),
                    )
                )
                continue
            txt = getattr(part, "text", None)
            if isinstance(txt, str) and txt.strip():
                text_chunks.append(txt.strip())

        content_clean = "\n".join(text_chunks).strip() if text_chunks else None
        if not content_clean and not parsed_tool_calls:
            return LLMCompletionResult(
                status="provider_error",
                provider=self.provider_name,
                model=self.model_name,
                error_code="provider_missing_content",
                error_message="Gemini response contained empty content and no function calls.",
            )

        model_ver = getattr(resp, "model_version", None) or self.model_name
        return LLMCompletionResult(
            status="success",
            provider=self.provider_name,
            model=str(model_ver),
            content=content_clean,
            tool_calls=tuple(parsed_tool_calls),
        )


def build_provider_from_settings(settings: Settings) -> LLMProvider:
    """Resolve configured provider safely without ever breaking application startup."""
    if not settings.assistant_enabled or settings.assistant_provider == "disabled":
        return DisabledProvider()

    if settings.assistant_provider == "gemini":
        api_key = settings.effective_assistant_api_key
        model = settings.effective_assistant_model
        if not api_key:
            return ConfigurationErrorProvider(
                "gemini",
                model,
                "GEMINI_API_KEY (or ASSISTANT_API_KEY) is required when ASSISTANT_PROVIDER=gemini.",
            )
        if not model:
            return ConfigurationErrorProvider(
                "gemini",
                None,
                "GEMINI_MODEL (or ASSISTANT_MODEL) is required when ASSISTANT_PROVIDER=gemini.",
            )
        return GeminiProvider(
            api_key=api_key,
            model=model,
            default_timeout_s=settings.assistant_timeout_s,
            default_max_tokens=settings.assistant_max_tokens,
        )

    if settings.assistant_provider == "openai_compatible":
        if not settings.assistant_api_base_url:
            return ConfigurationErrorProvider(
                "openai_compatible",
                settings.effective_assistant_model,
                "ASSISTANT_API_BASE_URL is required when ASSISTANT_PROVIDER=openai_compatible.",
            )
        api_key = settings.effective_assistant_api_key
        if not api_key:
            return ConfigurationErrorProvider(
                "openai_compatible",
                settings.effective_assistant_model,
                "ASSISTANT_API_KEY is required when ASSISTANT_PROVIDER=openai_compatible.",
            )
        model = settings.effective_assistant_model
        if not model:
            return ConfigurationErrorProvider(
                "openai_compatible",
                None,
                "ASSISTANT_MODEL is required when ASSISTANT_PROVIDER=openai_compatible.",
            )
        return OpenAICompatibleProvider(
            base_url=settings.assistant_api_base_url,
            api_key=api_key,
            model=model,
            default_timeout_s=settings.assistant_timeout_s,
            default_max_tokens=settings.assistant_max_tokens,
        )

    return ConfigurationErrorProvider(
        str(settings.assistant_provider),
        settings.effective_assistant_model,
        f"Unsupported assistant provider '{settings.assistant_provider}'.",
    )
