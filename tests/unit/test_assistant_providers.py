"""Unit tests for Phase E5.3 LLM provider abstraction (mocked HTTP only; zero paid calls)."""

from __future__ import annotations

import io
import json
import urllib.error
from unittest.mock import MagicMock, patch

from backend.app.core.config import Settings
from backend.app.services.assistant.providers import (
    ConfigurationErrorProvider,
    DisabledProvider,
    LLMMessage,
    OpenAICompatibleProvider,
    build_provider_from_settings,
    redact_secrets,
)


def _mock_http_response(body: bytes) -> MagicMock:
    resp = MagicMock()
    resp.read.return_value = body
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    return resp


def _msgs() -> list[LLMMessage]:
    return [
        LLMMessage(role="system", content="Ground strictly in evidence."),
        LLMMessage(role="user", content="Status of FD001-E001?"),
    ]


def test_disabled_provider_makes_zero_http_requests() -> None:
    cfg = Settings(
        _env_file=None,
        app_env="development",
        auth_enabled=False,
        database_url="sqlite:///:memory:",
        load_models_on_startup=False,
    )
    provider = build_provider_from_settings(cfg)
    assert isinstance(provider, DisabledProvider)
    with patch("urllib.request.urlopen") as mock_open:
        res = provider.complete(_msgs(), max_tokens=200, timeout_s=5.0)
        mock_open.assert_not_called()
    assert res.status == "provider_disabled"
    assert res.error_code == "provider_disabled"
    assert res.content is None


def test_provider_configuration_errors_never_crash_startup() -> None:
    # Missing API key
    p_no_key = build_provider_from_settings(
        Settings(
            _env_file=None,
            app_env="development",
            auth_enabled=False,
            database_url="sqlite:///:memory:",
            load_models_on_startup=False,
            assistant_enabled=True,
            assistant_provider="openai_compatible",
            assistant_api_base_url="https://llm.example.com/v1",
            assistant_model="test-model",
        )
    )
    assert isinstance(p_no_key, ConfigurationErrorProvider)
    assert p_no_key.complete(_msgs(), max_tokens=100, timeout_s=5.0).status == "configuration_error"

    # Missing model
    p_no_model = build_provider_from_settings(
        Settings(
            _env_file=None,
            app_env="development",
            auth_enabled=False,
            database_url="sqlite:///:memory:",
            load_models_on_startup=False,
            assistant_enabled=True,
            assistant_provider="openai_compatible",
            assistant_api_base_url="https://llm.example.com/v1",
            assistant_api_key="sk-testsecretkey123456",
        )
    )
    assert isinstance(p_no_model, ConfigurationErrorProvider)
    res_m = p_no_model.complete(_msgs(), max_tokens=100, timeout_s=5.0)
    assert res_m.status == "configuration_error"
    assert "sk-testsecretkey123456" not in (res_m.error_message or "")

    # Valid config returns OpenAICompatibleProvider
    p_ok = build_provider_from_settings(
        Settings(
            _env_file=None,
            app_env="development",
            auth_enabled=False,
            database_url="sqlite:///:memory:",
            load_models_on_startup=False,
            assistant_enabled=True,
            assistant_provider="openai_compatible",
            assistant_api_base_url="https://llm.example.com/v1",
            assistant_api_key="sk-testsecretkey123456",
            assistant_model="test-model",
        )
    )
    assert isinstance(p_ok, OpenAICompatibleProvider)


def test_openai_compatible_success_and_header_isolation() -> None:
    secret = "sk-supersecretkey987654321"
    provider = OpenAICompatibleProvider(
        base_url="https://llm.example.com/v1",
        api_key=secret,
        model="demo-model",
        default_timeout_s=10.0,
        default_max_tokens=500,
    )
    body = json.dumps(
        {
            "model": "demo-model",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": '{"answer":"ok","cited_evidence_ids":["E1"]}',
                    }
                }
            ],
        }
    ).encode("utf-8")

    with patch("urllib.request.urlopen", return_value=_mock_http_response(body)) as mock_open:
        res = provider.complete(_msgs(), max_tokens=200, timeout_s=5.0)
        sent_req = mock_open.call_args.args[0]
        assert secret not in sent_req.full_url
        assert sent_req.get_header("Authorization") == f"Bearer {secret}"
        assert mock_open.call_args.kwargs["timeout"] == 5.0
    assert res.status == "success"
    assert res.model == "demo-model"
    assert res.content is not None and "ok" in res.content


def test_openai_compatible_error_handling_and_secret_redaction() -> None:
    secret = "sk-leakedkeymaterial123456"
    provider = OpenAICompatibleProvider(
        base_url="https://llm.example.com/v1",
        api_key=secret,
        model="demo-model",
    )

    cases = [
        (401, "provider_auth_error"),
        (429, "provider_rate_limited"),
        (500, "provider_http_error"),
    ]
    for code, expected_err in cases:
        http_err = urllib.error.HTTPError(
            url="https://llm.example.com/v1/chat/completions",
            code=code,
            msg="fail",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(f"secret={secret}".encode()),
        )
        with patch("urllib.request.urlopen", side_effect=http_err):
            res = provider.complete(_msgs())
        assert res.status == "provider_error"
        assert res.error_code == expected_err
        assert secret not in (res.error_message or "")

    # Connection error (embedding secret inside reason)
    with patch(
        "urllib.request.urlopen",
        side_effect=urllib.error.URLError(reason=f"Bearer {secret} unreachable"),
    ):
        res = provider.complete(_msgs())
    assert res.error_code == "provider_connection_error"
    assert secret not in (res.error_message or "")

    # Timeout
    with patch("urllib.request.urlopen", side_effect=TimeoutError("timed out")):
        res = provider.complete(_msgs())
    assert res.error_code == "provider_timeout"

    # Malformed JSON
    with patch("urllib.request.urlopen", return_value=_mock_http_response(b"{not-json")):
        res = provider.complete(_msgs())
    assert res.error_code == "provider_invalid_json"

    # Missing choices / empty content / unexpected root structure
    for bad_payload, exp_code in [
        (b"[]", "provider_invalid_response"),
        (json.dumps({"choices": []}).encode(), "provider_missing_content"),
        (
            json.dumps({"choices": [{"message": {"content": "   "}}]}).encode(),
            "provider_missing_content",
        ),
    ]:
        with patch("urllib.request.urlopen", return_value=_mock_http_response(bad_payload)):
            res = provider.complete(_msgs())
        assert res.status == "provider_error"
        assert res.error_code == exp_code

    assert secret not in redact_secrets(f"token=Bearer {secret}", secret)
