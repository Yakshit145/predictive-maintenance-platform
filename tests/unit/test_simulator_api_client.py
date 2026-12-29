"""Unit tests for SimulatorApiClient using httpx.MockTransport (no live server)."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from simulator.app.api_client import SimulatorApiClient, SimulatorApiError


def _sample_payload() -> dict:
    return {
        "machine_code": "FD001-E001",
        "session_id": "sess-1",
        "cycle": 1,
        "source": "simulator",
        "op_setting_1": 0.0,
        "op_setting_2": 0.0,
        "op_setting_3": 100.0,
        "sensors": {f"sensor_{i}": float(i) for i in range(1, 22)},
    }


def test_fetch_active_sessions_and_sends_request_id() -> None:
    seen_headers: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.update(dict(request.headers))
        return httpx.Response(
            200,
            json={
                "items": [
                    {
                        "id": "s1",
                        "machine_code": "FD001-E001",
                        "source_engine_id": 1,
                        "status": "running",
                        "current_cycle": 2,
                        "max_available_cycle": 10,
                        "interval_ms": 500,
                    }
                ]
            },
        )

    async def _run() -> None:
        client = SimulatorApiClient(
            "http://test", transport=httpx.MockTransport(handler), max_retries=1
        )
        try:
            snaps = await client.fetch_active_sessions()
            assert len(snaps) == 1
            assert snaps[0].session_id == "s1"
            assert snaps[0].current_cycle == 2
            assert seen_headers["x-request-id"].startswith("sim-poll-")
        finally:
            await client.aclose()

    asyncio.run(_run())


def test_fetch_active_sessions_raises_on_http_error() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": {"code": "db_down", "message": "down"}})

    async def _run() -> None:
        client = SimulatorApiClient("http://test", transport=httpx.MockTransport(handler))
        try:
            with pytest.raises(SimulatorApiError, match="HTTP 503"):
                await client.fetch_active_sessions()
        finally:
            await client.aclose()

    asyncio.run(_run())


def test_retries_transient_503_then_succeeds() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert request.headers["x-request-id"].startswith("sim-")
        body = json.loads(request.content.decode("utf-8"))
        assert "actual_rul" not in body
        if calls < 3:
            return httpx.Response(503, json={"error": {"code": "temp", "message": "busy"}})
        return httpx.Response(201, json={"session_status": "running"})

    async def _run() -> None:
        retries = 0

        def _inc_retry() -> None:
            nonlocal retries
            retries += 1

        client = SimulatorApiClient(
            "http://test",
            max_retries=3,
            backoff_base_s=0.01,
            backoff_max_s=0.02,
            transport=httpx.MockTransport(handler),
        )
        try:
            res = await client.submit_reading(
                _sample_payload(),
                on_retry=_inc_retry,
            )
            assert res.kind == "accepted"
            assert res.attempts == 3
            assert calls == 3
            assert retries == 2
        finally:
            await client.aclose()

    asyncio.run(_run())


def test_bounded_retry_exhaustion_on_timeout_returns_transient_failed() -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("timed out")

    async def _run() -> None:
        client = SimulatorApiClient(
            "http://test",
            max_retries=2,
            backoff_base_s=0.01,
            backoff_max_s=0.02,
            transport=httpx.MockTransport(handler),
        )
        try:
            res = await client.submit_reading(_sample_payload())
            assert res.kind == "transient_failed"
            assert res.attempts == 3
            assert calls == 3
        finally:
            await client.aclose()

    asyncio.run(_run())


@pytest.mark.parametrize(
    ("status_code", "err_code", "expected_kind"),
    [
        (400, "bad_request", "permanent_failed"),
        (404, "not_found", "permanent_failed"),
        (422, "validation_error", "permanent_failed"),
        (409, "machine_session_mismatch", "permanent_failed"),
        (409, "duplicate_cycle", "resync_required"),
        (409, "out_of_order_cycle", "resync_required"),
        (409, "session_not_running", "session_not_running"),
    ],
)
def test_error_classification_never_retries_permanent_or_conflict(
    status_code: int,
    err_code: str,
    expected_kind: str,
) -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            status_code,
            json={"error": {"code": err_code, "message": "msg"}},
        )

    async def _run() -> None:
        client = SimulatorApiClient(
            "http://test",
            max_retries=3,
            backoff_base_s=0.01,
            transport=httpx.MockTransport(handler),
        )
        try:
            res = await client.submit_reading(_sample_payload())
            assert res.kind == expected_kind
            assert res.error_code == err_code
            assert calls == 1  # Never blindly retried!
        finally:
            await client.aclose()

    asyncio.run(_run())
