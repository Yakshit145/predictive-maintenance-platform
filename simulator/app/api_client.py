"""Async HTTP REST client for FastAPI with bounded transient retries and error classification."""

from __future__ import annotations

import asyncio
import logging
import random
from typing import Any
from uuid import uuid4

import httpx

from simulator.app.models import SessionSnapshot, SubmissionResult

logger = logging.getLogger(__name__)

TRANSIENT_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
RESYNC_CONFLICT_CODES: frozenset[str] = frozenset({"duplicate_cycle", "out_of_order_cycle"})
PERMANENT_CLIENT_STATUS_CODES: frozenset[int] = frozenset({400, 404, 422})


class SimulatorApiError(Exception):
    """Raised when polling active sessions fails."""


def _extract_error(response: httpx.Response) -> tuple[str | None, str]:
    try:
        data = response.json()
        if isinstance(data, dict) and isinstance(data.get("error"), dict):
            err = data["error"]
            return err.get("code"), str(err.get("message") or response.text)
    except Exception:
        pass
    return None, response.text[:300]


class SimulatorApiClient:
    """Thin async httpx client talking exclusively to FastAPI REST endpoints."""

    def __init__(
        self,
        base_url: str,
        timeout_seconds: float = 10.0,
        max_retries: int = 3,
        backoff_base_s: float = 0.25,
        backoff_max_s: float = 10.0,
        api_key: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._max_retries = max_retries
        self._backoff_base_s = backoff_base_s
        self._backoff_max_s = backoff_max_s
        self._api_key = api_key.strip() if api_key and api_key.strip() else None
        default_headers = {"X-Simulator-API-Key": self._api_key} if self._api_key else None
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=timeout_seconds,
            headers=default_headers,
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    def _compute_backoff(self, attempt: int) -> float:
        raw = min(self._backoff_max_s, self._backoff_base_s * (2**attempt))
        return raw * random.uniform(0.75, 1.25)

    async def fetch_active_sessions(self) -> list[SessionSnapshot]:
        """Call GET /api/v1/simulator/sessions/active and parse SessionSnapshot records."""
        req_id = f"sim-poll-{uuid4().hex[:10]}"
        try:
            response = await self._client.get(
                "/api/v1/simulator/sessions/active",
                headers={"X-Request-ID": req_id},
            )
        except httpx.HTTPError as exc:
            raise SimulatorApiError(f"Network error polling active sessions: {exc}") from exc

        if response.status_code != 200:
            code, msg = _extract_error(response)
            raise SimulatorApiError(f"Poll failed with HTTP {response.status_code} ({code}): {msg}")

        body = response.json()
        items = body.get("items", [])
        snapshots: list[SessionSnapshot] = []
        for item in items:
            if item.get("machine_code") is None or item.get("source_engine_id") is None:
                logger.warning(
                    "Skipping active session missing machine_code/source_engine_id",
                    extra={"event": "poll_incomplete_session", "session_id": item.get("id")},
                )
                continue
            snapshots.append(
                SessionSnapshot(
                    session_id=str(item["id"]),
                    machine_code=str(item["machine_code"]),
                    source_engine_id=int(item["source_engine_id"]),
                    status=str(item["status"]),
                    current_cycle=int(item["current_cycle"]),
                    max_available_cycle=int(item["max_available_cycle"]),
                    interval_ms=int(item["interval_ms"]),
                )
            )
        return snapshots

    async def submit_reading(
        self,
        payload: dict[str, Any],
        on_retry: Any | None = None,
    ) -> SubmissionResult:
        """POST /api/v1/sensor-readings with bounded retry strictly on transient failures."""
        req_id = f"sim-{uuid4().hex[:12]}"
        headers = {"X-Request-ID": req_id}

        last_status: int | None = None
        last_message: str | None = None

        for attempt in range(self._max_retries + 1):
            try:
                response = await self._client.post(
                    "/api/v1/sensor-readings",
                    json=payload,
                    headers=headers,
                )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_status = None
                last_message = str(exc)
                if attempt < self._max_retries:
                    if on_retry is not None:
                        on_retry()
                    await asyncio.sleep(self._compute_backoff(attempt))
                    continue
                return SubmissionResult(
                    kind="transient_failed",
                    status_code=None,
                    error_code="network_error",
                    message=last_message,
                    request_id=req_id,
                    attempts=attempt + 1,
                )

            if response.status_code in (200, 201):
                body = response.json()
                return SubmissionResult(
                    kind="accepted",
                    status_code=response.status_code,
                    session_status=body.get("session_status"),
                    request_id=req_id,
                    attempts=attempt + 1,
                )

            err_code, err_msg = _extract_error(response)
            last_status = response.status_code
            last_message = err_msg

            if response.status_code == 409:
                if err_code in RESYNC_CONFLICT_CODES:
                    # Never assume submitted cycle was committed; caller MUST reconcile!
                    return SubmissionResult(
                        kind="resync_required",
                        status_code=409,
                        error_code=err_code,
                        message=err_msg,
                        request_id=req_id,
                        attempts=attempt + 1,
                    )
                if err_code == "session_not_running":
                    return SubmissionResult(
                        kind="session_not_running",
                        status_code=409,
                        error_code=err_code,
                        message=err_msg,
                        request_id=req_id,
                        attempts=attempt + 1,
                    )
                # machine_session_mismatch or unknown integrity conflict -> permanent!
                return SubmissionResult(
                    kind="permanent_failed",
                    status_code=409,
                    error_code=err_code or "conflict",
                    message=err_msg,
                    request_id=req_id,
                    attempts=attempt + 1,
                )

            if response.status_code in PERMANENT_CLIENT_STATUS_CODES:
                # Never blindly retry permanent 4xx errors.
                return SubmissionResult(
                    kind="permanent_failed",
                    status_code=response.status_code,
                    error_code=err_code or f"http_{response.status_code}",
                    message=err_msg,
                    request_id=req_id,
                    attempts=attempt + 1,
                )

            if response.status_code in TRANSIENT_STATUS_CODES and attempt < self._max_retries:
                if on_retry is not None:
                    on_retry()
                await asyncio.sleep(self._compute_backoff(attempt))
                continue

            return SubmissionResult(
                kind="transient_failed"
                if response.status_code in TRANSIENT_STATUS_CODES
                else "permanent_failed",
                status_code=last_status,
                error_code=err_code or f"http_{response.status_code}",
                message=last_message,
                request_id=req_id,
                attempts=attempt + 1,
            )

        return SubmissionResult(
            kind="transient_failed",
            status_code=last_status,
            error_code="retries_exhausted",
            message=last_message,
            request_id=req_id,
            attempts=self._max_retries + 1,
        )
