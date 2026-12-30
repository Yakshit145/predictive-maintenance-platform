"""Typed REST API client for FastAPI (uses requests.Session per Streamlit user session)."""

from __future__ import annotations

from typing import Any
from urllib.parse import quote
from uuid import uuid4

import requests


class ApiClientError(Exception):
    """Normalized error raised when a FastAPI request fails or returns non-2xx."""

    def __init__(
        self,
        message: str,
        code: str = "api_error",
        status_code: int | None = None,
        details: dict[str, Any] | None = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.details = details or {}
        self.request_id = request_id

    @property
    def is_connection_error(self) -> bool:
        return self.code in {"backend_unreachable", "request_timeout"}


class DashboardApiClient:
    """Thin HTTP client wrapping all verified Phase 4 FastAPI endpoints."""

    def __init__(
        self,
        base_url: str,
        timeout_s: float = 10.0,
        assistant_timeout_s: float = 35.0,
        session: requests.Session | None = None,
        fleet_limit: int = 500,
        series_limit: int = 1000,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.assistant_timeout_s = assistant_timeout_s
        self.fleet_limit = fleet_limit
        self.series_limit = series_limit
        self._session = session or requests.Session()
        # In-memory per-user opaque Bearer token (never persisted to URLs/cookies/cache).
        self._auth_token: str | None = None

    def set_auth_token(self, token: str | None) -> None:
        self._auth_token = token.strip() if token and token.strip() else None

    def clear_auth_token(self) -> None:
        self._auth_token = None
        if hasattr(self._session, "cookies") and self._session.cookies is not None:
            self._session.cookies.clear()

    def close(self) -> None:
        self.clear_auth_token()
        self._session.close()

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        allow_status: set[int] | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        req_id = f"ui-{uuid4().hex[:10]}"
        url = f"{self.base_url}{path}"
        effective_timeout = self.timeout_s if timeout_s is None else float(timeout_s)
        cleaned_params = (
            {k: v for k, v in params.items() if v is not None} if params is not None else None
        )
        headers: dict[str, str] = {"X-Request-ID": req_id}
        if self._auth_token:
            headers["Authorization"] = f"Bearer {self._auth_token}"
        try:
            response = self._session.request(
                method=method,
                url=url,
                params=cleaned_params,
                json=json_body,
                headers=headers,
                timeout=effective_timeout,
            )
        except requests.Timeout as exc:
            raise ApiClientError(
                f"Request to {path} timed out after {effective_timeout:.1f}s.",
                code="request_timeout",
                request_id=req_id,
            ) from exc
        except requests.ConnectionError as exc:
            raise ApiClientError(
                f"Cannot reach FastAPI backend at {self.base_url}. Ensure the backend is running.",
                code="backend_unreachable",
                request_id=req_id,
            ) from exc
        except requests.RequestException as exc:
            raise ApiClientError(
                f"HTTP client error calling {path}: {exc}",
                code="http_client_error",
                request_id=req_id,
            ) from exc

        if allow_status and response.status_code in allow_status:
            return response.json()

        if 200 <= response.status_code < 300:
            if not response.content:
                return {}
            return response.json()

        code = f"http_{response.status_code}"
        message = response.text[:300] or f"HTTP {response.status_code}"
        details: dict[str, Any] = {}
        resp_req_id = response.headers.get("X-Request-ID", req_id)
        try:
            data = response.json()
            if isinstance(data, dict) and isinstance(data.get("error"), dict):
                err = data["error"]
                code = str(err.get("code") or code)
                message = str(err.get("message") or message)
                details = err.get("details") if isinstance(err.get("details"), dict) else {}
                resp_req_id = str(err.get("request_id") or resp_req_id)
        except ValueError:
            pass

        raise ApiClientError(
            message=message,
            code=code,
            status_code=response.status_code,
            details=details,
            request_id=resp_req_id,
        )

    # --- Health & Overview ---
    def get_health_ready(self) -> dict[str, Any]:
        # 503 returns structured readiness details; treat as readable status payload.
        return self._request("GET", "/api/v1/health/ready", allow_status={503})

    def get_overview(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/dashboard/overview")

    # --- Machines & Telemetry ---
    def get_machines(
        self,
        *,
        subset: str | None = None,
        health_status: str | None = None,
        anomaly_only: bool = False,
        search: str | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            "/api/v1/machines",
            params={
                "subset": subset,
                "health_status": health_status,
                "anomaly_only": True if anomaly_only else None,
                "search": search,
                "limit": limit or self.fleet_limit,
                "offset": offset,
            },
        )

    def get_machine_detail(self, machine_code: str) -> dict[str, Any]:
        return self._request("GET", f"/api/v1/machines/{machine_code}")

    def get_machine_sessions(self, machine_code: str) -> dict[str, Any]:
        return self._request("GET", f"/api/v1/machines/{machine_code}/sessions")

    def get_machine_readings(
        self,
        machine_code: str,
        *,
        session_id: str | None = None,
        from_cycle: int | None = None,
        to_cycle: int | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            f"/api/v1/machines/{machine_code}/readings",
            params={"session_id": session_id, "from_cycle": from_cycle, "to_cycle": to_cycle},
        )

    def get_machine_correlations(
        self, machine_code: str, *, session_id: str | None = None
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            f"/api/v1/machines/{machine_code}/analytics/correlations",
            params={"session_id": session_id},
        )

    # --- Predictions & What-If ---
    def get_machine_predictions(
        self,
        machine_code: str,
        *,
        session_id: str | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            f"/api/v1/machines/{machine_code}/predictions",
            params={
                "session_id": session_id,
                "limit": limit or self.series_limit,
                "offset": offset,
            },
        )

    def manual_predict(
        self,
        machine_code: str,
        *,
        session_id: str | None = None,
        evaluate_alerts: bool = False,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/v1/machines/{machine_code}/predict",
            json_body={"session_id": session_id, "evaluate_alerts": evaluate_alerts},
        )

    def what_if_predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/api/v1/predictions/what-if", json_body=payload)

    # --- Anomalies ---
    def get_anomalies(
        self,
        *,
        machine_code: str | None = None,
        session_id: str | None = None,
        only_flagged: bool = False,
        min_score: float | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            "/api/v1/anomalies",
            params={
                "machine_code": machine_code,
                "session_id": session_id,
                "only_flagged": True if only_flagged else None,
                "min_score": min_score,
                "limit": limit or self.series_limit,
                "offset": offset,
            },
        )

    def get_machine_anomalies(
        self,
        machine_code: str,
        *,
        session_id: str | None = None,
        only_flagged: bool = False,
        limit: int | None = None,
        offset: int = 0,
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            f"/api/v1/machines/{machine_code}/anomalies",
            params={
                "session_id": session_id,
                "only_flagged": True if only_flagged else None,
                "limit": limit or self.series_limit,
                "offset": offset,
            },
        )

    # --- Alerts ---
    def get_alerts_config(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/alerts/config")

    def get_alerts(
        self,
        *,
        status: str | None = None,
        severity: str | None = None,
        alert_type: str | None = None,
        acknowledged: bool | None = None,
        machine_code: str | None = None,
        session_id: str | None = None,
        limit: int = 200,
        offset: int = 0,
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            "/api/v1/alerts",
            params={
                "status": status,
                "severity": severity,
                "alert_type": alert_type,
                "acknowledged": acknowledged,
                "machine_code": machine_code,
                "session_id": session_id,
                "limit": limit,
                "offset": offset,
            },
        )

    def acknowledge_alert(self, alert_id: int, *, note: str | None = None) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/v1/alerts/{alert_id}/acknowledge",
            json_body={"note": note} if note else {},
        )

    def resolve_alert(self, alert_id: int) -> dict[str, Any]:
        return self._request("POST", f"/api/v1/alerts/{alert_id}/resolve")

    # --- Simulator Control Plane ---
    def get_simulator_sessions(
        self, *, status: str | None = None, active_only: bool = False
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            "/api/v1/simulator/sessions",
            params={"status": status, "active_only": True if active_only else None},
        )

    def start_session(self, machine_code: str, *, interval_ms: int | None = None) -> dict[str, Any]:
        body = {"interval_ms": interval_ms} if interval_ms is not None else {}
        return self._request(
            "POST", f"/api/v1/simulator/sessions/{machine_code}/start", json_body=body
        )

    def pause_session(self, machine_code: str) -> dict[str, Any]:
        return self._request("POST", f"/api/v1/simulator/sessions/{machine_code}/pause")

    def resume_session(self, machine_code: str) -> dict[str, Any]:
        return self._request("POST", f"/api/v1/simulator/sessions/{machine_code}/resume")

    def reset_session(
        self,
        machine_code: str,
        *,
        auto_start: bool = False,
        interval_ms: int | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/v1/simulator/sessions/{machine_code}/reset",
            json_body={"auto_start": auto_start, "interval_ms": interval_ms},
        )

    def update_session_speed(self, machine_code: str, interval_ms: int) -> dict[str, Any]:
        return self._request(
            "PATCH",
            f"/api/v1/simulator/sessions/{machine_code}/speed",
            json_body={"interval_ms": interval_ms},
        )

    # --- Models & Offline Evaluations ---
    def get_models(
        self, *, model_type: str | None = None, subset: str | None = None
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            "/api/v1/models",
            params={"model_type": model_type, "subset": subset},
        )

    def get_active_models(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/models/active")

    def get_model_evaluations(
        self, version: str, *, eval_split: str = "test_final_last_cycle"
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            f"/api/v1/models/{version}/evaluations",
            params={"eval_split": eval_split},
        )

    def get_rul_benchmark(
        self, *, subset: str = "FD001", sort_by: str = "near_eol_rmse"
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            "/api/v1/models/benchmarks/rul",
            params={"subset": subset, "sort_by": sort_by},
        )

    # --- Phase E3 Authentication & Session Endpoints ---
    def register(self, *, email: str, password: str, display_name: str) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/v1/auth/register",
            json_body={
                "email": email,
                "password": password,
                "display_name": display_name,
            },
        )

    def login(self, *, email: str, password: str) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/v1/auth/login",
            json_body={"email": email, "password": password},
        )

    def login_demo(self) -> dict[str, Any]:
        """Start an ephemeral read-only demo session enforced strictly by FastAPI."""
        return self._request("POST", "/api/v1/auth/demo")

    def logout(self) -> dict[str, Any]:
        return self._request("POST", "/api/v1/auth/logout")

    def get_me(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/auth/me")

    def get_google_oauth_start(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/auth/google/start")

    # --- Phase E5.5 AI Maintenance Assistant Endpoints (Read-Only) ---
    def get_assistant_status(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/assistant/status")

    def assistant_chat(
        self,
        question: str,
        *,
        conversation_id: str | None = None,
        machine_code: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"question": question}
        if conversation_id:
            body["conversation_id"] = conversation_id
        if machine_code:
            body["machine_code"] = machine_code
        if session_id:
            body["session_id"] = session_id
        return self._request(
            "POST",
            "/api/v1/assistant/chat",
            json_body=body,
            timeout_s=self.assistant_timeout_s,
        )

    def reset_assistant_conversation(self, conversation_id: str) -> dict[str, Any]:
        safe_id = quote(str(conversation_id).strip(), safe="")
        return self._request("POST", f"/api/v1/assistant/conversations/{safe_id}/reset")

    # --- Phase E8.3 Administration Endpoints (Admin Only) ---
    def get_admin_users(
        self,
        *,
        role: str | None = None,
        is_active: bool | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            "/api/v1/admin/users",
            params={
                "role": role,
                "is_active": is_active,
                "limit": limit,
                "offset": offset,
            },
        )

    def update_admin_user_status(self, user_id: int, *, is_active: bool) -> dict[str, Any]:
        return self._request(
            "PATCH",
            f"/api/v1/admin/users/{user_id}/status",
            json_body={"is_active": is_active},
        )

    def update_admin_user_role(self, user_id: int, *, role: str) -> dict[str, Any]:
        return self._request(
            "PATCH",
            f"/api/v1/admin/users/{user_id}/role",
            json_body={"role": role},
        )

    def get_admin_audit_logs(
        self,
        *,
        action: str | None = None,
        outcome: str | None = None,
        actor_user_id: int | None = None,
        created_from: str | None = None,
        created_to: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            "/api/v1/admin/audit-logs",
            params={
                "action": action,
                "outcome": outcome,
                "actor_user_id": actor_user_id,
                "created_from": created_from,
                "created_to": created_to,
                "limit": limit,
                "offset": offset,
            },
        )
