"""Unit tests for DashboardApiClient and pure formatting helpers."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
import requests

from dashboard.app.api_client import ApiClientError, DashboardApiClient
from dashboard.app.formatting import (
    build_machine_code_map,
    fmt_number,
    fmt_utc,
    format_anomaly_label,
    format_health_label,
    resolve_machine_code,
    sort_by_cycle_ascending,
    strip_ground_truth_fields,
)


def _mock_response(status_code: int, payload: dict, req_id: str = "req-1") -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.content = b"{}"
    resp.text = str(payload)
    resp.headers = {"X-Request-ID": req_id}
    resp.json.return_value = payload
    return resp


def test_api_client_passes_limits_headers_and_params() -> None:
    session = MagicMock(spec=requests.Session)
    session.request.return_value = _mock_response(200, {"items": [], "total": 0})
    client = DashboardApiClient("http://api.local/", session=session)

    client.get_machines()
    _, kwargs = session.request.call_args
    assert kwargs["url"] == "http://api.local/api/v1/machines"
    assert kwargs["params"] == {"limit": 500, "offset": 0}
    assert kwargs["headers"]["X-Request-ID"].startswith("ui-")

    client.get_machine_predictions("FD001-E001", session_id="s1")
    _, kwargs = session.request.call_args
    assert kwargs["url"] == "http://api.local/api/v1/machines/FD001-E001/predictions"
    assert kwargs["params"] == {"session_id": "s1", "limit": 1000, "offset": 0}

    client.get_machine_anomalies("FD001-E001", only_flagged=True)
    _, kwargs = session.request.call_args
    assert kwargs["params"] == {"only_flagged": True, "limit": 1000, "offset": 0}

    client.get_rul_benchmark(subset="FD001", sort_by="overall_rmse")
    _, kwargs = session.request.call_args
    assert kwargs["url"] == "http://api.local/api/v1/models/benchmarks/rul"
    assert kwargs["params"] == {"subset": "FD001", "sort_by": "overall_rmse"}


def test_api_client_parses_error_envelopes_and_503_readiness() -> None:
    session = MagicMock(spec=requests.Session)
    client = DashboardApiClient("http://api.local", session=session)

    # 503 on health/ready is returned cleanly as readable status dict
    session.request.return_value = _mock_response(503, {"status": "degraded"})
    assert client.get_health_ready()["status"] == "degraded"

    # 409 / 422 envelopes raise structured ApiClientError
    session.request.return_value = _mock_response(
        409,
        {
            "error": {
                "code": "duplicate_cycle",
                "message": "Already exists",
                "details": {"cycle": 3},
                "request_id": "req-xyz",
            }
        },
    )
    with pytest.raises(ApiClientError) as exc_info:
        client.start_session("FD001-E001")
    assert exc_info.value.status_code == 409
    assert exc_info.value.code == "duplicate_cycle"
    assert exc_info.value.request_id == "req-xyz"

    # Timeout & ConnectionError
    session.request.side_effect = requests.Timeout("slow")
    with pytest.raises(ApiClientError) as exc_t:
        client.get_overview()
    assert exc_t.value.code == "request_timeout"
    assert exc_t.value.is_connection_error is True

    session.request.side_effect = requests.ConnectionError("refused")
    with pytest.raises(ApiClientError) as exc_c:
        client.get_overview()
    assert exc_c.value.code == "backend_unreachable"
    assert exc_c.value.is_connection_error is True


def test_formatting_and_ground_truth_strip_helpers() -> None:
    assert fmt_number(None) == "—"
    assert fmt_number(42.345, 1, " cycles") == "42.3 cycles"
    assert format_health_label("idle_no_data") == "Idle / No Data"
    assert format_anomaly_label(None) == "No Data"
    assert format_anomaly_label(True) == "Anomaly Flagged"
    assert "UTC" in fmt_utc("2026-12-28T12:00:00+00:00")

    cmap = build_machine_code_map([{"id": 1, "machine_code": "FD001-E001"}])
    assert resolve_machine_code(1, cmap) == "FD001-E001"
    assert resolve_machine_code(99, cmap) == "ID #99"

    ordered = sort_by_cycle_ascending([{"cycle": 3, "id": 3}, {"cycle": 1, "id": 1}])
    assert [r["cycle"] for r in ordered] == [1, 3]

    stripped = strip_ground_truth_fields([{"cycle": 1, "predicted_rul": 40.0, "actual_rul": 35.0}])
    assert "actual_rul" not in stripped[0]
    assert stripped[0]["predicted_rul"] == 40.0
