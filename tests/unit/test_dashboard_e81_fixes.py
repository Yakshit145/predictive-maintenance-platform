"""Regression tests for Phase E8.1 dashboard correctness and visual quality fixes."""

from __future__ import annotations

import html
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from streamlit.testing.v1 import AppTest

from dashboard.app.api_client import ApiClientError
from dashboard.app.design_system.theme import build_theme_css
from dashboard.app.design_system.tokens import DARK_TOKENS, LIGHT_TOKENS
from dashboard.app.formatting import fmt_threshold, resolve_rul_thresholds

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _disable_dashboard_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    from dashboard.app.config import get_dashboard_settings

    monkeypatch.setenv("DASHBOARD_AUTH_ENABLED", "false")
    get_dashboard_settings.cache_clear()
    yield
    get_dashboard_settings.cache_clear()


def _base_client() -> MagicMock:
    client = MagicMock()
    client.base_url = "http://127.0.0.1:8000"
    client.get_health_ready.return_value = {
        "status": "ready",
        "rul_model": {"ready": True, "version": "rul-FD001-v1"},
        "anomaly_model": {"ready": True, "version": "anom-FD001-v1"},
    }
    client.get_overview.return_value = {
        "total_machines": 2,
        "idle_no_data": 0,
        "healthy": 1,
        "warning": 1,
        "critical": 0,
        "anomaly_flagged": 0,
        "active_alerts": 0,
        "critical_alerts": 0,
        "machines_with_predictions": 2,
        "avg_predicted_rul": 60.0,
    }
    client.get_machines.return_value = {
        "items": [
            {
                "id": 1,
                "machine_code": "FD001-E001",
                "subset": "FD001",
                "source_engine_id": 1,
                "max_available_cycle": 50,
                "latest_state": {
                    "health_status": "healthy",
                    "session_status": "running",
                    "active_session_id": "sess-1",
                    "current_cycle": 10,
                    "latest_predicted_rul": 80.0,
                    "latest_anomaly_flag": False,
                    "latest_anomaly_score": -0.05,
                    "active_alert_count": 0,
                    "consecutive_anomaly_count": 0,
                },
            },
            {
                "id": 2,
                "machine_code": "FD001-E002",
                "subset": "FD001",
                "source_engine_id": 2,
                "max_available_cycle": 50,
                "latest_state": {
                    "health_status": "warning",
                    "session_status": "running",
                    "active_session_id": "sess-2",
                    "current_cycle": 10,
                    "latest_predicted_rul": 40.0,
                    "latest_anomaly_flag": False,
                    "latest_anomaly_score": -0.02,
                    "active_alert_count": 0,
                    "consecutive_anomaly_count": 0,
                },
            },
        ],
        "total": 2,
    }
    client.get_alerts.return_value = {"items": [], "total": 0}
    client.get_alerts_config.return_value = {
        "rul_healthy_min": 65.0,
        "rul_warning_min": 30.0,
        "anomaly_consecutive_required": 2,
        "anomaly_alert_severity": "warning",
        "cooldown_cycles": 0,
    }
    client.get_active_models.return_value = {
        "rul_model": {"version": "rul-FD001-v1", "feature_config": {"output_columns": ["s2"]}},
        "anomaly_model": {"version": "anom-FD001-v1", "feature_config": {"output_columns": ["s2"]}},
    }
    client.get_machine_detail.return_value = {
        "machine": {
            "id": 1,
            "machine_code": "FD001-E001",
            "subset": "FD001",
            "source_engine_id": 1,
            "max_available_cycle": 50,
        },
        "latest_state": client.get_machines.return_value["items"][0]["latest_state"],
    }
    client.get_machine_sessions.return_value = {
        "items": [
            {
                "id": "sess-1",
                "run_number": 1,
                "status": "running",
                "current_cycle": 10,
                "max_available_cycle": 50,
            }
        ]
    }
    client.get_machine_readings.return_value = {
        "session_id": "sess-1",
        "items": [
            {
                "cycle": 1,
                "op_setting_1": 0.0,
                "op_setting_2": 0.0,
                "op_setting_3": 100.0,
                "sensors": {"sensor_2": 642.0},
            },
            {
                "cycle": 2,
                "op_setting_1": 0.0,
                "op_setting_2": 0.0,
                "op_setting_3": 100.0,
                "sensors": {"sensor_2": 642.2},
            },
        ],
    }
    client.get_machine_predictions.return_value = {"items": [], "total": 0}
    client.get_machine_anomalies.return_value = {"items": [], "total": 0}
    client.get_machine_correlations.return_value = {"sensors": [], "matrix": {}, "sample_count": 0}
    return client


def test_resolve_rul_thresholds_handles_valid_missing_and_invalid() -> None:
    assert resolve_rul_thresholds({"rul_healthy_min": 65, "rul_warning_min": 32.5}) == (
        65.0,
        32.5,
        False,
    )
    assert resolve_rul_thresholds(None) == (50.0, 20.0, True)
    assert resolve_rul_thresholds({}) == (50.0, 20.0, True)
    assert resolve_rul_thresholds({"rul_healthy_min": "bad", "rul_warning_min": 20}) == (
        50.0,
        20.0,
        True,
    )
    assert resolve_rul_thresholds({"rul_healthy_min": 20, "rul_warning_min": 50}) == (
        50.0,
        20.0,
        True,
    )
    assert resolve_rul_thresholds({"rul_healthy_min": 50, "rul_warning_min": -1}) == (
        50.0,
        20.0,
        True,
    )
    assert resolve_rul_thresholds({"rul_healthy_min": True, "rul_warning_min": 20}) == (
        50.0,
        20.0,
        True,
    )
    assert resolve_rul_thresholds({"rul_healthy_min": float("inf"), "rul_warning_min": 20}) == (
        50.0,
        20.0,
        True,
    )
    assert fmt_threshold(65.0) == "65"
    assert fmt_threshold(32.5) == "32.5"


def test_fleet_overview_uses_backend_alert_thresholds_and_caches_config() -> None:
    client = _base_client()
    at = AppTest.from_file(str(PROJECT_ROOT / "dashboard/app/Home.py"), default_timeout=15)
    at.session_state["api_client"] = client
    at.run()
    assert not at.exception
    rendered_md = html.unescape("\n".join(m.value for m in at.markdown))
    assert "RUL > 65 cyc" in rendered_md
    assert "30 < RUL ≤ 65" in rendered_md
    assert "RUL ≤ 30 cyc" in rendered_md
    assert client.get_alerts_config.call_count == 1

    # Fallback on non-401 alert config error must still render safely with caption
    client_fb = _base_client()
    client_fb.get_alerts_config.side_effect = ApiClientError(
        "boom", status_code=503, code="service_unavailable"
    )
    at_fb = AppTest.from_file(str(PROJECT_ROOT / "dashboard/app/Home.py"), default_timeout=15)
    at_fb.session_state["api_client"] = client_fb
    at_fb.run()
    assert not at_fb.exception
    assert any("fallback bounds" in c.value for c in at_fb.caption)


def test_alerts_center_uses_backend_alert_thresholds() -> None:
    client = _base_client()
    at = AppTest.from_file(
        str(PROJECT_ROOT / "dashboard/app/pages/3_Alerts_Center.py"), default_timeout=15
    )
    at.session_state["api_client"] = client
    at.run()
    assert not at.exception
    assert any("RUL thresholds ≤ 30" in c.value for c in at.caption)
    assert any("RUL ≤ 30 cycles" in m.value for m in at.markdown)


def test_sensor_exploration_reports_failed_comparison_machines_and_401() -> None:
    client = _base_client()

    def _readings_side_effect(code: str, session_id: str | None = None):
        if code == "FD001-E002":
            raise ApiClientError("backend timeout", status_code=503, code="upstream_timeout")
        return {
            "session_id": "sess-1",
            "items": [
                {"cycle": 1, "sensors": {"sensor_2": 642.0}},
                {"cycle": 2, "sensors": {"sensor_2": 642.2}},
            ],
        }

    client.get_machine_readings.side_effect = _readings_side_effect
    at = AppTest.from_file(
        str(PROJECT_ROOT / "dashboard/app/pages/6_Sensor_Exploration.py"), default_timeout=15
    )
    at.session_state["api_client"] = client
    at.session_state["exp_compare_codes"] = ["FD001-E001", "FD001-E002"]
    at.run()
    assert not at.exception
    warnings = [w.value for w in at.warning]
    assert any("FD001-E002" in w and "upstream_timeout" in w for w in warnings)

    # 401 expiry inside comparison loop must surface authentication error cleanly
    client_401 = _base_client()

    def _readings_401(code: str, session_id: str | None = None):
        if code == "FD001-E002":
            raise ApiClientError("session expired", status_code=401, code="unauthorized")
        return {
            "session_id": "sess-1",
            "items": [{"cycle": 1, "sensors": {"sensor_2": 642.0}}],
        }

    client_401.get_machine_readings.side_effect = _readings_401
    at_401 = AppTest.from_file(
        str(PROJECT_ROOT / "dashboard/app/pages/6_Sensor_Exploration.py"), default_timeout=15
    )
    at_401.session_state["api_client"] = client_401
    at_401.session_state["exp_compare_codes"] = ["FD001-E001", "FD001-E002"]
    at_401.run()
    assert not at_401.exception
    assert len(at_401.error) >= 1
    assert any("401" in e.value or "unauthorized" in e.value.lower() for e in at_401.error)


def test_machine_details_tab_label_and_model_analytics_full_width_layout() -> None:
    client = _base_client()
    at = AppTest.from_file(
        str(PROJECT_ROOT / "dashboard/app/pages/1_Machine_Details.py"), default_timeout=15
    )
    at.session_state["api_client"] = client
    at.run()
    assert not at.exception
    tab_labels = [t.label for t in at.tabs]
    assert "Manual & What-If" in tab_labels
    assert "Manual Re-run & What-If Lab" not in tab_labels

    ma_src = (PROJECT_ROOT / "dashboard/app/views/model_analytics.py").read_text(encoding="utf-8")
    assert "c1, c2 = st.columns(2)" not in ma_src

    for tokens in (DARK_TOKENS, LIGHT_TOKENS):
        css = build_theme_css(tokens)
        assert "white-space: nowrap;" in css
        assert "clamp(" in css
