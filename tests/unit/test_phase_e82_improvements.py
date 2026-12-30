"""Regression tests for Phase E8.2 telemetry reliability, caching, guards, and healthcheck."""

from __future__ import annotations

import asyncio
import html
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from backend.app.core.config import Settings
from backend.app.main import create_app
from backend.app.services.model_loader import ModelManager
from dashboard.app.api_client import ApiClientError
from simulator.app.config import SimulatorSettings
from simulator.app.dataset_reader import TrajectoryDataset
from simulator.app.models import SessionSnapshot
from simulator.app.worker import SimulatorWorker

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _make_client() -> MagicMock:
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
        "active_alerts": 1,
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
                    "active_session_id": "sess-alpha-1111",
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
                    "active_session_id": "sess-beta-2222",
                    "current_cycle": 10,
                    "latest_predicted_rul": 40.0,
                    "latest_anomaly_flag": False,
                    "latest_anomaly_score": -0.02,
                    "active_alert_count": 1,
                    "consecutive_anomaly_count": 0,
                },
            },
        ],
        "total": 2,
    }
    client.get_simulator_sessions.return_value = {
        "items": [
            {
                "id": "sess-alpha-1111",
                "machine_code": "FD001-E001",
                "status": "running",
                "current_cycle": 10,
                "max_available_cycle": 50,
                "interval_ms": 1000,
                "last_tick_at": "2026-12-29T12:00:00+00:00",
            }
        ]
    }
    client.get_alerts_config.return_value = {
        "rul_healthy_min": 50.0,
        "rul_warning_min": 20.0,
        "anomaly_consecutive_required": 2,
        "anomaly_alert_severity": "warning",
        "cooldown_cycles": 0,
    }
    client.get_active_models.return_value = {
        "rul_model": {"version": "rul-FD001-v1", "feature_config": {"output_columns": ["s2"]}},
        "anomaly_model": {
            "version": "anom-FD001-v1",
            "feature_config": {"base_columns": ["sensor_2"], "output_columns": ["sensor_2"]},
        },
    }
    client.get_machine_sessions.return_value = {
        "items": [
            {
                "id": "sess-alpha-1111",
                "run_number": 1,
                "status": "running",
                "current_cycle": 10,
                "max_available_cycle": 50,
            }
        ]
    }
    client.get_machine_predictions.return_value = {
        "items": [{"id": 1, "cycle": 1, "predicted_rul": 80.0}],
        "total": 350,
    }
    client.get_machine_anomalies.return_value = {
        "items": [
            {
                "id": 1,
                "cycle": 1,
                "anomaly_score": -0.05,
                "threshold_used": 0.05,
                "is_anomaly": False,
                "trigger_type": "normal",
                "top_deviations": [],
            }
        ],
        "total": 320,
    }
    client.get_machine_readings.return_value = {
        "session_id": "sess-alpha-1111",
        "items": [
            {
                "cycle": 1,
                "source": "simulator",
                "op_setting_1": 0.0,
                "op_setting_2": 0.0,
                "op_setting_3": 100.0,
                "sensors": {"sensor_2": 642.0},
            },
            {
                "cycle": 2,
                "source": "simulator",
                "op_setting_1": 0.0,
                "op_setting_2": 0.0,
                "op_setting_3": 100.0,
                "sensors": {"sensor_2": 642.3},
            },
        ],
    }
    client.get_machine_correlations.return_value = {
        "sample_count": 2,
        "sensors": ["sensor_2"],
        "matrix": {"sensor_2": {"sensor_2": 1.0}},
        "constant_sensors_omitted": [],
    }
    client.get_alerts.return_value = {"items": [], "total": 0}
    return client


def test_live_monitoring_explicit_session_truncation_and_sync_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dashboard.app.config import get_dashboard_settings

    monkeypatch.setenv("DASHBOARD_AUTH_ENABLED", "false")
    get_dashboard_settings.cache_clear()
    try:
        client = _make_client()
        at = AppTest.from_file(
            str(PROJECT_ROOT / "dashboard/app/pages/2_Live_Monitoring.py"), default_timeout=15
        )
        at.session_state["api_client"] = client
        at.run()
        assert not at.exception
        assert client.get_machine_predictions.call_args.kwargs["session_id"] == "sess-alpha-1111"
        assert client.get_machine_anomalies.call_args.kwargs["session_id"] == "sess-alpha-1111"
        assert client.get_machine_readings.call_args.kwargs["session_id"] == "sess-alpha-1111"
        warnings = "\n".join(w.value for w in at.warning)
        assert "History truncated" in warnings
        assert "1 of 350" in warnings
        assert "1 of 320" in warnings

        # Failed refresh must not render a fake "Last Synced" KPI
        client_fail = _make_client()
        client_fail.get_overview.side_effect = ApiClientError(
            "backend down", status_code=503, code="unavailable"
        )
        at_fail = AppTest.from_file(
            str(PROJECT_ROOT / "dashboard/app/pages/2_Live_Monitoring.py"), default_timeout=15
        )
        at_fail.session_state["api_client"] = client_fail
        at_fail.run()
        assert not at_fail.exception
        rendered_md = html.unescape("\n".join(m.value for m in at_fail.markdown))
        assert "Last Synced" not in rendered_md
        assert len(at_fail.error) >= 1
    finally:
        get_dashboard_settings.cache_clear()


def test_alerts_center_lazy_resolved_fetch_and_capped_kpi_clarity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dashboard.app.config import get_dashboard_settings

    monkeypatch.setenv("DASHBOARD_AUTH_ENABLED", "false")
    get_dashboard_settings.cache_clear()
    try:
        client = _make_client()
        client.get_alerts.side_effect = lambda **kw: (
            {
                "items": [
                    {
                        "id": 1,
                        "machine_id": 1,
                        "alert_type": "rul_warning",
                        "severity": "warning",
                        "status": "active",
                        "title": "Warn",
                        "description": "Desc",
                        "operating_cycle": 5,
                        "rule_snapshot": {},
                        "is_acknowledged": False,
                        "created_at": "2026-12-29T12:00:00+00:00",
                    }
                ],
                "total": 620,
            }
            if kw.get("status") == "active"
            else {"items": [], "total": 0}
        )
        at = AppTest.from_file(
            str(PROJECT_ROOT / "dashboard/app/pages/3_Alerts_Center.py"), default_timeout=15
        )
        at.session_state["api_client"] = client
        at.run()
        assert not at.exception
        # Only active alerts fetched initially (no eager resolved query!)
        statuses = [c.kwargs.get("status") for c in client.get_alerts.call_args_list]
        assert statuses == ["active"]
        rendered_md = html.unescape("\n".join(m.value for m in at.markdown))
        assert "Capped: 1 of 620 total" in rendered_md
        assert any("capped window" in w.value.lower() for w in at.warning)

        # Clicking Load Resolved History fetches resolved alerts once
        load_btn = next(b for b in at.button if b.label == "Load Resolved History")
        load_btn.click().run()
        assert not at.exception
        statuses_after = [c.kwargs.get("status") for c in client.get_alerts.call_args_list]
        assert "resolved" in statuses_after
    finally:
        get_dashboard_settings.cache_clear()


def test_sensor_exploration_caches_sessions_and_correlations_and_shows_sid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dashboard.app.config import get_dashboard_settings

    monkeypatch.setenv("DASHBOARD_AUTH_ENABLED", "false")
    get_dashboard_settings.cache_clear()
    try:
        client = _make_client()
        at = AppTest.from_file(
            str(PROJECT_ROOT / "dashboard/app/pages/6_Sensor_Exploration.py"), default_timeout=15
        )
        at.session_state["api_client"] = client
        at.run()
        assert not at.exception
        assert client.get_machine_sessions.call_count == 1
        assert client.get_machine_correlations.call_count == 1
        assert any("sess-alpha-1111" in c.value for c in at.caption)

        # Second rerun within TTL reuses cached sessions and correlations
        at.run()
        assert not at.exception
        assert client.get_machine_sessions.call_count == 1
        assert client.get_machine_correlations.call_count == 1
    finally:
        get_dashboard_settings.cache_clear()


@pytest.mark.parametrize(
    "page_rel",
    [
        "dashboard/app/pages/1_Machine_Details.py",
        "dashboard/app/pages/2_Live_Monitoring.py",
        "dashboard/app/pages/3_Alerts_Center.py",
        "dashboard/app/pages/4_Simulation_Control.py",
        "dashboard/app/pages/5_Model_Analytics.py",
        "dashboard/app/pages/6_Sensor_Exploration.py",
    ],
)
def test_standalone_legacy_pages_enforce_auth_gate(
    monkeypatch: pytest.MonkeyPatch, page_rel: str
) -> None:
    from dashboard.app.config import get_dashboard_settings

    monkeypatch.setenv("DASHBOARD_AUTH_ENABLED", "true")
    monkeypatch.setenv("DASHBOARD_PUBLIC_DEMO_MODE", "false")
    get_dashboard_settings.cache_clear()
    try:
        client = _make_client()
        client.get_google_oauth_start.side_effect = ApiClientError(
            "not configured", status_code=503, code="oauth_not_configured"
        )
        at = AppTest.from_file(str(PROJECT_ROOT / page_rel), default_timeout=15)
        at.session_state["api_client"] = client
        at.run()
        assert not at.exception
        rendered_md = "\n".join(m.value for m in at.markdown)
        assert "Sign In to Your Account" in rendered_md
        client.get_machines.assert_not_called()
        client.get_overview.assert_not_called()
        client.get_simulator_sessions.assert_not_called()
    finally:
        get_dashboard_settings.cache_clear()


def test_runtime_settings_consistency_on_backend_routers() -> None:
    # Static check: none of the three routers bind global Depends(get_settings) directly.
    for rel in (
        "backend/app/api/v1/alerts.py",
        "backend/app/api/v1/predictions.py",
        "backend/app/api/v1/readings.py",
    ):
        src = (PROJECT_ROOT / rel).read_text(encoding="utf-8")
        assert "Depends(get_settings)" not in src
        assert "Depends(get_runtime_settings)" in src

    custom_cfg = Settings(
        _env_file=None,
        app_env="development",
        auth_enabled=False,
        load_models_on_startup=False,
        rul_healthy_min=77.0,
        rul_warning_min=33.0,
    )
    app = create_app(settings=custom_cfg, model_manager=ModelManager(), init_db=False)
    with TestClient(app) as client:
        resp = client.get("/api/v1/alerts/config")
        assert resp.status_code == 200
        body = resp.json()
        assert body["rul_healthy_min"] == 77.0
        assert body["rul_warning_min"] == 33.0


def test_simulator_worker_writes_heartbeat_when_configured(tmp_path: Path) -> None:
    hb_path = tmp_path / "sim.heartbeat"
    settings = SimulatorSettings(sim_heartbeat_path=hb_path)
    dataset = TrajectoryDataset(subset="FD001", trajectories={}, max_cycles={})
    api_client = MagicMock()
    api_client.fetch_active_sessions = AsyncMock(
        return_value=[
            SessionSnapshot(
                session_id="s1",
                machine_code="FD001-E001",
                source_engine_id=1,
                status="paused",
                current_cycle=0,
                max_available_cycle=31,
                interval_ms=1000,
            )
        ]
    )
    worker = SimulatorWorker(settings=settings, dataset=dataset, api_client=api_client)
    ok = asyncio.run(worker.poll_once())
    assert ok is True
    assert hb_path.is_file()
    assert not hb_path.with_suffix(".heartbeat.tmp").exists()
    ts = float(hb_path.read_text(encoding="utf-8").strip())
    assert ts > 0


def test_simulation_control_renders_batch_progress_indicator() -> None:
    src = (PROJECT_ROOT / "dashboard/app/views/simulation_control.py").read_text(encoding="utf-8")
    assert "st.progress(" in src
    assert "progress_bar.empty()" in src
