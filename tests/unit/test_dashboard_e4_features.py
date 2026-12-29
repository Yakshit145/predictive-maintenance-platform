"""Unit & AppTest verification for Phase E4 Advanced Monitoring & Fleet Intelligence."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from streamlit.testing.v1 import AppTest

from dashboard.app.components.charts import (
    build_faceted_sensor_chart,
    build_standardized_sensor_overlay_chart,
)
from dashboard.app.components.filters import (
    classify_operational_status,
    compare_cycle_readings,
    compute_early_late_summary,
    compute_rul_delta,
    derive_fleet_metrics,
    detect_cycle_gaps,
    filter_alerts,
    filter_and_sort_machines,
    get_attention_machines,
    group_alerts_by_machine,
    insert_gap_nans,
)


def _sample_machines() -> list[dict]:
    return [
        {
            "id": 1,
            "machine_code": "FD001-E01",
            "subset": "FD001",
            "source_engine_id": 1,
            "max_available_cycle": 100,
            "display_name": "Engine 1",
            "latest_state": {
                "active_session_id": "sess-1",
                "session_status": "idle",
                "current_cycle": None,
                "health_status": "idle_no_data",
                "latest_predicted_rul": None,
                "latest_anomaly_flag": None,
                "latest_anomaly_score": None,
                "active_alert_count": 0,
                "consecutive_anomaly_count": 0,
                "updated_at": "2026-12-28T10:00:00Z",
            },
        },
        {
            "id": 2,
            "machine_code": "FD001-E02",
            "subset": "FD001",
            "source_engine_id": 2,
            "max_available_cycle": 120,
            "display_name": "Engine 2",
            "latest_state": {
                "active_session_id": "sess-2",
                "session_status": "running",
                "current_cycle": 80,
                "health_status": "critical",
                "latest_predicted_rul": 14.2,
                "latest_anomaly_flag": True,
                "latest_anomaly_score": 0.145,
                "active_alert_count": 2,
                "consecutive_anomaly_count": 3,
                "updated_at": "2026-12-28T10:05:00Z",
            },
        },
        {
            "id": 3,
            "machine_code": "FD001-E03",
            "subset": "FD001",
            "source_engine_id": 3,
            "max_available_cycle": 150,
            "display_name": "Engine 3",
            "latest_state": {
                "active_session_id": "sess-3",
                "session_status": "paused",
                "current_cycle": 50,
                "health_status": "warning",
                "latest_predicted_rul": 38.5,
                "latest_anomaly_flag": False,
                "latest_anomaly_score": -0.02,
                "active_alert_count": 1,
                "consecutive_anomaly_count": 0,
                "updated_at": "2026-12-28T10:04:00Z",
            },
        },
        {
            "id": 4,
            "machine_code": "FD001-E04",
            "subset": "FD001",
            "source_engine_id": 4,
            "max_available_cycle": 200,
            "display_name": "Engine 4",
            "latest_state": {
                "active_session_id": "sess-4",
                "session_status": "completed",
                "current_cycle": 200,
                "health_status": "healthy",
                "latest_predicted_rul": 92.0,
                "latest_anomaly_flag": False,
                "latest_anomaly_score": -0.08,
                "active_alert_count": 0,
                "consecutive_anomaly_count": 0,
                "updated_at": "2026-12-28T10:02:00Z",
            },
        },
    ]


def test_operational_status_never_confuses_no_data_with_healthy() -> None:
    machines = _sample_machines()
    assert classify_operational_status(machines[0]) == "no_data"
    assert classify_operational_status(machines[1]) == "running"
    assert classify_operational_status(machines[2]) == "paused"
    assert classify_operational_status(machines[3]) == "completed"

    metrics = derive_fleet_metrics(machines)
    assert metrics["total_machines"] == 4
    assert metrics["reporting_machines"] == 3
    assert metrics["no_data_machines"] == 1
    assert metrics["running_machines"] == 1
    assert metrics["paused_machines"] == 1
    assert metrics["completed_machines"] == 1
    assert metrics["machines_with_active_alerts"] == 2
    assert metrics["health_counts"]["healthy"] == 1
    assert metrics["health_counts"]["idle_no_data"] == 1


def test_machine_filtering_sorting_and_attention_queue() -> None:
    machines = _sample_machines()

    by_sev = filter_and_sort_machines(machines, sort_by="severity")
    assert [m["machine_code"] for m in by_sev] == [
        "FD001-E02",
        "FD001-E03",
        "FD001-E04",
        "FD001-E01",
    ]

    by_rul_asc = filter_and_sort_machines(machines, sort_by="rul_asc")
    assert by_rul_asc[0]["machine_code"] == "FD001-E02"
    assert by_rul_asc[-1]["machine_code"] == "FD001-E01"

    by_rul_desc = filter_and_sort_machines(machines, sort_by="rul_desc")
    assert by_rul_desc[0]["machine_code"] == "FD001-E04"

    by_prog = filter_and_sort_machines(machines, sort_by="progress_desc")
    assert by_prog[0]["machine_code"] == "FD001-E04"

    assert [m["machine_code"] for m in filter_and_sort_machines(machines, anomaly_only=True)] == [
        "FD001-E02"
    ]
    assert [m["machine_code"] for m in filter_and_sort_machines(machines, alerts_only=True)] == [
        "FD001-E02",
        "FD001-E03",
    ]
    assert [
        m["machine_code"] for m in filter_and_sort_machines(machines, operational_filter="no_data")
    ] == ["FD001-E01"]
    assert [m["machine_code"] for m in filter_and_sort_machines(machines, search_term="e03")] == [
        "FD001-E03"
    ]

    att = get_attention_machines(machines, limit=5)
    assert [m["machine_code"] for m in att] == ["FD001-E02", "FD001-E03"]


def test_rul_delta_gap_detection_and_no_interpolation() -> None:
    preds = [
        {"id": 1, "cycle": 1, "predicted_rul": 100.0},
        {"id": 2, "cycle": 2, "predicted_rul": 97.5},
        {"id": 3, "cycle": 3, "predicted_rul": 93.0},
    ]
    assert compute_rul_delta(preds) == pytest.approx(-4.5)
    assert compute_rul_delta(preds[:1]) is None

    readings = [
        {"cycle": 1, "sensors": {"sensor_2": 640.0, "sensor_4": 1400.0}},
        {"cycle": 2, "sensors": {"sensor_2": 641.0, "sensor_4": 1402.0}},
        # Missing cycles 3 and 4
        {"cycle": 5, "sensors": {"sensor_2": 644.0, "sensor_4": 1410.0}},
        {"cycle": 6, "sensors": {"sensor_2": 645.0, "sensor_4": 1412.0}},
    ]
    assert detect_cycle_gaps(readings) == [(3, 4)]

    xs, ys = insert_gap_nans([1, 2, 5, 6], [640.0, 641.0, 644.0, 645.0])
    assert None in ys
    assert len(xs) == 5

    # Faceted chart uses separate y-axes and never connects gaps
    fig_fac = build_faceted_sensor_chart(readings, ["sensor_2", "sensor_4"], theme_mode="light")
    assert len(fig_fac.data) == 2
    assert all(trace.connectgaps is False for trace in fig_fac.data)
    assert any(v is None for v in fig_fac.data[0].y)

    # Z-score overlay skips constant sensors and marks unitless sigma axis
    readings_const = [
        {"cycle": i, "sensors": {"sensor_1": 518.67, "sensor_2": 640.0 + i}} for i in range(1, 5)
    ]
    fig_z, skipped = build_standardized_sensor_overlay_chart(
        readings_const, ["sensor_1", "sensor_2"], theme_mode="dark"
    )
    assert skipped == ["sensor_1"]
    assert len(fig_z.data) == 1
    assert fig_z.data[0].connectgaps is False
    assert "Z-Score" in (fig_z.layout.yaxis.title.text or "")


def test_self_history_comparison_and_early_late_summary() -> None:
    readings = [
        {"cycle": 1, "sensors": {"sensor_2": 640.0, "sensor_4": 1400.0}},
        {"cycle": 2, "sensors": {"sensor_2": 641.0, "sensor_4": 1402.0}},
        {"cycle": 3, "sensors": {"sensor_2": 644.0, "sensor_4": 1408.0}},
        {"cycle": 4, "sensors": {"sensor_2": 646.0, "sensor_4": 1412.0}},
    ]
    cmp_rows = compare_cycle_readings(readings[0], readings[-1], ["sensor_2", "sensor_4"])
    assert cmp_rows[0]["Delta (New - Old)"] == pytest.approx(6.0)
    assert cmp_rows[1]["Delta (New - Old)"] == pytest.approx(12.0)

    el_rows = compute_early_late_summary(readings, ["sensor_2"])
    assert len(el_rows) == 1
    assert el_rows[0]["Delta (Late - Early)"] == pytest.approx(6.0)


def test_alert_search_and_grouping_by_machine() -> None:
    code_map = {2: "FD001-E02", 3: "FD001-E03"}
    alerts = [
        {
            "id": 10,
            "machine_id": 3,
            "severity": "warning",
            "alert_type": "rul_warning",
            "title": "RUL below 50",
            "description": "Warning threshold crossed",
            "is_acknowledged": False,
        },
        {
            "id": 11,
            "machine_id": 2,
            "severity": "critical",
            "alert_type": "rul_critical",
            "title": "RUL below 20",
            "description": "Critical threshold crossed",
            "is_acknowledged": False,
        },
        {
            "id": 12,
            "machine_id": 2,
            "severity": "warning",
            "alert_type": "anomaly_detected",
            "title": "Unusual drift",
            "description": "Two anomalous cycles",
            "is_acknowledged": True,
        },
    ]

    found = filter_alerts(alerts, code_map=code_map, search_term="E02")
    assert [a["id"] for a in found] == [11, 12]

    grouped = group_alerts_by_machine(alerts, code_map)
    assert grouped[0][0] == "FD001-E02"
    assert len(grouped[0][1]) == 2
    assert grouped[1][0] == "FD001-E03"


def test_fleet_overview_caches_avoid_redundant_api_calls_on_filter_rerun(monkeypatch) -> None:
    """In-memory filtering/sorting must NOT trigger extra backend API calls within TTL."""
    monkeypatch.setenv("DASHBOARD_AUTH_ENABLED", "false")
    from dashboard.app import config as cfg

    cfg.get_dashboard_settings.cache_clear()

    mock_client = MagicMock()
    mock_client.base_url = "http://mock-backend:8000"
    mock_client.get_health_ready.return_value = {
        "status": "ready",
        "rul_model": {"version": "rul-FD001-v1"},
        "anomaly_model": {"version": "anom-FD001-v1"},
    }
    mock_client.get_overview.return_value = {
        "total_machines": 4,
        "idle_no_data": 1,
        "healthy": 1,
        "warning": 1,
        "critical": 1,
        "anomaly_flagged": 1,
        "active_alerts": 3,
        "critical_alerts": 1,
        "machines_with_predictions": 3,
        "avg_predicted_rul": 48.2,
    }
    mock_client.get_machines.return_value = {"items": _sample_machines(), "total": 4}
    mock_client.get_alerts.return_value = {"items": [], "total": 0}

    home_path = Path(__file__).resolve().parents[2] / "dashboard" / "app" / "Home.py"
    at = AppTest.from_file(str(home_path), default_timeout=15)
    at.session_state["api_client"] = mock_client
    at.run()
    assert not at.exception
    initial_calls = mock_client.get_machines.call_count
    assert initial_calls == 1

    # Change in-memory search & sort filters and rerun
    search = next(t for t in at.text_input if "Search Machine" in t.label)
    search.set_value("FD001-E02")
    at.run()
    assert not at.exception
    assert mock_client.get_machines.call_count == initial_calls
    assert mock_client.get_overview.call_count == 1
    assert "session_token" not in str(at.query_params)
    cfg.get_dashboard_settings.cache_clear()
