"""Static isolation audit + Streamlit AppTest smoke tests across all 7 pages."""

from __future__ import annotations

import ast
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from streamlit.testing.v1 import AppTest

from dashboard.app.api_client import ApiClientError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DASHBOARD_DIR = PROJECT_ROOT / "dashboard"


@pytest.fixture(autouse=True)
def _disable_dashboard_auth_for_legacy_smoke(monkeypatch: pytest.MonkeyPatch) -> None:
    """Existing Phase 6 isolation smoke tests run unauthenticated views explicitly."""
    from dashboard.app.config import get_dashboard_settings

    monkeypatch.setenv("DASHBOARD_AUTH_ENABLED", "false")
    get_dashboard_settings.cache_clear()
    yield
    get_dashboard_settings.cache_clear()


FORBIDDEN_ROOT_IMPORTS = {
    "backend",
    "ml",
    "simulator",
    "sqlalchemy",
    "psycopg",
    "psycopg2",
    "joblib",
    "xgboost",
    "sklearn",
    "sqlite3",
}


def test_dashboard_has_no_forbidden_db_ml_or_dataset_imports() -> None:
    py_files = list(DASHBOARD_DIR.rglob("*.py"))
    assert len(py_files) >= 12
    for path in py_files:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in FORBIDDEN_ROOT_IMPORTS, (
                        f"Forbidden import '{alias.name}' in {path}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in FORBIDDEN_ROOT_IMPORTS, (
                    f"Forbidden import-from '{node.module}' in {path}"
                )
        assert "data/raw" not in source and "data\\raw" not in source
        assert "data/processed" not in source and "data\\processed" not in source
        assert "RUL_FD001" not in source


def _make_mock_client(empty: bool = False) -> MagicMock:
    client = MagicMock()
    client.base_url = "http://127.0.0.1:8000"
    client.get_health_ready.return_value = {
        "status": "ready",
        "rul_model": {"ready": True, "version": "rul-FD001-v1"},
        "anomaly_model": {"ready": True, "version": "anom-FD001-v1"},
    }
    if empty:
        client.get_overview.return_value = {
            "total_machines": 100,
            "idle_no_data": 100,
            "healthy": 0,
            "warning": 0,
            "critical": 0,
            "anomaly_flagged": 0,
            "active_alerts": 0,
            "critical_alerts": 0,
            "machines_with_predictions": 0,
            "avg_predicted_rul": None,
        }
        client.get_machines.return_value = {
            "items": [
                {
                    "id": 1,
                    "machine_code": "FD001-E001",
                    "subset": "FD001",
                    "source_engine_id": 1,
                    "max_available_cycle": 31,
                    "latest_state": {
                        "health_status": "idle_no_data",
                        "session_status": "idle",
                        "current_cycle": None,
                        "latest_predicted_rul": None,
                        "latest_anomaly_flag": None,
                        "latest_anomaly_score": None,
                        "active_alert_count": 0,
                        "consecutive_anomaly_count": 0,
                    },
                }
            ],
            "total": 1,
        }
        client.get_alerts.return_value = {"items": [], "total": 0}
        client.get_machine_sessions.return_value = {"items": []}
        client.get_machine_predictions.return_value = {"items": [], "total": 0}
        client.get_machine_anomalies.return_value = {"items": [], "total": 0}
        client.get_machine_readings.return_value = {"session_id": None, "items": []}
        client.get_simulator_sessions.return_value = {"items": []}
        client.get_alerts_config.return_value = {
            "rul_healthy_min": 50.0,
            "rul_warning_min": 20.0,
            "anomaly_consecutive_required": 2,
            "anomaly_alert_severity": "warning",
            "cooldown_cycles": 0,
            "disclaimer": "heuristic",
        }
        client.get_active_models.return_value = {
            "rul_model": {
                "version": "rul-FD001-v1",
                "feature_config": {
                    "requires_temporal_history": False,
                    "window_size": 1,
                    "output_columns": ["sensor_2"],
                },
            },
            "anomaly_model": {
                "version": "anom-FD001-v1",
                "threshold_used": 0.048,
                "feature_config": {"base_columns": ["sensor_2"], "output_columns": ["sensor_2"]},
            },
        }
        return client

    client.get_overview.return_value = {
        "total_machines": 2,
        "idle_no_data": 0,
        "healthy": 1,
        "warning": 1,
        "critical": 0,
        "anomaly_flagged": 1,
        "active_alerts": 1,
        "critical_alerts": 0,
        "machines_with_predictions": 2,
        "avg_predicted_rul": 52.5,
    }
    client.get_machines.return_value = {
        "items": [
            {
                "id": 1,
                "machine_code": "FD001-E001",
                "subset": "FD001",
                "source_engine_id": 1,
                "max_available_cycle": 31,
                "latest_state": {
                    "health_status": "warning",
                    "session_status": "running",
                    "current_cycle": 5,
                    "latest_predicted_rul": 35.0,
                    "latest_anomaly_flag": True,
                    "latest_anomaly_score": 0.09,
                    "active_alert_count": 1,
                    "consecutive_anomaly_count": 2,
                },
            }
        ],
        "total": 1,
    }
    client.get_machine_detail.return_value = {
        "machine": client.get_machines.return_value["items"][0],
        "latest_state": client.get_machines.return_value["items"][0]["latest_state"],
        "active_session": {
            "id": "sess-1",
            "run_number": 1,
            "status": "running",
            "current_cycle": 5,
            "max_available_cycle": 31,
            "interval_ms": 1000,
        },
        "latest_reading": {
            "cycle": 5,
            "source": "simulator",
            "ingested_at": "2026-12-28T12:00:00+00:00",
            "op_setting_1": 0.0,
            "op_setting_2": 0.0,
            "op_setting_3": 100.0,
            "sensors": {f"sensor_{i}": float(i) for i in range(1, 22)},
        },
    }
    client.get_machine_sessions.return_value = {
        "items": [
            {
                "id": "sess-1",
                "machine_id": 1,
                "machine_code": "FD001-E001",
                "run_number": 1,
                "status": "running",
                "current_cycle": 5,
                "max_available_cycle": 31,
                "interval_ms": 1000,
                "last_tick_at": "2026-12-28T12:00:00+00:00",
            }
        ]
    }
    client.get_simulator_sessions.return_value = client.get_machine_sessions.return_value
    client.get_machine_readings.return_value = {
        "session_id": "sess-1",
        "items": [
            {
                "cycle": 1,
                "source": "simulator",
                "op_setting_1": 0.0,
                "op_setting_2": 0.0,
                "op_setting_3": 100.0,
                "sensors": {f"sensor_{i}": float(i) for i in range(1, 22)},
            },
            {
                "cycle": 2,
                "source": "simulator",
                "op_setting_1": 0.0,
                "op_setting_2": 0.0,
                "op_setting_3": 100.0,
                "sensors": {f"sensor_{i}": float(i + 1) for i in range(1, 22)},
            },
        ],
    }
    client.get_machine_predictions.return_value = {
        "items": [
            {
                "id": 1,
                "cycle": 1,
                "predicted_rul": 40.0,
                "health_status": "warning",
                "trigger_type": "auto_ingest",
                "model_version": "rul-FD001-v1",
                "model_version_id": 1,
                "created_at": "2026-12-28T12:00:00+00:00",
            },
            {
                "id": 2,
                "cycle": 2,
                "predicted_rul": 35.0,
                "health_status": "warning",
                "trigger_type": "auto_ingest",
                "model_version": "rul-FD001-v1",
                "model_version_id": 1,
                "created_at": "2026-12-28T12:00:01+00:00",
            },
        ],
        "total": 2,
    }
    client.get_machine_anomalies.return_value = {
        "items": [
            {
                "id": 1,
                "cycle": 2,
                "is_anomaly": True,
                "anomaly_score": 0.09,
                "threshold_used": 0.048,
                "trigger_type": "auto_ingest",
                "top_deviations": [
                    {
                        "sensor": "sensor_11",
                        "value": 48.5,
                        "baseline_mean": 47.2,
                        "baseline_std": 0.2,
                        "z_score": 6.5,
                    }
                ],
            }
        ],
        "total": 1,
    }
    client.get_alerts_config.return_value = {
        "rul_healthy_min": 50.0,
        "rul_warning_min": 20.0,
        "anomaly_consecutive_required": 2,
        "anomaly_alert_severity": "warning",
        "cooldown_cycles": 0,
        "disclaimer": "heuristic thresholds",
    }
    client.get_alerts.return_value = {
        "items": [
            {
                "id": 10,
                "machine_id": 1,
                "alert_type": "rul_warning",
                "severity": "warning",
                "status": "active",
                "title": "Estimated RUL in Warning Band",
                "description": "Estimate only.",
                "operating_cycle": 2,
                "rule_snapshot": {"predicted_rul": 35.0},
                "is_acknowledged": False,
                "created_at": "2026-12-28T12:00:01+00:00",
            }
        ],
        "total": 1,
    }
    client.get_models.return_value = {
        "items": [
            {
                "version": "rul-FD001-v1",
                "model_type": "rul_regressor",
                "subset": "FD001",
                "algorithm": "xgboost",
                "target_strategy": "capped_125",
                "is_active": True,
                "artifact_sha256": "dbbe694166229a2e",
                "trained_at": "2026-12-28T13:14:59+00:00",
            },
            {
                "version": "anom-FD001-v1",
                "model_type": "anomaly_detector",
                "subset": "FD001",
                "algorithm": "isolation_forest",
                "target_strategy": None,
                "is_active": True,
                "artifact_sha256": "1f80dedb09ef1ff6",
                "trained_at": "2026-12-28T13:10:30+00:00",
            },
        ]
    }
    client.get_active_models.return_value = {
        "rul_model": {
            "version": "rul-FD001-v1",
            "feature_config": {
                "feature_mode": "instantaneous",
                "requires_temporal_history": False,
                "window_size": 1,
                "output_columns": ["sensor_2", "sensor_4"],
            },
            "metadata": {
                "metrics": {
                    "cv_metrics": {"near_eol_le_125": {"rmse": 20.75, "mae": 15.08, "r2": 0.6746}}
                }
            },
        },
        "anomaly_model": {
            "version": "anom-FD001-v1",
            "threshold_used": 0.0478,
            "feature_config": {
                "base_columns": ["sensor_2", "sensor_4"],
                "output_columns": ["sensor_2", "sensor_4"],
            },
            "metadata": {
                "metrics": {
                    "cv_diagnostics": {
                        "oof_healthy_flagged_rate": 0.01,
                        "oof_mid_life_50_100_flagged_rate": 0.20,
                        "oof_late_le_30_flagged_rate": 0.99,
                    }
                }
            },
        },
    }
    client.get_model_evaluations.return_value = {
        "model_version": "rul-FD001-v1",
        "eval_split": "test_final_last_cycle",
        "summary_metrics": {
            "final_test_evaluation": {
                "test_evaluation_official_last_cycle": {
                    "overall_uncapped": {
                        "mae": 13.26,
                        "rmse": 18.19,
                        "r2": 0.8085,
                        "nasa_phm_score": 958.11,
                        "nasa_phm_mean": 9.58,
                    }
                }
            }
        },
        "items": [
            {
                "engine_id": 1,
                "cycle": 31,
                "actual_rul": 112.0,
                "predicted_rul": 110.0,
                "residual": -2.0,
            }
        ],
    }
    client.get_machine_correlations.return_value = {
        "sample_count": 2,
        "sensors": ["sensor_2", "sensor_4"],
        "constant_sensors_omitted": ["sensor_1"],
        "matrix": {
            "sensor_2": {"sensor_2": 1.0, "sensor_4": 1.0},
            "sensor_4": {"sensor_2": 1.0, "sensor_4": 1.0},
        },
    }
    client.get_rul_benchmark.return_value = {
        "subset": "FD001",
        "source_report": "rul_cv_benchmark_FD001.json",
        "evaluation_scope": "cross_validation_train_only",
        "n_splits": 5,
        "rul_cap_cycles": 125,
        "evaluation_note": "Train-only GroupKFold CV against uncapped raw_rul.",
        "sort_by": "near_eol_rmse",
        "candidate_count": 2,
        "selection": {
            "selected_model_version": "rul-FD001-v1",
            "selected_candidate_id": "xgboost__capped_125__inst",
            "selection_rationale": "Best near-EOL RMSE in 5-fold CV.",
            "test_set_used_during_selection": False,
            "selection_source": "active_rul_manifest",
            "selection_verified_in_benchmark": True,
        },
        "unavailable_fields": ["per_fold_metrics", "output_feature_count"],
        "candidates": [
            {
                "candidate_id": "xgboost__capped_125__inst",
                "algorithm": "xgboost",
                "target_strategy": "capped_125",
                "feature_mode": "instantaneous",
                "window_size": 1,
                "params": {},
                "n_splits": 5,
                "avg_dropped_columns": 7.0,
                "fold_rmse_mean": 50.75,
                "fold_rmse_std": 2.48,
                "fold_near_eol_rmse_mean": 20.71,
                "fold_near_eol_rmse_std": 1.29,
                "overall_uncapped": {
                    "n_samples": 20631,
                    "mae": 34.38,
                    "rmse": 50.81,
                    "r2": 0.4558,
                    "nasa_phm_score": 100.0,
                    "nasa_phm_mean": 1.0,
                },
                "near_eol_le_125": {
                    "n_samples": 12600,
                    "mae": 15.08,
                    "rmse": 20.75,
                    "r2": 0.6746,
                    "nasa_phm_score": 50.0,
                    "nasa_phm_mean": 0.5,
                },
                "is_selected": True,
            },
            {
                "candidate_id": "ridge__raw_linear__inst",
                "algorithm": "ridge",
                "target_strategy": "raw_linear",
                "feature_mode": "instantaneous",
                "window_size": 1,
                "params": {},
                "n_splits": 5,
                "avg_dropped_columns": 7.0,
                "fold_rmse_mean": 44.22,
                "fold_rmse_std": 2.91,
                "fold_near_eol_rmse_mean": 33.92,
                "fold_near_eol_rmse_std": 4.54,
                "overall_uncapped": {
                    "n_samples": 20631,
                    "mae": 33.22,
                    "rmse": 44.32,
                    "r2": 0.586,
                    "nasa_phm_score": 200.0,
                    "nasa_phm_mean": 2.0,
                },
                "near_eol_le_125": {
                    "n_samples": 12600,
                    "mae": 27.23,
                    "rmse": 34.23,
                    "r2": 0.1145,
                    "nasa_phm_score": 80.0,
                    "nasa_phm_mean": 0.8,
                },
                "is_selected": False,
            },
        ],
        "isolation_note": "Train-only CV benchmark.",
    }
    return client


@pytest.mark.parametrize(
    "page_rel",
    [
        "dashboard/app/Home.py",
        "dashboard/app/pages/1_Machine_Details.py",
        "dashboard/app/pages/2_Live_Monitoring.py",
        "dashboard/app/pages/3_Alerts_Center.py",
        "dashboard/app/pages/4_Simulation_Control.py",
        "dashboard/app/pages/5_Model_Analytics.py",
        "dashboard/app/pages/6_Sensor_Exploration.py",
    ],
)
def test_all_seven_pages_render_without_exception(page_rel: str) -> None:
    at = AppTest.from_file(str(PROJECT_ROOT / page_rel), default_timeout=15)
    at.session_state["api_client"] = _make_mock_client(empty=False)
    at.run()
    assert not at.exception, f"Exception on {page_rel}: {at.exception}"


def test_home_empty_and_backend_unavailable_states() -> None:
    # Empty Idle/No Data fleet
    at_empty = AppTest.from_file(str(PROJECT_ROOT / "dashboard/app/Home.py"), default_timeout=15)
    at_empty.session_state["api_client"] = _make_mock_client(empty=True)
    at_empty.run()
    assert not at_empty.exception
    assert any("Idle / No Data" in info.value for info in at_empty.info)

    # Backend unavailable
    broken = _make_mock_client(empty=True)
    broken.get_health_ready.side_effect = ApiClientError("down", code="backend_unreachable")
    broken.get_overview.side_effect = ApiClientError(
        "Cannot reach backend", code="backend_unreachable"
    )
    at_err = AppTest.from_file(str(PROJECT_ROOT / "dashboard/app/Home.py"), default_timeout=15)
    at_err.session_state["api_client"] = broken
    at_err.run()
    assert not at_err.exception
    assert any("Cannot reach backend" in err.value for err in at_err.error)


def test_simulation_control_reset_requires_confirmation_and_refetches() -> None:
    mock_client = _make_mock_client(empty=False)
    mock_client.reset_session.return_value = {
        "previous_session_id": "sess-1",
        "resolved_alert_count": 1,
        "new_session": {"id": "sess-2", "run_number": 2, "status": "idle"},
    }
    at = AppTest.from_file(
        str(PROJECT_ROOT / "dashboard/app/pages/4_Simulation_Control.py"), default_timeout=15
    )
    at.session_state["api_client"] = mock_client
    at.run()
    assert not at.exception

    reset_btn = next(b for b in at.button if b.label == "Confirm Reset Selected")
    assert reset_btn.disabled is True  # Confirmation guard active!

    confirm_cb = next(c for c in at.checkbox if "confirm resetting" in c.label.lower())
    confirm_cb.check().run()
    assert not at.exception

    reset_btn = next(b for b in at.button if b.label == "Confirm Reset Selected")
    assert reset_btn.disabled is False
    reset_btn.click().run()
    assert not at.exception
    assert mock_client.reset_session.call_count == 1
    assert mock_client.get_simulator_sessions.call_count >= 2  # Re-fetched after reset!


def test_alerts_center_resolve_requires_confirmation_and_ack_refetches() -> None:
    mock_client = _make_mock_client(empty=False)
    mock_client.acknowledge_alert.return_value = {"alert": {"id": 10, "is_acknowledged": True}}
    at = AppTest.from_file(
        str(PROJECT_ROOT / "dashboard/app/pages/3_Alerts_Center.py"), default_timeout=15
    )
    at.session_state["api_client"] = mock_client
    at.run()
    assert not at.exception

    res_btn = next(b for b in at.button if b.label == "Resolve Alert")
    assert res_btn.disabled is True

    ack_btn = next(b for b in at.button if b.label == "Acknowledge")
    ack_btn.click().run()
    assert not at.exception
    assert mock_client.acknowledge_alert.call_count == 1
    assert mock_client.get_alerts.call_count >= 2  # Re-fetched after ack!


def test_live_pages_strip_stray_actual_rul() -> None:
    mock_client = _make_mock_client(empty=False)
    # Inject stray actual_rul field into mocked predictions to verify UI defense-in-depth.
    mock_client.get_machine_predictions.return_value["items"][0]["actual_rul"] = 999.0
    for rel in (
        "dashboard/app/Home.py",
        "dashboard/app/pages/1_Machine_Details.py",
        "dashboard/app/pages/2_Live_Monitoring.py",
    ):
        at = AppTest.from_file(str(PROJECT_ROOT / rel), default_timeout=15)
        at.session_state["api_client"] = mock_client
        at.run()
        assert not at.exception
        rendered_text = " ".join(m.value for m in at.markdown) + " ".join(
            c.value for c in at.caption
        )
        assert "999.0" not in rendered_text
        assert "actual_rul" not in rendered_text


def test_model_analytics_handles_missing_benchmark_gracefully() -> None:
    mock_client = _make_mock_client(empty=False)
    mock_client.get_rul_benchmark.side_effect = ApiClientError(
        "Benchmark missing", code="benchmark_not_found", status_code=404
    )
    at = AppTest.from_file(
        str(PROJECT_ROOT / "dashboard/app/pages/5_Model_Analytics.py"), default_timeout=15
    )
    at.session_state["api_client"] = mock_client
    at.run()
    assert not at.exception
    assert any("Benchmark missing" in err.value for err in at.error)
