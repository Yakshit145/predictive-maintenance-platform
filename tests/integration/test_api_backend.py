"""End-to-end API integration tests using actual frozen Phase 3 artifacts."""

from __future__ import annotations

import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sqlalchemy import func, select

from backend.app.db.models import (
    Alert,
    AnomalyDetection,
    Prediction,
    SensorReading,
    SimulationSession,
)
from backend.app.services import ingestion_service
from backend.app.services.model_loader import LoadedBundle
from ml.features.engineering import build_feature_matrix, fit_feature_spec
from tests.integration.conftest import sample_sensor_payload


def test_health_overview_initial_idle_state_and_offline_eval_isolation(api_env) -> None:
    client, session_local, _, _ = api_env

    assert client.get("/api/v1/health/live").status_code == 200
    ready = client.get("/api/v1/health/ready")
    assert ready.status_code == 200
    assert ready.json()["rul_model"]["version"] == "rul-FD001-v1"
    assert ready.json()["anomaly_model"]["version"] == "anom-FD001-v1"

    ov = client.get("/api/v1/dashboard/overview").json()
    assert ov["total_machines"] == 3
    assert ov["idle_no_data"] == 3
    assert ov["avg_predicted_rul"] is None
    assert ov["active_alerts"] == 0

    m1 = client.get("/api/v1/machines/FD001-E001").json()
    assert m1["latest_state"]["health_status"] == "idle_no_data"
    assert m1["latest_state"]["latest_predicted_rul"] is None
    assert m1["latest_state"]["latest_anomaly_score"] is None
    assert m1["latest_reading"] is None

    # Offline evaluations accessible ONLY on /models/{version}/evaluations
    evals = client.get("/api/v1/models/rul-FD001-v1/evaluations").json()
    assert len(evals["items"]) == 2
    assert "actual_rul" in evals["items"][0]
    assert "actual_rul" not in m1["latest_state"]


def test_ingestion_matches_phase3_model_and_guards_duplicates_and_order(api_env) -> None:
    client, _, manager, _ = api_env
    sess = client.post("/api/v1/simulator/sessions/FD001-E001/start").json()["session"]
    assert sess["status"] == "running"

    payload = {
        "machine_code": "FD001-E001",
        "session_id": sess["id"],
        "cycle": 1,
        **sample_sensor_payload(1),
    }
    resp = client.post("/api/v1/sensor-readings", json=payload)
    assert resp.status_code == 201
    body = resp.json()

    # Verify exact numerical parity with direct Phase 3 model prediction
    rul_spec = manager.rul_bundle.feature_spec
    row = {
        "engine_id": 1,
        "cycle": 1,
        "op_setting_1": payload["op_setting_1"],
        "op_setting_2": payload["op_setting_2"],
        "op_setting_3": payload["op_setting_3"],
        **payload["sensors"],
    }
    expected_rul = max(
        0.0,
        float(
            manager.rul_bundle.model.predict(build_feature_matrix(pd.DataFrame([row]), rul_spec))[0]
        ),
    )
    assert body["prediction"]["predicted_rul"] == pytest.approx(expected_rul, abs=1e-5)

    # Duplicate cycle -> 409
    dup = client.post("/api/v1/sensor-readings", json=payload)
    assert dup.status_code == 409
    assert dup.json()["error"]["code"] == "duplicate_cycle"

    # Out-of-order cycle -> 409
    oof = {**payload, "cycle": 3}
    assert client.post("/api/v1/sensor-readings", json=oof).status_code == 409

    # Mismatched machine/session -> 409
    mismatch = {**payload, "machine_code": "FD001-E002", "cycle": 2}
    assert client.post("/api/v1/sensor-readings", json=mismatch).status_code == 409


def test_transaction_rollback_on_inference_failure(
    api_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, session_local, _, _ = api_env
    sess = client.post("/api/v1/simulator/sessions/FD001-E002/start").json()["session"]

    def _boom(*_args, **_kwargs):
        raise RuntimeError("injected anomaly failure")

    monkeypatch.setattr(ingestion_service, "detect_anomaly_for_history", _boom)

    payload = {
        "machine_code": "FD001-E002",
        "session_id": sess["id"],
        "cycle": 1,
        **sample_sensor_payload(1),
    }
    with pytest.raises(RuntimeError, match="injected anomaly failure"):
        client.post("/api/v1/sensor-readings", json=payload)

    with session_local() as db:
        assert db.execute(select(func.count(SensorReading.id))).scalar_one() == 0
        assert db.execute(select(func.count(Prediction.id))).scalar_one() == 0
        assert db.execute(select(func.count(AnomalyDetection.id))).scalar_one() == 0
        assert db.execute(select(func.count(Alert.id))).scalar_one() == 0
        refreshed = db.get(SimulationSession, sess["id"])
        assert refreshed.current_cycle == 0


def test_full_lifecycle_anomaly_alert_manual_rerun_reset_and_autocomplete(api_env) -> None:
    client, session_local, _, _ = api_env
    sess1 = client.post(
        "/api/v1/simulator/sessions/FD001-E001/start", json={"interval_ms": 500}
    ).json()["session"]
    sid1 = sess1["id"]

    # Pause/resume/speed checks
    assert (
        client.post("/api/v1/simulator/sessions/FD001-E001/pause").json()["session"]["status"]
        == "paused"
    )
    paused_ing = client.post(
        "/api/v1/sensor-readings",
        json={
            "machine_code": "FD001-E001",
            "session_id": sid1,
            "cycle": 1,
            **sample_sensor_payload(1),
        },
    )
    assert paused_ing.status_code == 409
    assert (
        client.post("/api/v1/simulator/sessions/FD001-E001/resume").json()["session"]["status"]
        == "running"
    )
    assert (
        client.patch(
            "/api/v1/simulator/sessions/FD001-E001/speed", json={"interval_ms": 250}
        ).json()["session"]["interval_ms"]
        == 250
    )

    # Cycle 1: extreme anomalous spike -> streak=1, NO anomaly alert yet
    r1 = client.post(
        "/api/v1/sensor-readings",
        json={
            "machine_code": "FD001-E001",
            "session_id": sid1,
            "cycle": 1,
            **sample_sensor_payload(1, spike=True),
        },
    ).json()
    assert r1["anomaly"]["is_anomaly"] is True
    assert r1["anomaly"]["consecutive_anomaly_count"] == 1
    assert not any(a["alert_type"] == "anomaly_detected" for a in r1["alerts_created"])

    # Manual re-run (evaluate_alerts=false) MUST NOT advance streak or trigger anomaly alert!
    mr = client.post("/api/v1/machines/FD001-E001/predict").json()
    assert mr["alerts_evaluated"] is False
    assert mr["alerts_created"] == []
    assert mr["anomaly"]["trigger_type"] == "manual_rerun"
    assert mr["anomaly"]["consecutive_anomaly_count"] is None
    assert client.get("/api/v1/machines/FD001-E001/state").json()["consecutive_anomaly_count"] == 1

    # Cycle 2: 2nd consecutive anomaly -> fires warning anomaly alert (never critical!)
    r2 = client.post(
        "/api/v1/sensor-readings",
        json={
            "machine_code": "FD001-E001",
            "session_id": sid1,
            "cycle": 2,
            **sample_sensor_payload(2, spike=True),
        },
    ).json()
    anom_alerts = [a for a in r2["alerts_created"] if a["alert_type"] == "anomaly_detected"]
    assert len(anom_alerts) == 1
    assert anom_alerts[0]["severity"] == "warning"

    # Acknowledge & double-ack check
    aid = anom_alerts[0]["id"]
    ack = client.post(f"/api/v1/alerts/{aid}/acknowledge", json={"note": "investigating"})
    assert ack.status_code == 200 and ack.json()["alert"]["is_acknowledged"] is True
    assert client.post(f"/api/v1/alerts/{aid}/acknowledge").status_code == 409

    # Cycles 3 & 4 reach max_available_cycle=4 -> session auto-completes!
    client.post(
        "/api/v1/sensor-readings",
        json={
            "machine_code": "FD001-E001",
            "session_id": sid1,
            "cycle": 3,
            **sample_sensor_payload(3, spike=True),
        },
    )
    r4 = client.post(
        "/api/v1/sensor-readings",
        json={
            "machine_code": "FD001-E001",
            "session_id": sid1,
            "cycle": 4,
            **sample_sensor_payload(4, spike=True),
        },
    ).json()
    assert r4["session_status"] == "completed"
    # Restarting completed session without reset -> 409
    assert client.post("/api/v1/simulator/sessions/FD001-E001/start").status_code == 409

    # Reset -> resolves active alerts with 'session_reset', preserves history, resets latest_state!
    reset = client.post(
        "/api/v1/simulator/sessions/FD001-E001/reset", json={"auto_start": True}
    ).json()
    assert reset["previous_session_id"] == sid1
    assert reset["resolved_alert_count"] >= 1
    sid2 = reset["new_session"]["id"]
    assert sid2 != sid1
    assert reset["new_session"]["run_number"] == 2

    state = client.get("/api/v1/machines/FD001-E001/state").json()
    assert state["health_status"] == "idle_no_data"
    assert state["latest_predicted_rul"] is None
    assert state["consecutive_anomaly_count"] == 0
    assert state["active_alert_count"] == 0

    old_alert = client.get(f"/api/v1/alerts/{aid}").json()["alert"]
    assert old_alert["status"] == "resolved"
    assert old_alert["resolution_reason"] == "session_reset"
    assert old_alert["is_acknowledged"] is True

    # Historical readings under sid1 still intact; cycle 1 accepted in sid2!
    assert (
        len(client.get(f"/api/v1/machines/FD001-E001/readings?session_id={sid1}").json()["items"])
        == 4
    )
    re1 = client.post(
        "/api/v1/sensor-readings",
        json={
            "machine_code": "FD001-E001",
            "session_id": sid2,
            "cycle": 1,
            **sample_sensor_payload(1),
        },
    )
    assert re1.status_code == 201


def test_manual_alert_resolution(api_env) -> None:
    client, _, _, _ = api_env
    sess = client.post("/api/v1/simulator/sessions/FD001-E003/start").json()["session"]
    for cyc in (1, 2):
        resp = client.post(
            "/api/v1/sensor-readings",
            json={
                "machine_code": "FD001-E003",
                "session_id": sess["id"],
                "cycle": cyc,
                **sample_sensor_payload(cyc, spike=True),
            },
        ).json()
    aid = [a["id"] for a in resp["alerts_created"] if a["alert_type"] == "anomaly_detected"][0]
    resolved = client.post(f"/api/v1/alerts/{aid}/resolve")
    assert resolved.status_code == 200
    assert resolved.json()["alert"]["resolution_reason"] == "manual_resolution"
    assert client.post(f"/api/v1/alerts/{aid}/resolve").status_code == 409


def test_what_if_instantaneous_and_temporal_contract(api_env) -> None:
    client, session_local, manager, _ = api_env

    # Instantaneous frozen model -> works with zero history, zero DB writes
    resp = client.post("/api/v1/predictions/what-if", json=sample_sensor_payload(1))
    assert resp.status_code == 200
    data = resp.json()
    assert data["inference_mode"] == "single_observation"
    assert data["is_approximation"] is False
    assert data["persisted"] is False
    assert data["excluded_from_evaluation_metrics"] is True
    with session_local() as db:
        assert db.execute(select(func.count(SensorReading.id))).scalar_one() == 0
        assert db.execute(select(func.count(Prediction.id))).scalar_one() == 0

    # Swap in a synthetic temporal model (window_size=3) to verify strict 422/context rules
    orig_bundle = manager.rul_bundle
    rows = [
        {"engine_id": 1, "cycle": c, "sensor_2": 642.0 + c, "sensor_4": 1400.0 + c * 2}
        for c in range(1, 8)
    ]
    tdf = pd.DataFrame(rows)
    spec = fit_feature_spec(
        tdf,
        candidate_columns=("sensor_2", "sensor_4"),
        feature_mode="causal_temporal",
        window_size=3,
    )
    ridge = Ridge().fit(build_feature_matrix(tdf, spec), [100 - c * 5 for c in range(1, 8)])
    manager.rul_bundle = LoadedBundle(
        version="synthetic-temp-v1",
        artifact_dir=orig_bundle.artifact_dir,
        model=ridge,
        preprocessor={"feature_spec": spec.to_dict(), "clip_min": 0.0},
        manifest={"version": "synthetic-temp-v1"},
        feature_spec=spec,
    )
    try:
        # 1. No context + allow_approximation=false -> 422 temporal_context_required
        r422 = client.post("/api/v1/predictions/what-if", json=sample_sensor_payload(1))
        assert r422.status_code == 422
        assert r422.json()["error"]["code"] == "temporal_context_required"

        # 2. Explicit opt-in approximation -> labeled warning
        rapprox = client.post(
            "/api/v1/predictions/what-if",
            json={**sample_sensor_payload(1), "allow_approximation": True},
        )
        assert rapprox.status_code == 200
        assert rapprox.json()["inference_mode"] == "single_observation_approximation"
        assert rapprox.json()["is_approximation"] is True
        assert rapprox.json()["warning"] is not None

        # 3. Partial real history (1 prior cycle -> total 2 < 3)
        rpart = client.post(
            "/api/v1/predictions/what-if",
            json={
                **sample_sensor_payload(2),
                "recent_history": [{**sample_sensor_payload(1), "cycle": 1}],
            },
        )
        assert rpart.status_code == 200
        assert rpart.json()["inference_mode"] == "temporal_partial_context"
        assert rpart.json()["is_approximation"] is True
        assert rpart.json()["context_cycles_used"] == 2

        # 4. Full real history (2 prior cycles -> total 3 == 3)
        rfull = client.post(
            "/api/v1/predictions/what-if",
            json={
                **sample_sensor_payload(3),
                "recent_history": [
                    {**sample_sensor_payload(1), "cycle": 1},
                    {**sample_sensor_payload(2), "cycle": 2},
                ],
            },
        )
        assert rfull.status_code == 200
        assert rfull.json()["inference_mode"] == "temporal_with_context"
        assert rfull.json()["is_approximation"] is False
        assert rfull.json()["context_cycles_used"] == 3

        # 5. All cycles omitted (valid sequential positional history)
        romitted = client.post(
            "/api/v1/predictions/what-if",
            json={
                **sample_sensor_payload(3),
                "recent_history": [
                    sample_sensor_payload(1),
                    sample_sensor_payload(2),
                ],
            },
        )
        assert romitted.status_code == 200
        assert romitted.json()["inference_mode"] == "temporal_with_context"
        assert romitted.json()["context_cycles_used"] == 3

        # 6. Mixed explicit and omitted cycles -> 400 invalid_history_cycles
        rmixed = client.post(
            "/api/v1/predictions/what-if",
            json={
                **sample_sensor_payload(3),
                "recent_history": [
                    {**sample_sensor_payload(1), "cycle": 1},
                    {**sample_sensor_payload(2), "cycle": None},
                ],
            },
        )
        assert rmixed.status_code == 400
        assert rmixed.json()["error"]["code"] == "invalid_history_cycles"

        # 7. Duplicate cycles -> 400 invalid_history_order
        rdup = client.post(
            "/api/v1/predictions/what-if",
            json={
                **sample_sensor_payload(3),
                "recent_history": [
                    {**sample_sensor_payload(1), "cycle": 2},
                    {**sample_sensor_payload(2), "cycle": 2},
                ],
            },
        )
        assert rdup.status_code == 400
        assert rdup.json()["error"]["code"] == "invalid_history_order"

        # 8. Descending cycles -> 400 invalid_history_order
        rdesc = client.post(
            "/api/v1/predictions/what-if",
            json={
                **sample_sensor_payload(3),
                "recent_history": [
                    {**sample_sensor_payload(1), "cycle": 5},
                    {**sample_sensor_payload(2), "cycle": 3},
                ],
            },
        )
        assert rdesc.status_code == 400
        assert rdesc.json()["error"]["code"] == "invalid_history_order"
    finally:
        manager.rul_bundle = orig_bundle


def test_what_if_rejects_context_machine_session_mismatch(api_env) -> None:
    client, _, _, _ = api_env
    s2 = client.post("/api/v1/simulator/sessions/FD001-E002/start").json()["session"]
    resp = client.post(
        "/api/v1/predictions/what-if",
        json={
            **sample_sensor_payload(1),
            "context_machine_code": "FD001-E001",
            "context_session_id": s2["id"],
        },
    )
    assert resp.status_code == 409
    assert resp.json()["error"]["code"] == "machine_session_mismatch"
