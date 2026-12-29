"""Unit tests for alert rule engine transitions, deduplication, cooldown, and resolution."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.config import Settings
from backend.app.db.base import Base, utc_now
from backend.app.db.models import (
    Alert,
    AnomalyDetection,
    Machine,
    ModelVersion,
    Prediction,
    SensorReading,
    SimulationSession,
)
from backend.app.db.session import create_db_engine
from backend.app.services.alert_engine import (
    evaluate_anomaly_alerts,
    evaluate_rul_alerts,
    resolve_active_alerts_for_session,
)


def _setup_db(
    tmp_path: Path,
) -> tuple[Session, Machine, SimulationSession, ModelVersion, ModelVersion]:
    engine = create_db_engine(f"sqlite:///{tmp_path / 'alerts.db'}")
    Base.metadata.create_all(engine)
    db = sessionmaker(bind=engine)()

    machine = Machine(
        machine_code="FD001-E001",
        subset="FD001",
        source_split="test",
        source_engine_id=1,
        max_available_cycle=50,
        display_name="E001",
    )
    db.add(machine)
    db.flush()

    sess = SimulationSession(
        machine_id=machine.id,
        run_number=1,
        status="running",
        current_cycle=0,
        max_available_cycle=50,
        interval_ms=1000,
    )
    rul_mv = ModelVersion(
        model_type="rul_regressor",
        subset="FD001",
        version="r1",
        algorithm="xgboost",
        feature_config={},
        metrics={},
        artifact_path="a",
        artifact_sha256="x",
        is_active=True,
        trained_at=utc_now(),
    )
    anom_mv = ModelVersion(
        model_type="anomaly_detector",
        subset="FD001",
        version="a1",
        algorithm="isolation_forest",
        feature_config={},
        metrics={},
        artifact_path="b",
        artifact_sha256="y",
        is_active=True,
        trained_at=utc_now(),
    )
    db.add_all([sess, rul_mv, anom_mv])
    db.flush()
    return db, machine, sess, rul_mv, anom_mv


def _add_reading(db: Session, sess: SimulationSession, cycle: int) -> SensorReading:
    vals = {f"sensor_{i}": 1.0 for i in range(1, 22)}
    r = SensorReading(
        session_id=sess.id,
        machine_id=sess.machine_id,
        cycle=cycle,
        op_setting_1=0.0,
        op_setting_2=0.0,
        op_setting_3=100.0,
        **vals,
    )
    db.add(r)
    db.flush()
    return r


def _add_pred(
    db: Session,
    reading: SensorReading,
    mv: ModelVersion,
    rul: float,
    health: str,
) -> Prediction:
    p = Prediction(
        machine_id=reading.machine_id,
        session_id=reading.session_id,
        reading_id=reading.id,
        model_version_id=mv.id,
        cycle=reading.cycle,
        predicted_rul=rul,
        raw_predicted_rul=rul,
        health_status=health,
        trigger_type="auto_ingest",
        inference_ms=1.0,
    )
    db.add(p)
    db.flush()
    return p


def _add_anom(
    db: Session,
    reading: SensorReading,
    mv: ModelVersion,
    is_anomaly: bool,
    streak: int,
) -> AnomalyDetection:
    a = AnomalyDetection(
        machine_id=reading.machine_id,
        session_id=reading.session_id,
        reading_id=reading.id,
        model_version_id=mv.id,
        cycle=reading.cycle,
        is_anomaly=is_anomaly,
        anomaly_score=0.1 if is_anomaly else -0.05,
        raw_model_score=-0.1 if is_anomaly else 0.05,
        threshold_used=0.048,
        consecutive_anomaly_count=streak,
        top_deviations=[
            {
                "sensor": "sensor_11",
                "value": 2.0,
                "baseline_mean": 1.0,
                "baseline_std": 0.1,
                "z_score": 10.0,
            }
        ],
        trigger_type="auto_ingest",
        inference_ms=1.0,
    )
    db.add(a)
    db.flush()
    return a


def test_rul_alert_transitions_dedup_and_cooldown(tmp_path: Path) -> None:
    db, _, sess, rul_mv, _ = _setup_db(tmp_path)
    settings = Settings(_env_file=None, alert_cooldown_cycles=3)

    # Healthy -> no alert
    r1 = _add_reading(db, sess, 1)
    assert (
        evaluate_rul_alerts(db, _add_pred(db, r1, rul_mv, 60.0, "healthy"), settings).created == []
    )

    # Entering Warning -> creates rul_warning
    r2 = _add_reading(db, sess, 2)
    out2 = evaluate_rul_alerts(db, _add_pred(db, r2, rul_mv, 50.0, "warning"), settings)
    assert len(out2.created) == 1
    assert out2.created[0].alert_type == "rul_warning"
    db.flush()

    # Staying in Warning -> deduplicated (no duplicate created)
    r3 = _add_reading(db, sess, 3)
    out3 = evaluate_rul_alerts(db, _add_pred(db, r3, rul_mv, 40.0, "warning"), settings)
    assert out3.created == []

    # Escalating to Critical -> resolves warning (escalated_to_critical), opens critical
    r4 = _add_reading(db, sess, 4)
    out4 = evaluate_rul_alerts(db, _add_pred(db, r4, rul_mv, 20.0, "critical"), settings)
    assert len(out4.resolved) == 1
    assert out4.resolved[0].resolution_reason == "escalated_to_critical"
    assert len(out4.created) == 1
    assert out4.created[0].alert_type == "rul_critical"
    db.flush()

    # Acknowledging keeps alert active and prevents re-firing
    out4.created[0].is_acknowledged = True
    r5 = _add_reading(db, sess, 5)
    out5 = evaluate_rul_alerts(db, _add_pred(db, r5, rul_mv, 15.0, "critical"), settings)
    assert out5.created == [] and out5.resolved == []

    # Returning to Healthy -> resolves critical
    r6 = _add_reading(db, sess, 6)
    out6 = evaluate_rul_alerts(db, _add_pred(db, r6, rul_mv, 55.0, "healthy"), settings)
    assert len(out6.resolved) == 1
    assert out6.resolved[0].resolution_reason == "returned_to_healthy"
    assert out6.resolved[0].is_acknowledged is True  # preserved!
    db.flush()

    # Cooldown active at cycle 7 (7 - 6 = 1 < 3) -> suppressed!
    r7 = _add_reading(db, sess, 7)
    out7 = evaluate_rul_alerts(db, _add_pred(db, r7, rul_mv, 10.0, "critical"), settings)
    assert out7.created == []

    # Cooldown expired at cycle 9 (9 - 6 = 3 >= 3) -> fires again!
    r9 = _add_reading(db, sess, 9)
    out9 = evaluate_rul_alerts(db, _add_pred(db, r9, rul_mv, 10.0, "critical"), settings)
    assert len(out9.created) == 1
    db.close()


def test_anomaly_requires_two_consecutive_cycles_and_never_critical(tmp_path: Path) -> None:
    db, _, sess, _, anom_mv = _setup_db(tmp_path)
    settings = Settings(
        _env_file=None, anomaly_consecutive_required=2, anomaly_alert_severity="warning"
    )

    # 1st anomaly -> no alert yet
    r1 = _add_reading(db, sess, 1)
    out1 = evaluate_anomaly_alerts(db, _add_anom(db, r1, anom_mv, True, 1), 1, settings)
    assert out1.created == []

    # 2nd consecutive anomaly -> creates warning alert (never critical)
    r2 = _add_reading(db, sess, 2)
    out2 = evaluate_anomaly_alerts(db, _add_anom(db, r2, anom_mv, True, 2), 2, settings)
    assert len(out2.created) == 1
    assert out2.created[0].alert_type == "anomaly_detected"
    assert out2.created[0].severity == "warning"
    db.flush()

    # 3rd consecutive anomaly -> deduplicated
    r3 = _add_reading(db, sess, 3)
    out3 = evaluate_anomaly_alerts(db, _add_anom(db, r3, anom_mv, True, 3), 3, settings)
    assert out3.created == []

    # Cleared -> auto-resolves with anomaly_cleared
    r4 = _add_reading(db, sess, 4)
    out4 = evaluate_anomaly_alerts(db, _add_anom(db, r4, anom_mv, False, 0), 0, settings)
    assert len(out4.resolved) == 1
    assert out4.resolved[0].resolution_reason == "anomaly_cleared"

    # Trigger again and resolve via session_reset
    r5 = _add_reading(db, sess, 5)
    evaluate_anomaly_alerts(db, _add_anom(db, r5, anom_mv, True, 2), 2, settings)
    db.flush()
    resolved = resolve_active_alerts_for_session(
        db, sess.id, resolved_cycle=5, reason="session_reset"
    )
    assert len(resolved) == 1
    assert resolved[0].resolution_reason == "session_reset"
    assert len(db.query(Alert).all()) == 2  # Full history preserved!
    db.close()


def test_critical_to_warning_recovery_transition(tmp_path: Path) -> None:
    db, machine, sess, rul_mv, _ = _setup_db(tmp_path)
    settings = Settings(_env_file=None, alert_cooldown_cycles=0)

    # Enter Critical directly
    r1 = _add_reading(db, sess, 1)
    out1 = evaluate_rul_alerts(db, _add_pred(db, r1, rul_mv, 15.0, "critical"), settings)
    assert len(out1.created) == 1
    crit_alert = out1.created[0]
    assert crit_alert.alert_type == "rul_critical"
    db.flush()

    # Acknowledge critical alert before recovery
    crit_alert.is_acknowledged = True
    crit_alert.acknowledgement_note = "crew dispatched"
    db.flush()

    # Recover: Critical -> Warning
    r2 = _add_reading(db, sess, 2)
    out2 = evaluate_rul_alerts(db, _add_pred(db, r2, rul_mv, 35.0, "warning"), settings)
    assert len(out2.resolved) == 1
    assert out2.resolved[0].id == crit_alert.id
    assert out2.resolved[0].status == "resolved"
    assert out2.resolved[0].resolution_reason == "recovered_to_warning"
    assert out2.resolved[0].is_acknowledged is True
    assert out2.resolved[0].acknowledgement_note == "crew dispatched"

    assert len(out2.created) == 1
    warn_alert = out2.created[0]
    assert warn_alert.alert_type == "rul_warning"
    assert warn_alert.status == "active"
    db.flush()

    # Only ONE active RUL alert exists, and previous Critical remains in history
    all_alerts = db.query(Alert).filter(Alert.machine_id == machine.id).all()
    active_rul = [
        a
        for a in all_alerts
        if a.status == "active" and a.alert_type in ("rul_warning", "rul_critical")
    ]
    assert len(all_alerts) == 2
    assert len(active_rul) == 1
    assert active_rul[0].alert_type == "rul_warning"
    db.close()
