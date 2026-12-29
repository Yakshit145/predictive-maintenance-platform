"""Database constraint tests enforcing composite FKs, partial unique indexes, and CHECKs."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from backend.app.db.base import Base, utc_now
from backend.app.db.models import (
    Alert,
    AnomalyDetection,
    Machine,
    MachineLatestState,
    ModelVersion,
    Prediction,
    SensorReading,
    SimulationSession,
)
from backend.app.db.session import create_db_engine


def _new_session(tmp_path: Path):
    engine = create_db_engine(f"sqlite:///{tmp_path / 'constraints.db'}")
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine)()


def _seed_two_machines(db):
    m1 = Machine(
        machine_code="FD001-E001",
        subset="FD001",
        source_split="test",
        source_engine_id=1,
        max_available_cycle=20,
        display_name="E1",
    )
    m2 = Machine(
        machine_code="FD001-E002",
        subset="FD001",
        source_split="test",
        source_engine_id=2,
        max_available_cycle=20,
        display_name="E2",
    )
    db.add_all([m1, m2])
    db.flush()
    s1 = SimulationSession(
        machine_id=m1.id, run_number=1, status="running", current_cycle=0, max_available_cycle=20
    )
    s2 = SimulationSession(
        machine_id=m2.id, run_number=1, status="running", current_cycle=0, max_available_cycle=20
    )
    rul_mv = ModelVersion(
        model_type="rul_regressor",
        subset="FD001",
        version="v1",
        algorithm="xgboost",
        feature_config={},
        metrics={},
        artifact_path="x",
        artifact_sha256="abc",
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
        artifact_path="y",
        artifact_sha256="def",
        is_active=True,
        trained_at=utc_now(),
    )
    db.add_all([s1, s2, rul_mv, anom_mv])
    db.flush()
    return m1, m2, s1, s2, rul_mv, anom_mv


def _reading(sess: SimulationSession, machine_id: int, cycle: int = 1) -> SensorReading:
    return SensorReading(
        session_id=sess.id,
        machine_id=machine_id,
        cycle=cycle,
        op_setting_1=0.0,
        op_setting_2=0.0,
        op_setting_3=100.0,
        **{f"sensor_{i}": 1.0 for i in range(1, 22)},
    )


def test_composite_fk_rejects_mismatched_machine_on_reading_prediction_anomaly_alert(
    tmp_path: Path,
) -> None:
    db = _new_session(tmp_path)
    m1, m2, s1, s2, rul_mv, anom_mv = _seed_two_machines(db)

    # 1. Reading with s1.id but m2.id -> rejected by composite FK
    db.add(_reading(s1, m2.id, cycle=1))
    with pytest.raises(IntegrityError):
        db.flush()
    db.rollback()

    m1, m2, s1, s2, rul_mv, anom_mv = _seed_two_machines(db)
    r1 = _reading(s1, m1.id, cycle=1)
    r2 = _reading(s2, m2.id, cycle=1)
    db.add_all([r1, r2])
    db.flush()

    # 2. Prediction linking r1 with s2/m2 -> rejected
    db.add(
        Prediction(
            machine_id=m2.id,
            session_id=s2.id,
            reading_id=r1.id,
            model_version_id=rul_mv.id,
            cycle=1,
            predicted_rul=30.0,
            raw_predicted_rul=30.0,
            health_status="warning",
            trigger_type="auto_ingest",
            inference_ms=1.0,
        )
    )
    with pytest.raises(IntegrityError):
        db.flush()
    db.rollback()

    m1, m2, s1, s2, rul_mv, anom_mv = _seed_two_machines(db)
    r1 = _reading(s1, m1.id, cycle=1)
    db.add(r1)
    db.flush()
    a1 = AnomalyDetection(
        machine_id=m1.id,
        session_id=s1.id,
        reading_id=r1.id,
        model_version_id=anom_mv.id,
        cycle=1,
        is_anomaly=True,
        anomaly_score=0.2,
        raw_model_score=-0.2,
        threshold_used=0.05,
        consecutive_anomaly_count=2,
        top_deviations=[],
        trigger_type="auto_ingest",
        inference_ms=1.0,
    )
    db.add(a1)
    db.flush()

    # 3. Anomaly alert with severity='critical' -> rejected by CHECK constraint
    db.add(
        Alert(
            machine_id=m1.id,
            session_id=s1.id,
            prediction_id=None,
            anomaly_id=a1.id,
            alert_type="anomaly_detected",
            severity="critical",
            status="active",
            title="Bad",
            description="Bad",
            operating_cycle=1,
            rule_snapshot={},
        )
    )
    with pytest.raises(IntegrityError):
        db.flush()
    db.rollback()
    db.close()


def test_partial_unique_indexes_and_duplicate_cycle(tmp_path: Path) -> None:
    db = _new_session(tmp_path)
    m1, _, s1, _, _, _ = _seed_two_machines(db)

    # Duplicate active session on same machine -> rejected
    db.add(
        SimulationSession(
            machine_id=m1.id, run_number=2, status="paused", current_cycle=0, max_available_cycle=20
        )
    )
    with pytest.raises(IntegrityError):
        db.flush()
    db.rollback()

    m1, _, s1, _, _, _ = _seed_two_machines(db)
    db.add(_reading(s1, m1.id, cycle=1))
    db.flush()
    # Duplicate (session_id, cycle) -> rejected
    db.add(_reading(s1, m1.id, cycle=1))
    with pytest.raises(IntegrityError):
        db.flush()
    db.rollback()
    db.close()


def test_machine_latest_state_composite_fk_rejects_other_machine_session(tmp_path: Path) -> None:
    db = _new_session(tmp_path)
    m1, m2, s1, s2, _, _ = _seed_two_machines(db)

    # Assigning Machine A's latest state to Machine B's session -> rejected!
    db.add(
        MachineLatestState(
            machine_id=m1.id,
            active_session_id=s2.id,
            session_status="running",
            health_status="idle_no_data",
        )
    )
    with pytest.raises(IntegrityError):
        db.flush()
    db.rollback()

    # Valid same-machine active_session_id AND nullable active_session_id both succeed
    m1, m2, s1, s2, _, _ = _seed_two_machines(db)
    db.add(
        MachineLatestState(
            machine_id=m1.id,
            active_session_id=s1.id,
            session_status="running",
            health_status="idle_no_data",
        )
    )
    db.add(
        MachineLatestState(
            machine_id=m2.id,
            active_session_id=None,
            session_status="idle",
            health_status="idle_no_data",
        )
    )
    db.flush()
    db.close()
