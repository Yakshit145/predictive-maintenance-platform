"""Phase E6 production hardening & security remediation tests."""

from __future__ import annotations

import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from backend.app.core.config import Settings
from backend.app.core.security import SlidingWindowRateLimiter, login_rate_limiter
from backend.app.db.base import Base, utc_now
from backend.app.db.models import (
    Alert,
    AuditLog,
    Machine,
    ModelVersion,
    Prediction,
    SensorReading,
    SimulationSession,
    User,
)
from backend.app.db.seed import seed_machines
from backend.app.db.session import create_db_engine, get_db
from backend.app.main import create_app
from backend.app.services.auth_service import hash_password


def _make_env(tmp_path: Path):
    login_rate_limiter.reset()
    db_url = f"sqlite:///{tmp_path / 'e6.db'}"
    engine = create_db_engine(db_url)
    Base.metadata.create_all(engine)
    session_local = sessionmaker(
        bind=engine, autoflush=False, autocommit=False, expire_on_commit=False
    )
    sim_key = "e6-simulator-key-value-32chars-minimum"
    with session_local() as db:
        seed_machines(db, {1: 10, 2: 10}, subset="FD001", default_interval_ms=1000)
        admin = User(
            email="admin_e6@example.com",
            display_name="Admin E6",
            password_hash=hash_password("AdminPass!12345"),
            role="admin",
            is_active=True,
            email_verified=True,
        )
        op = User(
            email="user_e6@example.com",
            display_name="Op E6",
            password_hash=hash_password("UserPass!12345"),
            role="user",
            is_active=True,
            email_verified=False,
        )
        db.add_all([admin, op])
        db.commit()

    settings = Settings(
        _env_file=None,
        database_url=db_url,
        load_models_on_startup=False,
        auth_enabled=True,
        session_secret="e6-session-secret-material-at-least-32-chars",
        simulator_api_key_hash=hashlib.sha256(sim_key.encode("utf-8")).hexdigest(),
    )
    app = create_app(settings=settings, init_db=False)

    def _override_db():
        with session_local() as db:
            yield db

    app.dependency_overrides[get_db] = _override_db
    return TestClient(app), session_local, engine, sim_key


def _login_token(client: TestClient, email: str, password: str) -> str:
    resp = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert resp.status_code == 200
    return str(resp.json()["session_token"])


def _seed_alert(session_local, machine_code: str) -> tuple[int, str]:
    with session_local() as db:
        m = db.execute(select(Machine).where(Machine.machine_code == machine_code)).scalar_one()
        sess = db.execute(
            select(SimulationSession).where(SimulationSession.machine_id == m.id)
        ).scalar_one()
        mv = db.execute(
            select(ModelVersion).where(ModelVersion.version == "rul-test-e6")
        ).scalar_one_or_none()
        if mv is None:
            mv = ModelVersion(
                model_type="rul_regressor",
                subset="FD001",
                version="rul-test-e6",
                algorithm="xgboost",
                target_strategy="capped_125",
                feature_config={},
                metrics={},
                artifact_path="artifacts/rul/test",
                artifact_sha256="0" * 64,
                is_active=True,
                is_selected=True,
                trained_at=utc_now(),
            )
            db.add(mv)
            db.flush()
        sensors = {f"sensor_{i}": float(i) for i in range(1, 22)}
        reading = SensorReading(
            session_id=sess.id,
            machine_id=m.id,
            cycle=1,
            op_setting_1=0.0,
            op_setting_2=0.0,
            op_setting_3=100.0,
            source="simulator",
            **sensors,
        )
        db.add(reading)
        db.flush()
        pred = Prediction(
            machine_id=m.id,
            session_id=sess.id,
            reading_id=reading.id,
            model_version_id=mv.id,
            cycle=1,
            predicted_rul=35.0,
            raw_predicted_rul=35.0,
            health_status="warning",
            trigger_type="auto_ingest",
            inference_ms=1.0,
        )
        db.add(pred)
        db.flush()
        alert = Alert(
            machine_id=m.id,
            session_id=sess.id,
            prediction_id=pred.id,
            anomaly_id=None,
            alert_type="rul_warning",
            severity="warning",
            status="active",
            title="Estimated RUL Warning",
            description="Test alert",
            operating_cycle=1,
            rule_snapshot={"predicted_rul": 35.0},
        )
        db.add(alert)
        db.commit()
        return alert.id, sess.id


def test_operational_audit_logging_for_simulator_and_alerts(tmp_path: Path) -> None:
    client, sl, engine, sim_key = _make_env(tmp_path)
    try:
        admin_tok = _login_token(client, "admin_e6@example.com", "AdminPass!12345")
        user_tok = _login_token(client, "user_e6@example.com", "UserPass!12345")
        ah = {"Authorization": f"Bearer {admin_tok}"}
        uh = {"Authorization": f"Bearer {user_tok}"}

        # 1. Unauthorized attempts return 403 / 401 and record denied audit entries
        assert (
            client.post("/api/v1/simulator/sessions/FD001-E001/start", headers=uh).status_code
            == 403
        )
        alert_id, _sess_id = _seed_alert(sl, "FD001-E001")
        assert client.post(f"/api/v1/alerts/{alert_id}/resolve", headers=uh).status_code == 403
        # Clear TestClient cookie jar so the anonymous request truly carries no auth credentials.
        client.cookies.clear()
        assert client.post(f"/api/v1/alerts/{alert_id}/acknowledge").status_code == 401

        # 2. Failed operations do NOT emit misleading success audit logs
        assert (
            client.post("/api/v1/simulator/sessions/FD001-E999/start", headers=ah).status_code
            == 404
        )
        assert (
            client.post("/api/v1/simulator/sessions/FD001-E001/pause", headers=ah).status_code
            == 409
        )
        assert client.post("/api/v1/alerts/99999/acknowledge", headers=uh).status_code == 404

        # 3. Valid simulator lifecycle operations emit accurate success audit events
        assert (
            client.post(
                "/api/v1/simulator/sessions/FD001-E001/start",
                json={"interval_ms": 500},
                headers=ah,
            ).status_code
            == 200
        )
        assert (
            client.post("/api/v1/simulator/sessions/FD001-E001/pause", headers=ah).status_code
            == 200
        )
        assert (
            client.post("/api/v1/simulator/sessions/FD001-E001/resume", headers=ah).status_code
            == 200
        )
        assert (
            client.patch(
                "/api/v1/simulator/sessions/FD001-E001/speed",
                json={"interval_ms": 750},
                headers=ah,
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/api/v1/simulator/sessions/FD001-E001/reset",
                json={"auto_start": False},
                headers=ah,
            ).status_code
            == 200
        )

        # 4. Valid alert acknowledge (raw note NOT stored) & resolve emit success audit events
        ack_note = "Sensitive operator note must not leak to audit"
        assert (
            client.post(
                f"/api/v1/alerts/{alert_id}/acknowledge",
                json={"note": ack_note},
                headers=uh,
            ).status_code
            == 200
        )
        alert2_id, _ = _seed_alert(sl, "FD001-E002")
        assert client.post(f"/api/v1/alerts/{alert2_id}/resolve", headers=ah).status_code == 200

        with sl() as db:
            admin_user = db.execute(
                select(User).where(User.email == "admin_e6@example.com")
            ).scalar_one()
            op_user = db.execute(
                select(User).where(User.email == "user_e6@example.com")
            ).scalar_one()
            rows = db.execute(select(AuditLog)).scalars().all()

        by_action = {}
        for r in rows:
            by_action.setdefault(r.action, []).append(r)

        for sim_action in (
            "simulator.session_start",
            "simulator.session_pause",
            "simulator.session_resume",
            "simulator.session_speed_update",
            "simulator.session_reset",
        ):
            assert len(by_action.get(sim_action, [])) == 1
            ev = by_action[sim_action][0]
            assert ev.outcome == "success"
            assert ev.actor_user_id == admin_user.id
            assert ev.event_metadata.get("machine_code") == "FD001-E001"

        assert len(by_action["alert.acknowledge"]) == 1
        ack_ev = by_action["alert.acknowledge"][0]
        assert ack_ev.actor_user_id == op_user.id
        assert ack_ev.target_id == str(alert_id)
        assert ack_ev.event_metadata["has_note"] is True
        assert ack_note not in str(ack_ev.event_metadata)

        assert len(by_action["alert.resolve"]) == 1
        res_ev = by_action["alert.resolve"][0]
        assert res_ev.actor_user_id == admin_user.id
        assert res_ev.target_id == str(alert2_id)
        assert res_ev.event_metadata["resolution_reason"] == "manual_resolution"

        denied = by_action.get("auth.permission_denied", [])
        assert len(denied) == 3
        blob = str([r.event_metadata for r in rows])
        assert admin_tok not in blob and user_tok not in blob and sim_key not in blob
    finally:
        client.close()
        engine.dispose()


def test_rate_limiter_expiry_pruning_max_buckets_and_concurrency() -> None:
    limiter = SlidingWindowRateLimiter(max_buckets=3, prune_interval_ops=4)
    assert limiter.check_and_record("k1", max_attempts=2, window_s=1) is True
    assert limiter.check_and_record("k1", max_attempts=2, window_s=1) is True
    assert limiter.check_and_record("k1", max_attempts=2, window_s=1) is False

    # Active keys fill max_buckets -> new key fails closed (never silently allows bypass!)
    assert limiter.check_and_record("k2", max_attempts=1, window_s=60) is True
    assert limiter.check_and_record("k3", max_attempts=1, window_s=60) is True
    assert limiter.bucket_count == 3
    assert limiter.check_and_record("k4", max_attempts=1, window_s=60) is False

    # Wait for k1 (1s window) to expire -> pruning frees slot and drops empty key
    time.sleep(1.05)
    assert limiter.prune_expired() == 1
    assert limiter.bucket_count == 2
    assert limiter.check_and_record("k4", max_attempts=1, window_s=60) is True
    assert limiter.bucket_count == 3

    # Concurrency safety: exactly 5 of 20 simultaneous calls allowed
    conc_limiter = SlidingWindowRateLimiter(max_buckets=10, prune_interval_ops=50)
    with ThreadPoolExecutor(max_workers=10) as pool:
        results = list(
            pool.map(
                lambda _: conc_limiter.check_and_record("shared", max_attempts=5, window_s=30),
                range(20),
            )
        )
    assert sum(1 for r in results if r) == 5


def test_production_config_requires_manifest_pins_and_simulator_key() -> None:
    base = {
        "_env_file": None,
        "app_env": "production",
        "database_url": "postgresql+psycopg://pdm_user:SuperStrongSecretPass99!@db:5432/pdm",
        "session_secret": "s" * 40,
        "expected_rul_manifest_sha256": "1" * 64,
        "expected_anomaly_manifest_sha256": "2" * 64,
        "simulator_api_key_hash": "3" * 64,
    }
    valid = Settings(**base)
    assert valid.app_env == "production"

    # Missing RUL manifest pin fails fast
    with pytest.raises(ValidationError, match="EXPECTED_RUL_MANIFEST_SHA256"):
        Settings(**{**base, "expected_rul_manifest_sha256": None})

    # Missing anomaly manifest pin fails fast
    with pytest.raises(ValidationError, match="EXPECTED_ANOMALY_MANIFEST_SHA256"):
        Settings(**{**base, "expected_anomaly_manifest_sha256": None})

    # Missing simulator API key hash fails fast without echoing secret values
    raw_secret = "never_echo_this_secret_value_12345"
    with pytest.raises(ValidationError, match="SIMULATOR_API_KEY_HASH") as exc_info:
        Settings(**{**base, "simulator_api_key_hash": None, "simulator_api_key": None})
    assert raw_secret not in str(exc_info.value)

    # Raw SIMULATOR_API_KEY satisfies requirement via derived hash
    with_raw = Settings(**{**base, "simulator_api_key_hash": None, "simulator_api_key": raw_secret})
    assert (
        with_raw.effective_simulator_api_key_hash
        == hashlib.sha256(raw_secret.encode("utf-8")).hexdigest()
    )

    # Development mode remains unaffected (no pins or sim key required)
    dev = Settings(_env_file=None, app_env="development")
    assert dev.expected_rul_manifest_sha256 is None
    assert dev.effective_simulator_api_key_hash is None


def test_list_alerts_validates_machine_session_pairing(tmp_path: Path) -> None:
    client, sl, engine, _ = _make_env(tmp_path)
    try:
        tok = _login_token(client, "user_e6@example.com", "UserPass!12345")
        headers = {"Authorization": f"Bearer {tok}"}
        a1_id, s1_id = _seed_alert(sl, "FD001-E001")
        _a2_id, s2_id = _seed_alert(sl, "FD001-E002")

        # Valid pairing returns only Machine 1's alert
        ok = client.get(
            "/api/v1/alerts",
            params={"machine_code": "FD001-E001", "session_id": s1_id},
            headers=headers,
        )
        assert ok.status_code == 200
        assert [item["id"] for item in ok.json()["items"]] == [a1_id]

        # Mismatched pairing (E001 + E002's session) -> 409 machine_session_mismatch
        bad_pair = client.get(
            "/api/v1/alerts",
            params={"machine_code": "FD001-E001", "session_id": s2_id},
            headers=headers,
        )
        assert bad_pair.status_code == 409
        assert bad_pair.json()["error"]["code"] == "machine_session_mismatch"

        # Unknown session with machine_code -> 404 session_not_found
        missing = client.get(
            "/api/v1/alerts",
            params={"machine_code": "FD001-E001", "session_id": "nonexistent-session-id"},
            headers=headers,
        )
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == "session_not_found"
    finally:
        client.close()
        engine.dispose()


def test_duplicate_registration_audit_omits_raw_email(tmp_path: Path) -> None:
    client, sl, engine, _ = _make_env(tmp_path)
    try:
        target_email = "private.person@example.com"
        r1 = client.post(
            "/api/v1/auth/register",
            json={
                "email": target_email,
                "password": "StrongPassword!123",
                "display_name": "Private Person",
            },
        )
        assert r1.status_code == 201

        r2 = client.post(
            "/api/v1/auth/register",
            json={
                "email": target_email.upper(),
                "password": "AnotherPassword!123",
                "display_name": "Duplicate Attempt",
            },
        )
        assert r2.status_code == 409
        assert r2.json()["error"]["code"] == "email_already_exists"

        with sl() as db:
            logs = (
                db.execute(select(AuditLog).where(AuditLog.action == "auth.register"))
                .scalars()
                .all()
            )
        failures = [entry for entry in logs if entry.outcome == "failure"]
        successes = [entry for entry in logs if entry.outcome == "success"]
        assert len(failures) == 1
        assert len(successes) == 1
        assert failures[0].target_id is None
        assert failures[0].event_metadata == {"reason": "duplicate_email"}
        assert target_email not in str(failures[0].target_id)
        assert target_email not in str(failures[0].event_metadata).lower()
        assert successes[0].target_id is not None
        assert successes[0].actor_user_id is not None
    finally:
        client.close()
        engine.dispose()
