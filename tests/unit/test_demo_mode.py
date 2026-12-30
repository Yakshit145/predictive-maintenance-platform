"""Security, RBAC, expiration, rate-limit, assistant, and UI tests for Read-Only Demo Mode."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from streamlit.testing.v1 import AppTest

from backend.app.core.config import Settings
from backend.app.core.security import (
    DEMO_TOKEN_PREFIX,
    assistant_rate_limiter,
    demo_login_rate_limiter,
    demo_reset_rate_limiter,
    demo_what_if_rate_limiter,
    hash_password,
    reset_revoked_demo_sids,
    sha256_hex,
    verify_demo_token,
)
from backend.app.db.base import Base
from backend.app.db.models import (
    Alert,
    AnomalyDetection,
    AuditLog,
    Machine,
    MachineLatestState,
    ModelVersion,
    Prediction,
    SensorReading,
    SimulationSession,
    User,
    UserSession,
)
from backend.app.db.session import get_db
from backend.app.main import create_app
from backend.app.services.assistant.conversation_store import conversation_store
from backend.app.services.assistant.providers import DisabledProvider
from backend.app.services.auth_service import authenticate_user
from backend.app.services.model_loader import ModelManager

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_SESSION_SECRET = "test-demo-session-secret-key-at-least-32-chars-long"
_SIM_KEY = "test-demo-sim-key-123456"


def _make_settings(**overrides) -> Settings:
    base = {
        "_env_file": None,
        "app_env": "development",
        "auth_enabled": True,
        "database_url": "sqlite:///:memory:",
        "load_models_on_startup": False,
        "session_secret": _SESSION_SECRET,
        "simulator_api_key_hash": sha256_hex(_SIM_KEY),
        "demo_enabled": True,
        "demo_session_ttl_minutes": 30,
        "demo_login_rate_limit_attempts": 15,
        "demo_login_rate_limit_window_s": 300,
        "demo_assistant_rate_limit_per_min": 2,
        "assistant_enabled": False,
        "assistant_provider": "disabled",
    }
    base.update(overrides)
    return Settings(**base)


@pytest.fixture()
def demo_env():
    demo_login_rate_limiter.reset()
    demo_what_if_rate_limiter.reset()
    demo_reset_rate_limiter.reset()
    assistant_rate_limiter.reset()
    reset_revoked_demo_sids()
    conversation_store.clear_all()

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)
    db = SessionLocal()

    now = datetime.now(UTC)
    admin = User(
        email="admin@example.com",
        display_name="Admin User",
        password_hash=hash_password("AdminStrong!123"),
        role="admin",
        is_active=True,
        email_verified=True,
    )
    operator = User(
        email="op@example.com",
        display_name="Operator User",
        password_hash=hash_password("OperatorStrong!123"),
        role="user",
        is_active=True,
        email_verified=False,
    )
    m1 = Machine(
        machine_code="FD001-E001",
        subset="FD001",
        source_split="test",
        source_engine_id=1,
        max_available_cycle=31,
        display_name="Engine 001",
    )
    db.add_all([admin, operator, m1])
    db.flush()

    sess = SimulationSession(
        id="11111111-1111-1111-1111-111111111111",
        machine_id=m1.id,
        run_number=1,
        status="paused",
        current_cycle=1,
        max_available_cycle=31,
        interval_ms=1000,
    )
    rul_mv = ModelVersion(
        model_type="rul_regressor",
        subset="FD001",
        version="rul-FD001-v1",
        algorithm="xgboost",
        target_strategy="capped_125",
        feature_config={"output_columns": ["sensor_2"], "requires_temporal_history": False},
        metrics={"official_last_cycle": {"rmse": 18.19}},
        artifact_path="artifacts/rul/rul-FD001-v1",
        artifact_sha256="a" * 64,
        is_active=True,
        is_selected=True,
        trained_at=now,
    )
    anom_mv = ModelVersion(
        model_type="anomaly_detector",
        subset="FD001",
        version="anom-FD001-v1",
        algorithm="isolation_forest",
        feature_config={"output_columns": ["sensor_2"]},
        metrics={"threshold_used": 0.0478},
        artifact_path="artifacts/anomaly/anom-FD001-v1",
        artifact_sha256="b" * 64,
        is_active=True,
        is_selected=True,
        trained_at=now,
    )
    db.add_all([sess, rul_mv, anom_mv])
    db.flush()

    sensor_vals = {f"sensor_{i}": float(i) for i in range(1, 22)}
    reading = SensorReading(
        session_id=sess.id,
        machine_id=m1.id,
        cycle=1,
        op_setting_1=0.0,
        op_setting_2=0.0,
        op_setting_3=100.0,
        **sensor_vals,
    )
    db.add(reading)
    db.flush()

    pred = Prediction(
        machine_id=m1.id,
        session_id=sess.id,
        reading_id=reading.id,
        model_version_id=rul_mv.id,
        cycle=1,
        predicted_rul=45.0,
        raw_predicted_rul=45.0,
        health_status="warning",
        trigger_type="auto_ingest",
        inference_ms=1.0,
    )
    anom = AnomalyDetection(
        machine_id=m1.id,
        session_id=sess.id,
        reading_id=reading.id,
        model_version_id=anom_mv.id,
        cycle=1,
        is_anomaly=False,
        anomaly_score=0.01,
        raw_model_score=-0.01,
        threshold_used=0.0478,
        consecutive_anomaly_count=0,
        top_deviations=[],
        trigger_type="auto_ingest",
        inference_ms=0.5,
    )
    db.add_all([pred, anom])
    db.flush()

    alert = Alert(
        machine_id=m1.id,
        session_id=sess.id,
        prediction_id=pred.id,
        alert_type="rul_warning",
        severity="warning",
        status="active",
        title="Warning RUL",
        description="Predicted RUL <= 50 cycles.",
        operating_cycle=1,
        rule_snapshot={"rul_healthy_min": 50.0, "rul_warning_min": 20.0},
    )
    state = MachineLatestState(
        machine_id=m1.id,
        active_session_id=sess.id,
        session_status="paused",
        current_cycle=1,
        health_status="warning",
        latest_predicted_rul=45.0,
        latest_anomaly_flag=False,
        latest_anomaly_score=0.01,
        active_alert_count=1,
        consecutive_anomaly_count=0,
    )
    db.add_all([alert, state])
    db.commit()

    def _override_get_db():
        yield db

    settings = _make_settings()
    app = create_app(settings=settings)
    app.dependency_overrides[get_db] = _override_get_db
    client = TestClient(app)

    yield client, db, settings, alert, sess, app

    db.close()
    engine.dispose()
    demo_login_rate_limiter.reset()
    demo_what_if_rate_limiter.reset()
    demo_reset_rate_limiter.reset()
    assistant_rate_limiter.reset()
    reset_revoked_demo_sids()
    conversation_store.clear_all()


def _create_demo_token(client: TestClient) -> tuple[str, dict]:
    resp = client.post("/api/v1/auth/demo")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    return body["session_token"], body


def test_demo_login_creates_ephemeral_audited_session_without_db_user(demo_env) -> None:
    client, db, _settings, _alert, _sess, _app = demo_env
    users_before = db.execute(select(func.count(User.id))).scalar_one()
    sessions_before = db.execute(select(func.count(UserSession.id))).scalar_one()

    token, body = _create_demo_token(client)
    assert token.startswith(DEMO_TOKEN_PREFIX)
    assert body["user"]["role"] == "demo"
    assert body["user"]["id"] == 0
    assert body["user"]["email_verified"] is False
    assert body["token_type"] == "Bearer"

    # Zero DB users or user_sessions rows created!
    assert db.execute(select(func.count(User.id))).scalar_one() == users_before
    assert db.execute(select(func.count(UserSession.id))).scalar_one() == sessions_before

    # Audit event recorded cleanly without secrets.
    audit = db.execute(select(AuditLog).where(AuditLog.action == "auth.demo_login")).scalar_one()
    assert audit.outcome == "success"
    assert audit.actor_user_id is None
    assert audit.target_type == "demo_session"
    assert token not in json.dumps(audit.event_metadata)

    # Role payload injection in POST /auth/demo is ignored.
    r2 = client.post("/api/v1/auth/demo", json={"role": "admin"})
    assert r2.status_code == 200
    assert r2.json()["user"]["role"] == "demo"


def test_demo_disabled_unconfigured_and_rate_limited(demo_env) -> None:
    _client, db, _s, _a, _sess, _app = demo_env

    def _override_db():
        yield db

    # Disabled -> 403
    s_off = _make_settings(demo_enabled=False)
    app_off = create_app(settings=s_off)
    app_off.dependency_overrides[get_db] = _override_db
    c_off = TestClient(app_off)
    resp = c_off.post("/api/v1/auth/demo")
    assert resp.status_code == 403
    assert resp.json()["error"]["code"] == "demo_disabled"

    # Missing SESSION_SECRET -> 503 fail closed
    s_nosec = _make_settings(session_secret=None)
    app_nosec = create_app(settings=s_nosec)
    app_nosec.dependency_overrides[get_db] = _override_db
    c_nosec = TestClient(app_nosec)
    resp_ns = c_nosec.post("/api/v1/auth/demo")
    assert resp_ns.status_code == 503
    assert resp_ns.json()["error"]["code"] == "demo_not_configured"

    # Rate limit -> 429
    demo_login_rate_limiter.reset()
    s_rl = _make_settings(demo_login_rate_limit_attempts=2, demo_login_rate_limit_window_s=60)
    app_rl = create_app(settings=s_rl)
    app_rl.dependency_overrides[get_db] = _override_db
    c_rl = TestClient(app_rl)
    assert c_rl.post("/api/v1/auth/demo").status_code == 200
    assert c_rl.post("/api/v1/auth/demo").status_code == 200
    resp_429 = c_rl.post("/api/v1/auth/demo")
    assert resp_429.status_code == 429
    assert resp_429.json()["error"]["code"] == "demo_rate_limited"


def test_demo_read_only_routes_allowed_and_all_mutations_blocked(demo_env) -> None:
    client, db, _settings, alert, sess, _app = demo_env
    token, _body = _create_demo_token(client)
    hdrs = {"Authorization": f"Bearer {token}"}

    # All safe read-only GET endpoints allowed.
    for path in (
        "/api/v1/auth/me",
        "/api/v1/dashboard/overview",
        "/api/v1/machines",
        "/api/v1/machines/FD001-E001",
        "/api/v1/machines/FD001-E001/state",
        "/api/v1/machines/FD001-E001/sessions",
        "/api/v1/machines/FD001-E001/readings",
        "/api/v1/machines/FD001-E001/predictions",
        "/api/v1/machines/FD001-E001/anomalies",
        "/api/v1/anomalies",
        "/api/v1/alerts/config",
        "/api/v1/alerts",
        f"/api/v1/alerts/{alert.id}",
        "/api/v1/models",
        "/api/v1/models/benchmarks/rul",
        "/api/v1/simulator/sessions",
        "/api/v1/simulator/sessions/active",
        "/api/v1/assistant/status",
    ):
        resp = client.get(path, headers=hdrs)
        assert resp.status_code == 200, (
            f"Expected 200 on {path}, got {resp.status_code}: {resp.text}"
        )

    # /models/active passes demo auth (returns 503 only because fixture sets load_models=False).
    models_active_resp = client.get("/api/v1/models/active", headers=hdrs)
    assert models_active_resp.status_code in {200, 503}

    # Verify EVERY restricted operation is rejected server-side with 403.
    blocked_cases = [
        ("POST", f"/api/v1/alerts/{alert.id}/acknowledge", {"note": "hack"}, "demo_read_only"),
        ("POST", f"/api/v1/alerts/{alert.id}/resolve", None, "admin_required"),
        (
            "POST",
            "/api/v1/machines/FD001-E001/predict",
            {"evaluate_alerts": True},
            "demo_read_only",
        ),
        ("POST", "/api/v1/simulator/sessions/FD001-E001/start", None, "admin_required"),
        ("POST", "/api/v1/simulator/sessions/FD001-E001/pause", None, "admin_required"),
        ("POST", "/api/v1/simulator/sessions/FD001-E001/resume", None, "admin_required"),
        ("POST", "/api/v1/simulator/sessions/FD001-E001/reset", None, "admin_required"),
        (
            "PATCH",
            "/api/v1/simulator/sessions/FD001-E001/speed",
            {"interval_ms": 500},
            "admin_required",
        ),
        ("GET", "/api/v1/admin/users", None, "admin_required"),
        ("PATCH", "/api/v1/admin/users/2/role", {"role": "admin"}, "admin_required"),
        ("PATCH", "/api/v1/admin/users/2/status", {"is_active": False}, "admin_required"),
        ("GET", "/api/v1/admin/audit-logs", None, "admin_required"),
        ("GET", "/api/v1/auth/sessions", None, "demo_read_only"),
        ("POST", f"/api/v1/auth/sessions/{sess.id}/revoke", None, "demo_read_only"),
    ]
    for method, path, body, expected_code in blocked_cases:
        resp = client.request(method, path, headers=hdrs, json=body)
        assert resp.status_code == 403, f"Expected 403 on {method} {path}, got {resp.status_code}"
        assert resp.json()["error"]["code"] == expected_code

    # Simulator ingest endpoint rejects demo bearer token (requires X-Simulator-API-Key).
    ingest_resp = client.post("/api/v1/sensor-readings", headers=hdrs, json={})
    assert ingest_resp.status_code == 401

    # Confirm DB alert & session & prediction count were NOT mutated.
    db.expire_all()
    assert db.get(Alert, alert.id).is_acknowledged is False
    assert db.get(Alert, alert.id).status == "active"
    assert db.get(SimulationSession, sess.id).status == "paused"
    assert db.execute(select(func.count(Prediction.id))).scalar_one() == 1


def test_demo_escalation_tampering_expiry_and_logout_revocation(demo_env) -> None:
    client, db, _settings, _alert, _sess, _app = demo_env
    token, body = _create_demo_token(client)
    sid = body["session"]["id"]

    # 1. Tampering payload role -> admin with wrong signature is rejected.
    forged_payload = (
        base64.urlsafe_b64encode(
            json.dumps(
                {
                    "sid": sid,
                    "role": "admin",
                    "iat": int(time.time()),
                    "exp": int(time.time()) + 600,
                }
            ).encode()
        )
        .rstrip(b"=")
        .decode()
    )
    bad_sig = token.split(".")[2]
    assert (
        client.get(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer demo.{forged_payload}.{bad_sig}"},
        ).status_code
        == 401
    )

    # 2. Properly signed with SESSION_SECRET but role='admin' is STILL rejected!
    key = hashlib.sha256(b"pdm-demo-session-v1:" + _SESSION_SECRET.encode()).digest()
    admin_sig = (
        base64.urlsafe_b64encode(hmac.new(key, forged_payload.encode(), hashlib.sha256).digest())
        .rstrip(b"=")
        .decode()
    )
    assert (
        client.get(
            "/api/v1/auth/me",
            headers={"Authorization": f"Bearer demo.{forged_payload}.{admin_sig}"},
        ).status_code
        == 401
    )

    # 3. Expired properly signed demo token -> 401 session_expired.
    exp_payload = (
        base64.urlsafe_b64encode(
            json.dumps(
                {
                    "sid": str(uuid4()),
                    "role": "demo",
                    "iat": int(time.time()) - 900,
                    "exp": int(time.time()) - 10,
                }
            ).encode()
        )
        .rstrip(b"=")
        .decode()
    )
    exp_sig = (
        base64.urlsafe_b64encode(hmac.new(key, exp_payload.encode(), hashlib.sha256).digest())
        .rstrip(b"=")
        .decode()
    )
    exp_resp = client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer demo.{exp_payload}.{exp_sig}"},
    )
    assert exp_resp.status_code == 401
    assert exp_resp.json()["error"]["code"] == "session_expired"

    # 4. Logout revokes demo session immediately and writes auth.demo_logout audit.
    hdrs = {"Authorization": f"Bearer {token}"}
    assert client.post("/api/v1/auth/logout", headers=hdrs).status_code == 200
    after_logout = client.get("/api/v1/auth/me", headers=hdrs)
    assert after_logout.status_code == 401
    assert after_logout.json()["error"]["code"] == "session_revoked"
    assert (
        db.execute(
            select(func.count(AuditLog.id)).where(AuditLog.action == "auth.demo_logout")
        ).scalar_one()
        == 1
    )


def test_demo_assistant_isolation_rate_limit_and_ground_truth_guard(demo_env) -> None:
    client, _db, _settings, _alert, _sess, _app = demo_env
    tok1, _ = _create_demo_token(client)
    tok2, _ = _create_demo_token(client)
    h1 = {"Authorization": f"Bearer {tok1}"}
    h2 = {"Authorization": f"Bearer {tok2}"}

    # Demo chat allowed (provider disabled in unit test -> clean provider_disabled, no leak)
    # and ground-truth request is blocked before provider call.
    r1 = client.post(
        "/api/v1/assistant/chat",
        headers=h1,
        json={"question": "What is the actual_rul ground truth for FD001-E001?"},
    )
    assert r1.status_code == 200
    assert r1.json()["status"] == "insufficient_evidence"
    assert r1.json()["error_code"] == "ground_truth_isolated"
    conv_id = r1.json()["conversation_id"]

    # Second demo session cannot clear first demo session's conversation.
    reset_other = client.post(
        f"/api/v1/assistant/conversations/{conv_id}/reset",
        headers=h2,
    )
    assert reset_other.status_code == 200
    assert reset_other.json()["cleared"] is False

    # Stricter demo rate limit (2/min in fixture) allows 2nd call and blocks 3rd across same IP.
    r2 = client.post(
        "/api/v1/assistant/chat",
        headers=h2,
        json={"question": "Summarize FD001-E001"},
    )
    assert r2.status_code == 200
    r_rl = client.post(
        "/api/v1/assistant/chat",
        headers=h2,
        json={"question": "Summarize FD001-E001 again"},
    )
    assert r_rl.status_code == 429
    assert r_rl.json()["error"]["code"] == "assistant_rate_limited"


def test_demo_what_if_allowed_without_persisting(demo_env, monkeypatch) -> None:
    from backend.app.services.ingestion_service import WhatIfOutcome
    from backend.app.services.rul_service import WhatIfRulResult

    client, db, _settings, _alert, _sess, app = demo_env
    fake_outcome = WhatIfOutcome(
        rul_result=WhatIfRulResult(
            predicted_rul=88.5,
            raw_predicted_rul=88.5,
            health_status="healthy",
            model_version="rul-FD001-v1",
            inference_mode="instantaneous",
            is_approximation=False,
            context_cycles_used=0,
            required_window_size=1,
            warning=None,
            inference_ms=1.0,
        ),
        anomaly_flag=False,
        anomaly_score=0.01,
        raw_model_score=-0.01,
        threshold_used=0.0478,
        top_deviations=[],
        anomaly_model_version="anom-FD001-v1",
    )
    monkeypatch.setattr(
        "backend.app.api.v1.predictions.run_what_if_prediction",
        lambda **kwargs: fake_outcome,
    )
    app.state.model_manager = MagicMock(spec=ModelManager)

    token, _ = _create_demo_token(client)
    payload = {
        "op_setting_1": 0.0,
        "op_setting_2": 0.0,
        "op_setting_3": 100.0,
        "sensors": {f"sensor_{i}": float(i) for i in range(1, 22)},
    }
    resp = client.post(
        "/api/v1/predictions/what-if",
        headers={"Authorization": f"Bearer {token}"},
        json=payload,
    )
    assert resp.status_code == 200
    assert resp.json()["persisted"] is False
    assert db.execute(select(func.count(Prediction.id))).scalar_one() == 1


def test_existing_user_and_admin_still_work_alongside_demo(demo_env) -> None:
    client, db, settings, alert, _sess, _app = demo_env
    _op, _op_sess, op_tok = authenticate_user(
        db, email="op@example.com", password="OperatorStrong!123", settings=settings
    )
    _adm, _adm_sess, adm_tok = authenticate_user(
        db, email="admin@example.com", password="AdminStrong!123", settings=settings
    )
    # Normal user can still acknowledge alert, cannot resolve or access admin.
    assert (
        client.post(
            f"/api/v1/alerts/{alert.id}/acknowledge",
            headers={"Authorization": f"Bearer {op_tok}"},
            json={"note": "checked"},
        ).status_code
        == 200
    )
    assert (
        client.get(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {op_tok}"},
        ).status_code
        == 403
    )
    # Admin retains full access.
    assert (
        client.get(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {adm_tok}"},
        ).status_code
        == 200
    )
    assert (
        client.post(
            f"/api/v1/alerts/{alert.id}/resolve",
            headers={"Authorization": f"Bearer {adm_tok}"},
        ).status_code
        == 200
    )


def test_streamlit_explore_demo_button_banner_and_read_only_ui(monkeypatch) -> None:
    import streamlit as st

    from dashboard.app.config import get_dashboard_settings

    monkeypatch.setenv("DASHBOARD_AUTH_ENABLED", "true")
    monkeypatch.setenv("DASHBOARD_PUBLIC_DEMO_MODE", "false")
    get_dashboard_settings.cache_clear()

    demo_user = {
        "id": 0,
        "email": "demo@readonly.local",
        "display_name": "Demo Viewer",
        "role": "demo",
        "is_active": True,
        "email_verified": False,
    }
    mock_client = MagicMock()
    mock_client.base_url = "http://127.0.0.1:8000"
    mock_client.get_google_oauth_start.side_effect = Exception("skip")
    mock_client.login_demo.return_value = {
        "session_token": "demo.fake.sig",
        "user": demo_user,
    }
    mock_client.get_me.return_value = demo_user
    mock_client.get_health_ready.return_value = {
        "status": "ready",
        "rul_model": {"ready": True, "version": "rul-FD001-v1"},
        "anomaly_model": {"ready": True, "version": "anom-FD001-v1"},
    }
    mock_client.get_overview.return_value = {
        "total_machines": 100,
        "idle_no_data": 90,
        "healthy": 10,
        "warning": 0,
        "critical": 0,
        "anomaly_flagged": 0,
        "active_alerts": 0,
        "critical_alerts": 0,
        "machines_with_predictions": 10,
        "avg_predicted_rul": 115.0,
    }
    mock_client.get_machines.return_value = {"items": [], "total": 0}
    mock_client.get_alerts.return_value = {"items": [], "total": 0}
    mock_client.get_alerts_config.return_value = {"rul_healthy_min": 50.0, "rul_warning_min": 20.0}

    captured_nav: dict[str, list[str]] = {}
    orig_nav = st.navigation

    def _spy_nav(pages, *args, **kwargs):
        captured_nav.clear()
        for sec, items in pages.items():
            captured_nav[sec] = [p.title for p in items]
        return orig_nav(pages, *args, **kwargs)

    # Clear cache for oauth probe safely by passing ApiClientError instead
    from dashboard.app.api_client import ApiClientError

    mock_client.get_google_oauth_start.side_effect = ApiClientError(
        "not configured", code="oauth_not_configured", status_code=503
    )

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(st, "navigation", _spy_nav)
        at = AppTest.from_file(str(PROJECT_ROOT / "dashboard/app/Home.py"), default_timeout=15)
        at.session_state["api_client"] = mock_client
        at.run()
        assert not at.exception
        demo_btn = next(b for b in at.button if b.label == "Explore Demo (Read-Only)")
        demo_btn.click().run()
        assert not at.exception
        mock_client.login_demo.assert_called_once()
        assert at.session_state["pdm_auth_token"] == "demo.fake.sig"
        assert "ADMIN" not in captured_nav
        assert "Simulation Control" not in [t for items in captured_nav.values() for t in items]
        assert any("PUBLIC DEMO — READ ONLY" in w.value for w in at.warning)
        assert any(b.label == "Sign In / Admin Login" for b in at.button)

    # Alerts Center hides Acknowledge & Resolve in demo mode.
    mock_client.get_machines.return_value = {"items": [{"id": 1, "machine_code": "FD001-E001"}]}
    mock_client.get_alerts.return_value = {
        "items": [
            {
                "id": 99,
                "machine_id": 1,
                "alert_type": "rul_warning",
                "severity": "warning",
                "status": "active",
                "title": "Warn",
                "description": "Desc",
                "operating_cycle": 1,
                "rule_snapshot": {},
                "is_acknowledged": False,
                "created_at": "2026-12-30T12:00:00+00:00",
            }
        ],
        "total": 1,
    }
    at_al = AppTest.from_file(
        str(PROJECT_ROOT / "dashboard/app/pages/3_Alerts_Center.py"), default_timeout=15
    )
    at_al.session_state["api_client"] = mock_client
    at_al.session_state["pdm_auth_token"] = "demo.fake.sig"
    at_al.session_state["pdm_auth_user"] = demo_user
    at_al.run()
    assert not at_al.exception
    assert not any(b.label == "Acknowledge" for b in at_al.button)
    assert not any(b.label == "Resolve Alert" for b in at_al.button)
    _ = DisabledProvider


def test_public_recruiter_mode_lands_directly_on_fleet_overview(monkeypatch) -> None:
    import streamlit as st

    from dashboard.app.api_client import ApiClientError
    from dashboard.app.config import get_dashboard_settings

    monkeypatch.setenv("DASHBOARD_AUTH_ENABLED", "true")
    monkeypatch.setenv("DASHBOARD_PUBLIC_DEMO_MODE", "true")
    get_dashboard_settings.cache_clear()

    demo_user = {
        "id": 0,
        "email": "demo@readonly.local",
        "display_name": "Demo Viewer",
        "role": "demo",
        "is_active": True,
        "email_verified": False,
    }
    mock_client = MagicMock()
    mock_client.base_url = "http://127.0.0.1:8000"
    mock_client.login_demo.return_value = {
        "session_token": "demo.auto.sig",
        "user": demo_user,
    }
    mock_client.logout.return_value = {"status": "logged_out"}
    mock_client.get_me.return_value = demo_user
    mock_client.get_google_oauth_start.side_effect = ApiClientError(
        "not configured", code="oauth_not_configured", status_code=503
    )
    mock_client.get_health_ready.return_value = {
        "status": "ready",
        "rul_model": {"ready": True, "version": "rul-FD001-v1"},
        "anomaly_model": {"ready": True, "version": "anom-FD001-v1"},
    }
    mock_client.get_overview.return_value = {
        "total_machines": 100,
        "idle_no_data": 90,
        "healthy": 10,
        "warning": 0,
        "critical": 0,
        "anomaly_flagged": 0,
        "active_alerts": 0,
        "critical_alerts": 0,
        "machines_with_predictions": 10,
        "avg_predicted_rul": 115.0,
    }
    mock_client.get_machines.return_value = {"items": [], "total": 0}
    mock_client.get_alerts.return_value = {"items": [], "total": 0}
    mock_client.get_alerts_config.return_value = {"rul_healthy_min": 50.0, "rul_warning_min": 20.0}

    captured_nav: dict[str, list[str]] = {}
    orig_nav = st.navigation

    def _spy_nav(pages, *args, **kwargs):
        captured_nav.clear()
        for sec, items in pages.items():
            captured_nav[sec] = [p.title for p in items]
        return orig_nav(pages, *args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(st, "navigation", _spy_nav)
        at = AppTest.from_file(str(PROJECT_ROOT / "dashboard/app/Home.py"), default_timeout=15)
        at.session_state["api_client"] = mock_client
        # Zero clicks — fresh visitor opens Home.py and lands directly on Fleet Overview!
        at.run()
        assert not at.exception
        mock_client.login_demo.assert_called_once()
        assert at.session_state["pdm_auth_token"] == "demo.auto.sig"
        assert at.session_state["pdm_auth_user"]["role"] == "demo"
        all_titles = [t for items in captured_nav.values() for t in items]
        for public_page in (
            "Fleet Overview",
            "Live Monitoring",
            "Machine Details",
            "Sensor Exploration",
            "Alerts Center",
            "Model Analytics",
            "AI Maintenance Assistant",
        ):
            assert public_page in all_titles
        assert "ADMIN" not in captured_nav
        assert "Simulation Control" not in all_titles
        assert "Administration" not in all_titles
        assert any("PUBLIC DEMO — READ ONLY" in w.value for w in at.warning)

        # Clicking "Sign In / Admin Login" ends demo session and opens the login form.
        next(b for b in at.button if b.label == "Sign In / Admin Login").click().run()
        assert not at.exception
        mock_client.logout.assert_called_once()
        assert "pdm_auth_token" not in at.session_state
        assert at.session_state["pdm_show_login_screen"] is True
        assert any(b.label == "Sign In" for b in at.button)

    # Graceful fallback when auto-demo fails (no retry loop).
    mock_fail = MagicMock()
    mock_fail.base_url = "http://127.0.0.1:8000"
    mock_fail.login_demo.side_effect = ApiClientError(
        "demo disabled", code="demo_disabled", status_code=403
    )
    mock_fail.get_google_oauth_start.side_effect = ApiClientError(
        "not configured", code="oauth_not_configured", status_code=503
    )
    at_fail = AppTest.from_file(str(PROJECT_ROOT / "dashboard/app/Home.py"), default_timeout=15)
    at_fail.session_state["api_client"] = mock_fail
    at_fail.run()
    assert not at_fail.exception
    assert mock_fail.login_demo.call_count == 1
    assert any("disabled" in w.value.lower() for w in at_fail.warning)
    assert any(b.label == "Sign In" for b in at_fail.button)
    # Subsequent rerun on auth screen does not retry login_demo automatically.
    at_fail.run()
    assert mock_fail.login_demo.call_count == 1
    get_dashboard_settings.cache_clear()


def _sign_custom_demo_payload(payload: dict) -> str:
    payload_b64 = (
        base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
        .rstrip(b"=")
        .decode("ascii")
    )
    key = hashlib.sha256(b"pdm-demo-session-v1:" + _SESSION_SECRET.encode("utf-8")).digest()
    sig_b64 = (
        base64.urlsafe_b64encode(
            hmac.new(key, payload_b64.encode("ascii"), hashlib.sha256).digest()
        )
        .rstrip(b"=")
        .decode("ascii")
    )
    return f"{DEMO_TOKEN_PREFIX}{payload_b64}.{sig_b64}"


def test_demo_auth_sessions_denials_write_privacy_safe_audit_events(demo_env) -> None:
    client, db, _settings, _alert, sess, _app = demo_env
    token, _body = _create_demo_token(client)
    hdrs = {"Authorization": f"Bearer {token}"}

    r_list = client.get("/api/v1/auth/sessions", headers=hdrs)
    assert r_list.status_code == 403
    assert r_list.json()["error"]["code"] == "demo_read_only"

    r_revoke = client.post(f"/api/v1/auth/sessions/{sess.id}/revoke", headers=hdrs)
    assert r_revoke.status_code == 403
    assert r_revoke.json()["error"]["code"] == "demo_read_only"

    audits = (
        db.execute(
            select(AuditLog)
            .where(AuditLog.action == "auth.permission_denied")
            .order_by(AuditLog.id.asc())
        )
        .scalars()
        .all()
    )
    targets = {
        (a.target_id, a.outcome, a.actor_user_id, a.event_metadata.get("reason")) for a in audits
    }
    assert ("GET /api/v1/auth/sessions", "denied", None, "demo_read_only") in targets
    assert (
        f"POST /api/v1/auth/sessions/{sess.id}/revoke",
        "denied",
        None,
        "demo_read_only",
    ) in targets
    for a in audits:
        assert token not in json.dumps(a.event_metadata)


def test_demo_token_rejects_malformed_sid_and_boolean_timestamps(demo_env) -> None:
    client, _db, _settings, _alert, _sess, _app = demo_env
    now = int(time.time())
    valid_uuid = str(uuid4())

    # Valid canonical lowercase UUID still passes.
    valid_tok = _sign_custom_demo_payload(
        {"sid": valid_uuid, "role": "demo", "iat": now, "exp": now + 600}
    )
    assert verify_demo_token(valid_tok, _SESSION_SECRET) == (valid_uuid, now, now + 600)
    assert (
        client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {valid_tok}"}).status_code
        == 200
    )

    bad_payloads = [
        {"sid": "exp-sid", "role": "demo", "iat": now, "exp": now + 600},
        {"sid": "", "role": "demo", "iat": now, "exp": now + 600},
        {"sid": valid_uuid.upper(), "role": "demo", "iat": now, "exp": now + 600},
        {"sid": valid_uuid.replace("-", ""), "role": "demo", "iat": now, "exp": now + 600},
        {"sid": f" {valid_uuid} ", "role": "demo", "iat": now, "exp": now + 600},
        {"sid": "{" + valid_uuid + "}", "role": "demo", "iat": now, "exp": now + 600},
        {"sid": "a" * 128, "role": "demo", "iat": now, "exp": now + 600},
        {"sid": 12345, "role": "demo", "iat": now, "exp": now + 600},
        {"sid": valid_uuid, "role": "demo", "iat": True, "exp": now + 600},
        {"sid": valid_uuid, "role": "demo", "iat": now, "exp": True},
    ]
    for payload in bad_payloads:
        bad_tok = _sign_custom_demo_payload(payload)
        assert verify_demo_token(bad_tok, _SESSION_SECRET) is None, f"Should reject {payload}"
        resp = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {bad_tok}"})
        assert resp.status_code == 401
        assert resp.json()["error"]["code"] == "invalid_session"


def test_demo_what_if_rate_limit_isolation_and_normal_user_unaffected(
    demo_env, monkeypatch
) -> None:
    from backend.app.services.ingestion_service import WhatIfOutcome
    from backend.app.services.rul_service import WhatIfRulResult

    _client, db, _s, _a, _sess, _app = demo_env

    def _override_db():
        yield db

    settings = _make_settings(demo_what_if_rate_limit_per_min=2)
    app = create_app(settings=settings)
    app.dependency_overrides[get_db] = _override_db
    app.state.model_manager = MagicMock(spec=ModelManager)
    client = TestClient(app)

    fake_outcome = WhatIfOutcome(
        rul_result=WhatIfRulResult(
            predicted_rul=88.5,
            raw_predicted_rul=88.5,
            health_status="healthy",
            model_version="rul-FD001-v1",
            inference_mode="instantaneous",
            is_approximation=False,
            context_cycles_used=0,
            required_window_size=1,
            warning=None,
            inference_ms=1.0,
        ),
        anomaly_flag=False,
        anomaly_score=0.01,
        raw_model_score=-0.01,
        threshold_used=0.0478,
        top_deviations=[],
        anomaly_model_version="anom-FD001-v1",
    )
    calls = {"count": 0}

    def _spy_what_if(**_kwargs):
        calls["count"] += 1
        return fake_outcome

    current_ip = {"value": "198.51.100.1"}
    monkeypatch.setattr("backend.app.api.v1.predictions.run_what_if_prediction", _spy_what_if)
    monkeypatch.setattr(
        "backend.app.api.v1.predictions.get_client_ip",
        lambda _req: current_ip["value"],
    )

    payload = {
        "op_setting_1": 0.0,
        "op_setting_2": 0.0,
        "op_setting_3": 100.0,
        "sensors": {f"sensor_{i}": float(i) for i in range(1, 22)},
    }
    tok1, _ = _create_demo_token(client)
    tok2, _ = _create_demo_token(client)
    tok3, _ = _create_demo_token(client)

    # Session 1 on IP .1 consumes its 2/min quota.
    assert (
        client.post(
            "/api/v1/predictions/what-if",
            headers={"Authorization": f"Bearer {tok1}"},
            json=payload,
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/v1/predictions/what-if",
            headers={"Authorization": f"Bearer {tok1}"},
            json=payload,
        ).status_code
        == 200
    )
    r_sid_429 = client.post(
        "/api/v1/predictions/what-if",
        headers={"Authorization": f"Bearer {tok1}"},
        json=payload,
    )
    assert r_sid_429.status_code == 429
    assert r_sid_429.json()["error"]["code"] == "demo_what_if_rate_limited"
    assert calls["count"] == 2

    # Same session 1 from a DIFFERENT IP (.2) is still blocked by per-session limit.
    current_ip["value"] = "198.51.100.2"
    assert (
        client.post(
            "/api/v1/predictions/what-if",
            headers={"Authorization": f"Bearer {tok1}"},
            json=payload,
        ).status_code
        == 429
    )
    assert calls["count"] == 2

    # Session 2 on IP .2 succeeds (isolated from session 1 and IP .1).
    assert (
        client.post(
            "/api/v1/predictions/what-if",
            headers={"Authorization": f"Bearer {tok2}"},
            json=payload,
        ).status_code
        == 200
    )
    # Session 3 sharing IP .2 takes the 2nd IP slot, then next call hits per-IP limit.
    assert (
        client.post(
            "/api/v1/predictions/what-if",
            headers={"Authorization": f"Bearer {tok3}"},
            json=payload,
        ).status_code
        == 200
    )
    r_ip_429 = client.post(
        "/api/v1/predictions/what-if",
        headers={"Authorization": f"Bearer {tok3}"},
        json=payload,
    )
    assert r_ip_429.status_code == 429
    assert r_ip_429.json()["error"]["code"] == "demo_what_if_rate_limited"
    assert calls["count"] == 4

    # Denied-access audit event recorded without leaking tokens.
    rl_audit = (
        db.execute(select(AuditLog).where(AuditLog.action == "predictions.what_if_rate_limited"))
        .scalars()
        .all()
    )
    assert len(rl_audit) == 3
    assert all(a.outcome == "denied" and a.actor_user_id is None for a in rl_audit)

    # Normal user & admin remain unrestricted by demo what-if limits.
    _op, _op_s, op_tok = authenticate_user(
        db, email="op@example.com", password="OperatorStrong!123", settings=settings
    )
    _adm, _adm_s, adm_tok = authenticate_user(
        db, email="admin@example.com", password="AdminStrong!123", settings=settings
    )
    for tok in (op_tok, op_tok, op_tok, adm_tok):
        assert (
            client.post(
                "/api/v1/predictions/what-if",
                headers={"Authorization": f"Bearer {tok}"},
                json=payload,
            ).status_code
            == 200
        )


def test_demo_conversation_reset_rate_limit_isolation_and_normal_user_unaffected(
    demo_env, monkeypatch
) -> None:
    _client, db, _s, _a, _sess, _app = demo_env

    def _override_db():
        yield db

    settings = _make_settings(demo_reset_rate_limit_per_min=2)
    app = create_app(settings=settings)
    app.dependency_overrides[get_db] = _override_db
    client = TestClient(app)

    current_ip = {"value": "203.0.113.10"}
    monkeypatch.setattr(
        "backend.app.api.v1.assistant.get_client_ip",
        lambda _req: current_ip["value"],
    )

    reset_calls = {"count": 0}
    orig_reset = conversation_store.reset_conversation

    def _spy_reset(*args, **kwargs):
        reset_calls["count"] += 1
        return orig_reset(*args, **kwargs)

    monkeypatch.setattr(conversation_store, "reset_conversation", _spy_reset)

    conv_id = uuid4().hex
    tok1, _ = _create_demo_token(client)
    tok2, _ = _create_demo_token(client)
    tok3, _ = _create_demo_token(client)

    # Session 1 on IP .10 hits its 2/min limit.
    assert (
        client.post(
            f"/api/v1/assistant/conversations/{conv_id}/reset",
            headers={"Authorization": f"Bearer {tok1}"},
        ).status_code
        == 200
    )
    assert (
        client.post(
            f"/api/v1/assistant/conversations/{conv_id}/reset",
            headers={"Authorization": f"Bearer {tok1}"},
        ).status_code
        == 200
    )
    r_sid_429 = client.post(
        f"/api/v1/assistant/conversations/{conv_id}/reset",
        headers={"Authorization": f"Bearer {tok1}"},
    )
    assert r_sid_429.status_code == 429
    assert r_sid_429.json()["error"]["code"] == "demo_reset_rate_limited"
    assert reset_calls["count"] == 2

    # Same session 1 from a different IP (.20) is still blocked by per-session limit.
    current_ip["value"] = "203.0.113.20"
    assert (
        client.post(
            f"/api/v1/assistant/conversations/{conv_id}/reset",
            headers={"Authorization": f"Bearer {tok1}"},
        ).status_code
        == 429
    )
    assert reset_calls["count"] == 2

    # Session 2 on IP .20 succeeds; session 3 shares IP .20 cap.
    assert (
        client.post(
            f"/api/v1/assistant/conversations/{conv_id}/reset",
            headers={"Authorization": f"Bearer {tok2}"},
        ).status_code
        == 200
    )
    assert (
        client.post(
            f"/api/v1/assistant/conversations/{conv_id}/reset",
            headers={"Authorization": f"Bearer {tok3}"},
        ).status_code
        == 200
    )
    r_ip_429 = client.post(
        f"/api/v1/assistant/conversations/{conv_id}/reset",
        headers={"Authorization": f"Bearer {tok3}"},
    )
    assert r_ip_429.status_code == 429
    assert r_ip_429.json()["error"]["code"] == "demo_reset_rate_limited"
    assert reset_calls["count"] == 4

    rl_audits = (
        db.execute(select(AuditLog).where(AuditLog.action == "assistant.reset_rate_limited"))
        .scalars()
        .all()
    )
    assert len(rl_audits) == 3
    assert all(a.outcome == "denied" and a.actor_user_id is None for a in rl_audits)

    # Normal user & admin remain unrestricted by demo reset limits.
    _op, _op_s, op_tok = authenticate_user(
        db, email="op@example.com", password="OperatorStrong!123", settings=settings
    )
    _adm, _adm_s, adm_tok = authenticate_user(
        db, email="admin@example.com", password="AdminStrong!123", settings=settings
    )
    for tok in (op_tok, op_tok, op_tok, adm_tok):
        assert (
            client.post(
                f"/api/v1/assistant/conversations/{conv_id}/reset",
                headers={"Authorization": f"Bearer {tok}"},
            ).status_code
            == 200
        )
