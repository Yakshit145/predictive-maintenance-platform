"""ASGI integration test driving SimulatorWorker directly against Phase 4 FastAPI backend."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pandas as pd
from sqlalchemy.orm import sessionmaker

from backend.app.core.config import Settings
from backend.app.db.base import Base
from backend.app.db.seed import _upsert_model_version, seed_machines
from backend.app.db.session import create_db_engine, get_db
from backend.app.main import create_app
from backend.app.services.model_loader import ModelManager
from simulator.app.api_client import SimulatorApiClient
from simulator.app.config import SimulatorSettings
from simulator.app.dataset_reader import load_trajectory_dataset
from simulator.app.worker import SimulatorWorker
from tests.integration.conftest import resolve_test_artifacts, sample_sensor_payload


def test_simulator_worker_end_to_end_with_fastapi_and_frozen_models(tmp_path: Path) -> None:
    artifacts_dir, rul_dir, anom_dir = resolve_test_artifacts(tmp_path)

    # Synthetic 2-engine validated CSV (no NASA download required)
    rows = []
    for eid in (1, 2):
        for cyc in range(1, 4):
            p = sample_sensor_payload(cyc, spike=(eid == 2 and cyc >= 2))
            rows.append(
                {
                    "subset": "FD001",
                    "engine_id": eid,
                    "cycle": cyc,
                    "op_setting_1": p["op_setting_1"],
                    "op_setting_2": p["op_setting_2"],
                    "op_setting_3": p["op_setting_3"],
                    **p["sensors"],
                }
            )
    csv_path = tmp_path / "sim_e2e.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    dataset = load_trajectory_dataset(csv_path, expected_subset="FD001", expected_engine_count=2)

    db_url = f"sqlite:///{tmp_path / 'sim_e2e.db'}"
    engine = create_db_engine(db_url)
    Base.metadata.create_all(engine)
    session_local = sessionmaker(
        bind=engine, autoflush=False, autocommit=False, expire_on_commit=False
    )

    backend_settings = Settings(
        _env_file=None,
        database_url=db_url,
        artifacts_dir=artifacts_dir,
        active_rul_version="rul-FD001-v1",
        active_anomaly_version="anom-FD001-v1",
        load_models_on_startup=False,
        auth_enabled=False,
    )
    manager = ModelManager()
    manager.load_from_settings(backend_settings)

    with session_local() as db:
        seed_machines(db, {1: 3, 2: 3}, subset="FD001", default_interval_ms=100)
        _upsert_model_version(db, rul_dir, "FD001")
        _upsert_model_version(db, anom_dir, "FD001")
        db.commit()

    app = create_app(settings=backend_settings, model_manager=manager, init_db=False)

    def _override_db():
        with session_local() as db:
            yield db

    app.dependency_overrides[get_db] = _override_db

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://backend") as ctrl:
            # Start both engines
            s1 = (await ctrl.post("/api/v1/simulator/sessions/FD001-E001/start")).json()["session"]
            s2 = (await ctrl.post("/api/v1/simulator/sessions/FD001-E002/start")).json()["session"]

            sim_settings = SimulatorSettings(
                _env_file=None,
                backend_api_url="http://backend",
                sim_dataset_path=csv_path,
                sim_subset="FD001",
                sim_poll_interval_s=0.05,
                sim_max_concurrency=2,
                sim_max_retries=1,
            )
            sim_client = SimulatorApiClient("http://backend", transport=transport, max_retries=1)
            now = 0.0
            worker = SimulatorWorker(sim_settings, dataset, sim_client, clock=lambda: now)
            try:
                for _ in range(4):
                    await worker.poll_once()
                    worker.dispatch_due_ticks(now)
                    await worker.wait_for_in_flight()
                    now += 1.0

                # Both engines completed cleanly with real RUL + anomaly predictions!
                m1 = (await ctrl.get("/api/v1/machines/FD001-E001/state")).json()
                m2 = (await ctrl.get("/api/v1/machines/FD001-E002/state")).json()
                assert m1["session_status"] == "completed" and m1["current_cycle"] == 3
                assert m2["session_status"] == "completed" and m2["current_cycle"] == 3
                assert m1["latest_predicted_rul"] is not None
                assert m2["latest_anomaly_flag"] is True

                # Engine 2 had 2 consecutive anomalous cycles -> warning anomaly alert fired!
                alerts = (await ctrl.get("/api/v1/alerts?machine_code=FD001-E002")).json()["items"]
                assert any(
                    a["alert_type"] == "anomaly_detected" and a["severity"] == "warning"
                    for a in alerts
                )

                # Reset Engine 1 -> new UUID starts cleanly from cycle 1 without deleting s1 history
                reset = (
                    await ctrl.post(
                        "/api/v1/simulator/sessions/FD001-E001/reset", json={"auto_start": True}
                    )
                ).json()
                assert reset["new_session"]["id"] != s1["id"]
                await worker.poll_once()
                worker.dispatch_due_ticks(now + 1.0)
                await worker.wait_for_in_flight()

                old_hist = (
                    await ctrl.get(f"/api/v1/machines/FD001-E001/readings?session_id={s1['id']}")
                ).json()["items"]
                new_hist = (
                    await ctrl.get(
                        f"/api/v1/machines/FD001-E001/readings?session_id={reset['new_session']['id']}"
                    )
                ).json()["items"]
                assert len(old_hist) == 3
                assert len(new_hist) == 1
                assert s2["id"] != s1["id"]
            finally:
                await sim_client.aclose()

    asyncio.run(_run())
    engine.dispose()
