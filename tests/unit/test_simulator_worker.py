"""Unit tests for SimulatorWorker scheduling, reconciliation, concurrency, and recovery."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from simulator.app.api_client import SimulatorApiClient
from simulator.app.config import SimulatorSettings
from simulator.app.dataset_reader import SENSOR_COLS, load_trajectory_dataset
from simulator.app.models import SessionSnapshot
from simulator.app.worker import SimulatorWorker


def _make_dataset(tmp_path: Path, engines: dict[int, int]):
    rows = []
    for eid, max_c in engines.items():
        for cyc in range(1, max_c + 1):
            row: dict[str, Any] = {
                "engine_id": eid,
                "cycle": cyc,
                "op_setting_1": 0.0,
                "op_setting_2": 0.0,
                "op_setting_3": 100.0,
            }
            for idx, col in enumerate(SENSOR_COLS, start=1):
                row[col] = float(idx + cyc * 0.1)
            rows.append(row)
    csv_path = tmp_path / "test.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return load_trajectory_dataset(csv_path, expected_subset="FD001")


def _make_settings(tmp_path: Path, max_concurrency: int = 4) -> SimulatorSettings:
    return SimulatorSettings(
        _env_file=None,
        backend_api_url="http://test",
        sim_dataset_path=tmp_path / "test.csv",
        sim_subset="FD001",
        sim_poll_interval_s=0.05,
        sim_max_concurrency=max_concurrency,
        sim_max_retries=1,
        sim_backoff_base_s=0.01,
        sim_backoff_max_s=0.1,
    )


def test_worker_filters_running_replays_concurrently_and_stops_at_end(tmp_path: Path) -> None:
    ds = _make_dataset(tmp_path, {1: 2, 2: 3, 3: 2})
    settings = _make_settings(tmp_path)

    state: dict[str, dict[str, Any]] = {
        "s1": {
            "id": "s1",
            "machine_code": "FD001-E001",
            "source_engine_id": 1,
            "status": "running",
            "current_cycle": 0,
            "max_available_cycle": 2,
            "interval_ms": 100,
        },
        "s2": {
            "id": "s2",
            "machine_code": "FD001-E002",
            "source_engine_id": 2,
            "status": "running",
            "current_cycle": 0,
            "max_available_cycle": 3,
            "interval_ms": 100,
        },
        "s3": {
            "id": "s3",
            "machine_code": "FD001-E003",
            "source_engine_id": 3,
            "status": "paused",
            "current_cycle": 0,
            "max_available_cycle": 2,
            "interval_ms": 100,
        },
    }
    accepted: list[tuple[str, int]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/simulator/sessions/active":
            return httpx.Response(200, json={"items": list(state.values())})
        body = json.loads(request.content.decode("utf-8"))
        sid = body["session_id"]
        cyc = body["cycle"]
        s = state[sid]
        assert cyc == s["current_cycle"] + 1
        s["current_cycle"] = cyc
        accepted.append((sid, cyc))
        if cyc >= s["max_available_cycle"]:
            s["status"] = "completed"
        return httpx.Response(201, json={"session_status": s["status"]})

    async def _run() -> None:
        client = SimulatorApiClient(
            "http://test", transport=httpx.MockTransport(handler), max_retries=0
        )
        now = 0.0
        worker = SimulatorWorker(settings, ds, client, clock=lambda: now)
        try:
            await worker.poll_once()
            assert worker.active_session_ids == {"s1", "s2"}  # s3 paused ignored!

            for _ in range(4):
                tasks = worker.dispatch_due_ticks(now)
                if tasks:
                    await worker.wait_for_in_flight()
                now += 1.0
                await worker.poll_once()

            assert [c for s, c in accepted if s == "s1"] == [1, 2]
            assert [c for s, c in accepted if s == "s2"] == [1, 2, 3]
            assert [c for s, c in accepted if s == "s3"] == []
            assert worker.active_session_ids == set()
            assert worker.stats.sessions_completed == 2
        finally:
            await client.aclose()

    asyncio.run(_run())


def test_duplicate_cycle_reconciles_from_backend_without_assuming_commit(tmp_path: Path) -> None:
    ds = _make_dataset(tmp_path, {1: 4})
    settings = _make_settings(tmp_path)

    # First POST for cycle 1 returns 409 duplicate_cycle while backend reports current_cycle=0!
    # Worker MUST reconcile to backend's actual current_cycle (0), NOT assume cycle 1 committed!
    backend_current = 0
    post_cycles: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal backend_current
        if request.url.path == "/api/v1/simulator/sessions/active":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": "s1",
                            "machine_code": "FD001-E001",
                            "source_engine_id": 1,
                            "status": "running",
                            "current_cycle": backend_current,
                            "max_available_cycle": 4,
                            "interval_ms": 100,
                        }
                    ]
                },
            )
        body = json.loads(request.content.decode("utf-8"))
        cyc = body["cycle"]
        post_cycles.append(cyc)
        if len(post_cycles) == 1:
            # Simulate ambiguous conflict while backend says still at cycle 0
            return httpx.Response(
                409,
                json={"error": {"code": "duplicate_cycle", "message": "dup"}},
            )
        backend_current = cyc
        return httpx.Response(201, json={"session_status": "running"})

    async def _run() -> None:
        client = SimulatorApiClient(
            "http://test", transport=httpx.MockTransport(handler), max_retries=0
        )
        now = 0.0
        worker = SimulatorWorker(settings, ds, client, clock=lambda: now)
        try:
            await worker.poll_once()
            worker.dispatch_due_ticks(now)
            await worker.wait_for_in_flight()

            # Must be paused for resync, NOT incremented to 1!
            assert worker._runtimes["s1"].confirmed_cycle == 0
            assert worker._runtimes["s1"].needs_resync is True
            assert worker.dispatch_due_ticks(now + 5.0) == []

            # Reconcile poll reports backend is truly at cycle 0 -> retries cycle 1 safely!
            await worker.poll_once()
            assert worker._runtimes["s1"].confirmed_cycle == 0
            assert worker._runtimes["s1"].needs_resync is False

            worker.dispatch_due_ticks(now + 5.0)
            await worker.wait_for_in_flight()
            assert post_cycles == [1, 1]
            assert worker._runtimes["s1"].confirmed_cycle == 1
        finally:
            await client.aclose()

    asyncio.run(_run())


def test_backward_cycle_regression_quarantines_existing_session_but_reset_uuid_starts_fresh(
    tmp_path: Path,
) -> None:
    ds = _make_dataset(tmp_path, {1: 5})
    settings = _make_settings(tmp_path)

    async def _run() -> None:
        client = SimulatorApiClient("http://test")
        worker = SimulatorWorker(settings, ds, client, clock=lambda: 0.0)
        try:
            # Schedule session s1 at cycle 3
            worker.reconcile_snapshots(
                [SessionSnapshot("s1", "FD001-E001", 1, "running", 3, 5, 100)], now=0.0
            )
            assert "s1" in worker.active_session_ids

            # Refinement #4: unexpected backward movement on SAME session UUID s1 -> quarantine!
            worker.reconcile_snapshots(
                [SessionSnapshot("s1", "FD001-E001", 1, "running", 1, 5, 100)], now=1.0
            )
            assert "s1" not in worker.active_session_ids
            assert "s1" in worker.quarantined_session_ids
            assert worker.stats.consistency_errors == 1

            # Reset creates NEW session UUID s2 at cycle 0 -> accepted cleanly!
            worker.reconcile_snapshots(
                [SessionSnapshot("s2", "FD001-E001", 1, "running", 0, 5, 100)], now=2.0
            )
            assert "s2" in worker.active_session_ids
            assert worker._runtimes["s2"].confirmed_cycle == 0
        finally:
            await client.aclose()

    asyncio.run(_run())


def test_restart_recovery_resumes_from_backend_current_cycle(tmp_path: Path) -> None:
    ds = _make_dataset(tmp_path, {1: 4})
    settings = _make_settings(tmp_path)
    submitted: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/simulator/sessions/active":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": "s1",
                            "machine_code": "FD001-E001",
                            "source_engine_id": 1,
                            "status": "running",
                            "current_cycle": 2,  # Pretend prior process died after cycle 2
                            "max_available_cycle": 4,
                            "interval_ms": 100,
                        }
                    ]
                },
            )
        body = json.loads(request.content.decode("utf-8"))
        submitted.append(body["cycle"])
        return httpx.Response(201, json={"session_status": "running"})

    async def _run() -> None:
        client = SimulatorApiClient("http://test", transport=httpx.MockTransport(handler))
        worker = SimulatorWorker(settings, ds, client, clock=lambda: 0.0)
        try:
            await worker.poll_once()
            worker.dispatch_due_ticks(0.0)
            await worker.wait_for_in_flight()
            assert submitted == [3]
        finally:
            await client.aclose()

    asyncio.run(_run())


def test_invalid_mapping_or_422_quarantines_only_failing_machine(tmp_path: Path) -> None:
    ds = _make_dataset(tmp_path, {1: 3, 2: 3})
    settings = _make_settings(tmp_path)
    accepted_codes: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/simulator/sessions/active":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": "bad_map",
                            "machine_code": "FD001-E002",
                            "source_engine_id": 1,
                            "status": "running",
                            "current_cycle": 0,
                            "max_available_cycle": 3,
                            "interval_ms": 100,
                        },
                        {
                            "id": "bad_422",
                            "machine_code": "FD001-E002",
                            "source_engine_id": 2,
                            "status": "running",
                            "current_cycle": 0,
                            "max_available_cycle": 3,
                            "interval_ms": 100,
                        },
                        {
                            "id": "good_s1",
                            "machine_code": "FD001-E001",
                            "source_engine_id": 1,
                            "status": "running",
                            "current_cycle": 0,
                            "max_available_cycle": 3,
                            "interval_ms": 100,
                        },
                    ]
                },
            )
        body = json.loads(request.content.decode("utf-8"))
        if body["session_id"] == "bad_422":
            return httpx.Response(422, json={"error": {"code": "bad_payload", "message": "nope"}})
        accepted_codes.append(body["machine_code"])
        return httpx.Response(201, json={"session_status": "running"})

    async def _run() -> None:
        client = SimulatorApiClient(
            "http://test", transport=httpx.MockTransport(handler), max_retries=0
        )
        worker = SimulatorWorker(settings, ds, client, clock=lambda: 0.0)
        try:
            await worker.poll_once()
            assert "bad_map" in worker.quarantined_session_ids
            worker.dispatch_due_ticks(0.0)
            await worker.wait_for_in_flight()
            assert "bad_422" in worker.quarantined_session_ids
            assert accepted_codes == ["FD001-E001"]
            assert worker.active_session_ids == {"good_s1"}
        finally:
            await client.aclose()

    asyncio.run(_run())
