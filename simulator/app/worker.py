"""Async polling, scheduling, concurrency, retry, and recovery worker for the simulator."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Callable

from simulator.app.api_client import SimulatorApiClient, SimulatorApiError
from simulator.app.config import SimulatorSettings
from simulator.app.dataset_reader import TrajectoryDataset
from simulator.app.models import SessionRuntime, SessionSnapshot, WorkerStats

logger = logging.getLogger(__name__)


class SimulatorWorker:
    """Stateless multi-machine replay coordinator driven strictly by FastAPI session state."""

    def __init__(
        self,
        settings: SimulatorSettings,
        dataset: TrajectoryDataset,
        api_client: SimulatorApiClient,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._settings = settings
        self._dataset = dataset
        self._api = api_client
        self._clock = clock

        self._semaphore = asyncio.Semaphore(settings.sim_max_concurrency)
        self._runtimes: dict[str, SessionRuntime] = {}
        self._completed_sessions: set[str] = set()
        self._quarantined_sessions: set[str] = set()
        self._in_flight_tasks: set[asyncio.Task[None]] = set()
        self._poll_failures = 0
        self._next_poll_at = 0.0
        self._next_stats_log_at = 0.0
        self.stats = WorkerStats()

    @property
    def active_session_ids(self) -> set[str]:
        return set(self._runtimes.keys())

    @property
    def quarantined_session_ids(self) -> set[str]:
        return set(self._quarantined_sessions)

    def _quarantine(self, session_id: str, machine_code: str, reason: str, event: str) -> None:
        self._runtimes.pop(session_id, None)
        if session_id not in self._quarantined_sessions:
            self._quarantined_sessions.add(session_id)
            self.stats.sessions_quarantined += 1
            self.stats.quarantined_reasons[session_id] = reason
            logger.error(
                "Quarantined simulator session: %s",
                reason,
                extra={
                    "event": event,
                    "session_id": session_id,
                    "machine_code": machine_code,
                    "error_code": event,
                },
            )

    def reconcile_snapshots(self, snapshots: list[SessionSnapshot], now: float) -> None:
        """Reconcile desired running sessions from FastAPI against local runtime schedule."""
        running_by_id = {snap.session_id: snap for snap in snapshots if snap.status == "running"}

        # Drop sessions that are no longer running (paused/idle/completed/superseded by reset).
        for existing_id in list(self._runtimes.keys()):
            if existing_id not in running_by_id:
                removed = self._runtimes.pop(existing_id)
                logger.info(
                    "Session removed from active schedule",
                    extra={
                        "event": "session_removed",
                        "session_id": existing_id,
                        "machine_code": removed.machine_code,
                        "cycle": removed.confirmed_cycle,
                    },
                )

        for sid, snap in running_by_id.items():
            if sid in self._quarantined_sessions or sid in self._completed_sessions:
                continue

            # Refinement #2: strictly validate source_engine_id <-> dataset <-> machine_code.
            mapping_error = self._dataset.validate_mapping(
                machine_code=snap.machine_code,
                source_engine_id=snap.source_engine_id,
                session_max_cycle=snap.max_available_cycle,
            )
            if mapping_error is not None:
                self._quarantine(sid, snap.machine_code, mapping_error, "invalid_session_mapping")
                continue

            if snap.current_cycle >= snap.max_available_cycle:
                self._runtimes.pop(sid, None)
                self._completed_sessions.add(sid)
                self.stats.sessions_completed += 1
                logger.info(
                    "Session already at end of historical trajectory",
                    extra={
                        "event": "session_completed",
                        "session_id": sid,
                        "machine_code": snap.machine_code,
                        "cycle": snap.current_cycle,
                    },
                )
                continue

            existing = self._runtimes.get(sid)
            if existing is None:
                self._runtimes[sid] = SessionRuntime(
                    session_id=sid,
                    machine_code=snap.machine_code,
                    source_engine_id=snap.source_engine_id,
                    confirmed_cycle=snap.current_cycle,
                    max_available_cycle=snap.max_available_cycle,
                    interval_ms=snap.interval_ms,
                    next_due_at=now,
                )
                logger.info(
                    "Scheduled running session",
                    extra={
                        "event": "session_scheduled",
                        "session_id": sid,
                        "machine_code": snap.machine_code,
                        "source_engine_id": snap.source_engine_id,
                        "cycle": snap.current_cycle,
                    },
                )
                continue

            # Refinement #4: detect unexpected backward cycle movement for an existing session UUID.
            if snap.current_cycle < existing.confirmed_cycle:
                self.stats.consistency_errors += 1
                self._quarantine(
                    sid,
                    snap.machine_code,
                    (
                        f"Backend current_cycle ({snap.current_cycle}) moved backward from "
                        f"confirmed_cycle ({existing.confirmed_cycle}) for session {sid}"
                    ),
                    "session_cycle_regression",
                )
                continue

            # Advance forward if backend already has newer accepted cycle (e.g., after resync).
            if snap.current_cycle > existing.confirmed_cycle:
                existing.confirmed_cycle = snap.current_cycle
            existing.needs_resync = False

            # Apply live speed update immediately without resetting cycle position.
            if snap.interval_ms != existing.interval_ms:
                existing.interval_ms = snap.interval_ms
                existing.next_due_at = min(existing.next_due_at, now + existing.interval_seconds)

    async def poll_once(self) -> bool:
        """Fetch active sessions and reconcile. Returns True on success, False on poll failure."""
        now = self._clock()
        try:
            snapshots = await self._api.fetch_active_sessions()
        except SimulatorApiError as exc:
            self._poll_failures += 1
            self.stats.polls_failed += 1
            delay = min(
                self._settings.sim_backoff_max_s,
                self._settings.sim_backoff_base_s * (2 ** min(self._poll_failures, 6)),
            )
            self._next_poll_at = now + delay
            logger.warning(
                "Failed to poll active sessions: %s",
                exc,
                extra={"event": "poll_failed"},
            )
            return False

        self._poll_failures = 0
        self.stats.polls_ok += 1
        self._write_heartbeat()
        self.reconcile_snapshots(snapshots, now=self._clock())
        self._next_poll_at = self._clock() + self._settings.sim_poll_interval_s
        return True

    async def _submit_session_tick(self, runtime: SessionRuntime) -> None:
        next_cycle = runtime.confirmed_cycle + 1
        obs = self._dataset.get_observation(runtime.source_engine_id, next_cycle)
        if obs is None:
            self._quarantine(
                runtime.session_id,
                runtime.machine_code,
                f"Missing observation (engine_id={runtime.source_engine_id}, cycle={next_cycle})",
                "missing_observation",
            )
            return

        payload = obs.to_ingest_payload(
            machine_code=runtime.machine_code,
            session_id=runtime.session_id,
        )

        def _on_retry() -> None:
            self.stats.ticks_retried += 1

        start = self._clock()
        try:
            async with self._semaphore:
                result = await self._api.submit_reading(payload, on_retry=_on_retry)
        except Exception as exc:
            # Guard against unexpected exceptions isolating failure to this session only.
            runtime.needs_resync = True
            runtime.consecutive_transient_failures += 1
            delay = min(
                self._settings.sim_backoff_max_s,
                self._settings.sim_backoff_base_s
                * (2 ** min(runtime.consecutive_transient_failures, 6)),
            )
            runtime.next_due_at = self._clock() + delay
            self._next_poll_at = min(self._next_poll_at, self._clock())
            self.stats.ticks_transient_failed += 1
            logger.exception(
                "Unexpected error submitting tick: %s",
                exc,
                extra={
                    "event": "tick_unexpected_error",
                    "session_id": runtime.session_id,
                    "machine_code": runtime.machine_code,
                    "cycle": next_cycle,
                },
            )
            return
        finally:
            runtime.in_flight = False

        # If session was removed/quarantined while tick was in flight, discard result safely.
        if self._runtimes.get(runtime.session_id) is not runtime:
            return

        duration_ms = round((self._clock() - start) * 1000.0, 2)
        now = self._clock()

        if result.kind == "accepted":
            runtime.confirmed_cycle = next_cycle
            runtime.consecutive_transient_failures = 0
            runtime.needs_resync = False
            self.stats.ticks_accepted += 1
            logger.info(
                "Submitted sensor reading",
                extra={
                    "event": "tick_accepted",
                    "request_id": result.request_id,
                    "session_id": runtime.session_id,
                    "machine_code": runtime.machine_code,
                    "cycle": next_cycle,
                    "status_code": result.status_code,
                    "duration_ms": duration_ms,
                },
            )
            if (
                result.session_status == "completed"
                or runtime.confirmed_cycle >= runtime.max_available_cycle
            ):
                self._runtimes.pop(runtime.session_id, None)
                self._completed_sessions.add(runtime.session_id)
                self.stats.sessions_completed += 1
                logger.info(
                    "Session completed available historical trajectory",
                    extra={
                        "event": "session_completed",
                        "session_id": runtime.session_id,
                        "machine_code": runtime.machine_code,
                        "cycle": runtime.confirmed_cycle,
                    },
                )
            else:
                runtime.next_due_at = now + runtime.interval_seconds
            return

        if result.kind == "resync_required":
            # Refinement #1: NEVER assume submitted cycle was committed; reconcile via backend!
            runtime.needs_resync = True
            self._next_poll_at = min(self._next_poll_at, now)
            self.stats.conflicts_resynced += 1
            logger.warning(
                "Conflict requires backend cycle reconciliation: %s",
                result.message,
                extra={
                    "event": "tick_resync_required",
                    "request_id": result.request_id,
                    "session_id": runtime.session_id,
                    "machine_code": runtime.machine_code,
                    "cycle": next_cycle,
                    "status_code": result.status_code,
                    "error_code": result.error_code,
                },
            )
            return

        if result.kind == "session_not_running":
            self._runtimes.pop(runtime.session_id, None)
            self._next_poll_at = min(self._next_poll_at, now)
            logger.info(
                "Session no longer running; dropped stale tick",
                extra={
                    "event": "tick_dropped_not_running",
                    "request_id": result.request_id,
                    "session_id": runtime.session_id,
                    "machine_code": runtime.machine_code,
                    "cycle": next_cycle,
                },
            )
            return

        if result.kind == "transient_failed":
            # Uncertain outcome after retries -> mark needs_resync and back off this session only.
            runtime.needs_resync = True
            runtime.consecutive_transient_failures += 1
            delay = min(
                self._settings.sim_backoff_max_s,
                self._settings.sim_backoff_base_s
                * (2 ** min(runtime.consecutive_transient_failures, 6)),
            )
            runtime.next_due_at = now + delay
            self._next_poll_at = min(self._next_poll_at, now + min(delay, 1.0))
            self.stats.ticks_transient_failed += 1
            logger.warning(
                "Transient submission failure; holding cycle %d pending reconciliation: %s",
                next_cycle,
                result.message,
                extra={
                    "event": "tick_transient_failed",
                    "request_id": result.request_id,
                    "session_id": runtime.session_id,
                    "machine_code": runtime.machine_code,
                    "cycle": next_cycle,
                    "status_code": result.status_code,
                    "error_code": result.error_code,
                },
            )
            return

        # Permanent 4xx / mismatch error -> quarantine strictly this session.
        self._quarantine(
            runtime.session_id,
            runtime.machine_code,
            f"HTTP {result.status_code} ({result.error_code}): {result.message}",
            result.error_code or "permanent_api_error",
        )

    def dispatch_due_ticks(self, now: float) -> list[asyncio.Task[None]]:
        """Spawn isolated async tick tasks for due running sessions."""
        spawned: list[asyncio.Task[None]] = []
        for runtime in list(self._runtimes.values()):
            if runtime.in_flight or runtime.needs_resync:
                continue
            if runtime.next_due_at <= now:
                runtime.in_flight = True
                task = asyncio.create_task(self._submit_session_tick(runtime))
                self._in_flight_tasks.add(task)
                task.add_done_callback(self._in_flight_tasks.discard)
                spawned.append(task)
        return spawned

    def _write_heartbeat(self) -> None:
        heartbeat_path = self._settings.sim_heartbeat_path
        if heartbeat_path is None:
            return
        try:
            heartbeat_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = heartbeat_path.with_suffix(f"{heartbeat_path.suffix}.tmp")
            tmp_path.write_text(f"{time.time():.3f}\n", encoding="utf-8")
            tmp_path.replace(heartbeat_path)
        except OSError as exc:
            logger.warning(
                "Failed to write simulator heartbeat file: %s",
                exc,
                extra={"event": "heartbeat_write_failed"},
            )

    def _compute_sleep_timeout(self, now: float) -> float:
        deadlines = [self._next_poll_at]
        for runtime in self._runtimes.values():
            if not runtime.in_flight and not runtime.needs_resync:
                deadlines.append(runtime.next_due_at)
        return max(0.01, min(deadlines) - now)

    async def wait_for_in_flight(self, timeout_s: float | None = None) -> None:
        if not self._in_flight_tasks:
            return
        tasks = list(self._in_flight_tasks)
        if timeout_s is None:
            await asyncio.gather(*tasks, return_exceptions=True)
            return
        _done, pending = await asyncio.wait(tasks, timeout=timeout_s)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    async def run(self, stop_event: asyncio.Event) -> None:
        """Main event loop until stop_event is set (zero busy waiting)."""
        now = self._clock()
        self._next_poll_at = now
        self._next_stats_log_at = now + self._settings.sim_stats_log_interval_s
        logger.info(
            "Simulator worker started",
            extra={
                "event": "simulator_started",
                "stats": {
                    "loaded_engines": self._dataset.engine_count,
                    "loaded_rows": self._dataset.row_count,
                    "subset": self._dataset.subset,
                },
            },
        )

        try:
            while not stop_event.is_set():
                now = self._clock()
                if now >= self._next_poll_at:
                    await self.poll_once()
                    now = self._clock()

                self.dispatch_due_ticks(now)

                if now >= self._next_stats_log_at:
                    logger.info(
                        "Simulator worker heartbeat",
                        extra={
                            "event": "simulator_stats",
                            "stats": self.stats.to_log_dict(len(self._runtimes)),
                        },
                    )
                    self._next_stats_log_at = now + self._settings.sim_stats_log_interval_s

                timeout = self._compute_sleep_timeout(self._clock())
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(stop_event.wait(), timeout=timeout)
        finally:
            await self.wait_for_in_flight(timeout_s=self._settings.sim_shutdown_grace_s)
            logger.info(
                "Simulator worker stopped gracefully",
                extra={
                    "event": "simulator_stopped",
                    "stats": self.stats.to_log_dict(len(self._runtimes)),
                },
            )
