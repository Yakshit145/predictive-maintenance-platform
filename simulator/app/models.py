"""Typed dataclasses for simulator sessions, runtime scheduling, outcomes, and stats."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

SubmissionOutcomeKind = Literal[
    "accepted",
    "resync_required",
    "session_not_running",
    "transient_failed",
    "permanent_failed",
]


@dataclass(frozen=True)
class SessionSnapshot:
    """Backend session state retrieved from GET /api/v1/simulator/sessions/active."""

    session_id: str
    machine_code: str
    source_engine_id: int
    status: str
    current_cycle: int
    max_available_cycle: int
    interval_ms: int


@dataclass
class SessionRuntime:
    """In-memory scheduler state for one active running session UUID."""

    session_id: str
    machine_code: str
    source_engine_id: int
    confirmed_cycle: int
    max_available_cycle: int
    interval_ms: int
    next_due_at: float
    in_flight: bool = False
    needs_resync: bool = False
    consecutive_transient_failures: int = 0

    @property
    def interval_seconds(self) -> float:
        return self.interval_ms / 1000.0


@dataclass(frozen=True)
class SubmissionResult:
    """Classified outcome of POST /api/v1/sensor-readings."""

    kind: SubmissionOutcomeKind
    status_code: int | None = None
    error_code: str | None = None
    message: str | None = None
    session_status: str | None = None
    request_id: str | None = None
    attempts: int = 1


@dataclass
class WorkerStats:
    """Lightweight operational counters logged periodically."""

    polls_ok: int = 0
    polls_failed: int = 0
    ticks_accepted: int = 0
    ticks_retried: int = 0
    ticks_transient_failed: int = 0
    conflicts_resynced: int = 0
    consistency_errors: int = 0
    sessions_completed: int = 0
    sessions_quarantined: int = 0
    quarantined_reasons: dict[str, str] = field(default_factory=dict)

    def to_log_dict(self, active_running_count: int) -> dict[str, int]:
        return {
            "active_running_sessions": active_running_count,
            "polls_ok": self.polls_ok,
            "polls_failed": self.polls_failed,
            "ticks_accepted": self.ticks_accepted,
            "ticks_retried": self.ticks_retried,
            "ticks_transient_failed": self.ticks_transient_failed,
            "conflicts_resynced": self.conflicts_resynced,
            "consistency_errors": self.consistency_errors,
            "sessions_completed": self.sessions_completed,
            "sessions_quarantined": self.sessions_quarantined,
        }
