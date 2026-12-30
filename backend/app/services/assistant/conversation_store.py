"""Thread-safe bounded in-memory conversation store (Phase E5.4.2 — single Uvicorn worker).

Guarantees:
- Strictly keyed by (owner_key, conversation_id); owner_key is ALWAYS server-derived:
    * Authenticated user:   f"user:{user.id}"
    * Dev anonymous only:   f"dev_anon:{client_ip or 'local'}" (only when AUTH_ENABLED=false)
- Per-conversation non-blocking busy tracking (`_inflight` set) prevents simultaneous turns on
  the same (owner_key, conversation_id) without EVER holding the global lock during LLM calls.
- Optimistic `expected_version` check makes every commit atomic and prevents stale overwrites.
- `_reset_while_inflight` set (bounded strictly by active requests, cleaned in `finally`) stops
  an in-flight chat from resurrecting a conversation that was reset mid-request.
- Bounded TTL cleanup, per-user cap, global cap, max turns, max history chars & message length.
- Never stores API keys, Bearer tokens, passwords, raw tool JSON, or actual_rul.
- Process restart clears all in-memory conversations; multi-worker setups need a shared DB store.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Literal
from uuid import uuid4

from backend.app.services.assistant.providers import redact_secrets

MAX_STORED_MESSAGE_CHARS = 800
_CLEANUP_SCAN_BATCH = 64


@dataclass(frozen=True)
class ConversationTurn:
    role: Literal["user", "assistant"]
    content: str
    machine_code: str | None = None


@dataclass(frozen=True)
class ConversationSnapshot:
    owner_key: str
    conversation_id: str
    turns: tuple[ConversationTurn, ...]
    last_machine_code: str | None
    last_session_id: str | None
    version: int
    context_expired_or_missing: bool


@dataclass(frozen=True)
class CommitResult:
    committed: bool
    version: int | None
    reason: str | None = None


@dataclass
class _ConversationRecord:
    owner_key: str
    conversation_id: str
    turns: list[ConversationTurn] = field(default_factory=list)
    last_machine_code: str | None = None
    last_session_id: str | None = None
    last_accessed_mono: float = 0.0
    version: int = 0


def derive_owner_key(
    *,
    user_id: int | None,
    auth_enabled: bool,
    client_ip: str | None,
    demo_session_id: str | None = None,
) -> str:
    """Derive isolated conversation owner key strictly on the server."""
    if demo_session_id:
        safe_sid = demo_session_id.strip()[:64]
        if safe_sid:
            return f"demo:{safe_sid}"
    if user_id is not None and user_id > 0:
        return f"user:{int(user_id)}"
    if not auth_enabled:
        safe_ip = (client_ip or "local").strip()[:64] or "local"
        return f"dev_anon:{safe_ip}"
    raise ValueError("Authenticated user_id is required when AUTH_ENABLED=true.")


def _truncate_and_scrub(text: str, *, secret: str | None = None) -> str:
    return redact_secrets(text, secret, max_len=MAX_STORED_MESSAGE_CHARS)


def _trim_history(
    turns: list[ConversationTurn],
    *,
    max_turns: int,
    max_history_chars: int,
) -> list[ConversationTurn]:
    """Keep chronological tail respecting both turn-pair count (2*max_turns) and char budget."""
    max_messages = max(2, int(max_turns) * 2)
    trimmed = list(turns[-max_messages:])
    while trimmed and sum(len(t.content) for t in trimmed) > max_history_chars:
        trimmed.pop(0)
    return trimmed


class InMemoryConversationStore:
    """Thread-safe LRU + TTL store with per-conversation busy guard and versioned commits."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # OrderedDict keyed by (owner_key, conversation_id), LRU order (oldest first).
        self._entries: OrderedDict[tuple[str, str], _ConversationRecord] = OrderedDict()
        # Bounded strictly by active concurrent turns; cleaned deterministically in `finally`.
        self._inflight: set[tuple[str, str]] = set()
        self._reset_while_inflight: set[tuple[str, str]] = set()

    def _evict_expired_locked(self, now: float, ttl_s: int) -> None:
        """Bounded lazy cleanup removing expired entries starting from oldest LRU items."""
        cutoff = now - float(ttl_s)
        expired_keys: list[tuple[str, str]] = []
        for checked, (key, rec) in enumerate(self._entries.items(), start=1):
            if rec.last_accessed_mono <= cutoff:
                expired_keys.append(key)
            if checked >= _CLEANUP_SCAN_BATCH and rec.last_accessed_mono > cutoff:
                break
        for key in expired_keys:
            self._entries.pop(key, None)

    def _enforce_caps_locked(
        self,
        owner_key: str,
        *,
        max_per_user: int,
        max_total: int,
    ) -> None:
        owner_keys = [k for k in self._entries if k[0] == owner_key]
        while len(owner_keys) > max_per_user:
            victim = owner_keys.pop(0)
            self._entries.pop(victim, None)
        while len(self._entries) > max_total:
            self._entries.popitem(last=False)

    def try_begin_turn(self, *, owner_key: str, conversation_id: str) -> bool:
        """Atomically mark (owner_key, conversation_id) busy; False if already active."""
        key = (owner_key, conversation_id)
        with self._lock:
            if key in self._inflight:
                return False
            self._inflight.add(key)
            return True

    def end_turn(self, *, owner_key: str, conversation_id: str) -> None:
        """Always clear busy and reset-tombstone flags for (owner_key, conversation_id)."""
        key = (owner_key, conversation_id)
        with self._lock:
            self._inflight.discard(key)
            self._reset_while_inflight.discard(key)

    @contextmanager
    def acquire_conversation(self, *, owner_key: str, conversation_id: str) -> Iterator[bool]:
        """Non-blocking per-conversation guard releasing reliably even on exceptions."""
        acquired = self.try_begin_turn(owner_key=owner_key, conversation_id=conversation_id)
        try:
            yield acquired
        finally:
            if acquired:
                self.end_turn(owner_key=owner_key, conversation_id=conversation_id)

    def load_snapshot(
        self,
        *,
        owner_key: str,
        requested_conversation_id: str | None,
        ttl_s: int,
    ) -> ConversationSnapshot:
        """Load caller's immutable snapshot without locking during subsequent LLM I/O."""
        now = time.monotonic()
        with self._lock:
            self._evict_expired_locked(now, ttl_s)
            if not requested_conversation_id:
                return ConversationSnapshot(
                    owner_key=owner_key,
                    conversation_id=uuid4().hex,
                    turns=(),
                    last_machine_code=None,
                    last_session_id=None,
                    version=0,
                    context_expired_or_missing=False,
                )

            key = (owner_key, requested_conversation_id)
            rec = self._entries.get(key)
            if rec is None or (now - rec.last_accessed_mono) > float(ttl_s):
                if rec is not None:
                    self._entries.pop(key, None)
                # Unknown, foreign, or expired ID -> start clean fresh conversation (no probing).
                return ConversationSnapshot(
                    owner_key=owner_key,
                    conversation_id=uuid4().hex,
                    turns=(),
                    last_machine_code=None,
                    last_session_id=None,
                    version=0,
                    context_expired_or_missing=True,
                )

            rec.last_accessed_mono = now
            self._entries.move_to_end(key)
            return ConversationSnapshot(
                owner_key=owner_key,
                conversation_id=rec.conversation_id,
                turns=tuple(rec.turns),
                last_machine_code=rec.last_machine_code,
                last_session_id=rec.last_session_id,
                version=rec.version,
                context_expired_or_missing=False,
            )

    def commit_turn(
        self,
        *,
        owner_key: str,
        conversation_id: str,
        expected_version: int,
        user_message: str,
        assistant_message: str,
        active_machine_code: str | None,
        active_session_id: str | None,
        update_machine_context: bool,
        ttl_s: int,
        max_turns: int,
        max_history_chars: int,
        max_per_user: int,
        max_total: int,
        secret_to_redact: str | None = None,
    ) -> CommitResult:
        """Atomically append a turn ONLY if version matches and conversation was not reset."""
        now = time.monotonic()
        clean_user = _truncate_and_scrub(user_message, secret=secret_to_redact)
        clean_asst = _truncate_and_scrub(assistant_message, secret=secret_to_redact)
        key = (owner_key, conversation_id)

        with self._lock:
            self._evict_expired_locked(now, ttl_s)
            if key in self._reset_while_inflight:
                return CommitResult(committed=False, version=None, reason="reset_in_flight")

            rec = self._entries.get(key)
            if expected_version == 0:
                if rec is not None and (now - rec.last_accessed_mono) <= float(ttl_s):
                    return CommitResult(
                        committed=False,
                        version=rec.version,
                        reason="version_conflict",
                    )
                rec = _ConversationRecord(
                    owner_key=owner_key,
                    conversation_id=conversation_id,
                    last_accessed_mono=now,
                    version=0,
                )
                self._entries[key] = rec
            else:
                if rec is None or (now - rec.last_accessed_mono) > float(ttl_s):
                    if rec is not None:
                        self._entries.pop(key, None)
                    # Never resurrect a conversation removed by reset or expiry.
                    return CommitResult(
                        committed=False,
                        version=None,
                        reason="conversation_missing_or_expired",
                    )
                if rec.version != expected_version:
                    return CommitResult(
                        committed=False,
                        version=rec.version,
                        reason="version_conflict",
                    )

            rec.turns.append(
                ConversationTurn(
                    role="user",
                    content=clean_user,
                    machine_code=active_machine_code,
                )
            )
            rec.turns.append(
                ConversationTurn(
                    role="assistant",
                    content=clean_asst,
                    machine_code=active_machine_code,
                )
            )
            rec.turns = _trim_history(
                rec.turns,
                max_turns=max_turns,
                max_history_chars=max_history_chars,
            )
            if update_machine_context:
                rec.last_machine_code = active_machine_code
                rec.last_session_id = active_session_id
            rec.last_accessed_mono = now
            rec.version += 1
            self._entries.move_to_end(key)
            self._enforce_caps_locked(
                owner_key,
                max_per_user=max_per_user,
                max_total=max_total,
            )
            return CommitResult(committed=True, version=rec.version, reason=None)

    def reset_conversation(
        self,
        *,
        owner_key: str,
        conversation_id: str,
        ttl_s: int,
    ) -> bool:
        """Delete strictly the caller's conversation and block in-flight resurrection."""
        now = time.monotonic()
        key = (owner_key, conversation_id)
        with self._lock:
            self._evict_expired_locked(now, ttl_s)
            existed = self._entries.pop(key, None) is not None
            if key in self._inflight:
                # Signal any in-flight chat on this exact key not to recreate the conversation.
                self._reset_while_inflight.add(key)
                return existed or True
            return existed

    def is_inflight(self, *, owner_key: str, conversation_id: str) -> bool:
        """Test/diagnostic helper reporting whether a turn holds the busy flag."""
        with self._lock:
            return (owner_key, conversation_id) in self._inflight

    def clear_all(self) -> None:
        """Test helper clearing all in-memory entries and active flags."""
        with self._lock:
            self._entries.clear()
            self._inflight.clear()
            self._reset_while_inflight.clear()


conversation_store = InMemoryConversationStore()
