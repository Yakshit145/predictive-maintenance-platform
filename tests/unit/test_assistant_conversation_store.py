"""Unit tests for Phase E5.4.2 bounded, thread-safe, version-checked conversation store."""

from __future__ import annotations

import concurrent.futures
import time

import pytest

from backend.app.services.assistant.conversation_store import (
    MAX_STORED_MESSAGE_CHARS,
    InMemoryConversationStore,
    derive_owner_key,
)


def test_owner_key_derivation_is_isolated() -> None:
    assert derive_owner_key(user_id=7, auth_enabled=True, client_ip="127.0.0.1") == "user:7"
    assert (
        derive_owner_key(user_id=None, auth_enabled=False, client_ip="10.0.0.5")
        == "dev_anon:10.0.0.5"
    )
    with pytest.raises(ValueError):
        derive_owner_key(user_id=None, auth_enabled=True, client_ip="127.0.0.1")


def test_isolation_reset_and_unknown_or_expired_ids() -> None:
    store = InMemoryConversationStore()
    snap_a = store.load_snapshot(owner_key="user:1", requested_conversation_id=None, ttl_s=60)
    assert not snap_a.context_expired_or_missing
    res = store.commit_turn(
        owner_key="user:1",
        conversation_id=snap_a.conversation_id,
        expected_version=snap_a.version,
        user_message="Explain FD001-E001",
        assistant_message="It is critical.",
        active_machine_code="FD001-E001",
        active_session_id="sess-1",
        update_machine_context=True,
        ttl_s=60,
        max_turns=8,
        max_history_chars=6000,
        max_per_user=10,
        max_total=100,
    )
    assert res.committed is True
    assert res.version == 1

    # User B cannot read or reset User A's conversation
    snap_b = store.load_snapshot(
        owner_key="user:2",
        requested_conversation_id=snap_a.conversation_id,
        ttl_s=60,
    )
    assert snap_b.context_expired_or_missing is True
    assert snap_b.conversation_id != snap_a.conversation_id
    assert snap_b.turns == ()
    assert (
        store.reset_conversation(
            owner_key="user:2", conversation_id=snap_a.conversation_id, ttl_s=60
        )
        is False
    )

    # User A still sees intact history
    snap_a2 = store.load_snapshot(
        owner_key="user:1", requested_conversation_id=snap_a.conversation_id, ttl_s=60
    )
    assert snap_a2.last_machine_code == "FD001-E001"
    assert len(snap_a2.turns) == 2

    # User A resets cleanly
    assert (
        store.reset_conversation(
            owner_key="user:1", conversation_id=snap_a.conversation_id, ttl_s=60
        )
        is True
    )
    assert (
        store.reset_conversation(
            owner_key="user:1", conversation_id=snap_a.conversation_id, ttl_s=60
        )
        is False
    )


def test_bounds_truncation_secret_scrub_and_eviction() -> None:
    store = InMemoryConversationStore()
    secret = "sk-secretkeyvalue999888777"
    conv_id = "conv-bounds-01"
    expected_v = 0
    for i in range(6):
        res = store.commit_turn(
            owner_key="user:1",
            conversation_id=conv_id,
            expected_version=expected_v,
            user_message=f"turn {i} secret={secret} " + ("a" * 1200),
            assistant_message=f"reply {i} " + ("b" * 1200),
            active_machine_code="FD001-E001",
            active_session_id="sess-1",
            update_machine_context=True,
            ttl_s=60,
            max_turns=2,
            max_history_chars=1800,
            max_per_user=2,
            max_total=3,
            secret_to_redact=secret,
        )
        assert res.committed is True and res.version is not None
        expected_v = res.version

    snap = store.load_snapshot(owner_key="user:1", requested_conversation_id=conv_id, ttl_s=60)
    assert len(snap.turns) <= 4
    assert sum(len(t.content) for t in snap.turns) <= 1800
    assert all(len(t.content) <= MAX_STORED_MESSAGE_CHARS for t in snap.turns)
    assert all(secret not in t.content for t in snap.turns)

    # Per-user cap evicts oldest conversation
    for cid in ("conv-u1-a1", "conv-u1-b2", "conv-u1-c3"):
        r = store.commit_turn(
            owner_key="user:9",
            conversation_id=cid,
            expected_version=0,
            user_message="hi",
            assistant_message="hello",
            active_machine_code=None,
            active_session_id=None,
            update_machine_context=False,
            ttl_s=60,
            max_turns=4,
            max_history_chars=4000,
            max_per_user=2,
            max_total=4,
        )
        assert r.committed is True
    evicted = store.load_snapshot(
        owner_key="user:9", requested_conversation_id="conv-u1-a1", ttl_s=60
    )
    assert evicted.context_expired_or_missing is True

    # Global cap evicts oldest across users
    for uid in (10, 11, 12, 13, 14):
        r = store.commit_turn(
            owner_key=f"user:{uid}",
            conversation_id=f"conv-global-{uid}",
            expected_version=0,
            user_message="hi",
            assistant_message="hello",
            active_machine_code=None,
            active_session_id=None,
            update_machine_context=False,
            ttl_s=60,
            max_turns=4,
            max_history_chars=4000,
            max_per_user=5,
            max_total=3,
        )
        assert r.committed is True
    gone = store.load_snapshot(
        owner_key="user:10", requested_conversation_id="conv-global-10", ttl_s=60
    )
    assert gone.context_expired_or_missing is True


def test_ttl_expiry_and_optimistic_version_conflict() -> None:
    store = InMemoryConversationStore()
    r0 = store.commit_turn(
        owner_key="user:1",
        conversation_id="conv-ttl-001",
        expected_version=0,
        user_message="old",
        assistant_message="msg",
        active_machine_code="FD001-E001",
        active_session_id=None,
        update_machine_context=True,
        ttl_s=1,
        max_turns=8,
        max_history_chars=6000,
        max_per_user=10,
        max_total=50,
    )
    assert r0.committed is True and r0.version == 1

    # Incorrect expected_version is rejected atomically without mutating state
    stale = store.commit_turn(
        owner_key="user:1",
        conversation_id="conv-ttl-001",
        expected_version=0,
        user_message="stale",
        assistant_message="stale-reply",
        active_machine_code="FD001-E002",
        active_session_id=None,
        update_machine_context=True,
        ttl_s=1,
        max_turns=8,
        max_history_chars=6000,
        max_per_user=10,
        max_total=50,
    )
    assert stale.committed is False
    assert stale.reason == "version_conflict"
    after_stale = store.load_snapshot(
        owner_key="user:1", requested_conversation_id="conv-ttl-001", ttl_s=1
    )
    assert after_stale.last_machine_code == "FD001-E001"
    assert len(after_stale.turns) == 2

    # Wait for TTL expiry -> stale expected_version=1 must NOT resurrect expired conversation
    time.sleep(1.05)
    expired_commit = store.commit_turn(
        owner_key="user:1",
        conversation_id="conv-ttl-001",
        expected_version=1,
        user_message="late",
        assistant_message="late",
        active_machine_code="FD001-E001",
        active_session_id=None,
        update_machine_context=True,
        ttl_s=1,
        max_turns=8,
        max_history_chars=6000,
        max_per_user=10,
        max_total=50,
    )
    assert expired_commit.committed is False
    assert expired_commit.reason == "conversation_missing_or_expired"
    expired = store.load_snapshot(
        owner_key="user:1", requested_conversation_id="conv-ttl-001", ttl_s=1
    )
    assert expired.context_expired_or_missing is True

    # Concurrent stale commits with identical expected_version=0 -> exactly ONE wins!
    shared_id = "conv-shared-01"

    def _race_commit(idx: int):
        return store.commit_turn(
            owner_key="user:42",
            conversation_id=shared_id,
            expected_version=0,
            user_message=f"q-{idx}",
            assistant_message=f"a-{idx}",
            active_machine_code="FD001-E001",
            active_session_id="sess-1",
            update_machine_context=True,
            ttl_s=60,
            max_turns=20,
            max_history_chars=12000,
            max_per_user=10,
            max_total=100,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_race_commit, range(12)))
    winners = [r for r in results if r.committed]
    losers = [r for r in results if not r.committed]
    assert len(winners) == 1
    assert winners[0].version == 1
    assert len(losers) == 11
    assert all(r.reason == "version_conflict" for r in losers)
    final = store.load_snapshot(owner_key="user:42", requested_conversation_id=shared_id, ttl_s=60)
    assert len(final.turns) == 2


def test_busy_guard_and_reset_tombstone_cleanup_on_exception() -> None:
    store = InMemoryConversationStore()
    with store.acquire_conversation(owner_key="user:1", conversation_id="conv-busy-1") as acq1:
        assert acq1 is True
        with store.acquire_conversation(owner_key="user:1", conversation_id="conv-busy-1") as acq2:
            assert acq2 is False
        # Reset during inflight blocks resurrection
        assert (
            store.reset_conversation(owner_key="user:1", conversation_id="conv-busy-1", ttl_s=60)
            is True
        )
        blocked = store.commit_turn(
            owner_key="user:1",
            conversation_id="conv-busy-1",
            expected_version=0,
            user_message="late",
            assistant_message="late",
            active_machine_code=None,
            active_session_id=None,
            update_machine_context=False,
            ttl_s=60,
            max_turns=8,
            max_history_chars=6000,
            max_per_user=10,
            max_total=50,
        )
        assert blocked.committed is False
        assert blocked.reason == "reset_in_flight"
    # Released cleanly after exit
    assert store.is_inflight(owner_key="user:1", conversation_id="conv-busy-1") is False

    # Exception releases busy flag unconditionally
    with (
        pytest.raises(RuntimeError, match="boom"),
        store.acquire_conversation(owner_key="user:1", conversation_id="conv-exc-1") as acq,
    ):
        assert acq is True
        raise RuntimeError("boom")
    assert store.is_inflight(owner_key="user:1", conversation_id="conv-exc-1") is False
