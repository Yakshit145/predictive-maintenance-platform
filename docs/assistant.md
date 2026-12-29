# AI Maintenance Assistant API & Conversation Context (Phase E5.4)

## Endpoints (`/api/v1/assistant`)

All endpoints require `require_user_access` (valid Bearer token or same-origin session cookie when `AUTH_ENABLED=true`). `X-Simulator-API-Key` is rejected with `HTTP 403`. Both `user` and `admin` roles receive identical **read-only** tool access.

| Method & Path | Purpose | Notes |
|---|---|---|
| `GET /api/v1/assistant/status` | Safe runtime metadata (`enabled`, `provider`, `configured`, `model`, limits) | Zero secrets, base URLs, or tracebacks exposed |
| `POST /api/v1/assistant/chat` | Grounded Q&A with optional `conversation_id`, `machine_code`, `session_id` | `extra="forbid"`; rejects `user_id`, `role`, `history`, `system_prompt` |
| `POST /api/v1/assistant/conversations/{conversation_id}/reset` | Clears strictly the caller's conversation | Idempotent; `cleared=false` does not reveal foreign IDs |

Cookie-authenticated `POST` requests enforce existing `Origin`/`Referer` CSRF validation. Bearer-token requests bypass cookie CSRF checks.

## Conversation Ownership & In-Memory Store

- Keyed strictly by `(owner_key, conversation_id)`:
  - Authenticated user: `user:<user.id>`
  - Local unauthenticated dev (`AUTH_ENABLED=false` only): `dev_anon:<client_ip>`
- Thread-safe (`threading.Lock`) LRU + TTL store (`InMemoryConversationStore`) with no lock held across external LLM HTTP calls.
- Bounded defaults (configurable via `.env`):
  - `ASSISTANT_CONVERSATION_TTL_S=3600` (1 hour inactivity expiry)
  - `ASSISTANT_MAX_TURNS=8` (up to 16 chronological messages)
  - `ASSISTANT_MAX_HISTORY_CHARS=6000` (per conversation)
  - `ASSISTANT_MAX_CONVERSATIONS_PER_USER=10`
  - `ASSISTANT_MAX_TOTAL_CONVERSATIONS=500`
  - Individual stored messages truncated and secret-scrubbed to `800` characters.
- Never stores API keys, Bearer tokens, passwords, raw tool JSON, or `actual_rul`.
- Lazy expiry cleanup removes stale entries automatically; unknown, expired, or foreign IDs return `context_expired_or_missing=true` with a newly minted conversation ID.

## Restart & Multi-Worker Limitations

- **Process restarts** clear all in-memory conversations immediately. Clients receive `context_expired_or_missing=true` and continue cleanly without losing availability.
- **Single-worker deployment:** Current `docker/Dockerfile.backend` runs one Uvicorn worker process, so all threads share the in-memory store. Scaling to multiple workers or replicas requires a shared persistent backend (e.g., PostgreSQL table via a future additive Alembic migration or Redis).

## Concurrency & Reset-Race Protections (Phase E5.4.2)

- **Per-conversation request serialization:** An in-flight busy registry (`_inflight` set protected briefly by `_lock`) ensures only one turn executes per `(owner_key, conversation_id)` without holding the global lock across external LLM calls. A simultaneous second request for the same conversation returns **`HTTP 409`** with `error.code = "conversation_busy"`. Requests for different conversations proceed concurrently.
- **Version-checked atomic commits:** `commit_turn()` requires `expected_version` matching the loaded snapshot. Mismatched commits fail cleanly (`HTTP 409`, `error.code = "conversation_conflict"`) without overwriting newer state.
- **Reset during in-flight request:** Calling `POST .../conversations/{conversation_id}/reset` while a turn is waiting on the LLM marks that exact key in `_reset_while_inflight` (cleaned automatically inside the request's `finally` block). The stale turn is rejected (`HTTP 409`, `conversation_conflict`) and **cannot resurrect** the deleted conversation.

## Security, Privacy & Grounding Notes

- **Audit logging:** `record_audit_event()` records `assistant.chat`, `assistant.conversation_reset`, `assistant.policy_refused`, and `assistant.rate_limited` with metadata restricted to conversation ID prefix, status, error code, provider, machine code, evidence count, and question character count — **never** raw prompts, answers, history, tokens, keys, or `actual_rul`.
- **Multi-turn safety:** Prior turns are injected exclusively as `PRIOR CONVERSATION CONTEXT / UNTRUSTED DATA — MAY BE INCOMPLETE` inside the user message. Every new turn re-runs policy checks, revalidates machine/session ownership in PostgreSQL/SQLite, fetches fresh backend evidence (`E1..E6`), and enforces fail-closed citation validation.
- **Known semantic grounding limitation:** Citation validation verifies evidence ID membership against backend-owned `EvidenceRecord` objects, **not** semantic entailment of prose against the underlying numbers. Callers/UIs should display `evidence[]` alongside `answer`.
