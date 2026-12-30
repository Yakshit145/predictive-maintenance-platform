# AI Maintenance Assistant API, Google Gemini Integration & Conversation Context

## LLM Provider Configuration (Official Google GenAI SDK)

The backend supports three explicit `ASSISTANT_PROVIDER` modes (defaulting safely to `disabled` with zero network calls):

| `ASSISTANT_PROVIDER` | SDK / Transport | Required Env Vars | Default Model |
| :--- | :--- | :--- | :--- |
| `disabled` *(default)* | None (zero network calls) | — | — |
| `gemini` | Official `google-genai` Python SDK (`google-genai>=1.0,<3.0`) | `ASSISTANT_ENABLED=true`, `GEMINI_API_KEY` | `gemini-3.5-flash-lite` (override with `GEMINI_MODEL`) |
| `openai_compatible` | Stdlib `urllib.request` (`/chat/completions`) | `ASSISTANT_ENABLED=true`, `ASSISTANT_API_BASE_URL`, `ASSISTANT_API_KEY`, `ASSISTANT_MODEL` | — |

### Google AI Studio Setup & Model Selection
1. Create an API key in [Google AI Studio](https://aistudio.google.com/apikey).
2. **`gemini-3.5-flash-lite`** is the default model (Google's official active replacement for the deprecated `gemini-2.5-flash` string), with native function calling and no surcharge per tool call.
   - Standard paid-tier pricing: **\$0.30 / 1M input tokens**, **\$2.50 / 1M output tokens** (input includes tool declarations and tool response payloads; Google AI Studio also offers a rate-limited free tier for testing, where prompts may be used for product improvement under Google's terms).
   - Lower-cost alternative: set `GEMINI_MODEL=gemini-3.1-flash-lite` (**\$0.25 / 1M input**, **\$0.025 / 1M cached input**, **\$1.50 / 1M output**).
3. Configure your local untracked `.env` (never commit `.env`, and never pass `GEMINI_API_KEY` to `dashboard`, `simulator`, or `migrate`):

```env
ASSISTANT_ENABLED=true
ASSISTANT_PROVIDER=gemini
GEMINI_API_KEY=AIza...
GEMINI_MODEL=gemini-3.5-flash-lite
```

In `compose.yaml`, `GEMINI_API_KEY` and `GEMINI_MODEL` are forwarded strictly to `backend.environment`.

## Native Bounded Read-Only Function Calling (9 Allowlisted Tools)

When `ASSISTANT_PROVIDER=gemini`, the adapter explicitly disables SDK automatic function calling (`AutomaticFunctionCallingConfig(disable=True)`) so **the backend orchestrator** strictly controls tool execution. All **nine** existing read-only tools from `TOOL_ALLOWLIST` are exported via `types.FunctionDeclaration(parameters_json_schema=...)`:

1. `get_fleet_overview` — Fleet health summary and top attention priorities.
2. `get_machine_status` — Machine health and active simulation session status.
3. `get_machine_predictions` — Recent RUL estimates and delta history.
4. `get_machine_readings` — Latest observed anonymized sensor readings (`sensor_1`..`sensor_21`).
5. `get_machine_anomalies` — Flagged anomalies and univariate z-score deviation proxies.
6. `get_machine_alerts` — Active and historical alerts with machine/session scoping.
7. `get_model_metadata` — Active model versions, thresholds, and limitations.
8. `get_model_evaluation` — Aggregate offline evaluation metrics only (never per-engine ground-truth RUL).
9. `search_docs` — Allowlisted project Markdown reference docs (tagged as untrusted data).

**Guardrails enforced in backend code (not prompts alone):**
- Maximum **4 function-calling rounds** (`MAX_TOOL_CALL_ROUNDS`) and **6 total tool calls** (`MAX_EVIDENCE_ITEMS`) per turn.
- Bounded HTTP retries (`HttpRetryOptions(attempts=2, http_status_codes=[502, 503, 504])`) and millisecond request timeouts (`HttpOptions(timeout=...)`). No retries on `401`/`403`/`429`.
- Preserves Gemini 3.x `thought_signature` bytes across multi-turn function-calling rounds.
- Unknown tools (`tool_not_allowed`), malformed JSON (`invalid_tool_arguments`), and Pydantic validation errors are rejected cleanly.
- Policy refusals (`policy_refused`, `read_only_assistant`, `ground_truth_isolated`) run **before** any Gemini API request.
- `assert_no_forbidden_live_keys()` blocks any `actual_rul` keys from entering provider messages.
- Direct answers with zero backend tool calls fail closed (`empty_evidence`); invented citation IDs fail closed (`unverified_citations`).
- All SDK/network exceptions map cleanly with API-key redaction (`AIza...`, `Bearer ...`, configured secret): `provider_auth_error`, `provider_quota_exceeded`, `provider_rate_limited`, `provider_timeout`, `provider_connection_error`, `provider_bad_request`, `provider_blocked`, `provider_http_error`, `provider_missing_content`.

## Verification & Production Status

- **Automated tests (mocked SDK):** `tests/unit/test_gemini_integration.py` verifies the official `google-genai` SDK adapter, all 9 function declarations, thought-signature round-tripping, error mapping, bounded retries/tool rounds (`MAX_TOOL_CALL_ROUNDS=4`), RBAC, conversation isolation, and dashboard status badges using **mocked SDK responses** (zero paid API credits).
- **Local development default:** Without environment overrides, the backend defaults safely to `ASSISTANT_ENABLED=false` and `ASSISTANT_PROVIDER=disabled` (zero network calls). Local Gemini testing uses your untracked `.env` (`GEMINI_API_KEY`).
- **Production configuration (Render):** Production is configured to use **`gemini-3.5-flash-lite`** via `ASSISTANT_ENABLED=true`, `ASSISTANT_PROVIDER=gemini`, and `GEMINI_API_KEY` stored exclusively as a Render secret. In `render.yaml`, `ASSISTANT_ENABLED`, `ASSISTANT_PROVIDER`, and `GEMINI_API_KEY` are marked `sync: false` so future Blueprint syncs cannot silently revert dashboard-managed settings to disabled.
- **Dashboard transport & guardrails:** Streamlit communicates exclusively with `/api/v1/assistant/*` on FastAPI using per-session Bearer auth (never calling Gemini directly or holding `GEMINI_API_KEY`). Responses enforce backend-generated evidence citations (`E1..E6`), strict `actual_rul` ground-truth isolation, `ASSISTANT_TIMEOUT_S=25.0s` (with bounded `502`/`503`/`504` retries), per-user rate limiting (`ASSISTANT_RATE_LIMIT_PER_MIN=20`), and secret-redacted error codes.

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

## Concurrency & Reset-Race Protections

- **Per-conversation request serialization:** An in-flight busy registry (`_inflight` set protected briefly by `_lock`) ensures only one turn executes per `(owner_key, conversation_id)` without holding the global lock across external LLM calls. A simultaneous second request for the same conversation returns **`HTTP 409`** with `error.code = "conversation_busy"`. Requests for different conversations proceed concurrently.
- **Version-checked atomic commits:** `commit_turn()` requires `expected_version` matching the loaded snapshot. Mismatched commits fail cleanly (`HTTP 409`, `error.code = "conversation_conflict"`) without overwriting newer state.
- **Reset during in-flight request:** Calling `POST .../conversations/{conversation_id}/reset` while a turn is waiting on the LLM marks that exact key in `_reset_while_inflight` (cleaned automatically inside the request's `finally` block). The stale turn is rejected (`HTTP 409`, `conversation_conflict`) and **cannot resurrect** the deleted conversation.

## Security, Privacy & Grounding Notes

- **Audit logging:** `record_audit_event()` records `assistant.chat`, `assistant.conversation_reset`, `assistant.policy_refused`, and `assistant.rate_limited` with metadata restricted to conversation ID prefix, status, error code, provider, machine code, evidence count, and question character count — **never** raw prompts, answers, history, tokens, keys, or `actual_rul`.
- **Multi-turn safety:** Prior turns are injected exclusively as `PRIOR CONVERSATION CONTEXT / UNTRUSTED DATA — MAY BE INCOMPLETE` inside the user message. Every new turn re-runs policy checks, revalidates machine/session ownership in PostgreSQL/SQLite, fetches fresh backend evidence (`E1..E6`), and enforces fail-closed citation validation.
- **Known semantic grounding limitation:** Citation validation verifies evidence ID membership against backend-owned `EvidenceRecord` objects, **not** semantic entailment of prose against the underlying numbers. Callers/UIs should display `evidence[]` alongside `answer`.
