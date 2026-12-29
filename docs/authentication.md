# Authentication, RBAC & Audit Logging Guide (Phase E2)

FastAPI owns **all** authentication, authorization, session storage, OAuth verification, simulator service authentication, and audit logging. Streamlit never acts as a security authority.

---

## 1. Architecture Overview

- **Password Hashing:** Argon2id (`argon2-cffi`, 64 MiB memory, constant-time verification including dummy-hash path on unknown emails).
- **Server-Side Sessions:** Opaque 256-bit random tokens (`secrets.token_urlsafe(32)`). Raw tokens are returned **once** at session creation and delivered via both JSON (`session_token`) and an `HttpOnly`, `SameSite=Lax` (configurable) cookie (`Secure` automatically enabled in `APP_ENV=production`). Only `SHA-256(token)` is persisted in PostgreSQL (`user_sessions`).
- **Google OAuth 2.0 / OIDC:** Authorization Code flow + S256 PKCE + random state & nonce + Fernet-encrypted `code_verifier_encrypted` + one-time `oauth_states` consumption + strict `iss`, `aud`, `exp`, `nonce`, signature, and `email_verified` checks via `PyJWT[crypto]`.
- **RBAC Roles:** `user` (read monitoring/analytics, manual & what-if predictions, acknowledge alerts) and `admin` (all `user` actions plus user management, audit logs, manual alert resolution, and simulator start/pause/resume/reset/speed).
- **Simulator Service Auth:** Dedicated `X-Simulator-API-Key` header verified in constant time against `SIMULATOR_API_KEY_HASH` (SHA-256). Grants **only** `GET /api/v1/simulator/sessions/active` and `POST /api/v1/sensor-readings` — never user or admin permissions.
- **Audit Logs:** Stored in PostgreSQL (`audit_logs`) with request IDs, actor IDs, outcomes (`success`, `failure`, `denied`), and recursive secret redaction.

---

## 2. Environment Variables

| Variable | Purpose | Production Requirement |
|---|---|---|
| `AUTH_ENABLED` | Enables auth/RBAC enforcement on fleet & simulator routes (default `true` in `Settings`; `.env.example` / `compose.yaml` default to `false` in `development` until explicitly enabled) | **Must be `true`** |
| `SESSION_SECRET` | Secret material (>=32 chars) fed into HKDF-SHA256 (`info=b"pdm-oauth-pkce-v1"`) to derive the Fernet key for OAuth PKCE verifiers. Never falls back to `GOOGLE_CLIENT_SECRET`. | **Required (>=32 chars)** |
| `SESSION_SECRET_PREVIOUS` | Optional prior secret accepted for decrypt-only rotation via `MultiFernet` until unconsumed 10-minute OAuth states expire | Remove after 10 min |
| `SESSION_TTL_HOURS` | Session lifetime in hours (default `24`) | Recommended `<=24` |
| `SESSION_COOKIE_NAME` | Cookie name (default `pdm_session`) | — |
| `SESSION_COOKIE_SAMESITE` | `lax`, `strict`, or `none` | `none` requires `Secure=true` |
| `SESSION_COOKIE_SECURE` | Override cookie `Secure` flag | Defaults to `true` in production |
| `LOGIN_RATE_LIMIT_ATTEMPTS` | Max failed/total login attempts per `(IP, email)` window (default `10`) | Adjust for proxy setup |
| `LOGIN_RATE_LIMIT_WINDOW_S` | Sliding window in seconds (default `300`) | — |
| `GOOGLE_CLIENT_ID` / `GOOGLE_CLIENT_SECRET` / `GOOGLE_REDIRECT_URI` | Google OAuth credentials (optional in dev; returns clear HTTP `503` if unset) | Required for Google sign-in |
| `GOOGLE_ALLOWED_REDIRECT_URIS` | Comma-separated allowlist for redirect URIs | Strict exact match |
| `SIMULATOR_API_KEY_HASH` | Preferred SHA-256 hex hash of simulator service key on backend | Recommended over raw key |
| `SIMULATOR_API_KEY` | Optional raw key on backend (hashed in memory) | Prefer hash in production |
| `SIM_API_KEY` | Raw key supplied to the standalone simulator container/process | Must match backend hash |
| `BOOTSTRAP_ADMIN_EMAIL` / `BOOTSTRAP_ADMIN_PASSWORD` | Used strictly by `python -m backend.app.cli.create_admin` | Never hardcoded |

---

## 3. Initial Admin Bootstrap

No default admin user or hardcoded password is created automatically.

```powershell
$env:BOOTSTRAP_ADMIN_EMAIL = "admin@example.com"
$env:BOOTSTRAP_ADMIN_PASSWORD = "<strong-random-password>"
.\.venv\Scripts\python.exe -m backend.app.cli.create_admin
```

Generate secrets safely in PowerShell / Python:

```powershell
# SESSION_SECRET
.\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(48))"

# Simulator key + SHA-256 hash
.\.venv\Scripts\python.exe -c "import secrets, hashlib; k=secrets.token_urlsafe(32); print('SIM_API_KEY=', k); print('SIMULATOR_API_KEY_HASH=', hashlib.sha256(k.encode()).hexdigest())"
```

---

## 4. API Endpoints

- `POST /api/v1/auth/register` — Creates `user` account (ignores any supplied role field). `email_verified` remains `false` (no email provider configured).
- `POST /api/v1/auth/login` — Rate-limited login; generic `401` on wrong password, unknown email, or inactive account.
- `POST /api/v1/auth/logout` — Revokes active session and clears cookie.
- `GET /api/v1/auth/me` — Returns current user profile (never includes `password_hash`).
- `GET /api/v1/auth/sessions` & `POST /api/v1/auth/sessions/{id}/revoke` — Manage own sessions.
- `GET /api/v1/auth/google/start` & `GET /api/v1/auth/google/callback` — PKCE OAuth flow.
- `GET /api/v1/admin/users` — Admin user listing.
- `PATCH /api/v1/admin/users/{id}/status` — Activate/deactivate user (protects last active admin; revokes all sessions on deactivation).
- `PATCH /api/v1/admin/users/{id}/role` — Change role (`user`/`admin`; protects last active admin).
- `GET /api/v1/admin/audit-logs` — Filterable audit log view (`action`, `outcome`, `actor_user_id`, UTC `created_from` / `created_to` with `HTTP 400 invalid_date_range` on inverted bounds, `limit`, `offset`; admin only).

---

## 5. Honest Limitations & Production Considerations

1. **No Email Provider:** Self-registered accounts remain `email_verified = false`. No verification email is sent or simulated.
2. **Unsafe Auto-Linking Blocked:** Google sign-in refuses to automatically link to an existing **unverified** password account with the same email (`HTTP 409 oauth_account_link_blocked`).
3. **In-Memory Rate Limiter:** `SlidingWindowRateLimiter` protects a single backend process. Multi-replica production deployments should enforce rate limiting at a reverse proxy or shared store.
4. **Development Compatibility:** Local `.env.example` and `compose.yaml` default `AUTH_ENABLED=false` in `development` unless configured. Production startup (`APP_ENV=production`) strictly forbids `AUTH_ENABLED=false`.
5. **Cookie CSRF Protection:** Cookie-authenticated state-changing requests (`POST`, `PUT`, `PATCH`, `DELETE`) enforce strict `Origin` (preferred) or `Referer` matching against `DASHBOARD_ORIGINS` and the API's own origin, in addition to `HttpOnly` + `SameSite=Lax`. Requests missing both `Origin` and `Referer` are rejected with `HTTP 403 csrf_origin_missing`; cross-origin requests are rejected with `HTTP 403 csrf_origin_denied`. `Authorization: Bearer` and `X-Simulator-API-Key` requests bypass browser Origin checks because browsers never attach those headers automatically.
6. **OAuth Key Rotation:** Set `SESSION_SECRET` to the new secret and `SESSION_SECRET_PREVIOUS` to the old secret, restart the backend, wait longer than `OAUTH_STATE_TTL_S` (default 10 minutes), and then remove `SESSION_SECRET_PREVIOUS`.
7. **Admin Bootstrap Safety:** `python -m backend.app.cli.create_admin` never silently promotes an existing ordinary user, never overwrites an existing admin's password, and refuses to create a second admin unless explicit flags (`--promote-existing`, `--reset-password`, `--allow-additional-admin`) are supplied. PostgreSQL invocations serialize via `pg_advisory_xact_lock`.
8. **Google OAuth End-to-End Status:** Backend PKCE/OIDC logic is unit-tested, but live Google OAuth sign-in has **not** yet been verified end-to-end against real Google credentials and a same-origin HTTPS reverse proxy.

---

## 6. Streamlit Dashboard Authentication & Admin Control Center (Phases E3–E8.3)

- **Transport Decision:** Because the browser communicates with Streamlit (`:8501`) while Streamlit's Python server calls FastAPI (`http://backend:8000`), a backend `HttpOnly` cookie issued on `:8000` is not shared across the browser/container boundary. The dashboard therefore stores an opaque 256-bit `Authorization: Bearer <token>` strictly inside each user's isolated server-side `st.session_state` (`pdm_auth_token`) and never places tokens in URLs, query parameters, `localStorage`, cookies, or shared `@st.cache_*` resources. **A full browser reload clears this in-memory session and redirects to Sign In.**
- **Auth Mode:** `DASHBOARD_AUTH_ENABLED` defaults to `true` in `DashboardSettings`. In `compose.yaml`, it automatically mirrors `AUTH_ENABLED` (`DASHBOARD_AUTH_ENABLED=${AUTH_ENABLED:-false}`). Flipping `AUTH_ENABLED=true` enables both FastAPI enforcement and the Streamlit Login/Registration gate together.
- **Standalone Wrapper Guard (Phase E8.2):** Legacy `dashboard/app/pages/1..6_*.py` wrappers call `enforce_standalone_page_auth(get_api_client())` so direct navigation cannot bypass `Home.py`'s Sign In screen when auth is enabled.
- **Role-Aware UI & Administration Control Center (Phase E8.3):** Sidebar navigation reads `role` from `/api/v1/auth/me`. Normal `user` accounts do not see `Simulation Control`, `Administration`, or alert `Resolve Alert` controls, and all privileged operations remain enforced independently by FastAPI (`401`/`403`, with `require_admin_always` on `/api/v1/admin/*`). Administrators have a full **User Management** panel (filter, paginate, confirm-gated activate/deactivate and role updates with `last_admin_protected` handling) and an on-demand **Audit Log Viewer** (action, outcome, actor, UTC date range, pagination, and redacted metadata inspector).
- **Google OAuth Note:** When Google OAuth is configured on the backend, the Login screen presents `Continue with Google` pointing to Google's authorization URL from `/api/v1/auth/google/start`. When unconfigured (`HTTP 503`), the button is disabled with an explanatory message. Seamless browser-callback handoff to Streamlit without putting tokens in URLs requires hosting both FastAPI (`/api`) and Streamlit (`/`) behind a same-origin HTTPS reverse proxy in production.
