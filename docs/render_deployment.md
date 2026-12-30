# Free-Tier Deployment Guide (Render Free + Neon Free + Streamlit Community Cloud)

This guide deploys a **no-credit-card** recruiter demo using the Phase R2 additive configuration while leaving your local `compose.yaml` and self-hosted `compose.prod.yaml` workflows untouched.

> **Honest Scope Limitations:**
> - **Hosted continuous simulation is NOT included** in this initial free deployment (Render Free has no background workers, and no embedded simulator is enabled). Populate initial demo telemetry via your local standalone simulator pointed at the Render HTTPS URL with `SIM_API_KEY`, or evaluate hosted ticking separately after verifying the backend.
> - **Google OAuth 2.0 is disabled** on this split-domain topology (`*.streamlit.app` + `*.onrender.com`) because seamless browser-callback handoff without putting tokens in URLs requires a same-origin HTTPS proxy (`compose.prod.yaml`). Email/password auth + RBAC work cleanly via Bearer tokens in `st.session_state`.
> - **Cold starts:** Render Free sleeps after `15 min` idle (`~50s` wake-up); Neon Free scales to zero after `5 min` (`~1–2s` wake-up); Streamlit Community Cloud sleeps after `12h` (wake button).
> - **In-memory state resets on sleep/restart:** Assistant conversation history and sliding-window rate limiters live in single-worker process memory.
> - **Backups:** Neon Free provides built-in point-in-time/branch restore history, but **this is not a complete automated off-host backup solution**. Run periodic `pg_dump -Fc` exports (via `BACKUP_MODE=direct ./scripts/backup_postgres.sh`) to encrypted off-host storage.

---

## Architecture

- **FastAPI Backend:** Single **Render Free** Docker web service (`512 MB` RAM, `750 hrs/mo`, `--workers 1`, binds `$PORT`, `/api/v1/health/live`).
- **PostgreSQL 16:** **Neon Free** serverless Postgres (`1 GB` storage, `100 CU-hrs/mo`, TLS `sslmode=require`, never expires in 30 days).
- **Streamlit Dashboard:** **Streamlit Community Cloud** (permanent free tier, server-to-server Bearer auth over HTTPS; never receives DB, ML, or Gemini keys).
- **Gemini AI Assistant:** Configured on Render using **`gemini-3.5-flash-lite`** with `GEMINI_API_KEY` stored strictly as a Render backend secret (never in Streamlit Cloud or Git). `render.yaml` marks `ASSISTANT_ENABLED`, `ASSISTANT_PROVIDER`, and `GEMINI_API_KEY` with `sync: false` so Blueprint syncs cannot silently reset production Gemini settings to disabled.

---

## Step 1 — Create a Neon Free PostgreSQL Project

1. Sign up at https://neon.tech (no credit card required) and create a project running **PostgreSQL 16**.
2. Copy **both** TLS connection strings (`sslmode=require`, `channel_binding=require`):
   - **Pooled URL** (`-pooler` host) → convert scheme to `postgresql+psycopg://...` and use for **Render runtime** (`DATABASE_URL`).
   - **Direct / unpooled URL** (non-pooler host) → convert scheme to `postgresql+psycopg://...` and use for **one-time Alembic migrations, seeding, and `create_admin`**.
3. Store Neon URLs separately in your local gitignored `.env.neon` (never in `.env`, never in Git, and never in Streamlit Community Cloud).

---

## Step 2 — Run Migrations & One-Time Seed Safely (From Local Machine)

The `data/processed/ml_reports/*` files (`~596 KB`) are only needed during initial seeding and do **not** need to be uploaded to Render. **Use the direct (unpooled) Neon URL** so advisory locks and transactional DDL behave reliably:

```powershell
# Load ONLY NEON_DATABASE_URL_UNPOOLED from gitignored .env.neon into this shell command
$directLine = Get-Content .env.neon | Where-Object { $_ -like 'NEON_DATABASE_URL_UNPOOLED=*' } | Select-Object -First 1
$env:DATABASE_URL = $directLine.Substring('NEON_DATABASE_URL_UNPOOLED='.Length)
.\.venv\Scripts\python.exe -m alembic -c backend/alembic.ini upgrade head
.\.venv\Scripts\python.exe -m backend.app.db.seed
Remove-Item Env:DATABASE_URL
```

Confirm 100 machines, model metadata, and offline evaluation rows exist before deploying the backend. *(Never run `alembic downgrade` or reset commands against your live demo database.)*

---

## Step 3 — Package Frozen ML Artifacts (`~2.8 MB`)

Because `.dockerignore` excludes `/artifacts` (and Git does not track binary models), build a reproducible compressed archive using [scripts/package_artifacts.py](../scripts/package_artifacts.py) and host it in a GitHub Release (or private object store):

```powershell
.\.venv\Scripts\python.exe scripts/package_artifacts.py
```

The script verifies the frozen SHA-256 manifests, packages strictly the approved `rul-FD001-v1` and `anom-FD001-v1` files into `tmp/pdm-artifacts-fd001-v1.tar.gz`, and prints the archive SHA-256 digest.

Record:
- `ARTIFACTS_ARCHIVE_URL` — direct **HTTPS** download URL (no embedded credentials).
- `ARTIFACTS_ARCHIVE_SHA256` — 64-char hex digest from `sha256sum`.
- `ARTIFACTS_DOWNLOAD_TOKEN` — read-only Bearer token (required only if the asset URL is private).
- `EXPECTED_RUL_MANIFEST_SHA256` — `sha256sum artifacts/rul/rul-FD001-v1/manifest.json`.
- `EXPECTED_ANOMALY_MANIFEST_SHA256` — `sha256sum artifacts/anomaly/anom-FD001-v1/manifest.json`.

At container startup, `python -m backend.app.cli.fetch_artifacts` verifies the archive SHA-256 **before** extraction, rejects path traversal/symlinks/disallowed prefixes, and exits non-zero on any integrity failure. `ModelManager` then verifies both manifest SHA-256 digests **before** unpickling any `.joblib` file.

---

## Step 4 — Deploy the Backend on Render Free

1. Sign up at https://render.com (no credit card required).
2. Create a **Blueprint** pointing to your repository root (reads [render.yaml](../render.yaml) — provisions **1** free Docker web service, zero paid resources, zero disks, zero Render DBs).
3. In the Render service **Environment** panel, supply all `sync: false` variables:

   | Variable | Notes |
   | :--- | :--- |
   | `DATABASE_URL` | **Pooled** Neon URL (`postgresql+psycopg://...?sslmode=require&channel_binding=require`) |
   | `SESSION_SECRET` | Random `>=32` chars (`secrets.token_urlsafe(48)`) |
   | `SIMULATOR_API_KEY_HASH` | SHA-256 hex digest of your simulator key |
   | `EXPECTED_RUL_MANIFEST_SHA256` | SHA-256 hex digest of `rul-FD001-v1/manifest.json` |
   | `EXPECTED_ANOMALY_MANIFEST_SHA256` | SHA-256 hex digest of `anom-FD001-v1/manifest.json` |
   | `DASHBOARD_ORIGINS` | `https://<your-app>.streamlit.app` |
   | `ALLOWED_HOSTS` | `<your-service>.onrender.com,127.0.0.1,localhost` |
   | `ARTIFACTS_ARCHIVE_URL` | HTTPS URL of `pdm-artifacts-fd001-v1.tar.gz` |
   | `ARTIFACTS_ARCHIVE_SHA256` | SHA-256 hex digest of archive |
   | `ARTIFACTS_DOWNLOAD_TOKEN` | Read-only token *(if private URL)* |
   | `ASSISTANT_ENABLED` | Set to `true` in Render Dashboard (`sync: false` preserves it across Blueprint syncs) |
   | `ASSISTANT_PROVIDER` | Set to `gemini` in Render Dashboard (`sync: false` preserves it across Blueprint syncs) |
   | `GEMINI_API_KEY` | Secret — Google AI Studio API key (backend Render service **only**) |

4. Deploy and wait for `GET https://<your-service>.onrender.com/api/v1/health/live` → `200`, then confirm `GET https://<your-service>.onrender.com/api/v1/health/ready` → `200` (confirms Neon DB + both frozen models loaded).
5. Confirm `GET /docs` and `GET /openapi.json` return `404` (`ENABLE_API_DOCS=false`).

---

## Step 5 — Bootstrap Initial Admin Account (Never Commit Passwords)

Run once from your local `.venv` pointing securely at Neon:

```powershell
$env:DATABASE_URL = "postgresql+psycopg://<user>:<password>@<neon-host>/<db>?sslmode=require"
$env:BOOTSTRAP_ADMIN_EMAIL = "<your-admin-email>"
$env:BOOTSTRAP_ADMIN_PASSWORD = "<strong-unique-password>"
.\.venv\Scripts\python.exe -m backend.app.cli.create_admin
Remove-Item Env:BOOTSTRAP_ADMIN_PASSWORD, Env:BOOTSTRAP_ADMIN_EMAIL, Env:DATABASE_URL
```

---

## Step 6 — Deploy Streamlit Community Cloud

1. Go to https://share.streamlit.io (no credit card required).
2. Point to your GitHub repository `main` branch with Main file path: **`dashboard/app/Home.py`**.
3. Dependencies are automatically installed from **`dashboard/app/requirements.txt`** (mirrors `requirements-dashboard.txt` with exact version constraints and zero DB/ML/Gemini libraries or relative `-r` includes).
4. In **App Settings → Secrets** (TOML), add **only** non-sensitive dashboard settings:

   ```toml
   BACKEND_API_URL = "https://<your-service>.onrender.com"
   DASHBOARD_AUTH_ENABLED = "true"
   DASHBOARD_API_TIMEOUT_S = "60"
   DASHBOARD_ASSISTANT_TIMEOUT_S = "60"
   DASHBOARD_DEFAULT_REFRESH_S = "5"
   ```

   Never place `DATABASE_URL`, `SESSION_SECRET`, `SIM_API_KEY`, or `GEMINI_API_KEY` in Streamlit Cloud secrets.
5. Open the `*.streamlit.app` URL and verify cold-start wake-up completes within the `60s` timeout.

---

## Step 7 — Post-Deploy Smoke Verification

Verify each item in order:
1. **Unauthenticated guard:** `GET /api/v1/machines` and `GET /api/v1/assistant/status` return `401`.
2. **Admin & standard user login:** sign in via Streamlit Cloud, verify `/api/v1/auth/me` works, verify standard `user` cannot see `Simulation Control` or `Administration` and receives `403` on `/api/v1/admin/users`.
3. **Fleet & models:** confirm 100 machines load, `Model Analytics` shows the 16-candidate CV benchmark, and manual/what-if predictions work against frozen `rul-FD001-v1` and `anom-FD001-v1`.
4. **Optional live replay (temporary local run):** run your local standalone simulator pointed at `BACKEND_API_URL=https://<your-service>.onrender.com` with matching `SIM_API_KEY` to populate representative Healthy/Warning/Critical states & alerts in Neon.
5. **Gemini assistant:** Verify `/api/v1/assistant/status` returns `401` unauthenticated; when signed in on Streamlit, test a machine-specific query (citing backend evidence `E1..E6`), a fleet overview query, and a ground-truth `actual_rul` refusal; confirm `GEMINI_API_KEY` never appears in API responses or logs.

---

## Step 8 — Limits & Recovery Notes

- **512 MB RAM budget:** Backend idles around `~200 MiB`. Argon2id retains full `64 MiB` security parameters protected by a `BoundedSemaphore(2)` (`128 MiB` max concurrent hashing) without blocking the event loop. Keep Uvicorn at `--workers 1`.
- **Render `15 min` sleep / `750 hrs/mo`:** A single free web service fits cleanly within `750 hrs/mo` even if always awake. First hit after sleep takes `~50s`; `DASHBOARD_API_TIMEOUT_S=60` prevents premature UI errors.
- **Recovery:** Redeploying Render preserves Neon data permanently. Keep periodic `pg_dump -Fc` backups off-host using `BACKUP_MODE=direct DATABASE_URL=... ./scripts/backup_postgres.sh`.
