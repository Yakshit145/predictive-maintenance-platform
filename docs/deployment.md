# Deployment & Local Operations Guide

This guide covers clean-clone local development, **Docker Compose** execution, runtime mount requirements, architecture details, and troubleshooting for the **AI-Powered Predictive Maintenance & Failure Early Warning Platform**.

> **Important Scope Note:** Raw NASA datasets (`data/raw/`), processed runtime datasets (`data/processed/`), and frozen binary ML artifacts (`artifacts/**`) are intentionally excluded from Git. The version-controlled train-only benchmark report (`backend/app/data/rul_cv_benchmark_FD001.json`) **is** tracked so `GET /api/v1/models/benchmarks/rul` works even on a clean clone.

---

## 1. Prerequisites

- **OS:** Windows 11 (primary tested environment) or Linux/macOS.
- **IDE:** Visual Studio Code (open repository root as a single workspace).
- **Python:** Python `3.11` (`py -3.11` on Windows).
- **Docker:** Docker Desktop with **Linux containers** (WSL2 backend on Windows Home).
- **Git:** Git 2.x.

### Windows Memory Note (WSL2)
On an 8 GB RAM Windows host, Docker Desktop + WSL2 can reserve extra memory. You can optionally cap WSL2 memory in `%USERPROFILE%\.wslconfig`:
```ini
[wsl2]
memory=3GB
```

---

## 2. Clean-Clone Local Python Development

### PowerShell (Windows)
```powershell
git clone <your-repo-url> predictive-maintenance-platform
cd predictive-maintenance-platform

py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt

Copy-Item .env.example .env
```

### Linux / macOS
```bash
git clone <your-repo-url> predictive-maintenance-platform
cd predictive-maintenance-platform

python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt

cp .env.example .env
```

Update `POSTGRES_PASSWORD` (and `DATABASE_URL` if running PostgreSQL locally) inside `.env`. **Never commit `.env`.**

### Download & Validate NASA C-MAPSS `FD001`
```powershell
.\.venv\Scripts\python.exe -m ml.data.prepare --subset FD001
```
Useful flags:
- `--local-archive <path>`: extract from a previously downloaded zip archive.
- `--skip-download`: validate and preprocess existing files in `data/raw/`.
- `--force`: re-download/re-extract raw files.

### Model Artifacts (`rul-FD001-v1` and `anom-FD001-v1`)
The runtime backend loads the **frozen Phase 3 models** (`rul-FD001-v1` and `anom-FD001-v1`) — normal deployment and operation **never** retrain them.

Because binary model artifacts and processed NASA evaluation files are excluded from Git, obtain them in one of two ways:
1. **Use the frozen project artifacts** placed locally under:
   - `artifacts/rul/rul-FD001-v1/{model.joblib,preprocessor.joblib,manifest.json}`
   - `artifacts/anomaly/anom-FD001-v1/{model.joblib,preprocessor.joblib,baseline_stats.json,manifest.json}`
   - `data/processed/test_FD001_validated.csv`
   - `data/processed/ml_reports/{rul_test_evaluation_FD001.json,anomaly_test_diagnostic_FD001.json,rul_test_last_cycle_predictions_FD001.csv,rul_test_trajectory_predictions_FD001.csv}`
2. **Or regenerate locally** using the Phase 3 CLI scripts (documented in [docs/ml_methodology.md](ml_methodology.md)):
   - `ml.training.train_rul` (`--mode benchmark` then `--mode finalize`)
   - `ml.training.train_anomaly`
   - `ml.training.evaluate`

> Automated CI **does not** require these gitignored files or NASA downloads — it uses self-contained synthetic fixtures.

---

## 3. Running the Full Stack with Docker Compose

### Step 1: Create `.env` from `.env.example`
```powershell
Copy-Item .env.example .env
```
Open `.env` and replace `CHANGE_ME_LOCAL_ONLY` with a strong local password (for example, generated via `[guid]::NewGuid().ToString('N')` in PowerShell). Avoid printing `.env` contents in shared logs.

Optional: pin manifest SHA-256 hashes in `.env` (`EXPECTED_RUL_MANIFEST_SHA256`, `EXPECTED_ANOMALY_MANIFEST_SHA256`). When set, the backend rejects any missing or tampered `manifest.json` **before** unpickling joblib files.

### Step 2: Confirm Required Read-Only Mount Files Exist
`compose.yaml` sets `create_host_path: false` and `migrate` fails fast if any required file is missing or empty:

| Service | Host Path (Read-Only) | Container Path | Purpose |
| :--- | :--- | :--- | :--- |
| `migrate`, `backend` | `./artifacts/rul/rul-FD001-v1` | `/app/artifacts/rul/rul-FD001-v1` | Frozen RUL model bundle |
| `migrate`, `backend` | `./artifacts/anomaly/anom-FD001-v1` | `/app/artifacts/anomaly/anom-FD001-v1` | Frozen anomaly model bundle |
| `migrate` | `./data/processed/test_FD001_validated.csv` | `/app/data/processed/test_FD001_validated.csv` | Engine ID & cycle bounds only |
| `migrate` | `./data/processed/ml_reports/rul_test_evaluation_FD001.json` | same path under `/app/` | Offline evaluation summary |
| `migrate` | `./data/processed/ml_reports/anomaly_test_diagnostic_FD001.json` | same path under `/app/` | Offline anomaly diagnostic |
| `migrate` | `./data/processed/ml_reports/rul_test_last_cycle_predictions_FD001.csv` | same path under `/app/` | Offline last-cycle rows (100) |
| `migrate` | `./data/processed/ml_reports/rul_test_trajectory_predictions_FD001.csv` | same path under `/app/` | Offline diagnostic rows (13,096) |
| `simulator` | `./data/processed/test_FD001_validated.csv` | `/app/data/processed/test_FD001_validated.csv` | **Sensor replay only** (never RUL labels) |
| `dashboard` | *(none)* | *(none)* | Pure REST client |

### Step 3: Validate, Build & Start
If `docker` is not on your shell `PATH` in Windows PowerShell:
```powershell
$env:PATH = "C:\Program Files\Docker\Docker\resources\bin;" + $env:PATH
```

```powershell
# Validate Compose YAML and env interpolation
docker compose --env-file .env config --quiet

# Build images (first time) and start all 5 services
docker compose --env-file .env up -d --build --wait

# Inspect status and logs
docker compose --env-file .env ps -a
docker compose --env-file .env logs migrate
docker compose --env-file .env logs -f backend simulator dashboard
```

### Step 4: Access URLs
- **Streamlit Dashboard:** `http://127.0.0.1:8501`
- **FastAPI OpenAPI Docs:** `http://127.0.0.1:8000/docs`
- **Readiness Endpoint:** `http://127.0.0.1:8000/api/v1/health/ready`
- **Train-Only CV Benchmark API:** `http://127.0.0.1:8000/api/v1/models/benchmarks/rul?subset=FD001`
- **PostgreSQL:** Internal Docker network `db_net` only (no host port published by default).

### Step 5: Enabling Authentication & Initial Admin Bootstrap
In local `.env` (never committed):
1. Set `AUTH_ENABLED=true` (`DASHBOARD_AUTH_ENABLED` automatically mirrors it in `compose.yaml`).
2. Generate `SESSION_SECRET` (`>=32` chars) and a matching `SIM_API_KEY` + SHA-256 `SIMULATOR_API_KEY_HASH` (commands in [docs/authentication.md](authentication.md)).
3. Recreate only application services: `docker compose --env-file .env up -d --build backend simulator dashboard`.
4. Bootstrap the first Admin account safely inside the backend container (supplying credentials via interactive/env injection — never hardcode or commit passwords):
   ```powershell
   docker compose --env-file .env exec backend python -m backend.app.cli.create_admin
   ```
   Once signed in, administrators can manage user accounts, roles, and redacted audit logs inside **Administration**.

### Step 6: Health Checks (Including Simulator Heartbeat)
- **`postgres`:** `pg_isready -U $POSTGRES_USER -d $POSTGRES_DB`
- **`backend`:** `GET http://127.0.0.1:8000/api/v1/health/ready` (`200` when DB + both frozen models are ready; `503` otherwise)
- **`dashboard`:** `GET http://127.0.0.1:8501/_stcore/health` (`200 ok`)
- **`simulator`:** Checks `/tmp/simulator.heartbeat` (`SIM_HEARTBEAT_PATH`) is updated within the last `30s` after each successful poll (`interval: 15s`, `retries: 3`).

### Step 7: Safe PostgreSQL Backup & Restore (`pg_dump` / `pg_restore`)
Always back up the database **before** risky upgrades or migrations. Avoid executing destructive restores against live data.

```powershell
# Create a compressed custom-format backup (host-side file, never commit backups!)
docker exec pdm-platform-postgres-1 pg_dump -U pdm_user -d pdm_db -Fc -f /tmp/pdm_backup.dump
docker cp pdm-platform-postgres-1:/tmp/pdm_backup.dump .\pdm_backup.dump
docker exec pdm-platform-postgres-1 rm /tmp/pdm_backup.dump

# Restore into a SEPARATE verification/recovery database (safe, non-destructive)
docker exec pdm-platform-postgres-1 createdb -U pdm_user pdm_restore_test
docker cp .\pdm_backup.dump pdm-platform-postgres-1:/tmp/pdm_backup.dump
docker exec pdm-platform-postgres-1 pg_restore -U pdm_user -d pdm_restore_test --no-owner --exit-on-error /tmp/pdm_backup.dump
docker exec pdm-platform-postgres-1 rm /tmp/pdm_backup.dump
```
*(Delete local `.dump` files securely after verification or move them to encrypted off-host storage; never commit `.dump` files to Git.)*

### Step 8: Stop or Intentionally Reset
```powershell
# Stop containers while PRESERVING PostgreSQL data (pgdata volume)
docker compose --env-file .env down

# DESTRUCTIVE: stop containers AND wipe PostgreSQL volume (fresh re-seed on next up)
docker compose --env-file .env down -v
```

---

## 4. Container Architecture & Measured Footprint

```mermaid
flowchart LR
    Browser["Browser (127.0.0.1:8501)"] --> Dash["dashboard<br/>(Streamlit, UID 10001)"]
    Dash -->|"REST only: http://backend:8000"| API["backend<br/>(FastAPI/Uvicorn, UID 10001)"]
    Sim["simulator<br/>(Async httpx, UID 10001)"] -->|"REST only: http://backend:8000"| API
    Mig["migrate (one-shot)<br/>alembic upgrade + seed"] -->|"SQL: postgres:5432"| PG[("postgres:16-alpine<br/>(no host port)")]
    API -->|"SQLAlchemy/psycopg"| PG
    PG --> Vol[("pgdata volume")]

    subgraph db_net["db_net (internal: true)"]
        PG
        Mig
        API
    end
```

- **Two isolated networks:**
  - `db_net` (`internal: true`): `postgres`, `migrate`, `backend` only. Neither `simulator` nor `dashboard` can resolve or connect to `postgres:5432`.
  - `app_net`: `backend`, `simulator`, `dashboard`.
- **Startup order:** `postgres` (`service_healthy`) → `migrate` (`service_completed_successfully`, idempotent) → `backend` (`service_healthy`) → `simulator` + `dashboard`.
- **Inference & alert flow:** `simulator` replays authentic historical cycles to `POST /api/v1/sensor-readings` → `backend` atomically persists observation, runs frozen RUL & anomaly models, classifies health (`>50` Healthy, `20–50` Warning, `<=20` Critical), evaluates alerts (2 consecutive anomalous auto cycles required, anomaly-only alerts never Critical, deduplicated), updates `machine_latest_state`, and commits to PostgreSQL.
- **Measured local Compose RAM (`docker stats --no-stream`):**
  - Idle: **`~384 MiB`** total (`postgres 56 MiB`, `backend 174 MiB`, `simulator 87 MiB`, `dashboard 68 MiB`).
  - Active 2-engine inference: **`~400 MiB`** total.
  - 100-machine concurrent fleet (`SIM_MAX_CONCURRENCY=10`): **`~423 MiB`** total (limits total `2,176 MiB`).
- **Image disk sizes (Phase 7B):** `pdm-simulator:7b` `419 MB`, `pdm-dashboard:7b` `1.09 GB`, `pdm-backend:7b` `1.94 GB` (Linux `xgboost` wheel includes `nvidia-nccl-cu12`, ~336.6 MB).

---

## 5. Troubleshooting

| Symptom | Likely Cause | Fix |
| :--- | :--- | :--- |
| `docker` not found in PowerShell | Docker Desktop bin dir not in session `PATH` | Run `$env:PATH = "C:\Program Files\Docker\Docker\resources\bin;" + $env:PATH` (or restart terminal). |
| `error getting credentials` / `docker-credential-desktop` | Same `PATH` issue for credential helper | Prepend `C:\Program Files\Docker\Docker\resources\bin` to `PATH` before `docker build`. |
| Cannot connect to Docker daemon | Docker Desktop not running or WSL2 backend stopped | Launch Docker Desktop, wait until Engine status is green, then retry. |
| `migrate` fails: `Missing or empty required seed file` | Gitignored `data/processed/` or `artifacts/` file missing locally | Run `python -m ml.data.prepare --subset FD001` and restore/generate frozen Phase 3 artifacts. |
| `postgres` never turns healthy | Corrupt or incompatible `pgdata` volume or low memory | Inspect `docker compose --env-file .env logs postgres`; verify `.env` password matches original volume creation. |
| `migrate` fails on SQL / Alembic | Database schema conflict or interrupted run | Inspect `docker compose --env-file .env logs migrate`. `migrate` is idempotent and safe to re-run (`docker compose --env-file .env run --rm --no-deps migrate`). |
| `backend` stays unhealthy (`503`) | Model checksum mismatch, missing manifest, or DB unreachable | Set `EXPOSE_HEALTH_DETAILS=false` (default in Compose) and inspect **internal** logs: `docker compose --env-file .env logs backend`. |
| `simulator` runs but cycles do not advance | Machines are still `idle`/`paused` or completed | Open **Simulation Control** (`http://127.0.0.1:8501`), select machines, and click **Start Selected**. Check `docker compose --env-file .env logs simulator`. |
| Dashboard shows `Backend Unreachable` | Wrong `BACKEND_API_URL` or backend stopped/unhealthy | Inside Compose, keep `BACKEND_API_URL=http://backend:8000` (not `localhost`). Verify `docker compose ps` shows `backend` healthy. |
| PowerShell refuses `.venv\Scripts\Activate.ps1` | Execution policy restriction | Invoke `.\.venv\Scripts\python.exe` directly, or run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`. |
| Data unexpectedly disappeared after restart | Used `docker compose down -v` | Avoid `-v` unless intentionally wiping PostgreSQL. Plain `docker compose down` preserves `pdm-platform_pgdata`. |

---

## 6. Production Overlay (`compose.prod.yaml` + `deploy/Caddyfile`, Phase D2)

The local development workflow (`docker compose --env-file .env up -d`) remains unchanged. For a single-host HTTPS deployment behind **Caddy**, layer `compose.prod.yaml` on top of `compose.yaml` using a separate server-only `.env.prod` file (never committed):

```bash
# Validate merged local + production configuration
docker compose -f compose.yaml -f compose.prod.yaml --env-file .env.prod config --quiet

# Start stack (ONLY caddy publishes ports 80 and 443)
docker compose -f compose.yaml -f compose.prod.yaml --env-file .env.prod up -d --wait
```

### Required `.env.prod` variables (names only — never commit values)
- **Domain & TLS:** `APP_DOMAIN`, `CADDY_EMAIL`, `ALLOWED_HOSTS` *(include internal names: `<domain>,backend,127.0.0.1,localhost`)*
- **Database:** `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD` *(strong random password)*
- **Auth & Simulator:** `SESSION_SECRET` *(>=32 chars)*, `SIMULATOR_API_KEY_HASH`, `SIM_API_KEY`
- **Model Integrity Pins:** `EXPECTED_RUL_MANIFEST_SHA256`, `EXPECTED_ANOMALY_MANIFEST_SHA256`
- **Edge Hardening (optional overrides):** `ENABLE_API_DOCS` *(default `false`)*, `TRUSTED_PROXY_CIDRS` *(default `172.30.0.10/32`)*, `CADDY_EDGE_IP` *(default `172.30.0.10`)*, `EDGE_NET_SUBNET` *(default `172.30.0.0/28`)*, `HSTS_ENABLED` *(default `true`)*
- **Optional Gemini Assistant (backend only):** `ASSISTANT_ENABLED`, `ASSISTANT_PROVIDER`, `GEMINI_API_KEY`, `GEMINI_MODEL`

### Edge Routing, Proxy Trust & Security Controls
- **Caddy ([deploy/Caddyfile](../deploy/Caddyfile)):** Provisions automatic Let's Encrypt TLS, redirects HTTP → HTTPS, sets HSTS and browser security headers, strips `Authorization`/`Cookie`/`Set-Cookie`/`X-Simulator-API-Key` from access logs, blocks `/docs`, `/redoc`, and `/openapi.json` (`404`), routes `/api/*` to `backend:8000`, and proxies `/` (including Streamlit WebSocket `/_stcore/stream` with `flush_interval -1`) to `dashboard:8501`.
- **FastAPI:** Enforces `TrustedHostMiddleware` (when `ALLOWED_HOSTS` excludes `*`), disables `/docs`/`/redoc`/`/openapi.json` when `APP_ENV=production`, emits security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy`, optional `HSTS`, and `Cache-Control: no-store` on auth/admin/assistant paths), and trusts `X-Forwarded-For` **strictly** from `TRUSTED_PROXY_CIDRS` (selecting the rightmost untrusted hop to defeat spoofed headers).
- **Host firewall:** Permit only ports `22` (key-only SSH), `80`, and `443`. Never publish `5432`, `8000`, or `8501` publicly.
- **CI secret scanning ([scripts/check_secrets.py](../scripts/check_secrets.py)):** Scans tracked files for private keys, AWS keys, GitHub tokens, `sk-*` keys, and Google AI Studio key formats (`AIza...` and `AQ.Ab8...`).

### Automated Non-Destructive Backups & Safe Restore Drill
Use [scripts/backup_postgres.sh](../scripts/backup_postgres.sh) (Docker mode by default; supports `BACKUP_MODE=direct` with `DATABASE_URL` for managed PostgreSQL):

```bash
# Create & verify a custom-format backup (never modifies or deletes the database)
PG_CONTAINER=pdm-platform-postgres-1 PG_USER=pdm_user PG_DB=pdm_db \
  BACKUP_DIR=/var/backups/pdm ./scripts/backup_postgres.sh
```

The script applies `umask 077`, writes to a temporary file, verifies the archive TOC with `pg_restore --list`, atomically moves the `.dump` file into place, and prints its byte size and SHA-256 digest. Sync backups to encrypted off-host storage and run a monthly restore test into a separate database (`pdm_restore_test`).

---

## 7. Pre-Launch Checklist (Not Yet Deployed)
No live public cloud deployment has been performed yet (Phase D3+). Before exposing this platform publicly:
1. Provision a host (e.g., Hetzner CX22 or Oracle Cloud Always Free ARM), upload frozen `artifacts/` and `data/processed/` files securely, and verify SHA-256 checksums.
2. Create server-only `.env.prod` with freshly rotated secrets (rotate the local `.env` Gemini key if previously echoed in logs) and set Google AI Studio quota/billing alerts.
3. Validate Caddy TLS issuance, HTTP→HTTPS redirect, WebSockets, distinct client IPs behind the proxy, and auth/RBAC/Gemini smoke tests.
4. Schedule daily runs of `scripts/backup_postgres.sh` + off-host sync + uptime monitoring.
5. Before scaling beyond `1` Uvicorn worker/replica, replace single-worker in-memory rate limiters and assistant conversation storage with Redis or PostgreSQL backing.
6. Email verification/password reset and live Google OAuth 2.0 sign-in remain unconfigured/unverified until tested against real providers on the same-origin HTTPS domain.
