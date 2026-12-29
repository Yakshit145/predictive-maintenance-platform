# AI-Powered Predictive Maintenance & Failure Early Warning Platform

A software-only, end-to-end predictive maintenance platform built with **FastAPI**, **PostgreSQL 16**, **XGBoost / Scikit-learn**, an async **Virtual Sensor Simulator**, **Streamlit** (Dark & Light Industrial themes), and **Docker Compose** using the **NASA C-MAPSS Turbofan Engine Degradation Simulation Dataset (`FD001`)**.

> **Important Disclaimer:** Remaining Useful Life (RUL) predictions are statistical estimates under C-MAPSS simulated degradation trajectories—not guaranteed failure times. Anomaly flags and maintenance alerts highlight unusual sensor patterns relative to a healthy baseline and **never** represent confirmed mechanical failures. Physical sensor names/units are not invented where NASA's documentation does not define them.

---

## Problem Statement & Objectives

Industrial equipment degrades gradually over operating cycles. Reactive maintenance causes unexpected breakdowns, while fixed-interval servicing replaces healthy parts prematurely. This platform demonstrates a production-style software architecture that:
- Estimates **Remaining Useful Life (RUL)** across a virtual fleet of 100 turbofan engines.
- Detects **unusual sensor behavior** independently via unsupervised anomaly detection.
- Raises **configurable, deduplicated early-warning alerts** with full lifecycle history.
- Enforces **server-side authentication, RBAC, CSRF protection, and audit logging** in FastAPI.
- Provides a **read-only, evidence-grounded AI Maintenance Assistant** (disabled safely by default when no external LLM key is configured).
- Replays authentic historical observations strictly over REST without physical hardware.

---

## Key Features

- **NASA C-MAPSS `FD001` Data Pipeline:** Automated download, strict validation, train/test separation, and zero ground-truth RUL columns in live replay files.
- **Frozen XGBoost RUL Prediction (`rul-FD001-v1`):** Separate regression model with causal feature specifications, manual re-runs (`evaluate_alerts=False` by default), and strictly read-only, non-persistent what-if analysis.
- **Unsupervised Anomaly Detection (`anom-FD001-v1`):** Separate `IsolationForest` detector returning `-decision_function` scores (higher = more anomalous) and top-k univariate z-score sensor deviations (not SHAP).
- **Health Classification & Maintenance Alerts:** Configurable heuristic RUL bands (`>50` Healthy, `20 < RUL <= 50` Warning, `<=20` Critical), 2 consecutive anomalous auto-ingest cycles required before raising anomaly alerts, anomaly-only alerts **never** Critical, deduplication, acknowledgement, manual resolution, and `session_reset` transitions.
- **Fleet Monitoring & Sensor Exploration:** Interactive triage, filtering, sorting, self-history comparison, gap-aware sensor charts (no misleading interpolation across missing cycles), and correlation views.
- **Live Virtual Sensor Simulator:** Separate async `httpx` worker replaying `test_FD001_validated.csv` strictly over REST using `X-Simulator-API-Key`, with pause/resume/speed/reset controls, duplicate-cycle reconciliation, restart recovery, atomic heartbeat healthcheck (`SIM_HEARTBEAT_PATH`), and graceful `SIGTERM` drain.
- **Authentication, RBAC & Administration Control Center:** Argon2id password hashing, opaque 256-bit server-side sessions (SHA-256 hashes in PostgreSQL), `user`/`admin` RBAC, optional Google OAuth 2.0/OIDC (S256 PKCE), cookie Origin/Referer CSRF enforcement, shared auth guard on legacy standalone page wrappers, full **User Management & Audit Log Viewer** UI, and secret-redacted audit logs.
- **AI Maintenance Assistant (Read-Only):** 9 explicitly allowlisted read-only backend tools, deterministic orchestration, backend-owned evidence IDs (`E1`..`E6`), fail-closed citation validation, per-user conversation isolation, concurrency & reset-race guards (`409 conversation_busy` / `conversation_conflict`), and honest provider-disabled behavior.

---

## Architecture Overview

```mermaid
flowchart LR
    Browser["User Browser<br/>127.0.0.1:8501"] --> Dash["Streamlit Dashboard<br/>(REST only · UID 10001)"]
    Dash -->|"Bearer Auth · http://backend:8000"| API["FastAPI Backend<br/>(Auth, ML, Alerts, Assistant · UID 10001)"]
    Sim["Virtual Sensor Simulator<br/>(Async httpx · X-Simulator-API-Key · UID 10001)"] -->|"http://backend:8000"| API
    Migrate["One-Shot Migrate & Seed<br/>(Alembic + Idempotent Seed)"] -->|"SQL"| PG[("PostgreSQL 16<br/>(internal db_net)")]
    API -->|"SQLAlchemy 2.x + psycopg"| PG
    PG --> Vol[("pgdata Volume")]
```

- **Strict separation:** Neither `dashboard` nor `simulator` imports backend ORM/ML modules, connects to PostgreSQL, or reads `RUL_FD001.txt`.
- **Single source of truth:** FastAPI owns authentication, authorization, ML inference, alert state transitions, persistence, and read-only assistant orchestration.
- **Docker network isolation:** `postgres`, `migrate`, and `backend` share `db_net` (`internal: true`); `dashboard` and `simulator` connect only to `app_net`.

---

## Dashboard Pages

The dashboard uses grouped `st.navigation()` with **Dark Industrial** (default) and **Light Industrial** session themes across **8 operational/analytics pages** plus **1 additional admin page**:

| Group | Page | Access (when `AUTH_ENABLED=true`) | Purpose |
| :--- | :--- | :--- | :--- |
| **MONITOR** | **Fleet Overview** | `user`, `admin` | Fleet KPIs, session status counts, priority queue, charts, in-memory filter/sort |
| **MONITOR** | **Live Monitoring** | `user`, `admin` | Live stream tracking, RUL deltas, cycle progress, anomaly flags |
| **MONITOR** | **Machine Details** | `user`, `admin` | Diagnostics, self-history comparison, manual re-run, What-If Lab, **Ask Assistant** handoff |
| **MONITOR** | **Sensor Exploration** | `user`, `admin` | Faceted independent-axis sensor trends, z-score overlay, cycle window & gaps |
| **OPERATIONS** | **Alerts Center** | `user`, `admin` *(resolve: `admin`)* | Search/group alerts, acknowledge (`user`/`admin`), manual resolve (`admin`) |
| **OPERATIONS** | **Simulation Control** | `admin` only | Start, pause, resume, speed control, and confirmed session reset |
| **INTELLIGENCE** | **Model Analytics** | `user`, `admin` | Frozen model metadata, 16-candidate train-only CV benchmark, isolated offline evals |
| **INTELLIGENCE** | **AI Maintenance Assistant** | `user`, `admin` *(read-only)* | Grounded Q&A over backend evidence, machine/session scoping, reset confirmation |
| **ADMIN** | **Administration** *(additional admin page)* | `admin` only | User Management (activate/deactivate, role updates, last-admin protection) & on-demand Audit Log Viewer (filters, UTC date range, pagination, redacted metadata) |

---

## Screenshots (Genuine Chrome Captures)

| Dark Industrial — Fleet Overview (E5.5.1) | Light Industrial — Fleet Overview (E4)* |
| :---: | :---: |
| ![Fleet Overview Dark](docs/screenshots/fleet_overview_dark.png) | ![Fleet Overview Light](docs/screenshots/fleet_overview_light.png) |

| Dark Industrial — Machine Details (`Ask Assistant`) | Dark Industrial — AI Assistant (Provider Disabled) |
| :---: | :---: |
| ![Machine Details Dark](docs/screenshots/machine_details_dark.png) | ![AI Assistant Dark](docs/screenshots/ai_assistant_dark.png) |

| Light Industrial — AI Assistant (E5.5.1) |
| :---: |
| ![AI Assistant Light](docs/screenshots/ai_assistant_light.png) |

*\*`fleet_overview_light.png` was captured during Phase E4 verification (prior to adding `AI Maintenance Assistant` under `INTELLIGENCE`). All screenshots are genuine captures from the local Dockerized application using disposable example accounts. Updated live authenticated captures for post-E8.1/E8.3 views (including the full Administration Control Center) have not yet been recorded in the automated browser pane because it requires interactive sign-in.*

---

## ML Methodology & Verified Evaluation (`FD001`)

Full details: [docs/ml_methodology.md](docs/ml_methodology.md)

### Train/Test Separation & Engine-Grouped Validation
- All EDA, healthy-baseline analysis (`cycle <= 30`, 3,000 rows, 100/100 training engines), column selection, scaling, 16-candidate RUL benchmarking, model selection, and anomaly fitting ran **strictly on `train_FD001_validated.csv`** using **5-fold engine-grouped `GroupKFold` CV**.
- `test_FD001` and `RUL_FD001.txt` were held out and evaluated **once**, only after freezing `rul-FD001-v1` and `anom-FD001-v1` with SHA-256 manifests.
- `test_FD001_validated.csv` contains zero RUL columns; `actual_rul` is stored solely in `offline_evaluations` and never exposed during live simulation.

### Verified RUL Model Metrics (`rul-FD001-v1` — `xgboost__capped_125__inst`, 17 features)

| Evaluation Scope | `n` | MAE | RMSE | R² | NASA PHM Mean |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train 5-Fold CV — Near-EOL (`raw_rul <= 125`)** | 12,600 | 15.08 | 20.75 | 0.6746 | 20.77 |
| **Train 5-Fold CV — Overall Uncapped** | 20,631 | 34.38 | 50.81 | 0.4558 | 136,195.97 |
| **Official Final-Cycle Test (`T_obs`, held out)** | **100** | **13.26** | **18.19** | **0.8085** | **9.58** *(sum: 958.11)* |
| **Diagnostic Full-Trajectory Test (all cycles, uncapped)** | 13,096 | 44.27 | 59.36 | -0.0129 | 57,672.36 |

*These scopes measure different problems: official final-cycle evaluation checks one truncated observation per engine (`n=100`), whereas full-trajectory evaluation scores every early healthy cycle against uncapped `raw_rul` even though a `capped_125` model intentionally caps predictions at 125 cycles.*

### Unsupervised Anomaly Detection (`anom-FD001-v1`)
- `StandardScaler` + `IsolationForest` (`n_estimators=200`) trained on healthy `train_FD001` (`cycle <= 30`, 15 non-constant sensors; threshold `0.047792`).
- **Limitations:** `FD001` provides **no ground-truth anomaly labels**, so precision, recall, and F1 are intentionally not reported. Explanations (`top_deviations`) are univariate z-score proxies relative to healthy baseline—**not** TreeSHAP attributions or physical root-cause diagnoses.

---

## Authentication & Security

Full details: [docs/authentication.md](docs/authentication.md)

- **Password Hashing:** Argon2id (`argon2-cffi`, 64 MiB memory) with constant-time verification including a dummy-hash path on unknown emails.
- **Opaque Server-Side Sessions:** 256-bit random tokens; only `SHA-256(token)` is persisted in `user_sessions`. Streamlit holds the token strictly in per-user server-side `st.session_state` (`Authorization: Bearer`)—never in URLs, query parameters, or `localStorage`.
- **RBAC:** Enforced authoritatively in FastAPI (`user` vs `admin`). Self-registration always assigns `role="user"`; `X-Simulator-API-Key` is restricted strictly to `GET /api/v1/simulator/sessions/active` and `POST /api/v1/sensor-readings` (denied `403` on user/admin/assistant routes).
- **Google OAuth Backend Support:** OIDC Authorization Code + S256 PKCE with HKDF-SHA256 + `MultiFernet`-encrypted verifiers (`SESSION_SECRET` required), single-use `oauth_states`, and strict issuer/audience/nonce/`email_verified` validation (optional; returns `503` when unconfigured).
- **CSRF Protection:** Cookie-authenticated unsafe requests enforce strict `Origin`/`Referer` validation against `DASHBOARD_ORIGINS` plus the API's own origin.
- **Audit Logging:** `audit_logs` records auth, admin, assistant, simulator control (`start`, `pause`, `resume`, `reset`, `speed`), and alert (`acknowledge`, `resolve`) events with request IDs and recursive secret redaction. Failed duplicate registrations omit raw email addresses from audit records.
- **Phase E6 Hardening Controls:**
  1. Operational audit logging across simulator controls and alert acknowledgement/resolution (recording `has_note` rather than raw note text).
  2. Bounded `SlidingWindowRateLimiter` memory with periodic lazy expiry pruning and fail-closed `max_buckets`.
  3. Fail-fast `APP_ENV=production` config validation requiring model-manifest SHA-256 pins and `SIMULATOR_API_KEY_HASH` (or `SIMULATOR_API_KEY`).
  4. Alert `machine_code` / `session_id` ownership pairing validation via `resolve_session_for_machine()`.
  5. Failed-registration email privacy (omits raw email from `audit_logs.target_id` and `metadata`).
- **Container Hardening:** Non-root UID `10001`, `no-new-privileges:true`, `cap_drop: [ALL]`, internal `db_net`, no published PostgreSQL port by default, and `127.0.0.1`-only host bindings.

---

## AI Maintenance Assistant (Read-Only)

Full details: [docs/assistant.md](docs/assistant.md)

- **9 allowlisted read-only tools:** `get_fleet_overview`, `get_machine_status`, `get_machine_predictions`, `get_machine_readings`, `get_machine_anomalies`, `get_machine_alerts`, `get_model_metadata`, `get_model_evaluation`, and `search_docs` (4 allowlisted Markdown docs, marked untrusted reference material).
- **Grounded & fail-closed:** Deterministic tool routing (zero autonomous tool calling), backend-minted evidence IDs (`E1`..`E6`), recursive blocking of `actual_rul`, strict Pydantic schemas (`extra="forbid"`), and fail-closed citation validation (unverified or missing citations never return `status="success"`).
- **Conversation isolation & concurrency:** Thread-safe in-memory store keyed strictly by `(owner_key, conversation_id)`, non-blocking per-conversation busy guard (`409 conversation_busy`), optimistic `expected_version` commits (`409 conversation_conflict`), and reset-during-in-flight protection.
- **Honest provider status & limitations:**
  - Defaults to `ASSISTANT_ENABLED=false` / `ASSISTANT_PROVIDER=disabled`, disabling chat submission in the UI and **never** generating fake AI answers.
  - **Live external LLM provider integration has NOT yet been verified with a real paid API key**; provider behavior was verified using deterministic mocks.
  - Conversation storage and rate limiting are **single-worker in-memory** and clear on backend restart. Citation checks validate ID membership, not full semantic entailment of prose.

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Language** | Python `3.11` |
| **Data & ML** | NumPy, Pandas, SciPy, Scikit-learn, XGBoost, Joblib |
| **Backend & DB** | FastAPI, Uvicorn, Pydantic v2, SQLAlchemy 2.x, Alembic, PostgreSQL 16 (`psycopg[binary]`) |
| **Security** | Argon2id (`argon2-cffi`), `cryptography` (HKDF/MultiFernet), `PyJWT[crypto]`, `email-validator` |
| **Simulator** | Async Python (`asyncio` + `httpx`) |
| **Dashboard** | Streamlit `1.69`, Plotly, Requests |
| **Testing & Quality** | Pytest, HTTPX, Ruff (lint + format) |
| **Containers & CI** | Docker, Docker Compose, GitHub Actions |

---

## Repository Structure

```text
predictive-maintenance-platform/
├── .github/workflows/ci.yml      # GitHub Actions CI definition (not yet run on GitHub)
├── .streamlit/config.toml        # Dual Dark/Light native Streamlit theme config
├── .vscode/                      # Shared VS Code settings & extensions
├── docker/                       # Service Dockerfiles (backend, simulator, dashboard)
├── configs/app_config.yaml       # Non-secret defaults (URLs, subset map, alert thresholds)
├── backend/
│   ├── alembic.ini & alembic/    # Migrations (0001_initial_schema, 0002_auth_rbac_audit)
│   └── app/
│       ├── api/                  # Centralized deps + v1 routers (auth, admin, assistant, etc.)
│       ├── cli/create_admin.py   # Safe advisory-locked admin bootstrap CLI
│       ├── core/                 # Settings, Argon2id/PKCE/rate limiter, JSON logging, errors
│       ├── data/                 # Version-controlled sanitized CV benchmark JSON
│       ├── db/                   # SQLAlchemy 2.x ORM, session pool, idempotent seed
│       ├── schemas/              # Pydantic v2 request/response DTOs
│       └── services/             # ML inference, alerts, ingestion, auth, oauth, assistant/
├── simulator/app/                # Standalone async REST sensor replay worker
├── dashboard/app/                # Home shell, auth_state, api_client, design_system, views/
├── ml/                           # Data pipeline, causal features, training, artifact registry
├── tests/                        # Unit, SQLite & PostgreSQL 16 integration, AppTests
├── docs/                         # data_pipeline, ml_methodology, authentication, assistant, deployment
│   └── screenshots/              # Genuine Chrome screenshots
├── data/                         # sample/ tracked; raw/, processed/, interim/ gitignored
├── artifacts/                    # Frozen ML bundles (gitignored)
├── compose.yaml                  # 5-service isolated Docker Compose stack
├── requirements*.txt             # Split service deps + umbrella requirements.txt
└── requirements-dev.txt          # Dev, lint & testing dependencies
```

---

## Installation, Configuration & Local Run

### 1. Environment Configuration
```powershell
Copy-Item .env.example .env
```
Replace `CHANGE_ME_LOCAL_ONLY` with a strong local `POSTGRES_PASSWORD`. **Never commit `.env`.**
To test authentication end-to-end, set `AUTH_ENABLED=true`, generate a `SESSION_SECRET` (>=32 chars), and configure `SIMULATOR_API_KEY_HASH` / `SIM_API_KEY` (see [docs/authentication.md](docs/authentication.md)).
Keep `ASSISTANT_ENABLED=false` unless supplying your own backend-only `ASSISTANT_API_*` credentials (never placed in dashboard config).

### 2. Docker Compose (5-Service Local Stack)
Full guide: [docs/deployment.md](docs/deployment.md)

```powershell
# PowerShell (ensure data/processed/ and frozen artifacts/ exist locally)
docker compose --env-file .env up -d --build --wait
docker compose --env-file .env ps -a
```

### 3. Local Python Development (Windows PowerShell + VS Code)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m ml.data.prepare --subset FD001
```
Run services individually (with PostgreSQL reachable via `DATABASE_URL`):
```powershell
.\.venv\Scripts\python.exe -m alembic -c backend/alembic.ini upgrade head
.\.venv\Scripts\python.exe -m backend.app.db.seed
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
.\.venv\Scripts\python.exe -m simulator.app.main
.\.venv\Scripts\python.exe -m streamlit run dashboard/app/Home.py --server.port 8501
```

### Local Access URLs
- **Dashboard:** `http://127.0.0.1:8501`
- **API Docs (Swagger):** `http://127.0.0.1:8000/docs`
- **Readiness Check:** `http://127.0.0.1:8000/api/v1/health/ready`
- **CV Benchmark API:** `http://127.0.0.1:8000/api/v1/models/benchmarks/rul?subset=FD001`

---

## Test & Quality Verification

```powershell
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
docker compose --env-file .env config --quiet
$env:POSTGRES_TEST_URL = "postgresql+psycopg://<user>:<password>@127.0.0.1:5432/<test_db>"
.\.venv\Scripts\python.exe -m pytest
```

**Latest local Phase E8.4 PostgreSQL-backed test results** *(local machine verification — E8.1–E8.4 changes are local and uncommitted; remote GitHub Actions CI run status at `4123d35` was not queryable locally because `gh` CLI is not installed)*:
- **Pytest (PostgreSQL 16):** `225 passed, 0 failed, 0 skipped` (`1` non-blocking `StarletteDeprecationWarning` from `fastapi/testclient.py:1`).
- **Ruff lint & format:** `All checks passed!`, `160 files already formatted`.
- **Docker Compose validation:** `exit 0`.
- **Model artifact SHA-256 checksums:** All `5` files across `rul-FD001-v1` and `anom-FD001-v1` verified.

---

## Documentation

- [docs/data_pipeline.md](docs/data_pipeline.md) — NASA `FD001` download, validation, preprocessing, and ground-truth isolation.
- [docs/ml_methodology.md](docs/ml_methodology.md) — EDA, baseline drift study, feature engineering, 16-candidate CV benchmark, and final test evaluation.
- [docs/authentication.md](docs/authentication.md) — Argon2id, opaque sessions, RBAC, Google OAuth PKCE, CSRF, and admin bootstrap.
- [docs/assistant.md](docs/assistant.md) — Assistant API contract, bounded in-memory conversation store, concurrency protections, and limitations.
- [docs/deployment.md](docs/deployment.md) — Docker Compose mounts, resource footprint, troubleshooting, and clean-clone setup.

---

## Known Limitations & Future Improvements

- **No live public production deployment:** Intended for local portfolio demonstration today. Production deployment requires a reverse proxy with **HTTPS/TLS termination** (`SESSION_COOKIE_SECURE=true`, same-origin `/api` routing), managed PostgreSQL backups, monitoring, and explicit manifest SHA-256 pins.
- **AI Maintenance Assistant disabled by default:** External LLM provider integration has **not** been verified with a live paid API key; the assistant stays disabled unless configured with backend-only `ASSISTANT_API_*` credentials.
- **Google OAuth end-to-end flow unverified:** Backend PKCE/OIDC support and unit tests are implemented, but live Google OAuth sign-in has **not** been executed end-to-end (requires real OAuth credentials and a same-origin HTTPS proxy).
- **Browser reload clears Streamlit session:** By design, bearer session tokens live strictly in per-tab server-side `st.session_state` (never in URLs, cookies, or `localStorage`), so reloading the browser redirects to Sign In.
- **Single-worker in-memory stores:** Conversation history and sliding-window rate limiters live in process memory, clear on restart, and are **not** distributed across multiple workers or replicas (requires Redis or PostgreSQL backing for horizontal scaling).
- **No email verification provider:** Self-registered accounts remain `email_verified = false`; password-reset email flows are not configured.
- **Semantic entailment not checked:** Assistant citation validation checks backend evidence ID membership, not semantic entailment of prose against underlying numbers.
- **Existing deprecation warning:** Pytest emits 1 non-blocking `StarletteDeprecationWarning` (`httpx` / `starlette.testclient`).
- **Subset scope:** Validated for NASA C-MAPSS `FD001` only (`FD002`–`FD004` are future extensions).
- **Backend image size:** `pdm-backend:7b` is `1.94 GB` on disk due to NVIDIA CUDA wheels pulled by Linux `xgboost`.

---

## Responsible Usage & Dataset Attribution

Uses the **NASA C-MAPSS Turbofan Engine Degradation Simulation Data Set (`FD001`)** published by NASA's Prognostics Center of Excellence (PCoE):
- Official repository: https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/
- Configured archive (`configs/app_config.yaml`): `https://data.nasa.gov/docs/legacy/CMAPSSData.zip`
- Raw datasets (`data/raw/`), processed runtime CSVs (`data/processed/`), and binary model artifacts (`artifacts/`) are excluded from Git and never baked into Docker images.
- Do not use simulated C-MAPSS predictions for safety-critical or real-world operational maintenance decisions.
