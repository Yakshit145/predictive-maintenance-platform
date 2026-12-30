# AI-Powered Predictive Maintenance & Failure Early Warning Platform

[![CI](https://github.com/Yakshit145/predictive-maintenance-platform/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Yakshit145/predictive-maintenance-platform/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![PostgreSQL 16](https://img.shields.io/badge/PostgreSQL-16-4169E1?logo=postgresql&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Docker Compose](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)

A software-only, end-to-end industrial predictive maintenance platform that estimates **Remaining Useful Life (RUL)** and detects anomalous sensor behavior across a virtual fleet of 100 turbofan engines using the **NASA C-MAPSS `FD001`** simulation dataset.

**Key Engineering Highlights**
- **Verified RUL Performance (Official Final-Cycle Test, `n=100` held-out engines):** RMSE **`18.19`** · MAE **`13.26`** · R² **`0.8085`** *(see full scope breakdown below; these reflect one final observed cycle per engine, not full-trajectory accuracy)*.
- **Production-Style Architecture:** Isolated 5-service Docker Compose stack (`db_net internal: true`, non-root UID `10001`), SQLAlchemy 2.x + Alembic, composite foreign-key integrity, and an async REST sensor simulator with heartbeat healthcheck.
- **Security & Governance:** Argon2id hashing, SHA-256-hashed opaque server-side sessions, `user`/`admin` RBAC, CSRF protection, last-active-admin safeguards, redacted audit logs, and an Administration Control Center.
- **Verified Quality:** **`271 passed, 0 failed, 0 skipped`** in the latest full PostgreSQL-backed suite (`da72374`) · **`92 passed, 0 failed`** in the latest dashboard & navigation suite (`35bff07`). *(Latest GitHub Actions runs are available via the CI badge above.)*

> **Disclaimer:** RUL predictions are statistical estimates under simulated C-MAPSS degradation—not guaranteed failure times. Anomaly flags and maintenance alerts indicate unusual sensor patterns relative to a healthy baseline and **never** represent confirmed mechanical failures. Physical sensor names and units are intentionally omitted where NASA documentation does not define them.

---

## Problem Statement & Objectives

Reactive maintenance causes unplanned downtime, while fixed-interval servicing replaces healthy parts prematurely. This platform demonstrates a cohesive software engineering approach to predictive maintenance:
- Estimate **Remaining Useful Life (RUL)** across 100 virtual turbofan engines using causal, leakage-free ML.
- Detect **unusual sensor behavior** independently through unsupervised anomaly detection.
- Generate **configurable, deduplicated early-warning alerts** with full lifecycle tracking.
- Enforce **backend-owned authentication, RBAC, CSRF protection, and audit logging** in FastAPI.
- Provide a **read-only, evidence-grounded AI Maintenance Assistant** powered by Google Gemini (`gemini-3.5-flash-lite` in production; safely defaults to `disabled` in local dev when no API key is set).
- Replay authentic historical sensor observations strictly over REST without physical hardware.

---

## Live Demo & Free-Tier Deployment

A free-tier deployment blueprint is provided for recruiter demonstrations (**Render Free** Docker backend + **Neon Free** PostgreSQL + **Streamlit Community Cloud** frontend). Full setup instructions: [docs/render_deployment.md](docs/render_deployment.md).

- **Backend:** Render Free Web Service (`--workers 1`, binds `$PORT`, `/api/v1/health/live` & `/api/v1/health/ready`, `ENABLE_API_DOCS=false`).
- **Database:** Neon Free serverless PostgreSQL (`sslmode=require`, Alembic revision `0002_auth_rbac_audit`).
- **Frontend:** Streamlit Community Cloud (`dashboard/app/Home.py`, dependencies in `dashboard/app/requirements.txt`).
- **Production Disclosures:**
  - **Cold starts:** Render Free sleeps after `15 min` idle (`~50s` wake-up); Neon scales to zero after `5 min` idle (`~1–2s` wake-up); Streamlit Cloud sleeps after `12h`.
  - **No hosted simulator / background worker:** Render Free does not include a continuous background worker. Live telemetry ingestion is driven from the standalone simulator run externally with `SIM_API_KEY`.
  - **AI Maintenance Assistant (Google Gemini):** Production backend is configured to use Google Gemini (`gemini-3.5-flash-lite`) via the official `google-genai` SDK. `GEMINI_API_KEY` is stored exclusively as a secret in Render (`sync: false`), never in Streamlit Cloud or Git. `render.yaml` marks `ASSISTANT_ENABLED` and `ASSISTANT_PROVIDER` as `sync: false` so future Blueprint syncs preserve dashboard-managed settings.
  - **Google OAuth disabled on split-domain free hosting:** Email/password authentication and RBAC operate via Bearer tokens in per-tab `st.session_state`.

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

- **Strict service boundaries:** Neither `dashboard` nor `simulator` imports backend ORM/ML modules, connects to PostgreSQL, or reads `RUL_FD001.txt`.
- **Single source of truth:** FastAPI owns authentication, authorization, ML inference, alert transitions, persistence, and read-only assistant orchestration.
- **Network isolation:** `postgres`, `migrate`, and `backend` share `db_net` (`internal: true`); `dashboard` and `simulator` attach only to `app_net`.

### Atomic Ingestion & Alert Lifecycle

```mermaid
flowchart TD
    In["POST /api/v1/sensor-readings<br/>(X-Simulator-API-Key)"] --> Val["Validate Session Ownership,<br/>Mapping & Non-Duplicate Cycle"]
    Val --> Persist["Persist SensorReading<br/>(composite FK: session_id + machine_id)"]
    Persist --> Rul["Run Frozen XGBoost RUL Model<br/>(rul-FD001-v1)"]
    Persist --> Anom["Run Frozen IsolationForest<br/>(anom-FD001-v1)"]
    Rul --> Health["Classify Health Band<br/>(>50 Healthy · 20–50 Warning · <=20 Critical)"]
    Anom --> Streak["Update Consecutive Anomaly Streak<br/>(auto_ingest only · >=2 cycles required)"]
    Health --> Alerts["Evaluate & Deduplicate Alerts<br/>(anomalies never escalate to Critical)"]
    Streak --> Alerts
    Alerts --> State["Update machine_latest_state &<br/>session current_cycle"]
    State --> Commit["Atomic PostgreSQL Transaction Commit"]
```

### Database Entity-Relationship Diagram

```mermaid
erDiagram
    machines ||--o| machine_latest_state : "summarizes"
    machines ||--o{ simulation_sessions : "owns runs"
    simulation_sessions ||--o| machine_latest_state : "active_session_id + machine_id"
    simulation_sessions ||--o{ sensor_readings : "session_id + machine_id"
    simulation_sessions ||--o{ predictions : "session_id + machine_id"
    simulation_sessions ||--o{ anomaly_detections : "session_id + machine_id"
    simulation_sessions ||--o{ alerts : "session_id + machine_id"
    sensor_readings ||--o{ predictions : "reading_id + session_id + machine_id"
    sensor_readings ||--o{ anomaly_detections : "reading_id + session_id + machine_id"
    model_versions ||--o{ predictions : "model_version_id"
    model_versions ||--o{ anomaly_detections : "model_version_id"
    model_versions ||--o{ offline_evaluations : "isolated offline eval"
    predictions ||--o{ alerts : "optional prediction_id"
    anomaly_detections ||--o{ alerts : "optional anomaly_id"
    users ||--o{ user_sessions : "user_id"
    users ||--o{ oauth_accounts : "user_id"
    users ||--o{ audit_logs : "nullable actor_user_id"

    machines {
        int id PK
        string machine_code UK
        string subset
        int source_engine_id
        int max_available_cycle
    }
    simulation_sessions {
        string id PK
        int machine_id FK
        int run_number
        string status
        int current_cycle
        int interval_ms
    }
    sensor_readings {
        int id PK
        string session_id FK
        int machine_id FK
        int cycle
        float op_setting_1
        float sensor_1_to_21
    }
    predictions {
        int id PK
        int machine_id FK
        string session_id FK
        int reading_id FK
        int model_version_id FK
        float predicted_rul
        string health_status
        string trigger_type
    }
    anomaly_detections {
        int id PK
        int machine_id FK
        string session_id FK
        int reading_id FK
        int model_version_id FK
        boolean is_anomaly
        float anomaly_score
        int consecutive_anomaly_count
    }
    alerts {
        int id PK
        int machine_id FK
        string session_id FK
        int prediction_id FK
        int anomaly_id FK
        string alert_type
        string severity
        string status
        string resolution_reason
    }
    machine_latest_state {
        int machine_id PK
        string active_session_id FK
        string health_status
        float latest_predicted_rul
        boolean latest_anomaly_flag
        int active_alert_count
    }
    model_versions {
        int id PK
        string model_type
        string version
        string artifact_sha256
        boolean is_active
    }
    offline_evaluations {
        int id PK
        int model_version_id FK
        string eval_split
        float actual_rul
        float predicted_rul
        float residual
    }
    users {
        int id PK
        string email UK
        string role
        boolean is_active
        boolean email_verified
    }
    user_sessions {
        string id PK
        int user_id FK
        string session_token_hash UK
        datetime expires_at
        datetime revoked_at
    }
    oauth_accounts {
        int id PK
        int user_id FK
        string provider
        string provider_user_id
    }
    oauth_states {
        int id PK
        string state_hash UK
        string code_verifier_encrypted
        datetime consumed_at
    }
    audit_logs {
        int id PK
        int actor_user_id FK
        string action
        string target_type
        string outcome
        json metadata
    }
```

---

## Key REST API Endpoints

All endpoints are served under `/api/v1` (interactive docs at `http://127.0.0.1:8000/docs` in local development; disabled in production when `ENABLE_API_DOCS=false`).

| Method & Path | Access | Purpose |
| :--- | :--- | :--- |
| `POST /api/v1/sensor-readings` | `X-Simulator-API-Key` | Atomic ingestion: persists observation, runs RUL + anomaly models, evaluates alerts, updates fleet state |
| `POST /api/v1/machines/{machine_code}/predict` | `user`, `admin` | Manual re-run on the latest persisted reading (`evaluate_alerts=false` by default) |
| `POST /api/v1/predictions/what-if` | `user`, `admin` | Read-only, non-persistent what-if inference (`persisted=false`) |
| `GET /api/v1/alerts` | `user`, `admin` | Filtered alert query with `machine_code`/`session_id` ownership check (`POST .../acknowledge`, admin `POST .../resolve`) |
| `GET /api/v1/models/benchmarks/rul` | `user`, `admin` | Returns the 16-candidate train-only 5-fold `GroupKFold` CV benchmark |
| `GET /api/v1/admin/users` | `admin` (always) | Paginated user directory (`PATCH .../status`, `PATCH .../role` with last-admin protection) |
| `GET /api/v1/admin/audit-logs` | `admin` (always) | Redacted audit log query with action, outcome, actor, UTC date range, and pagination |
| `POST /api/v1/assistant/chat` | `user`, `admin` | Grounded read-only Q&A via FastAPI + Gemini (`gemini-3.5-flash-lite`) with evidence citations, rate limiting, timeouts, and concurrency guards |

Health probes: `GET /api/v1/health/live` and `GET /api/v1/health/ready` (returns `200` when DB and both frozen models are ready, `503` otherwise).

---

## Design Decisions & Trade-offs

- **Opaque server-side sessions vs. stateless JWT:** Random 256-bit tokens are returned once and only `SHA-256(token)` is persisted in `user_sessions`. *Why:* instant server-side revocation on logout, session management, or admin deactivation without maintaining a JWT denylist—trading one indexed DB lookup per request for strict revocability.
- **Engine-grouped `GroupKFold` vs. random split:** All feature selection, scaling, 16-candidate benchmarking, and anomaly fitting split strictly by `engine_id` on `train_FD001`. *Why:* random row splits leak near-identical adjacent cycles from the same engine across train and validation sets, inflating accuracy unrealistically.
- **Capped RUL training target (`capped_125`) vs. raw linear RUL:** Training caps RUL at `125` cycles while evaluation always scores against uncapped true RUL. *Why:* turbofan degradation signatures are flat early in life; capping focuses XGBoost capacity on the actionable near-end-of-life region (improving CV near-EOL RMSE while intentionally under-predicting >125-cycle healthy rows).
- **Per-conversation concurrency guard vs. global lock:** `InMemoryConversationStore` guards turns with a lightweight `_inflight` set (`409 conversation_busy`), optimistic `expected_version` commits (`409 conversation_conflict`), and reset-in-flight tombstones—without holding the lock across external LLM HTTP calls. *Trade-off:* single-worker in-memory design keeps local deployment simple, while horizontal scaling requires Redis or PostgreSQL backing.
- **Composite foreign keys & partial unique indexes in PostgreSQL:** Child tables (`sensor_readings`, `predictions`, `anomaly_detections`, `alerts`, `machine_latest_state`) reference composite keys `(session_id, machine_id)` (and `(reading_id, session_id, machine_id)`), and partial unique indexes enforce at most one active session per machine and one active alert per `(machine_id, session_id, alert_type)`. *Why:* prevents cross-machine data corruption and duplicate active alerts directly inside PostgreSQL rather than relying solely on application checks.

---

## Dashboard Pages

Grouped `st.navigation()` with **Dark Industrial** (default) and **Light Industrial** session themes:

| Group | Page | Access (when `AUTH_ENABLED=true`) | Purpose |
| :--- | :--- | :--- | :--- |
| **MONITOR** | **Fleet Overview** | `user`, `admin` | Fleet KPIs, session status counts, dynamic RUL threshold histogram, priority triage, in-memory filter/sort |
| **MONITOR** | **Live Monitoring** | `user`, `admin` | Live stream tracking, explicit session pinning, truncation warnings, RUL deltas |
| **MONITOR** | **Machine Details** | `user`, `admin` | Diagnostics, self-history comparison, **`Manual & What-If`** lab, **Ask Assistant** handoff |
| **MONITOR** | **Sensor Exploration** | `user`, `admin` | Faceted independent-axis sensor trends, z-score overlay, cycle gaps, cross-machine comparison with error warnings |
| **OPERATIONS** | **Alerts Center** | `user`, `admin` *(resolve: `admin`)* | Search/group alerts, capped-window clarity, acknowledge (`user`/`admin`), manual resolve (`admin`), on-demand resolved history |
| **INTELLIGENCE** | **Model Analytics** | `user`, `admin` | Frozen model metadata, full-width KPI cards, 16-candidate train-only CV benchmark, isolated offline evals |
| **INTELLIGENCE** | **AI Maintenance Assistant** | `user`, `admin` *(read-only)* | Grounded Gemini Q&A over backend evidence citations, machine/session scoping, timeout/rate-limit handling, and reset confirmation |
| **ADMIN** | **Simulation Control** | `admin` only | Start, pause, resume, speed control, batch progress feedback, and confirmed session reset |
| **ADMIN** | **Administration** | `admin` only | Full **User Management** (activate/deactivate, role updates, last-admin protection) & on-demand **Audit Log Viewer** |

---

## Screenshots

> The two **AI Maintenance Assistant** screenshots below are genuine captures from the deployed **Streamlit Community Cloud + Render Gemini (`gemini-3.5-flash-lite`)** production app (sidebar collapsed for privacy). The other three images are historical local captures from earlier verification runs using disposable example accounts.

| Dark Industrial — Fleet Overview *(Idle, Historical)* | Light Industrial — Fleet Overview *(Pre-Assistant, Historical)* |
| :---: | :---: |
| ![Fleet Overview Dark](docs/screenshots/fleet_overview_dark.png) | ![Fleet Overview Light](docs/screenshots/fleet_overview_light.png) |

| Dark Industrial — Machine Details *(Idle, Historical)* | Dark Industrial — AI Assistant *(Live Production Gemini)* |
| :---: | :---: |
| ![Machine Details Dark](docs/screenshots/machine_details_dark.png) | ![AI Assistant Dark](docs/screenshots/ai_assistant_dark.png) |

| Light Industrial — AI Assistant *(Live Production Gemini)* |
| :---: |
| ![AI Assistant Light](docs/screenshots/ai_assistant_light.png) |

**Pending latest authenticated wide (`1440×900`) screenshots:** `fleet_overview_populated_dark.png`, `model_analytics_dark.png`, `machine_details_populated_dark.png`, `sensor_exploration_dark.png`, `alerts_center_dark.png`, and `admin_control_center_dark.png`.

---

## ML Methodology & Verified Evaluation (`FD001`)

Full details: [docs/ml_methodology.md](docs/ml_methodology.md)

- **Train/test separation:** Healthy-baseline study (`cycle <= 30`, 3,000 rows, 100/100 engines), feature selection, scaling, 16-candidate benchmarking, and anomaly fitting ran strictly on `train_FD001_validated.csv` with 5-fold engine-grouped `GroupKFold` CV.
- **Held-out test set:** `test_FD001` and `RUL_FD001.txt` were evaluated once after freezing `rul-FD001-v1` and `anom-FD001-v1` with SHA-256 manifests. `test_FD001_validated.csv` contains zero RUL columns; `actual_rul` lives solely in `offline_evaluations`.

| Evaluation Scope (`rul-FD001-v1`, 17 features, `capped_125`) | `n` | MAE | RMSE | R² | NASA PHM Mean |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train 5-Fold CV — Near-EOL (`raw_rul <= 125`)** | 12,600 | 15.08 | 20.75 | 0.6746 | 20.77 |
| **Train 5-Fold CV — Overall Uncapped** | 20,631 | 34.38 | 50.81 | 0.4558 | 136,195.97 |
| **Official Final-Cycle Test (`T_obs`, held out)** | **100** | **13.26** | **18.19** | **0.8085** | **9.58** *(sum: 958.11)* |
| **Diagnostic Full-Trajectory Test (all cycles, uncapped)** | 13,096 | 44.27 | 59.36 | -0.0129 | 57,672.36 |

*These scopes measure different problems: official final-cycle evaluation checks one truncated observation per engine (`n=100`), whereas full-trajectory evaluation scores every early healthy cycle against uncapped `raw_rul` even though a `capped_125` model intentionally caps predictions at 125 cycles.*

**Anomaly Detection (`anom-FD001-v1`):** `StandardScaler` + `IsolationForest` (`n_estimators=200`, 15 non-constant sensors, threshold `0.047792`). `FD001` contains no ground-truth anomaly labels, so precision/recall/F1 are intentionally not reported; `top_deviations` are univariate z-score proxies rather than TreeSHAP attributions.

---

## Security & Authentication Summary

Full details: [docs/authentication.md](docs/authentication.md)

- **Passwords & Sessions:** Argon2id hashing (64 MiB memory, dummy-hash timing protection), opaque 256-bit tokens (only `SHA-256(token)` persisted). Streamlit stores tokens strictly in per-tab server-side `st.session_state` (`Authorization: Bearer`)—never in URLs, query parameters, cookies, or `localStorage`.
- **RBAC & Service Isolation:** `user` vs `admin` enforced authoritatively in FastAPI (`require_admin_always` on `/api/v1/admin/*`). `X-Simulator-API-Key` grants access strictly to active-session polling and sensor ingestion. Legacy standalone `dashboard/app/pages/*.py` wrappers invoke the shared auth gate (`enforce_standalone_page_auth`).
- **OAuth, CSRF & Hardening:** Optional Google OAuth 2.0/OIDC (S256 PKCE, HKDF-SHA256 + `MultiFernet`-encrypted verifiers), cookie `Origin`/`Referer` CSRF enforcement, bounded `SlidingWindowRateLimiter`, fail-fast production config validation requiring SHA-256 manifest pins and simulator key config, alert `machine_code`/`session_id` ownership validation, privacy-safe failed-registration audit entries, and container hardening (UID `10001`, `no-new-privileges:true`, `cap_drop: [ALL]`, internal `db_net`).

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Language** | Python `3.11` |
| **Data & ML** | NumPy, Pandas, SciPy, Scikit-learn, XGBoost, Joblib |
| **Backend & DB** | FastAPI, Uvicorn, Pydantic v2, SQLAlchemy 2.x, Alembic, PostgreSQL 16 (`psycopg[binary]`) |
| **AI Assistant** | Official `google-genai` Python SDK (`gemini-3.5-flash-lite`, 9 backend-owned read-only tools, evidence citations; local default `disabled`) |
| **Security** | Argon2id (`argon2-cffi`), `cryptography` (HKDF/MultiFernet), `PyJWT[crypto]`, `email-validator` |
| **Simulator** | Async Python (`asyncio` + `httpx`) with atomic heartbeat healthcheck |
| **Dashboard** | Streamlit `1.69`, Plotly, Requests |
| **Testing & CI** | Pytest, HTTPX, Ruff (lint + format), GitHub Actions |
| **Containers** | Docker, Docker Compose |

---

## Repository Structure

```text
predictive-maintenance-platform/
├── .github/workflows/ci.yml      # GitHub Actions CI workflow
├── .streamlit/config.toml        # Dual Dark/Light native Streamlit theme config
├── docker/                       # Service Dockerfiles (backend, simulator, dashboard)
├── deploy/                       # Reverse-proxy config (Caddyfile) for self-hosted HTTPS
├── scripts/                      # Hygiene scanner, artifact packager, Postgres backup script
├── configs/app_config.yaml       # Non-secret defaults (URLs, subset map, alert thresholds)
├── backend/
│   ├── alembic.ini & alembic/    # Migrations (0001_initial_schema, 0002_auth_rbac_audit)
│   ├── start_render.sh           # Render Free startup (artifact verify + single-worker Uvicorn)
│   └── app/                      # FastAPI routers, deps, schemas, DB, auth, ML, assistant/, cli/
├── simulator/app/                # Standalone async REST replay worker + heartbeat
├── dashboard/app/                # Home shell, auth_state, api_client, design_system, views/, requirements.txt
├── ml/                           # Data pipeline, causal features, training, registry
├── tests/                        # Unit, SQLite & PostgreSQL 16 integration, AppTests
├── docs/                         # data_pipeline, ml_methodology, authentication, assistant, deployment, render_deployment
│   └── screenshots/              # Genuine Chrome captures
├── data/                         # sample/ tracked; raw/, processed/, interim/ gitignored
├── artifacts/                    # Frozen ML bundles (gitignored)
├── compose.yaml                  # 5-service isolated local Docker Compose stack
├── compose.prod.yaml             # Production HTTPS overlay (Caddy + hardened backend)
├── render.yaml                   # Render Free Docker Blueprint
└── requirements*.txt             # Split service deps + umbrella & dev requirements
```

---

## Quick Start

Full guide (including safe `pg_dump`/`pg_restore` backup & restore, admin bootstrap, and troubleshooting): [docs/deployment.md](docs/deployment.md)

### Docker Compose — Windows PowerShell
```powershell
Copy-Item .env.example .env
# Edit .env and set a strong POSTGRES_PASSWORD (plus AUTH_ENABLED/SESSION_SECRET/SIM_* keys for auth)
docker compose --env-file .env up -d --build --wait
docker compose --env-file .env ps -a
```

### Docker Compose — Linux / macOS
```bash
cp .env.example .env
# Edit .env and set a strong POSTGRES_PASSWORD (plus AUTH_ENABLED/SESSION_SECRET/SIM_* keys for auth)
docker compose --env-file .env up -d --build --wait
docker compose --env-file .env ps -a
```

### Local Python Development (Windows PowerShell)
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

## Test & CI Verification

```powershell
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
docker compose --env-file .env config --quiet
$env:POSTGRES_TEST_URL = "postgresql+psycopg://<user>:<password>@127.0.0.1:5432/<test_db>"
.\.venv\Scripts\python.exe -m pytest
```

- **Full PostgreSQL-backed suite (commit `da72374`):** **`271 passed, 0 failed, 0 skipped`**.
- **Dashboard & navigation suite (commit `35bff07`):** **`92 passed, 0 failed`** (`1` non-blocking `StarletteDeprecationWarning`), Ruff lint & format passed, secret scanner clean (`217` tracked files).
- **GitHub Actions CI:** Workflow definitions live in `.github/workflows/ci.yml` (*Repository & Artifact Hygiene*, *Code Quality (Ruff)*, *Automated Tests*, and *Docker Build & Compose Validation*). See the CI badge at the top of this README for current run status.

---

## Documentation

- [docs/data_pipeline.md](docs/data_pipeline.md) — NASA `FD001` download, validation, preprocessing, and ground-truth isolation.
- [docs/ml_methodology.md](docs/ml_methodology.md) — EDA, baseline drift study, feature engineering, 16-candidate CV benchmark, and final test evaluation.
- [docs/authentication.md](docs/authentication.md) — Argon2id, opaque sessions, RBAC, Google OAuth PKCE, CSRF, admin bootstrap, and Admin Center.
- [docs/assistant.md](docs/assistant.md) — Google AI Studio setup (`GEMINI_API_KEY`/`GEMINI_MODEL`), 9 read-only tools, bounded function calling, concurrency protections, and limitations.
- [docs/deployment.md](docs/deployment.md) — Docker Compose mounts, simulator healthcheck, `pg_dump`/`pg_restore` backups, production checklist, and troubleshooting.
- [docs/render_deployment.md](docs/render_deployment.md) — Free-tier deployment guide (Render Free + Neon Free + Streamlit Community Cloud).

---

## Known Limitations & Future Improvements

- **Free-tier demo deployment limitations:** Deployed demo uses Render Free (single worker, `15 min` idle sleep / `~50s` cold start, no hosted simulator worker), Neon Free PostgreSQL (`5 min` idle scale-to-zero), and Streamlit Community Cloud. For always-on self-hosted HTTPS with Google OAuth, use `compose.prod.yaml` and `deploy/Caddyfile`.
- **AI Maintenance Assistant (Google Gemini production integration):** The backend integrates Google's official `google-genai` Python SDK (`google-genai>=1.0,<3.0`, model `gemini-3.5-flash-lite`) with bounded read-only function calling across 9 allowlisted tools, evidence citations (`E1..E6`), strict `actual_rul` ground-truth isolation, backend timeouts (`ASSISTANT_TIMEOUT_S=25s`), per-user rate limiting (`20/min`), and redacted error handling. Streamlit communicates exclusively through FastAPI over Bearer auth, and `GEMINI_API_KEY` is stored solely as a Render secret (`sync: false` in `render.yaml`). Local development continues to default safely to `disabled` when no key is set. See [docs/assistant.md](docs/assistant.md).
- **Google OAuth end-to-end flow unverified:** Backend PKCE/OIDC support and unit tests are implemented, but live Google OAuth sign-in has **not** been executed end-to-end.
- **Browser reload clears Streamlit session:** Bearer tokens live strictly in per-tab server-side `st.session_state` (never in URLs, cookies, or `localStorage`), so reloading the browser redirects to Sign In.
- **Single-worker in-memory stores:** Conversation history and sliding-window rate limiters live in process memory, clear on restart, and are **not** distributed across multiple workers/replicas (Redis or PostgreSQL backing required for horizontal scaling).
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
