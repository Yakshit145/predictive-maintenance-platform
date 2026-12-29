"""Read-side query service for overview KPIs, machines, analytics, alerts, and evals."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.errors import (
    ConflictError,
    DomainValidationError,
    ModelUnavailableError,
    NotFoundError,
)
from backend.app.db.base import utc_now
from backend.app.db.models import (
    Alert,
    AnomalyDetection,
    Machine,
    MachineLatestState,
    ModelVersion,
    OfflineEvaluation,
    Prediction,
    SensorReading,
    SimulationSession,
)
from backend.app.services.alert_engine import count_active_alerts_for_machine
from backend.app.services.model_loader import ModelManager


def get_machine_or_404(db: Session, machine_code: str) -> Machine:
    machine = db.execute(
        select(Machine).where(Machine.machine_code == machine_code)
    ).scalar_one_or_none()
    if machine is None:
        raise NotFoundError(f"Machine '{machine_code}' not found.", code="machine_not_found")
    return machine


def resolve_session_for_machine(
    db: Session,
    machine: Machine,
    session_id: str | None = None,
) -> SimulationSession | None:
    if session_id is not None:
        session = db.get(SimulationSession, session_id)
        if session is None:
            raise NotFoundError(
                f"Simulation session '{session_id}' not found.", code="session_not_found"
            )
        if session.machine_id != machine.id:
            raise ConflictError(
                f"Session '{session_id}' does not belong to machine '{machine.machine_code}'.",
                code="machine_session_mismatch",
            )
        return session
    state = db.get(MachineLatestState, machine.id)
    if state and state.active_session_id:
        return db.get(SimulationSession, state.active_session_id)
    return db.execute(
        select(SimulationSession)
        .where(SimulationSession.machine_id == machine.id)
        .order_by(SimulationSession.run_number.desc())
        .limit(1)
    ).scalar_one_or_none()


def get_dashboard_overview(db: Session) -> dict[str, Any]:
    states = db.execute(select(MachineLatestState)).scalars().all()
    total = len(states)
    idle_no_data = sum(1 for s in states if s.health_status == "idle_no_data")
    healthy = sum(1 for s in states if s.health_status == "healthy")
    warning = sum(1 for s in states if s.health_status == "warning")
    critical = sum(1 for s in states if s.health_status == "critical")
    anomaly_flagged = sum(1 for s in states if s.latest_anomaly_flag is True)
    rul_vals = [float(s.latest_predicted_rul) for s in states if s.latest_predicted_rul is not None]

    active_alerts = int(
        db.execute(select(func.count(Alert.id)).where(Alert.status == "active")).scalar_one()
    )
    critical_alerts = int(
        db.execute(
            select(func.count(Alert.id)).where(
                Alert.status == "active",
                Alert.severity == "critical",
            )
        ).scalar_one()
    )

    return {
        "total_machines": total,
        "idle_no_data": idle_no_data,
        "healthy": healthy,
        "warning": warning,
        "critical": critical,
        "anomaly_flagged": anomaly_flagged,
        "active_alerts": active_alerts,
        "critical_alerts": critical_alerts,
        "machines_with_predictions": len(rul_vals),
        # Strictly NULL when zero predictions exist (never fabricate defaults).
        "avg_predicted_rul": (sum(rul_vals) / len(rul_vals)) if rul_vals else None,
    }


def list_machines(
    db: Session,
    subset: str | None = None,
    health_status: str | None = None,
    anomaly_only: bool = False,
    search: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> tuple[list[tuple[Machine, MachineLatestState | None]], int]:
    base_stmt = select(Machine, MachineLatestState).outerjoin(
        MachineLatestState, MachineLatestState.machine_id == Machine.id
    )
    if subset:
        base_stmt = base_stmt.where(Machine.subset == subset.upper())
    if health_status:
        base_stmt = base_stmt.where(MachineLatestState.health_status == health_status)
    if anomaly_only:
        base_stmt = base_stmt.where(MachineLatestState.latest_anomaly_flag.is_(True))
    if search:
        pattern = f"%{search.strip()}%"
        base_stmt = base_stmt.where(
            Machine.machine_code.ilike(pattern) | Machine.display_name.ilike(pattern)
        )

    total = int(db.execute(select(func.count()).select_from(base_stmt.subquery())).scalar_one())
    rows = list(
        db.execute(base_stmt.order_by(Machine.machine_code.asc()).limit(limit).offset(offset)).all()
    )
    return rows, total


def compute_sensor_correlations(
    db: Session,
    machine_code: str,
    session_id: str | None = None,
) -> dict[str, Any]:
    machine = get_machine_or_404(db, machine_code)
    session = resolve_session_for_machine(db, machine, session_id=session_id)
    if session is None:
        raise DomainValidationError("No session found for correlation analysis.")

    rows = (
        db.execute(
            select(SensorReading)
            .where(SensorReading.session_id == session.id)
            .order_by(SensorReading.cycle.asc())
        )
        .scalars()
        .all()
    )
    if len(rows) < 2:
        raise DomainValidationError(
            "At least 2 sensor observations are required to compute correlations.",
            code="insufficient_samples",
            details={"sample_count": len(rows)},
        )

    sensor_cols = [f"sensor_{i}" for i in range(1, 22)]
    df = pd.DataFrame([{col: float(getattr(r, col)) for col in sensor_cols} for r in rows])
    constant = [c for c in sensor_cols if df[c].std(ddof=0) <= 1e-12]
    variable = [c for c in sensor_cols if c not in constant]

    matrix: dict[str, dict[str, float | None]] = {}
    if variable:
        corr_df = df[variable].corr(method="spearman")
        for r_col in variable:
            matrix[r_col] = {
                c_col: (
                    None if pd.isna(corr_df.loc[r_col, c_col]) else float(corr_df.loc[r_col, c_col])
                )
                for c_col in variable
            }
    return {
        "machine_code": machine.machine_code,
        "session_id": session.id,
        "sample_count": len(rows),
        "sensors": variable,
        "constant_sensors_omitted": constant,
        "matrix": matrix,
    }


def acknowledge_alert(db: Session, alert_id: int, note: str | None = None) -> Alert:
    alert = db.get(Alert, alert_id)
    if alert is None:
        raise NotFoundError(f"Alert {alert_id} not found.", code="alert_not_found")
    if alert.is_acknowledged:
        raise ConflictError(
            f"Alert {alert_id} is already acknowledged.",
            code="alert_already_acknowledged",
        )
    alert.is_acknowledged = True
    alert.acknowledged_at = utc_now()
    alert.acknowledgement_note = note
    db.commit()
    db.refresh(alert)
    return alert


def resolve_alert_manually(db: Session, alert_id: int) -> Alert:
    alert = db.get(Alert, alert_id)
    if alert is None:
        raise NotFoundError(f"Alert {alert_id} not found.", code="alert_not_found")
    if alert.status == "resolved":
        raise ConflictError(
            f"Alert {alert_id} is already resolved.",
            code="alert_already_resolved",
        )
    session = db.get(SimulationSession, alert.session_id)
    now = utc_now()
    alert.status = "resolved"
    alert.resolved_at = now
    alert.resolved_cycle = session.current_cycle if session else alert.operating_cycle
    alert.resolution_reason = "manual_resolution"
    db.flush()

    state = db.get(MachineLatestState, alert.machine_id)
    if state is not None:
        state.active_alert_count = count_active_alerts_for_machine(db, alert.machine_id)
        state.updated_at = now

    db.commit()
    db.refresh(alert)
    return alert


def list_offline_evaluations(
    db: Session,
    version: str,
    eval_split: str = "test_final_last_cycle",
) -> tuple[ModelVersion, list[OfflineEvaluation]]:
    mv = db.execute(
        select(ModelVersion).where(ModelVersion.version == version)
    ).scalar_one_or_none()
    if mv is None:
        raise NotFoundError(f"Model version '{version}' not found.", code="model_not_found")
    rows = (
        db.execute(
            select(OfflineEvaluation)
            .where(
                OfflineEvaluation.model_version_id == mv.id,
                OfflineEvaluation.eval_split == eval_split,
            )
            .order_by(OfflineEvaluation.engine_id.asc(), OfflineEvaluation.cycle.asc())
        )
        .scalars()
        .all()
    )
    return mv, list(rows)


def list_predictions_for_machine(
    db: Session,
    machine_code: str,
    session_id: str | None = None,
    limit: int = 200,
    offset: int = 0,
) -> tuple[list[tuple[Prediction, str]], int]:
    machine = get_machine_or_404(db, machine_code)
    stmt = (
        select(Prediction, ModelVersion.version)
        .join(ModelVersion, ModelVersion.id == Prediction.model_version_id)
        .where(Prediction.machine_id == machine.id)
    )
    if session_id is not None:
        resolve_session_for_machine(db, machine, session_id=session_id)
        stmt = stmt.where(Prediction.session_id == session_id)
    total = int(db.execute(select(func.count()).select_from(stmt.subquery())).scalar_one())
    rows = list(
        db.execute(
            stmt.order_by(Prediction.cycle.desc(), Prediction.id.desc()).limit(limit).offset(offset)
        ).all()
    )
    return rows, total


def list_anomalies(
    db: Session,
    machine_code: str | None = None,
    session_id: str | None = None,
    only_flagged: bool = False,
    min_score: float | None = None,
    limit: int = 200,
    offset: int = 0,
) -> tuple[list[tuple[AnomalyDetection, str, str]], int]:
    stmt = (
        select(AnomalyDetection, Machine.machine_code, ModelVersion.version)
        .join(Machine, Machine.id == AnomalyDetection.machine_id)
        .join(ModelVersion, ModelVersion.id == AnomalyDetection.model_version_id)
    )
    if machine_code is not None:
        machine = get_machine_or_404(db, machine_code)
        stmt = stmt.where(AnomalyDetection.machine_id == machine.id)
        if session_id is not None:
            resolve_session_for_machine(db, machine, session_id=session_id)
    if session_id is not None:
        stmt = stmt.where(AnomalyDetection.session_id == session_id)
    if only_flagged:
        stmt = stmt.where(AnomalyDetection.is_anomaly.is_(True))
    if min_score is not None:
        stmt = stmt.where(AnomalyDetection.anomaly_score >= min_score)

    total = int(db.execute(select(func.count()).select_from(stmt.subquery())).scalar_one())
    rows = list(
        db.execute(
            stmt.order_by(AnomalyDetection.created_at.desc(), AnomalyDetection.id.desc())
            .limit(limit)
            .offset(offset)
        ).all()
    )
    return rows, total


_BENCHMARK_FORBIDDEN_KEYS: frozenset[str] = frozenset(
    {
        "actual_rul",
        "true_rul",
        "test_predictions",
        "test_evaluation",
        "test_evaluation_official_last_cycle",
        "test_evaluation_diagnostic_full_trajectory",
        "test_labels",
        "rul_fd001",
        "y_test",
    }
)
_BENCHMARK_UNAVAILABLE_FIELDS: list[str] = [
    "per_fold_metrics",
    "output_feature_count",
    "training_time_seconds",
    "inference_time_ms",
    "benchmark_created_at_utc",
]
_BENCHMARK_METRIC_KEYS: tuple[str, ...] = (
    "n_samples",
    "mae",
    "rmse",
    "r2",
    "nasa_phm_score",
    "nasa_phm_mean",
)
_BENCHMARK_ALLOWED_SORTS: dict[str, Any] = {
    "near_eol_rmse": lambda c: (c["near_eol_le_125"]["rmse"], c["candidate_id"]),
    "overall_rmse": lambda c: (c["overall_uncapped"]["rmse"], c["candidate_id"]),
    "near_eol_phm_mean": lambda c: (c["near_eol_le_125"]["nasa_phm_mean"], c["candidate_id"]),
    "candidate_id": lambda c: c["candidate_id"],
}


def _assert_no_forbidden_benchmark_keys(obj: Any, path: str = "$") -> None:
    if isinstance(obj, dict):
        for key, value in obj.items():
            if str(key).lower() in _BENCHMARK_FORBIDDEN_KEYS:
                raise ModelUnavailableError(
                    f"Benchmark artifact contains disallowed field '{key}' at {path}.",
                    code="benchmark_invalid",
                )
            _assert_no_forbidden_benchmark_keys(value, f"{path}.{key}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_no_forbidden_benchmark_keys(item, f"{path}[{idx}]")


def _extract_metric_block(raw_block: Any, label: str, candidate_id: str) -> dict[str, Any]:
    if not isinstance(raw_block, dict):
        raise ModelUnavailableError(
            f"Benchmark candidate '{candidate_id}' is missing metric block '{label}'.",
            code="benchmark_invalid",
        )
    missing = [k for k in _BENCHMARK_METRIC_KEYS if k not in raw_block]
    if missing:
        raise ModelUnavailableError(
            f"Benchmark candidate '{candidate_id}' metric block '{label}' missing keys: {missing}.",
            code="benchmark_invalid",
        )
    return {
        "n_samples": int(raw_block["n_samples"]),
        "mae": float(raw_block["mae"]),
        "rmse": float(raw_block["rmse"]),
        "r2": float(raw_block["r2"]),
        "nasa_phm_score": float(raw_block["nasa_phm_score"]),
        "nasa_phm_mean": float(raw_block["nasa_phm_mean"]),
    }


def _resolve_benchmark_path(benchmark_dir: Path, subset: str) -> tuple[str, Path]:
    normalized = subset.upper().strip()
    if not re.fullmatch(r"[A-Z0-9_-]{1,16}", normalized):
        raise DomainValidationError(
            f"Invalid benchmark subset '{subset}'.",
            code="invalid_benchmark_subset",
        )
    base = benchmark_dir.resolve()
    report_path = (base / f"rul_cv_benchmark_{normalized}.json").resolve()
    if report_path.parent != base:
        raise DomainValidationError(
            f"Invalid benchmark subset '{subset}'.",
            code="invalid_benchmark_subset",
        )
    return normalized, report_path


def load_rul_cv_benchmark(
    settings: Settings,
    subset: str,
    model_manager: ModelManager | None = None,
    sort_by: str = "near_eol_rmse",
) -> dict[str, Any]:
    """Load the sanitized train-only CV benchmark JSON and cross-reference active manifest."""
    if sort_by not in _BENCHMARK_ALLOWED_SORTS:
        raise DomainValidationError(
            f"Unsupported sort_by '{sort_by}'. Allowed: {sorted(_BENCHMARK_ALLOWED_SORTS)}.",
            code="invalid_benchmark_sort",
        )

    normalized, report_path = _resolve_benchmark_path(settings.benchmark_data_dir, subset)
    if not report_path.is_file():
        raise NotFoundError(
            f"RUL cross-validation benchmark for subset '{normalized}' was not found.",
            code="benchmark_not_found",
            details={"subset": normalized},
        )

    try:
        raw = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        raise ModelUnavailableError(
            f"Benchmark artifact for subset '{normalized}' could not be parsed.",
            code="benchmark_invalid",
            details={"subset": normalized, "reason": str(exc)},
        ) from exc

    if not isinstance(raw, dict):
        raise ModelUnavailableError(
            "Benchmark artifact must be a JSON object.",
            code="benchmark_invalid",
        )
    _assert_no_forbidden_benchmark_keys(raw)

    raw_results = raw.get("results")
    if not isinstance(raw_results, list) or not raw_results:
        raise ModelUnavailableError(
            "Benchmark artifact must contain a non-empty 'results' list.",
            code="benchmark_invalid",
        )

    required_candidate_keys = (
        "candidate_id",
        "algorithm",
        "target_strategy",
        "feature_mode",
        "window_size",
        "params",
        "n_splits",
        "avg_dropped_columns",
        "fold_rmse_mean",
        "fold_rmse_std",
        "fold_near_eol_rmse_mean",
        "fold_near_eol_rmse_std",
        "overall_uncapped",
        "near_eol_le_125",
    )

    candidates: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for entry in raw_results:
        if not isinstance(entry, dict):
            raise ModelUnavailableError(
                "Each benchmark candidate entry must be an object.",
                code="benchmark_invalid",
            )
        missing = [k for k in required_candidate_keys if k not in entry]
        if missing:
            cid = str(entry.get("candidate_id") or "<unknown>")
            raise ModelUnavailableError(
                f"Benchmark candidate '{cid}' is missing required keys: {missing}.",
                code="benchmark_invalid",
            )
        cid = str(entry["candidate_id"])
        if cid in seen_ids:
            raise ModelUnavailableError(
                f"Duplicate candidate_id '{cid}' found in benchmark artifact.",
                code="benchmark_invalid",
            )
        seen_ids.add(cid)
        params = entry["params"]
        if not isinstance(params, dict):
            raise ModelUnavailableError(
                f"Benchmark candidate '{cid}' field 'params' must be an object.",
                code="benchmark_invalid",
            )
        candidates.append(
            {
                "candidate_id": cid,
                "algorithm": str(entry["algorithm"]),
                "target_strategy": str(entry["target_strategy"]),
                "feature_mode": str(entry["feature_mode"]),
                "window_size": int(entry["window_size"]),
                "params": dict(params),
                "n_splits": int(entry["n_splits"]),
                "avg_dropped_columns": float(entry["avg_dropped_columns"]),
                "fold_rmse_mean": float(entry["fold_rmse_mean"]),
                "fold_rmse_std": float(entry["fold_rmse_std"]),
                "fold_near_eol_rmse_mean": float(entry["fold_near_eol_rmse_mean"]),
                "fold_near_eol_rmse_std": float(entry["fold_near_eol_rmse_std"]),
                "overall_uncapped": _extract_metric_block(
                    entry["overall_uncapped"], "overall_uncapped", cid
                ),
                "near_eol_le_125": _extract_metric_block(
                    entry["near_eol_le_125"], "near_eol_le_125", cid
                ),
                "is_selected": False,
            }
        )

    # Cross-reference frozen active RUL manifest only when subset matches (never invent fields).
    selection: dict[str, Any] = {
        "selected_model_version": None,
        "selected_candidate_id": None,
        "selection_rationale": None,
        "test_set_used_during_selection": None,
        "selection_source": None,
        "selection_verified_in_benchmark": False,
    }
    manifest: dict[str, Any] | None = None
    if model_manager is not None and model_manager.rul_bundle is not None:
        manifest = model_manager.rul_bundle.manifest
    elif settings.active_rul_artifact_dir.joinpath("manifest.json").is_file():
        try:
            loaded = json.loads(
                (settings.active_rul_artifact_dir / "manifest.json").read_text(encoding="utf-8")
            )
            if isinstance(loaded, dict):
                manifest = loaded
        except (OSError, ValueError):
            manifest = None

    if manifest and str(manifest.get("subset", "")).upper() == normalized:
        sel_cid = manifest.get("candidate_id")
        verified = isinstance(sel_cid, str) and sel_cid in seen_ids
        selection = {
            "selected_model_version": manifest.get("version"),
            "selected_candidate_id": str(sel_cid) if isinstance(sel_cid, str) else None,
            "selection_rationale": manifest.get("selection_rationale"),
            "test_set_used_during_selection": (
                bool(manifest["test_set_used_during_selection"])
                if "test_set_used_during_selection" in manifest
                else None
            ),
            "selection_source": "active_rul_manifest",
            "selection_verified_in_benchmark": verified,
        }
        if verified:
            for c in candidates:
                c["is_selected"] = c["candidate_id"] == sel_cid

    candidates.sort(key=_BENCHMARK_ALLOWED_SORTS[sort_by])

    return {
        "subset": str(raw.get("subset") or normalized).upper(),
        "source_report": report_path.name,
        "evaluation_scope": "cross_validation_train_only",
        "n_splits": int(raw.get("n_splits", 0)),
        "rul_cap_cycles": (
            int(raw["rul_cap_cycles"]) if raw.get("rul_cap_cycles") is not None else None
        ),
        "evaluation_note": str(raw.get("evaluation_note") or ""),
        "sort_by": sort_by,
        "candidate_count": len(candidates),
        "selection": selection,
        "unavailable_fields": list(_BENCHMARK_UNAVAILABLE_FIELDS),
        "candidates": candidates,
        "isolation_note": (
            "Train-only engine-grouped cross-validation results. Contains no test-set "
            "predictions or ground-truth test labels."
        ),
    }
