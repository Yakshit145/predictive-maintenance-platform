"""Idempotent database seeder: 100 test machines, frozen model metadata, offline evals."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.core.config import Settings, get_settings
from backend.app.db.base import ensure_utc, utc_now
from backend.app.db.models import (
    Machine,
    MachineLatestState,
    ModelVersion,
    OfflineEvaluation,
    SimulationSession,
)
from backend.app.db.session import get_session_factory

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _parse_iso_utc(raw: str | None) -> datetime:
    if not raw:
        return utc_now()
    dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    return ensure_utc(dt) or utc_now()


def _machine_code(subset: str, engine_id: int) -> str:
    return f"{subset}-E{engine_id:03d}"


def seed_machines(
    db: Session,
    engine_max_cycles: dict[int, int],
    subset: str,
    default_interval_ms: int,
) -> int:
    """Register virtual machines idempotently with Idle / No Data state and NULL metrics."""
    created_count = 0
    for engine_id in sorted(engine_max_cycles.keys()):
        max_cycle = int(engine_max_cycles[engine_id])
        code = _machine_code(subset, engine_id)
        existing = db.execute(
            select(Machine).where(Machine.machine_code == code)
        ).scalar_one_or_none()

        if existing is None:
            machine = Machine(
                machine_code=code,
                subset=subset,
                source_split="test",
                source_engine_id=int(engine_id),
                max_available_cycle=max_cycle,
                display_name=f"{subset} Virtual Engine {engine_id:03d}",
                created_at=utc_now(),
            )
            db.add(machine)
            db.flush()

            session = SimulationSession(
                machine_id=machine.id,
                run_number=1,
                status="idle",
                current_cycle=0,
                max_available_cycle=max_cycle,
                interval_ms=default_interval_ms,
                created_at=utc_now(),
                updated_at=utc_now(),
            )
            db.add(session)
            db.flush()

            latest_state = MachineLatestState(
                machine_id=machine.id,
                active_session_id=session.id,
                session_status="idle",
                current_cycle=None,
                health_status="idle_no_data",
                latest_predicted_rul=None,
                latest_anomaly_flag=None,
                latest_anomaly_score=None,
                active_alert_count=0,
                consecutive_anomaly_count=0,
                updated_at=utc_now(),
            )
            db.add(latest_state)
            created_count += 1
        else:
            # Ensure latest_state exists if seed is re-run on partial state
            state = db.get(MachineLatestState, existing.id)
            if state is None:
                active_sess = db.execute(
                    select(SimulationSession).where(
                        SimulationSession.machine_id == existing.id,
                        SimulationSession.status.in_(("idle", "running", "paused")),
                    )
                ).scalar_one_or_none()
                db.add(
                    MachineLatestState(
                        machine_id=existing.id,
                        active_session_id=active_sess.id if active_sess else None,
                        session_status=active_sess.status if active_sess else "idle",
                        current_cycle=None,
                        health_status="idle_no_data",
                        latest_predicted_rul=None,
                        latest_anomaly_flag=None,
                        latest_anomaly_score=None,
                        active_alert_count=0,
                        consecutive_anomaly_count=0,
                        updated_at=utc_now(),
                    )
                )
    return created_count


def _upsert_model_version(
    db: Session,
    artifact_dir: Path,
    subset: str,
    eval_summary: dict[str, Any] | None = None,
) -> ModelVersion | None:
    manifest_path = artifact_dir / "manifest.json"
    if not manifest_path.exists():
        logger.warning("Skipping missing model manifest: %s", manifest_path)
        return None

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    model_type = manifest["model_type"]
    version = manifest["version"]

    metrics_payload: dict[str, Any] = {}
    if "cv_metrics" in manifest:
        metrics_payload["cv_metrics"] = manifest["cv_metrics"]
    if "cv_diagnostics" in manifest:
        metrics_payload["cv_diagnostics"] = manifest["cv_diagnostics"]
    if eval_summary:
        metrics_payload["final_test_evaluation"] = eval_summary

    existing = db.execute(
        select(ModelVersion).where(
            ModelVersion.model_type == model_type,
            ModelVersion.subset == subset,
            ModelVersion.version == version,
        )
    ).scalar_one_or_none()

    if existing is not None:
        if eval_summary and "final_test_evaluation" not in existing.metrics:
            merged = dict(existing.metrics)
            merged["final_test_evaluation"] = eval_summary
            existing.metrics = merged
        return existing

    # Ensure only one active row per (model_type, subset)
    prior_active = (
        db.execute(
            select(ModelVersion).where(
                ModelVersion.model_type == model_type,
                ModelVersion.subset == subset,
                ModelVersion.is_active.is_(True),
            )
        )
        .scalars()
        .all()
    )
    for row in prior_active:
        row.is_active = False
    db.flush()

    model_sha = manifest.get("checksums_sha256", {}).get("model.joblib", "")
    mv = ModelVersion(
        model_type=model_type,
        subset=subset,
        version=version,
        algorithm=manifest["algorithm"],
        target_strategy=manifest.get("target_strategy"),
        feature_config=manifest["feature_config"],
        metrics=metrics_payload,
        artifact_path=str(artifact_dir),
        artifact_sha256=model_sha,
        is_active=True,
        is_selected=True,
        notes=manifest.get("selection_rationale") or manifest.get("explanation_method"),
        trained_at=_parse_iso_utc(manifest.get("created_at_utc")),
    )
    db.add(mv)
    db.flush()
    return mv


def seed_offline_evaluations(
    db: Session,
    rul_model: ModelVersion | None,
    subset: str,
    reports_dir: Path,
) -> int:
    """Seed isolated offline evaluation rows from Phase 3 CSV exports idempotently."""
    if rul_model is None:
        return 0

    inserted = 0
    split_files = [
        ("test_final_last_cycle", reports_dir / f"rul_test_last_cycle_predictions_{subset}.csv"),
        (
            "test_trajectory_diagnostic",
            reports_dir / f"rul_test_trajectory_predictions_{subset}.csv",
        ),
    ]
    for eval_split, csv_path in split_files:
        if not csv_path.exists():
            logger.warning("Offline eval CSV not found, skipping %s: %s", eval_split, csv_path)
            continue
        existing_count = db.execute(
            select(func.count(OfflineEvaluation.id)).where(
                OfflineEvaluation.model_version_id == rul_model.id,
                OfflineEvaluation.eval_split == eval_split,
            )
        ).scalar_one()
        if existing_count > 0:
            continue

        df = pd.read_csv(csv_path)
        now = utc_now()
        rows = [
            OfflineEvaluation(
                model_version_id=rul_model.id,
                subset=subset,
                eval_split=eval_split,
                engine_id=int(r.engine_id),
                cycle=int(r.cycle),
                actual_rul=float(r.actual_rul),
                predicted_rul=float(r.predicted_rul),
                residual=float(r.residual),
                created_at=now,
            )
            for r in df.itertuples(index=False)
        ]
        db.bulk_save_objects(rows)
        inserted += len(rows)
    return inserted


def run_seed(db: Session, settings: Settings | None = None) -> dict[str, int]:
    """Run full idempotent seed reading only validated read-only Phase 2/3 outputs."""
    cfg = settings or get_settings()
    subset = cfg.dataset_subset
    test_csv = cfg.dataset_processed_dir / f"test_{subset}_validated.csv"
    if not test_csv.exists():
        raise FileNotFoundError(
            f"Validated test CSV not found: {test_csv}. Run Phase 2 data preparation first."
        )

    # Read ONLY engine_id and cycle bounds (never ground-truth RUL labels!)
    test_bounds = pd.read_csv(test_csv, usecols=["engine_id", "cycle"])
    engine_max_cycles = {
        int(eid): int(max_c)
        for eid, max_c in test_bounds.groupby("engine_id")["cycle"].max().items()
    }

    reports_dir = cfg.dataset_processed_dir / "ml_reports"
    rul_eval_json = reports_dir / f"rul_test_evaluation_{subset}.json"
    anom_diag_json = reports_dir / f"anomaly_test_diagnostic_{subset}.json"

    rul_eval_summary = (
        json.loads(rul_eval_json.read_text(encoding="utf-8")) if rul_eval_json.exists() else None
    )
    anom_eval_summary = (
        json.loads(anom_diag_json.read_text(encoding="utf-8")) if anom_diag_json.exists() else None
    )

    machines_created = seed_machines(
        db=db,
        engine_max_cycles=engine_max_cycles,
        subset=subset,
        default_interval_ms=cfg.sim_default_interval_ms,
    )
    rul_mv = _upsert_model_version(
        db=db,
        artifact_dir=cfg.active_rul_artifact_dir,
        subset=subset,
        eval_summary=rul_eval_summary,
    )
    anom_mv = _upsert_model_version(
        db=db,
        artifact_dir=cfg.active_anomaly_artifact_dir,
        subset=subset,
        eval_summary=anom_eval_summary,
    )
    evals_created = seed_offline_evaluations(
        db=db,
        rul_model=rul_mv,
        subset=subset,
        reports_dir=reports_dir,
    )
    db.commit()

    summary = {
        "machines_created": machines_created,
        "machines_total_expected": len(engine_max_cycles),
        "rul_model_seeded": 1 if rul_mv else 0,
        "anomaly_model_seeded": 1 if anom_mv else 0,
        "offline_evaluations_created": evals_created,
    }
    logger.info("Seed complete: %s", summary)
    return summary


def main() -> int:
    factory = get_session_factory()
    with factory() as db:
        run_seed(db)
    return 0


if __name__ == "__main__":
    sys.exit(main())
