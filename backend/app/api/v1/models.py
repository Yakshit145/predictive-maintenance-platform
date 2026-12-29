"""Model registry metadata and strictly isolated offline evaluation endpoints."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.api.deps import require_user_access
from backend.app.api.v1.mappers import to_model_version_dto
from backend.app.core.config import Settings, get_settings
from backend.app.core.errors import ModelUnavailableError
from backend.app.db.models import ModelVersion
from backend.app.db.session import get_db
from backend.app.schemas import OfflineEvaluationDTO, RulBenchmarkResponseDTO
from backend.app.services.model_loader import ModelManager
from backend.app.services.query_service import list_offline_evaluations, load_rul_cv_benchmark

router = APIRouter(prefix="/models", tags=["models"], dependencies=[Depends(require_user_access)])


@router.get("")
def list_models(
    model_type: str | None = None,
    subset: str | None = None,
    db: Session = Depends(get_db),  # noqa: B008
) -> dict[str, Any]:
    stmt = select(ModelVersion)
    if model_type is not None:
        stmt = stmt.where(ModelVersion.model_type == model_type)
    if subset is not None:
        stmt = stmt.where(ModelVersion.subset == subset.upper())
    rows = db.execute(stmt.order_by(ModelVersion.trained_at.desc())).scalars().all()
    return {"items": [to_model_version_dto(m).model_dump() for m in rows]}


@router.get("/active")
def get_active_models(request: Request, db: Session = Depends(get_db)) -> dict[str, Any]:  # noqa: B008
    manager: ModelManager = request.app.state.model_manager
    if not manager.is_ready:
        raise ModelUnavailableError(
            "One or more active model bundles are not loaded.",
            details=manager.load_errors,
        )
    assert manager.rul_bundle is not None and manager.anomaly_bundle is not None
    rul_mv = db.execute(
        select(ModelVersion).where(ModelVersion.version == manager.rul_bundle.version)
    ).scalar_one_or_none()
    anom_mv = db.execute(
        select(ModelVersion).where(ModelVersion.version == manager.anomaly_bundle.version)
    ).scalar_one_or_none()

    return {
        "rul_model": {
            "version": manager.rul_bundle.version,
            "feature_config": manager.rul_bundle.feature_spec.to_dict(),
            "metadata": to_model_version_dto(rul_mv).model_dump() if rul_mv else None,
        },
        "anomaly_model": {
            "version": manager.anomaly_bundle.version,
            "threshold_used": float(manager.anomaly_bundle.preprocessor["threshold"]),
            "score_direction": manager.anomaly_bundle.preprocessor.get("score_direction"),
            "feature_config": manager.anomaly_bundle.feature_spec.to_dict(),
            "metadata": to_model_version_dto(anom_mv).model_dump() if anom_mv else None,
        },
    }


@router.get("/benchmarks/rul", response_model=RulBenchmarkResponseDTO)
def get_rul_cv_benchmark(
    request: Request,
    subset: str = Query(default="FD001", pattern="^[A-Za-z0-9_-]{1,16}$"),
    sort_by: Literal["near_eol_rmse", "overall_rmse", "near_eol_phm_mean", "candidate_id"] = Query(
        default="near_eol_rmse"
    ),
) -> dict[str, Any]:
    """Return the version-controlled, sanitized train-only RUL CV benchmark."""
    settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    manager: ModelManager | None = getattr(request.app.state, "model_manager", None)
    return load_rul_cv_benchmark(
        settings=settings,
        subset=subset,
        model_manager=manager,
        sort_by=sort_by,
    )


@router.get("/{version}/evaluations")
def get_model_evaluations(
    version: str,
    eval_split: str = Query(
        default="test_final_last_cycle",
        pattern="^(cv_val|test_final_last_cycle|test_trajectory_diagnostic)$",
    ),
    db: Session = Depends(get_db),  # noqa: B008
) -> dict[str, Any]:
    mv, rows = list_offline_evaluations(db, version=version, eval_split=eval_split)
    return {
        "model_version": mv.version,
        "eval_split": eval_split,
        "summary_metrics": mv.metrics,
        "items": [OfflineEvaluationDTO.model_validate(r).model_dump() for r in rows],
        "isolation_note": (
            "Offline evaluation records only. Never exposed inside live simulation endpoints."
        ),
    }
