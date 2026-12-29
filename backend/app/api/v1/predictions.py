"""Prediction history, manual re-run, and read-only what-if endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy.orm import Session

from backend.app.api.deps import get_runtime_settings, require_user_access
from backend.app.api.v1.mappers import to_alert_dto, to_anomaly_dto, to_prediction_dto
from backend.app.core.config import Settings
from backend.app.db.session import get_db
from backend.app.schemas import ManualPredictRequest, WhatIfPredictRequest
from backend.app.services.ingestion_service import (
    manual_rerun_prediction,
    run_what_if_prediction,
)
from backend.app.services.model_loader import ModelManager
from backend.app.services.query_service import list_predictions_for_machine

router = APIRouter(tags=["predictions"], dependencies=[Depends(require_user_access)])


@router.get("/machines/{machine_code}/predictions")
def get_machine_predictions(
    machine_code: str,
    session_id: str | None = None,
    limit: int = Query(default=200, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),  # noqa: B008
) -> dict[str, Any]:
    rows, total = list_predictions_for_machine(
        db=db,
        machine_code=machine_code,
        session_id=session_id,
        limit=limit,
        offset=offset,
    )
    return {
        "items": [to_prediction_dto(p, model_version=ver).model_dump() for p, ver in rows],
        "total": total,
    }


@router.post("/machines/{machine_code}/predict")
def post_manual_predict(
    machine_code: str,
    request: Request,
    payload: ManualPredictRequest | None = None,
    db: Session = Depends(get_db),  # noqa: B008
    settings: Settings = Depends(get_runtime_settings),  # noqa: B008
) -> dict[str, Any]:
    req = payload or ManualPredictRequest()
    manager: ModelManager = request.app.state.model_manager
    outcome = manual_rerun_prediction(
        db=db,
        machine_code=machine_code,
        model_manager=manager,
        settings=settings,
        session_id=req.session_id,
        evaluate_alerts=req.evaluate_alerts,
    )
    rul_ver = manager.rul_bundle.version if manager.rul_bundle else None
    anom_ver = manager.anomaly_bundle.version if manager.anomaly_bundle else None
    return {
        "prediction": to_prediction_dto(outcome.prediction, model_version=rul_ver).model_dump(),
        "anomaly": to_anomaly_dto(
            outcome.anomaly,
            machine_code=machine_code,
            model_version=anom_ver,
        ).model_dump(),
        "alerts_evaluated": outcome.alerts_evaluated,
        "alerts_created": [to_alert_dto(a).model_dump() for a in outcome.alerts_created],
        "alerts_resolved": [to_alert_dto(a).model_dump() for a in outcome.alerts_resolved],
    }


@router.post("/predictions/what-if")
def post_what_if_predict(
    payload: WhatIfPredictRequest,
    request: Request,
    db: Session = Depends(get_db),  # noqa: B008
    settings: Settings = Depends(get_runtime_settings),  # noqa: B008
) -> dict[str, Any]:
    manager: ModelManager = request.app.state.model_manager
    outcome = run_what_if_prediction(
        db=db,
        payload=payload.model_dump(),
        model_manager=manager,
        settings=settings,
    )
    res = outcome.rul_result
    return {
        "predicted_rul": res.predicted_rul,
        "raw_predicted_rul": res.raw_predicted_rul,
        "provisional_health_status": res.health_status,
        "inference_mode": res.inference_mode,
        "is_approximation": res.is_approximation,
        "context_cycles_used": res.context_cycles_used,
        "required_window_size": res.required_window_size,
        "warning": res.warning,
        "anomaly_flag": outcome.anomaly_flag,
        "anomaly_score": outcome.anomaly_score,
        "raw_model_score": outcome.raw_model_score,
        "threshold_used": outcome.threshold_used,
        "top_deviations": outcome.top_deviations,
        "model_versions": {
            "rul_model": res.model_version,
            "anomaly_model": outcome.anomaly_model_version,
        },
        "persisted": False,
        "excluded_from_evaluation_metrics": True,
    }
