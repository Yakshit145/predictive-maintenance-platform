"""Prediction history, manual re-run, and read-only what-if endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy.orm import Session

from backend.app.api.deps import (
    get_client_ip,
    get_runtime_settings,
    get_user_agent,
    require_demo_read_or_user_access,
    require_user_access,
    require_write_user_access,
)
from backend.app.api.v1.mappers import to_alert_dto, to_anomaly_dto, to_prediction_dto
from backend.app.core.config import Settings
from backend.app.core.errors import TooManyRequestsError
from backend.app.core.security import demo_what_if_rate_limiter
from backend.app.db.models import User, UserSession
from backend.app.db.session import get_db
from backend.app.schemas import ManualPredictRequest, WhatIfPredictRequest
from backend.app.services.audit_service import record_audit_event
from backend.app.services.auth_service import DemoPrincipal, DemoSession, is_demo_user
from backend.app.services.ingestion_service import (
    manual_rerun_prediction,
    run_what_if_prediction,
)
from backend.app.services.model_loader import ModelManager
from backend.app.services.query_service import list_predictions_for_machine

router = APIRouter(tags=["predictions"])


@router.get(
    "/machines/{machine_code}/predictions",
    dependencies=[Depends(require_user_access)],
)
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


@router.post(
    "/machines/{machine_code}/predict",
    dependencies=[Depends(require_write_user_access)],
)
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
    current: tuple[User | DemoPrincipal | None, UserSession | DemoSession | None] = Depends(  # noqa: B008
        require_demo_read_or_user_access
    ),
) -> dict[str, Any]:
    user, auth_sess = current
    if is_demo_user(user):
        demo_limit = settings.demo_what_if_rate_limit_per_min
        demo_sid = auth_sess.id if auth_sess is not None else "unknown"
        client_ip = get_client_ip(request)
        sid_allowed = demo_what_if_rate_limiter.check_and_record(
            f"demo_what_if_sid:{demo_sid}",
            max_attempts=demo_limit,
            window_s=60,
        )
        ip_allowed = sid_allowed and demo_what_if_rate_limiter.check_and_record(
            f"demo_what_if_ip:{client_ip or 'unknown'}",
            max_attempts=demo_limit,
            window_s=60,
        )
        if not sid_allowed or not ip_allowed:
            record_audit_event(
                db,
                action="predictions.what_if_rate_limited",
                outcome="denied",
                actor_user_id=None,
                target_type="prediction",
                ip_address=client_ip,
                user_agent=get_user_agent(request),
                metadata={
                    "limit_per_min": demo_limit,
                    "scope": "session" if not sid_allowed else "ip",
                },
                commit=True,
            )
            raise TooManyRequestsError(
                "Demo what-if rate limit exceeded. Please wait before submitting another request.",
                code="demo_what_if_rate_limited",
            )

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
