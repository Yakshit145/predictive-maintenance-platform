"""Liveness and readiness endpoints."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, Request, status
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.app.core.config import Settings, get_settings
from backend.app.db.session import get_db
from backend.app.services.model_loader import ModelManager

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/health", tags=["health"])


@router.get("/live")
def health_live() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/ready")
def health_ready(request: Request, db: Session = Depends(get_db)) -> Any:  # noqa: B008
    cfg: Settings = getattr(request.app.state, "settings", None) or get_settings()
    expose_details = cfg.effective_expose_health_details

    db_ok = False
    db_error: str | None = None
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
    except Exception as exc:
        logger.error(
            "Readiness database check failed: %s",
            exc,
            extra={"event": "health_ready_db_error"},
        )
        db_error = str(exc) if expose_details else "database_unavailable"

    manager: ModelManager = request.app.state.model_manager
    rul_ok = manager.rul_bundle is not None
    anom_ok = manager.anomaly_bundle is not None
    rul_error: str | None = None
    anom_error: str | None = None
    if not rul_ok:
        raw_err = manager.load_errors.get("rul_model") or "model not loaded"
        logger.error(
            "Readiness RUL model check failed: %s",
            raw_err,
            extra={"event": "health_ready_rul_error"},
        )
        rul_error = raw_err if expose_details else "model_unavailable"
    if not anom_ok:
        raw_err = manager.load_errors.get("anomaly_model") or "model not loaded"
        logger.error(
            "Readiness anomaly model check failed: %s",
            raw_err,
            extra={"event": "health_ready_anomaly_error"},
        )
        anom_error = raw_err if expose_details else "model_unavailable"

    overall_ok = db_ok and rul_ok and anom_ok

    payload = {
        "status": "ready" if overall_ok else "degraded",
        "database": {"ready": db_ok, "error": db_error},
        "rul_model": {
            "ready": rul_ok,
            "version": manager.rul_bundle.version if rul_ok and manager.rul_bundle else None,
            "error": rul_error,
        },
        "anomaly_model": {
            "ready": anom_ok,
            "version": manager.anomaly_bundle.version
            if anom_ok and manager.anomaly_bundle
            else None,
            "error": anom_error,
        },
    }
    if overall_ok:
        return payload
    return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content=payload)
