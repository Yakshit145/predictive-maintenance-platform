"""Anomaly detection query endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from backend.app.api.deps import require_user_access
from backend.app.api.v1.mappers import to_anomaly_dto
from backend.app.db.session import get_db
from backend.app.services.query_service import list_anomalies

router = APIRouter(tags=["anomalies"], dependencies=[Depends(require_user_access)])


@router.get("/anomalies")
def get_anomalies(
    machine_code: str | None = None,
    session_id: str | None = None,
    only_flagged: bool = False,
    min_score: float | None = None,
    limit: int = Query(default=200, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),  # noqa: B008
) -> dict[str, Any]:
    rows, total = list_anomalies(
        db=db,
        machine_code=machine_code,
        session_id=session_id,
        only_flagged=only_flagged,
        min_score=min_score,
        limit=limit,
        offset=offset,
    )
    return {
        "items": [
            to_anomaly_dto(a, machine_code=code, model_version=ver).model_dump()
            for a, code, ver in rows
        ],
        "total": total,
    }


@router.get("/machines/{machine_code}/anomalies")
def get_machine_anomalies(
    machine_code: str,
    session_id: str | None = None,
    only_flagged: bool = False,
    limit: int = Query(default=200, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),  # noqa: B008
) -> dict[str, Any]:
    rows, total = list_anomalies(
        db=db,
        machine_code=machine_code,
        session_id=session_id,
        only_flagged=only_flagged,
        limit=limit,
        offset=offset,
    )
    return {
        "items": [
            to_anomaly_dto(a, machine_code=code, model_version=ver).model_dump()
            for a, code, ver in rows
        ],
        "total": total,
    }
