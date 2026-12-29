"""Sensor reading ingestion endpoint (atomic pipeline: persist -> RUL -> anomaly -> alerts)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request, status
from sqlalchemy.orm import Session

from backend.app.api.deps import get_runtime_settings, require_simulator_access
from backend.app.api.v1.mappers import to_alert_dto, to_anomaly_dto, to_prediction_dto
from backend.app.core.config import Settings
from backend.app.db.session import get_db
from backend.app.schemas import SensorReadingIngestRequest
from backend.app.services.ingestion_service import ingest_sensor_reading
from backend.app.services.model_loader import ModelManager

router = APIRouter(tags=["readings"], dependencies=[Depends(require_simulator_access)])


@router.post("/sensor-readings", status_code=status.HTTP_201_CREATED)
def post_sensor_reading(
    payload: SensorReadingIngestRequest,
    request: Request,
    db: Session = Depends(get_db),  # noqa: B008
    settings: Settings = Depends(get_runtime_settings),  # noqa: B008
) -> dict[str, Any]:
    manager: ModelManager = request.app.state.model_manager
    outcome = ingest_sensor_reading(
        db=db,
        payload=payload.model_dump(),
        model_manager=manager,
        settings=settings,
    )
    rul_ver = manager.rul_bundle.version if manager.rul_bundle else None
    anom_ver = manager.anomaly_bundle.version if manager.anomaly_bundle else None
    return {
        "reading_id": outcome.reading.id,
        "session_id": outcome.reading.session_id,
        "machine_id": outcome.reading.machine_id,
        "cycle": outcome.reading.cycle,
        "session_status": outcome.session_status,
        "prediction": to_prediction_dto(outcome.prediction, model_version=rul_ver).model_dump(),
        "anomaly": to_anomaly_dto(
            outcome.anomaly,
            machine_code=payload.machine_code,
            model_version=anom_ver,
        ).model_dump(),
        "alerts_created": [to_alert_dto(a).model_dump() for a in outcome.alerts_created],
        "alerts_resolved": [to_alert_dto(a).model_dump() for a in outcome.alerts_resolved],
    }
