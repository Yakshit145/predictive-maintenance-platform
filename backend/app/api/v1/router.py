"""Aggregate all API v1 routers."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.api.v1 import (
    admin,
    alerts,
    anomalies,
    assistant,
    auth,
    dashboard,
    health,
    machines,
    models,
    predictions,
    readings,
    simulator,
)

api_v1_router = APIRouter()
api_v1_router.include_router(health.router)
api_v1_router.include_router(auth.router)
api_v1_router.include_router(admin.router)
api_v1_router.include_router(dashboard.router)
api_v1_router.include_router(machines.router)
api_v1_router.include_router(readings.router)
api_v1_router.include_router(predictions.router)
api_v1_router.include_router(anomalies.router)
api_v1_router.include_router(alerts.router)
api_v1_router.include_router(simulator.router)
api_v1_router.include_router(models.router)
api_v1_router.include_router(assistant.router)
