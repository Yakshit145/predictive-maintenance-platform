"""Dashboard overview KPI aggregation endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.app.api.deps import require_user_access
from backend.app.db.session import get_db
from backend.app.schemas import DashboardOverviewDTO
from backend.app.services.query_service import get_dashboard_overview

router = APIRouter(
    prefix="/dashboard",
    tags=["dashboard"],
    dependencies=[Depends(require_user_access)],
)


@router.get("/overview", response_model=DashboardOverviewDTO)
def dashboard_overview(db: Session = Depends(get_db)) -> DashboardOverviewDTO:  # noqa: B008
    return DashboardOverviewDTO(**get_dashboard_overview(db))
