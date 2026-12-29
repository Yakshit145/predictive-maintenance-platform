"""Alert rule engine: RUL transitions, 2-cycle anomaly rule, dedup, cooldown, resolution."""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.db.base import utc_now
from backend.app.db.models import Alert, AnomalyDetection, Prediction


@dataclass
class AlertEvaluationOutcome:
    created: list[Alert]
    resolved: list[Alert]


def _get_active_alert(
    db: Session,
    machine_id: int,
    session_id: str,
    alert_type: str,
) -> Alert | None:
    return db.execute(
        select(Alert).where(
            Alert.machine_id == machine_id,
            Alert.session_id == session_id,
            Alert.alert_type == alert_type,
            Alert.status == "active",
        )
    ).scalar_one_or_none()


def _last_resolved_cycle_for_type(
    db: Session,
    machine_id: int,
    session_id: str,
    alert_type: str,
) -> int | None:
    return db.execute(
        select(func.max(Alert.resolved_cycle)).where(
            Alert.machine_id == machine_id,
            Alert.session_id == session_id,
            Alert.alert_type == alert_type,
            Alert.status == "resolved",
        )
    ).scalar_one_or_none()


def _is_within_cooldown(
    db: Session,
    machine_id: int,
    session_id: str,
    alert_type: str,
    current_cycle: int,
    cooldown_cycles: int,
) -> bool:
    if cooldown_cycles <= 0:
        return False
    last_resolved = _last_resolved_cycle_for_type(db, machine_id, session_id, alert_type)
    if last_resolved is None:
        return False
    return (current_cycle - last_resolved) < cooldown_cycles


def _resolve_alert(alert: Alert, cycle: int, reason: str) -> Alert:
    alert.status = "resolved"
    alert.resolved_at = utc_now()
    alert.resolved_cycle = cycle
    alert.resolution_reason = reason
    return alert


def evaluate_rul_alerts(
    db: Session,
    prediction: Prediction,
    settings: Settings,
) -> AlertEvaluationOutcome:
    """Evaluate RUL health-band transition rules with deduplication and cooldown."""
    created: list[Alert] = []
    resolved: list[Alert] = []

    machine_id = prediction.machine_id
    session_id = prediction.session_id
    cycle = prediction.cycle
    status = prediction.health_status

    active_warn = _get_active_alert(db, machine_id, session_id, "rul_warning")
    active_crit = _get_active_alert(db, machine_id, session_id, "rul_critical")

    if status == "healthy":
        if active_warn is not None:
            resolved.append(_resolve_alert(active_warn, cycle, "returned_to_healthy"))
        if active_crit is not None:
            resolved.append(_resolve_alert(active_crit, cycle, "returned_to_healthy"))
    elif status == "warning":
        if active_crit is not None:
            resolved.append(_resolve_alert(active_crit, cycle, "recovered_to_warning"))
        if active_warn is None and not _is_within_cooldown(
            db, machine_id, session_id, "rul_warning", cycle, settings.alert_cooldown_cycles
        ):
            db.flush()  # Ensure prior resolution frees partial unique index slot first.
            alert = Alert(
                machine_id=machine_id,
                session_id=session_id,
                prediction_id=prediction.id,
                anomaly_id=None,
                alert_type="rul_warning",
                severity="warning",
                status="active",
                title="Estimated RUL in Warning Band",
                description=(
                    f"Estimated RUL is {prediction.predicted_rul:.1f} cycles "
                    f"(threshold: {settings.rul_warning_min:.0f} < RUL <= "
                    f"{settings.rul_healthy_min:.0f}). This is a model estimate for early "
                    "maintenance planning, not a confirmed mechanical failure."
                ),
                operating_cycle=cycle,
                rule_snapshot={
                    "predicted_rul": prediction.predicted_rul,
                    "rul_healthy_min": settings.rul_healthy_min,
                    "rul_warning_min": settings.rul_warning_min,
                    "trigger_type": prediction.trigger_type,
                },
                is_acknowledged=False,
                created_at=utc_now(),
            )
            db.add(alert)
            created.append(alert)
    elif status == "critical":
        if active_warn is not None:
            resolved.append(_resolve_alert(active_warn, cycle, "escalated_to_critical"))
        if active_crit is None and not _is_within_cooldown(
            db, machine_id, session_id, "rul_critical", cycle, settings.alert_cooldown_cycles
        ):
            db.flush()
            alert = Alert(
                machine_id=machine_id,
                session_id=session_id,
                prediction_id=prediction.id,
                anomaly_id=None,
                alert_type="rul_critical",
                severity="critical",
                status="active",
                title="Estimated RUL in Critical Band",
                description=(
                    f"Estimated RUL is {prediction.predicted_rul:.1f} cycles "
                    f"(threshold: RUL <= {settings.rul_warning_min:.0f}). Prioritize inspection "
                    "review. Model estimate only—not a confirmed mechanical failure."
                ),
                operating_cycle=cycle,
                rule_snapshot={
                    "predicted_rul": prediction.predicted_rul,
                    "rul_healthy_min": settings.rul_healthy_min,
                    "rul_warning_min": settings.rul_warning_min,
                    "trigger_type": prediction.trigger_type,
                },
                is_acknowledged=False,
                created_at=utc_now(),
            )
            db.add(alert)
            created.append(alert)

    return AlertEvaluationOutcome(created=created, resolved=resolved)


def evaluate_anomaly_alerts(
    db: Session,
    detection: AnomalyDetection,
    effective_consecutive_count: int,
    settings: Settings,
) -> AlertEvaluationOutcome:
    """Evaluate anomaly alert rules independently (never Critical severity)."""
    created: list[Alert] = []
    resolved: list[Alert] = []

    machine_id = detection.machine_id
    session_id = detection.session_id
    cycle = detection.cycle

    active_anom = _get_active_alert(db, machine_id, session_id, "anomaly_detected")
    required = settings.anomaly_consecutive_required

    if detection.is_anomaly:
        if (
            effective_consecutive_count >= required
            and active_anom is None
            and not _is_within_cooldown(
                db,
                machine_id,
                session_id,
                "anomaly_detected",
                cycle,
                settings.alert_cooldown_cycles,
            )
        ):
            top_sensors = [str(d["sensor"]) for d in detection.top_deviations[:3]]
            alert = Alert(
                machine_id=machine_id,
                session_id=session_id,
                prediction_id=None,
                anomaly_id=detection.id,
                alert_type="anomaly_detected",
                # Enforced non-critical by Settings validator AND DB CHECK constraint.
                severity=settings.anomaly_alert_severity,
                status="active",
                title="Sustained Unusual Sensor Behavior Detected",
                description=(
                    f"Anomaly score {detection.anomaly_score:.4f} exceeded threshold "
                    f"{detection.threshold_used:.4f} for {effective_consecutive_count} "
                    f"consecutive cycles (top deviating sensors: {', '.join(top_sensors)}). "
                    "An anomaly alone does not confirm mechanical failure."
                ),
                operating_cycle=cycle,
                rule_snapshot={
                    "anomaly_score": detection.anomaly_score,
                    "threshold_used": detection.threshold_used,
                    "consecutive_anomaly_count": effective_consecutive_count,
                    "consecutive_required": required,
                    "top_sensors": top_sensors,
                    "trigger_type": detection.trigger_type,
                },
                is_acknowledged=False,
                created_at=utc_now(),
            )
            db.add(alert)
            created.append(alert)
    elif active_anom is not None:
        resolved.append(_resolve_alert(active_anom, cycle, "anomaly_cleared"))

    return AlertEvaluationOutcome(created=created, resolved=resolved)


def resolve_active_alerts_for_session(
    db: Session,
    session_id: str,
    resolved_cycle: int | None,
    reason: str = "session_reset",
) -> list[Alert]:
    """Resolve all active alerts belonging to a superseded session while preserving history."""
    active_alerts = (
        db.execute(select(Alert).where(Alert.session_id == session_id, Alert.status == "active"))
        .scalars()
        .all()
    )
    resolved: list[Alert] = []
    for alert in active_alerts:
        resolved.append(_resolve_alert(alert, resolved_cycle or alert.operating_cycle, reason))
    return resolved


def count_active_alerts_for_machine(db: Session, machine_id: int) -> int:
    return int(
        db.execute(
            select(func.count(Alert.id)).where(
                Alert.machine_id == machine_id,
                Alert.status == "active",
            )
        ).scalar_one()
    )


def get_latest_auto_consecutive_count(db: Session, session_id: str) -> int:
    """Return latest consecutive anomaly count strictly from auto_ingest detections."""
    value = db.execute(
        select(AnomalyDetection.consecutive_anomaly_count)
        .where(
            AnomalyDetection.session_id == session_id,
            AnomalyDetection.trigger_type == "auto_ingest",
        )
        .order_by(AnomalyDetection.cycle.desc(), AnomalyDetection.id.desc())
        .limit(1)
    ).scalar_one_or_none()
    return int(value or 0)
