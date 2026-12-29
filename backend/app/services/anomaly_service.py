"""Anomaly detection inference service reusing Phase 3 score_anomaly_rows directly."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import pandas as pd

from backend.app.core.config import Settings
from backend.app.services.model_loader import LoadedBundle
from ml.training.train_anomaly import score_anomaly_rows


@dataclass(frozen=True)
class AnomalyInferenceResult:
    is_anomaly: bool
    anomaly_score: float
    raw_model_score: float
    threshold_used: float
    top_deviations: list[dict[str, Any]]
    inference_ms: float
    model_version: str


def detect_anomaly_for_history(
    history_df: pd.DataFrame,
    bundle: LoadedBundle,
    settings: Settings,
) -> AnomalyInferenceResult:
    """Score the latest observation in history_df using frozen Isolation Forest bundle."""
    start = time.perf_counter()
    ordered = history_df.sort_values("cycle", kind="mergesort")
    # Reuse Phase 3 scorer directly so score direction & z-score logic never diverge.
    scored = score_anomaly_rows(
        df=ordered.iloc[[-1]].reset_index(drop=True)
        if not bundle.feature_spec.requires_temporal_history
        else ordered,
        model=bundle.model,
        preprocessor=bundle.preprocessor,
        top_k=settings.anomaly_top_k_deviations,
    )
    latest = scored[-1]
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return AnomalyInferenceResult(
        is_anomaly=bool(latest["is_anomaly"]),
        anomaly_score=float(latest["anomaly_score"]),
        raw_model_score=float(latest["raw_model_score"]),
        threshold_used=float(latest["threshold_used"]),
        top_deviations=latest["top_deviations"],
        inference_ms=elapsed_ms,
        model_version=bundle.version,
    )
