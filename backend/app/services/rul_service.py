"""RUL inference service reusing Phase 3 FeatureSpec and strict what-if compatibility rules."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from backend.app.core.config import Settings
from backend.app.core.errors import TemporalContextRequiredError
from backend.app.services.model_loader import LoadedBundle
from ml.features.engineering import build_last_row_features


@dataclass(frozen=True)
class RulInferenceResult:
    predicted_rul: float
    raw_predicted_rul: float
    health_status: str
    inference_ms: float
    model_version: str


@dataclass(frozen=True)
class WhatIfRulResult:
    predicted_rul: float
    raw_predicted_rul: float
    health_status: str
    inference_mode: str
    is_approximation: bool
    context_cycles_used: int
    required_window_size: int
    warning: str | None
    inference_ms: float
    model_version: str


def classify_health_status(predicted_rul: float, settings: Settings) -> str:
    """Classify machine health from configurable RUL heuristic thresholds.

    - Healthy:  RUL > rul_healthy_min (default > 50)
    - Warning:  rul_warning_min < RUL <= rul_healthy_min (default 20 < RUL <= 50)
    - Critical: RUL <= rul_warning_min (default <= 20)
    """
    if predicted_rul > settings.rul_healthy_min:
        return "healthy"
    if predicted_rul > settings.rul_warning_min:
        return "warning"
    return "critical"


def predict_rul_from_history(
    history_df: pd.DataFrame,
    bundle: LoadedBundle,
    settings: Settings,
    group_col: str = "engine_id",
) -> RulInferenceResult:
    """Predict RUL for the latest cycle in history_df using exact model FeatureSpec."""
    start = time.perf_counter()
    x_row = build_last_row_features(history_df, spec=bundle.feature_spec, group_col=group_col)
    raw_pred = float(bundle.model.predict(x_row)[0])
    clip_min = float(bundle.preprocessor.get("clip_min", 0.0))
    clipped = float(np.clip(raw_pred, a_min=clip_min, a_max=None))
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return RulInferenceResult(
        predicted_rul=clipped,
        raw_predicted_rul=raw_pred,
        health_status=classify_health_status(clipped, settings),
        inference_ms=elapsed_ms,
        model_version=bundle.version,
    )


def predict_rul_what_if(
    current_row: dict[str, Any],
    prior_history_rows: list[dict[str, Any]],
    bundle: LoadedBundle,
    settings: Settings,
    allow_approximation: bool = False,
) -> WhatIfRulResult:
    """Execute read-only what-if RUL prediction enforcing temporal compatibility rules.

    Never fabricates missing historical readings.
    """
    spec = bundle.feature_spec
    required_window = spec.window_size
    prior_count = len(prior_history_rows)

    if not spec.requires_temporal_history:
        # Instantaneous model works cleanly with a single observation.
        single_df = pd.DataFrame([current_row])
        result = predict_rul_from_history(single_df, bundle=bundle, settings=settings)
        return WhatIfRulResult(
            predicted_rul=result.predicted_rul,
            raw_predicted_rul=result.raw_predicted_rul,
            health_status=result.health_status,
            inference_mode="single_observation",
            is_approximation=False,
            context_cycles_used=1,
            required_window_size=1,
            warning=None,
            inference_ms=result.inference_ms,
            model_version=result.model_version,
        )

    # Temporal model path: NEVER silently run degenerate single-row rolling window.
    if prior_count == 0:
        if not allow_approximation:
            raise TemporalContextRequiredError(
                message=(
                    f"Active RUL model '{bundle.version}' requires temporal history "
                    f"(window_size={required_window}). Provide at least {required_window - 1} "
                    "genuine prior readings via 'recent_history' or 'context_machine_code', "
                    "or explicitly set 'allow_approximation=true'."
                ),
                details={
                    "model_version": bundle.version,
                    "feature_mode": spec.feature_mode,
                    "required_window_size": required_window,
                    "provided_prior_rows": 0,
                },
            )
        single_df = pd.DataFrame([current_row])
        result = predict_rul_from_history(single_df, bundle=bundle, settings=settings)
        return WhatIfRulResult(
            predicted_rul=result.predicted_rul,
            raw_predicted_rul=result.raw_predicted_rul,
            health_status=result.health_status,
            inference_mode="single_observation_approximation",
            is_approximation=True,
            context_cycles_used=1,
            required_window_size=required_window,
            warning=(
                f"Approximation only: active model '{bundle.version}' expects "
                f"window_size={required_window}, but only 1 observation was provided. "
                "Temporal features were computed without fabricated history and results may "
                "diverge significantly from full-window estimates. Exclude from evaluation metrics."
            ),
            inference_ms=result.inference_ms,
            model_version=result.model_version,
        )

    # Genuine prior rows provided (tail up to window_size - 1 + current).
    ordered_prior = prior_history_rows[-(required_window - 1) :]
    combined_rows = [*ordered_prior, current_row]
    history_df = pd.DataFrame(combined_rows)
    result = predict_rul_from_history(history_df, bundle=bundle, settings=settings)
    total_used = len(combined_rows)

    if total_used < required_window:
        return WhatIfRulResult(
            predicted_rul=result.predicted_rul,
            raw_predicted_rul=result.raw_predicted_rul,
            health_status=result.health_status,
            inference_mode="temporal_partial_context",
            is_approximation=True,
            context_cycles_used=total_used,
            required_window_size=required_window,
            warning=(
                f"Partial temporal context: used {total_used} genuine cycle(s) out of "
                f"required window_size={required_window}. No missing history was fabricated. "
                "Exclude approximation from exact evaluation metrics."
            ),
            inference_ms=result.inference_ms,
            model_version=result.model_version,
        )

    return WhatIfRulResult(
        predicted_rul=result.predicted_rul,
        raw_predicted_rul=result.raw_predicted_rul,
        health_status=result.health_status,
        inference_mode="temporal_with_context",
        is_approximation=False,
        context_cycles_used=total_used,
        required_window_size=required_window,
        warning=None,
        inference_ms=result.inference_ms,
        model_version=result.model_version,
    )
