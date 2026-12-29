"""Regression evaluation metrics including the NASA PHM08 asymmetric scoring function."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def nasa_phm_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute NASA PHM08 asymmetric RUL score (sum over samples; lower is better).

    For error d = y_pred - y_true:
      - Early prediction (d < 0):  exp(-d / 13) - 1
      - Late prediction  (d >= 0): exp( d / 10) - 1

    Late predictions (overestimating RUL) are penalized more heavily than early ones.
    """
    true_arr = np.asarray(y_true, dtype=np.float64)
    pred_arr = np.asarray(y_pred, dtype=np.float64)
    if true_arr.shape != pred_arr.shape:
        raise ValueError(f"Shape mismatch: y_true={true_arr.shape}, y_pred={pred_arr.shape}")
    if true_arr.size == 0:
        raise ValueError("Cannot compute NASA PHM score on empty arrays.")

    diff = pred_arr - true_arr
    # Guard only against float64 overflow in extreme synthetic/bad-model cases.
    early_exp = np.clip(-diff / 13.0, a_min=-700.0, a_max=700.0)
    late_exp = np.clip(diff / 10.0, a_min=-700.0, a_max=700.0)
    penalties = np.where(diff < 0.0, np.expm1(early_exp), np.expm1(late_exp))
    return float(np.sum(penalties))


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int]:
    """Compute MAE, RMSE, R2, and NASA asymmetric PHM score (sum and mean)."""
    true_arr = np.asarray(y_true, dtype=np.float64)
    pred_arr = np.asarray(y_pred, dtype=np.float64)
    if true_arr.shape != pred_arr.shape:
        raise ValueError(f"Shape mismatch: y_true={true_arr.shape}, y_pred={pred_arr.shape}")
    if true_arr.size == 0:
        raise ValueError("Cannot compute metrics on empty arrays.")

    score_sum = nasa_phm_score(true_arr, pred_arr)
    r2_val = float(r2_score(true_arr, pred_arr)) if true_arr.size >= 2 else float("nan")
    return {
        "n_samples": int(true_arr.size),
        "mae": float(mean_absolute_error(true_arr, pred_arr)),
        "rmse": float(root_mean_squared_error(true_arr, pred_arr)),
        "r2": r2_val,
        "nasa_phm_score": score_sum,
        "nasa_phm_mean": float(score_sum / true_arr.size),
    }


def evaluate_with_near_eol_slice(
    y_true_uncapped: np.ndarray,
    y_pred: np.ndarray,
    slice_max_rul: float = 125.0,
) -> dict[str, Any]:
    """Evaluate predictions strictly against true UNCAPPED RUL, plus near-EOL slice."""
    true_arr = np.asarray(y_true_uncapped, dtype=np.float64)
    pred_arr = np.asarray(y_pred, dtype=np.float64)

    overall = compute_regression_metrics(true_arr, pred_arr)
    mask = true_arr <= slice_max_rul
    near_eol: dict[str, float | int] | None = None
    if int(np.sum(mask)) > 0:
        near_eol = compute_regression_metrics(true_arr[mask], pred_arr[mask])

    return {
        "overall_uncapped": overall,
        f"near_eol_le_{int(slice_max_rul)}": near_eol,
    }
