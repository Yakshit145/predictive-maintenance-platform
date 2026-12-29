"""Pure Plotly chart builders using centralized Dark/Light Industrial chart theming."""

from __future__ import annotations

import math
from typing import Any

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dashboard.app.components.filters import insert_gap_nans
from dashboard.app.design_system.charts import apply_chart_theme
from dashboard.app.design_system.tokens import SEMANTIC, get_theme_tokens
from dashboard.app.formatting import (
    ANOMALY_COLOR,
    DEFAULT_RUL_HEALTHY_MIN,
    DEFAULT_RUL_WARNING_MIN,
    HEALTH_COLORS,
    fmt_threshold,
    resolve_rul_thresholds,
    sort_by_cycle_ascending,
    strip_ground_truth_fields,
)


def _empty_figure(
    title: str,
    message: str = "No data available yet.",
    *,
    theme_mode: str | None = None,
    height: int = 310,
) -> go.Figure:
    tokens = get_theme_tokens(theme_mode)
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font={"size": 13, "color": tokens.muted},
    )
    apply_chart_theme(fig, theme_mode, title=title, height=height)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def build_health_distribution_donut(
    overview: dict[str, Any], *, theme_mode: str | None = None
) -> go.Figure:
    tokens = get_theme_tokens(theme_mode)
    labels = ["Healthy", "Warning", "Critical", "Idle / No Data"]
    values = [
        int(overview.get("healthy", 0)),
        int(overview.get("warning", 0)),
        int(overview.get("critical", 0)),
        int(overview.get("idle_no_data", 0)),
    ]
    colors = [
        HEALTH_COLORS["healthy"],
        HEALTH_COLORS["warning"],
        HEALTH_COLORS["critical"],
        HEALTH_COLORS["idle_no_data"],
    ]
    total = sum(values)
    if total == 0:
        return _empty_figure("Fleet Health Distribution", theme_mode=theme_mode)

    slice_text = [
        f"{v}<br>{(v / total) * 100:.0f}%"
        if (v > 0 and v < total and (v / total) * 100.0 >= 8.0)
        else ""
        for v in values
    ]
    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                sort=False,
                hole=0.62,
                marker={"colors": colors, "line": {"color": tokens.panel, "width": 2}},
                text=slice_text,
                textinfo="text",
                textposition="inside",
                textfont={"color": tokens.badge_text, "size": 11},
                insidetextorientation="horizontal",
                hovertemplate="%{label}: %{value} machines (%{percent})<extra></extra>",
            )
        ]
    )
    apply_chart_theme(
        fig,
        theme_mode,
        title="Fleet Health Distribution",
        height=330,
        margin={"l": 18, "r": 18, "t": 52, "b": 18},
    )
    fig.add_annotation(
        text=f"<b>{total}</b><br><span style='font-size:11px;color:{tokens.muted}'>Total</span>",
        x=0.5,
        y=0.5,
        font={"size": 17, "color": tokens.text},
        showarrow=False,
    )
    return fig


def build_fleet_rul_bar(
    machines: list[dict[str, Any]], max_bars: int = 30, *, theme_mode: str | None = None
) -> go.Figure:
    """Horizontal bar chart of predicted RUL (lowest first; omits Idle/No Data machines)."""
    rows = []
    for m in machines:
        state = m.get("latest_state") or {}
        rul = state.get("latest_predicted_rul")
        if rul is not None:
            rows.append(
                {
                    "machine_code": str(m["machine_code"]),
                    "rul": float(rul),
                    "health_status": str(state.get("health_status") or "idle_no_data"),
                }
            )
    if not rows:
        return _empty_figure(
            "Lowest Predicted RUL Across Fleet",
            "No live predictions yet. Start a simulation to populate RUL estimates.",
            theme_mode=theme_mode,
        )

    rows.sort(key=lambda r: r["rul"])
    rows = rows[:max_bars]
    fig = go.Figure(
        data=[
            go.Bar(
                y=[r["machine_code"] for r in rows],
                x=[r["rul"] for r in rows],
                orientation="h",
                marker={
                    "color": [HEALTH_COLORS.get(r["health_status"], SEMANTIC["idle"]) for r in rows]
                },
                hovertemplate="%{y}: %{x:.1f} cycles<extra></extra>",
            )
        ]
    )
    apply_chart_theme(
        fig,
        theme_mode,
        title=f"Lowest Predicted RUL (Showing {len(rows)} Observed Machines)",
        height=max(330, 22 * len(rows) + 84),
        xaxis_title="Estimated RUL (cycles)",
    )
    fig.update_yaxes(autorange="reversed")
    return fig


def build_rul_distribution_histogram(
    machines: list[dict[str, Any]],
    *,
    healthy_min: float = DEFAULT_RUL_HEALTHY_MIN,
    warning_min: float = DEFAULT_RUL_WARNING_MIN,
    theme_mode: str | None = None,
) -> go.Figure:
    """Distribution histogram of live predicted RUL across observed machines."""
    tokens = get_theme_tokens(theme_mode)
    h_min, w_min, _ = resolve_rul_thresholds(
        {"rul_healthy_min": healthy_min, "rul_warning_min": warning_min}
    )
    h_txt = fmt_threshold(h_min)
    w_txt = fmt_threshold(w_min)
    ruls = [
        float((m.get("latest_state") or {})["latest_predicted_rul"])
        for m in machines
        if (m.get("latest_state") or {}).get("latest_predicted_rul") is not None
    ]
    if not ruls:
        return _empty_figure(
            "Predicted RUL Distribution",
            "Awaiting live observations to display RUL distribution.",
            theme_mode=theme_mode,
            height=290,
        )
    fig = go.Figure(
        data=[
            go.Histogram(
                x=ruls,
                nbinsx=min(20, max(5, len(ruls) // 3)),
                marker={"color": tokens.accent},
                hovertemplate="RUL ~%{x:.0f} cycles<br>Machines: %{y}<extra></extra>",
            )
        ]
    )
    fig.add_vline(
        x=h_min,
        line_dash="dash",
        line_color=SEMANTIC["warning"],
        annotation_text=f"Warning ({h_txt})",
        annotation_position="top right",
        annotation_font={"color": SEMANTIC["warning"], "size": 10},
    )
    fig.add_vline(
        x=w_min,
        line_dash="dash",
        line_color=SEMANTIC["critical"],
        annotation_text=f"Critical ({w_txt})",
        annotation_position="top left",
        annotation_font={"color": SEMANTIC["critical"], "size": 10},
    )
    apply_chart_theme(
        fig,
        theme_mode,
        title=f"Predicted RUL Distribution (n={len(ruls)} Observed)",
        height=290,
        xaxis_title="Estimated RUL (cycles)",
        yaxis_title="Machines",
    )
    return fig


def build_rul_history_chart(
    predictions: list[dict[str, Any]],
    *,
    healthy_min: float = DEFAULT_RUL_HEALTHY_MIN,
    warning_min: float = DEFAULT_RUL_WARNING_MIN,
    title: str = "Predicted RUL Over Operating Cycles (Live Estimate)",
    theme_mode: str | None = None,
) -> go.Figure:
    tokens = get_theme_tokens(theme_mode)
    h_min, w_min, _ = resolve_rul_thresholds(
        {"rul_healthy_min": healthy_min, "rul_warning_min": warning_min}
    )
    safe = sort_by_cycle_ascending(strip_ground_truth_fields(predictions))
    if not safe:
        return _empty_figure(
            title, "No predictions recorded for this session yet.", theme_mode=theme_mode
        )

    cycles_raw = [int(p["cycle"]) for p in safe]
    ruls_raw = [float(p["predicted_rul"]) for p in safe]
    cycles, ruls = insert_gap_nans(cycles_raw, ruls_raw)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=cycles,
            y=ruls,
            mode="lines+markers",
            connectgaps=False,
            name="Predicted RUL (Model Estimate)",
            line={"color": tokens.accent, "width": 2.2},
            marker={"size": 4},
            hovertemplate="Cycle %{x}<br>Predicted RUL: %{y:.1f} cycles<extra></extra>",
        )
    )
    fig.add_hline(
        y=h_min,
        line_dash="dash",
        line_color=HEALTH_COLORS["warning"],
        annotation_text=f"Warning ({fmt_threshold(h_min)})",
    )
    fig.add_hline(
        y=w_min,
        line_dash="dash",
        line_color=HEALTH_COLORS["critical"],
        annotation_text=f"Critical ({fmt_threshold(w_min)})",
    )
    apply_chart_theme(
        fig,
        theme_mode,
        title=title,
        height=340,
        xaxis_title="Operating Cycle",
        yaxis_title="Estimated RUL (cycles)",
    )
    return fig


def build_anomaly_score_chart(
    anomalies: list[dict[str, Any]],
    *,
    title: str = "Anomaly Score Over Operating Cycles (Higher = More Anomalous)",
    theme_mode: str | None = None,
) -> go.Figure:
    safe = sort_by_cycle_ascending(strip_ground_truth_fields(anomalies))
    if not safe:
        return _empty_figure(
            title, "No anomaly detections recorded for this session yet.", theme_mode=theme_mode
        )

    tokens = get_theme_tokens(theme_mode)
    cycles_raw = [int(a["cycle"]) for a in safe]
    scores_raw = [float(a["anomaly_score"]) for a in safe]
    cycles, scores = insert_gap_nans(cycles_raw, scores_raw)
    threshold = float(safe[-1]["threshold_used"])
    flagged_cycles = [int(a["cycle"]) for a in safe if a.get("is_anomaly")]
    flagged_scores = [float(a["anomaly_score"]) for a in safe if a.get("is_anomaly")]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=cycles,
            y=scores,
            mode="lines",
            connectgaps=False,
            name="Anomaly Score (Model Estimate)",
            line={"color": tokens.accent, "width": 2.0},
            hovertemplate="Cycle %{x}<br>Score: %{y:.4f}<extra></extra>",
        )
    )
    if flagged_cycles:
        fig.add_trace(
            go.Scatter(
                x=flagged_cycles,
                y=flagged_scores,
                mode="markers",
                name="Flagged Anomaly",
                marker={"color": ANOMALY_COLOR, "size": 7, "symbol": "diamond"},
                hovertemplate="Cycle %{x}<br>Flagged Score: %{y:.4f}<extra></extra>",
            )
        )
    fig.add_hline(
        y=threshold,
        line_dash="dash",
        line_color=HEALTH_COLORS["critical"],
        annotation_text=f"Threshold ({threshold:.4f})",
    )
    apply_chart_theme(
        fig,
        theme_mode,
        title=title,
        height=340,
        xaxis_title="Operating Cycle",
        yaxis_title="Anomaly Score (-decision_function)",
    )
    return fig


def build_deviation_bar_chart(
    top_deviations: list[dict[str, Any]], *, theme_mode: str | None = None
) -> go.Figure:
    tokens = get_theme_tokens(theme_mode)
    if not top_deviations:
        return _empty_figure(
            "Top Sensor Deviations (Z-Score vs Healthy Baseline)",
            theme_mode=theme_mode,
            height=290,
        )
    sensors = [str(d["sensor"]) for d in top_deviations]
    z_scores = [float(d["z_score"]) for d in top_deviations]
    colors = [SEMANTIC["critical"] if z >= 0 else tokens.accent for z in z_scores]

    fig = go.Figure(
        data=[
            go.Bar(
                y=sensors,
                x=z_scores,
                orientation="h",
                marker={"color": colors},
                hovertemplate="%{y}: z=%{x:.2f}<extra></extra>",
            )
        ]
    )
    apply_chart_theme(
        fig,
        theme_mode,
        title="Top Deviating Sensors (Univariate Z-Score vs Healthy Baseline)",
        height=290,
        xaxis_title="Z-Score (signed deviation)",
    )
    fig.update_yaxes(autorange="reversed")
    return fig


def build_sensor_trends_chart(
    readings: list[dict[str, Any]],
    selected_sensors: list[str],
    *,
    title: str = "Sensor Measurements Over Operating Cycles",
    theme_mode: str | None = None,
) -> go.Figure:
    """Single-axis sensor chart (strictly used for single sensor or equal-unit views)."""
    safe = sort_by_cycle_ascending(strip_ground_truth_fields(readings))
    if not safe or not selected_sensors:
        return _empty_figure(
            title,
            "Select at least one sensor once readings are ingested.",
            theme_mode=theme_mode,
            height=380,
        )

    cycles_raw = [int(r["cycle"]) for r in safe]
    fig = go.Figure()
    for sensor in selected_sensors:
        vals_raw = [(r.get("sensors") or {}).get(sensor) for r in safe]
        xs, ys = insert_gap_nans(cycles_raw, vals_raw)
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                connectgaps=False,
                name=sensor,
                line={"width": 2},
                hovertemplate=f"{sensor} | Cycle %{{x}}: %{{y:.4f}}<extra></extra>",
            )
        )
    y_label = (
        f"{selected_sensors[0]} (raw observed value)"
        if len(selected_sensors) == 1
        else "Raw Observed Value (units differ by sensor)"
    )
    apply_chart_theme(
        fig,
        theme_mode,
        title=title,
        height=380,
        xaxis_title="Operating Cycle",
        yaxis_title=y_label,
    )
    return fig


def build_faceted_sensor_chart(
    readings: list[dict[str, Any]],
    selected_sensors: list[str],
    *,
    title: str = "Observed Sensor Trajectories (Independent Axes — Units Differ)",
    theme_mode: str | None = None,
) -> go.Figure:
    """Render each sensor in its own subplot row with an independent y-axis (no fake dual axes)."""
    safe = sort_by_cycle_ascending(strip_ground_truth_fields(readings))
    if not safe or not selected_sensors:
        return _empty_figure(
            title,
            "Select at least one sensor once readings are ingested.",
            theme_mode=theme_mode,
            height=360,
        )

    tokens = get_theme_tokens(theme_mode)
    n_sensors = len(selected_sensors)
    cols = 2 if n_sensors > 1 else 1
    rows = math.ceil(n_sensors / cols)
    palette = [
        tokens.accent,
        SEMANTIC["healthy"],
        SEMANTIC["warning"],
        SEMANTIC["anomaly"],
        SEMANTIC["critical"],
        SEMANTIC["info"],
        tokens.accent_hover,
        SEMANTIC["idle"],
    ]
    fig = make_subplots(
        rows=rows,
        cols=cols,
        subplot_titles=[f"{s} (observed)" for s in selected_sensors],
        vertical_spacing=0.14 if rows > 1 else 0.08,
        horizontal_spacing=0.08,
    )
    cycles_raw = [int(r["cycle"]) for r in safe]
    for idx, sensor in enumerate(selected_sensors):
        r_idx = (idx // cols) + 1
        c_idx = (idx % cols) + 1
        vals_raw = [(r.get("sensors") or {}).get(sensor) for r in safe]
        xs, ys = insert_gap_nans(cycles_raw, vals_raw)
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                connectgaps=False,
                name=sensor,
                line={"width": 2, "color": palette[idx % len(palette)]},
                hovertemplate=f"{sensor} | Cycle %{{x}}: %{{y:.4f}}<extra></extra>",
                showlegend=False,
            ),
            row=r_idx,
            col=c_idx,
        )
        fig.update_yaxes(title_text=sensor, row=r_idx, col=c_idx)
        if r_idx == rows:
            fig.update_xaxes(title_text="Cycle", row=r_idx, col=c_idx)

    height = max(320, 235 * rows + 70)
    apply_chart_theme(fig, theme_mode, title=title, height=height)
    for ann in fig.layout.annotations or ():
        ann.font = {"size": 12, "color": tokens.text}
    return fig


def build_standardized_sensor_overlay_chart(
    readings: list[dict[str, Any]],
    selected_sensors: list[str],
    *,
    title: str = "Unitless Standardized Overlay (Z-Score vs Selected Session Mean)",
    theme_mode: str | None = None,
) -> tuple[go.Figure, list[str]]:
    """Overlay multiple sensors strictly as unitless session z-scores; returns skipped constants."""
    safe = sort_by_cycle_ascending(strip_ground_truth_fields(readings))
    if not safe or not selected_sensors:
        return (
            _empty_figure(
                title,
                "Select at least one sensor once readings are ingested.",
                theme_mode=theme_mode,
                height=360,
            ),
            [],
        )

    cycles_raw = [int(r["cycle"]) for r in safe]
    fig = go.Figure()
    skipped_constant: list[str] = []
    for sensor in selected_sensors:
        vals_raw = [(r.get("sensors") or {}).get(sensor) for r in safe]
        numeric = [float(v) for v in vals_raw if v is not None]
        if len(numeric) < 2:
            skipped_constant.append(sensor)
            continue
        mean = sum(numeric) / len(numeric)
        var = sum((x - mean) ** 2 for x in numeric) / len(numeric)
        std = math.sqrt(var)
        if std <= 1e-12:
            skipped_constant.append(sensor)
            continue
        z_raw: list[float | None] = [
            ((float(v) - mean) / std) if v is not None else None for v in vals_raw
        ]
        xs, ys = insert_gap_nans(cycles_raw, z_raw)
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                connectgaps=False,
                name=f"{sensor} (z)",
                line={"width": 2},
                hovertemplate=f"{sensor} | Cycle %{{x}}: z=%{{y:.2f}}<extra></extra>",
            )
        )

    if not fig.data:
        return (
            _empty_figure(
                title,
                "Selected sensors have constant or insufficient values to standardize.",
                theme_mode=theme_mode,
                height=360,
            ),
            skipped_constant,
        )

    fig.add_hline(y=0.0, line_dash="dot", line_color=SEMANTIC["idle"])
    apply_chart_theme(
        fig,
        theme_mode,
        title=title,
        height=380,
        xaxis_title="Operating Cycle",
        yaxis_title="Standardized Z-Score (unitless σ from session mean)",
    )
    return fig, skipped_constant


def build_correlation_heatmap(
    corr_payload: dict[str, Any], *, theme_mode: str | None = None
) -> go.Figure:
    sensors: list[str] = corr_payload.get("sensors") or []
    matrix_dict: dict[str, dict[str, float | None]] = corr_payload.get("matrix") or {}
    if not sensors or not matrix_dict:
        return _empty_figure(
            "Spearman Sensor Correlation Heatmap",
            "Insufficient variance.",
            theme_mode=theme_mode,
            height=480,
        )

    z = [[matrix_dict.get(r, {}).get(c) for c in sensors] for r in sensors]
    fig = go.Figure(
        data=[
            go.Heatmap(
                z=z,
                x=sensors,
                y=sensors,
                colorscale="RdBu",
                zmid=0.0,
                zmin=-1.0,
                zmax=1.0,
                hovertemplate="%{y} vs %{x}: %{z:.3f}<extra></extra>",
            )
        ]
    )
    apply_chart_theme(
        fig,
        theme_mode,
        title=f"Spearman Sensor Correlation (n={corr_payload.get('sample_count', 0)} cycles)",
        height=480,
    )
    return fig


def build_offline_actual_vs_pred_chart(
    items: list[dict[str, Any]], label: str, *, theme_mode: str | None = None
) -> go.Figure:
    tokens = get_theme_tokens(theme_mode)
    if not items:
        return _empty_figure(f"Offline Evaluation — {label}", theme_mode=theme_mode, height=380)
    actual = [float(i["actual_rul"]) for i in items]
    pred = [float(i["predicted_rul"]) for i in items]
    max_val = max(max(actual), max(pred), 1.0)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=actual,
            y=pred,
            mode="markers",
            name="Predictions",
            marker={"color": tokens.accent, "size": 6, "opacity": 0.78},
            hovertemplate="Actual: %{x:.1f}<br>Predicted: %{y:.1f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, max_val],
            y=[0, max_val],
            mode="lines",
            name="Ideal (y = x)",
            line={"color": HEALTH_COLORS["critical"], "dash": "dash"},
        )
    )
    apply_chart_theme(
        fig,
        theme_mode,
        title=f"Offline Actual vs Predicted RUL — {label} (NOT Live Data)",
        height=380,
        xaxis_title="Actual RUL (cycles)",
        yaxis_title="Predicted RUL (cycles)",
    )
    return fig


def build_offline_residual_chart(
    items: list[dict[str, Any]], label: str, *, theme_mode: str | None = None
) -> go.Figure:
    if not items:
        return _empty_figure(
            f"Offline Residual Distribution — {label}", theme_mode=theme_mode, height=380
        )
    tokens = get_theme_tokens(theme_mode)
    residuals = [float(i["residual"]) for i in items]
    fig = go.Figure(
        data=[
            go.Histogram(
                x=residuals,
                nbinsx=25,
                marker={"color": tokens.accent},
                hovertemplate="Residual: %{x:.1f}<br>Count: %{y}<extra></extra>",
            )
        ]
    )
    fig.add_vline(x=0.0, line_dash="dash", line_color=HEALTH_COLORS["critical"])
    apply_chart_theme(
        fig,
        theme_mode,
        title=f"Offline Residuals (Predicted - Actual) — {label}",
        height=380,
        xaxis_title="Residual (cycles)",
        yaxis_title="Count",
    )
    return fig


def build_rul_cv_benchmark_chart(
    candidates: list[dict[str, Any]],
    *,
    metric_scope: str = "near_eol_le_125",
    title: str = "RUL Cross-Validation Benchmark (Train-Only, 5-Fold GroupKFold)",
    theme_mode: str | None = None,
) -> go.Figure:
    """Horizontal RMSE bar chart with fold std error bars highlighting the selected candidate."""
    tokens = get_theme_tokens(theme_mode)
    if not candidates:
        return _empty_figure(
            title, "No cross-validation benchmark candidates available.", theme_mode=theme_mode
        )

    is_near = metric_scope == "near_eol_le_125"
    rmse_vals = [float((c.get(metric_scope) or {}).get("rmse", 0.0)) for c in candidates]
    err_vals = [
        float(c.get("fold_near_eol_rmse_std" if is_near else "fold_rmse_std") or 0.0)
        for c in candidates
    ]
    labels = [str(c["candidate_id"]) for c in candidates]
    colors = []
    for c in candidates:
        if c.get("is_selected"):
            colors.append(SEMANTIC["healthy"])
        elif c.get("target_strategy") == "capped_125":
            colors.append(tokens.accent)
        else:
            colors.append(SEMANTIC["idle"])

    hover_texts = [
        (
            f"{c['candidate_id']}<br>"
            f"Target: {c['target_strategy']} | Features: {c['feature_mode']}<br>"
            f"RMSE: {rmse:.2f} (fold std ±{std:.2f})<br>"
            f"MAE: {float((c.get(metric_scope) or {}).get('mae', 0.0)):.2f} | "
            f"R²: {float((c.get(metric_scope) or {}).get('r2', 0.0)):.4f}<br>"
            f"{'★ SELECTED (frozen)' if c.get('is_selected') else ''}"
        )
        for c, rmse, std in zip(candidates, rmse_vals, err_vals, strict=True)
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                y=labels,
                x=rmse_vals,
                orientation="h",
                marker={"color": colors},
                error_x={
                    "type": "data",
                    "array": err_vals,
                    "color": tokens.muted,
                    "thickness": 1.2,
                },
                hovertext=hover_texts,
                hovertemplate="%{hovertext}<extra></extra>",
            )
        ]
    )
    axis_label = (
        "Near-EOL RMSE (cycles, true RUL <= 125)"
        if is_near
        else "Overall Uncapped RMSE (cycles, all train rows)"
    )
    apply_chart_theme(
        fig,
        theme_mode,
        title=title,
        height=max(360, 26 * len(candidates) + 95),
        xaxis_title=axis_label,
    )
    fig.update_yaxes(autorange="reversed")
    return fig
