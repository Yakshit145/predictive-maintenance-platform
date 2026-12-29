"""Unit tests for pure Plotly chart builders (empty, populated, and theme parity)."""

from __future__ import annotations

import plotly.graph_objects as go

from dashboard.app.components.charts import (
    build_anomaly_score_chart,
    build_correlation_heatmap,
    build_deviation_bar_chart,
    build_fleet_rul_bar,
    build_health_distribution_donut,
    build_offline_actual_vs_pred_chart,
    build_offline_residual_chart,
    build_rul_cv_benchmark_chart,
    build_rul_distribution_histogram,
    build_rul_history_chart,
    build_sensor_trends_chart,
)
from dashboard.app.design_system.tokens import DARK_TOKENS, LIGHT_TOKENS, SEMANTIC


def test_all_charts_handle_empty_inputs_cleanly() -> None:
    figs = [
        build_health_distribution_donut({}),
        build_rul_distribution_histogram([]),
        build_fleet_rul_bar([]),
        build_rul_history_chart([]),
        build_anomaly_score_chart([]),
        build_deviation_bar_chart([]),
        build_sensor_trends_chart([], []),
        build_correlation_heatmap({}),
        build_offline_actual_vs_pred_chart([], "Test"),
        build_offline_residual_chart([], "Test"),
        build_rul_cv_benchmark_chart([]),
    ]
    for fig in figs:
        assert isinstance(fig, go.Figure)


def test_populated_charts_sort_cycles_and_label_offline_distinctly() -> None:
    overview = {"healthy": 10, "warning": 3, "critical": 1, "idle_no_data": 86}
    assert isinstance(build_health_distribution_donut(overview), go.Figure)

    machines = [
        {
            "machine_code": "FD001-E001",
            "latest_state": {"latest_predicted_rul": 15.0, "health_status": "critical"},
        },
        {
            "machine_code": "FD001-E002",
            "latest_state": {"latest_predicted_rul": 40.0, "health_status": "warning"},
        },
        {
            "machine_code": "FD001-E003",
            "latest_state": {"latest_predicted_rul": None, "health_status": "idle_no_data"},
        },
    ]
    hist = build_rul_distribution_histogram(machines, theme_mode="dark")
    assert isinstance(hist, go.Figure)
    assert list(hist.data[0].x) == [15.0, 40.0]
    assert hist.layout.paper_bgcolor == DARK_TOKENS.panel

    hist_light = build_rul_distribution_histogram(machines, theme_mode="light")
    assert hist_light.layout.paper_bgcolor == LIGHT_TOKENS.panel
    assert hist_light.layout.plot_bgcolor == LIGHT_TOKENS.panel

    bar = build_fleet_rul_bar(machines)
    assert list(bar.data[0].y) == ["FD001-E001", "FD001-E002"]  # Lowest RUL first, Idle omitted

    # Descending input sorted ascending before plotting
    preds = [
        {"id": 3, "cycle": 3, "predicted_rul": 30.0},
        {"id": 1, "cycle": 1, "predicted_rul": 55.0},
        {"id": 2, "cycle": 2, "predicted_rul": 42.0},
    ]
    rul_fig = build_rul_history_chart(preds)
    assert list(rul_fig.data[0].x) == [1, 2, 3]
    assert "Live" in rul_fig.layout.title.text

    anoms = [
        {"id": 2, "cycle": 2, "anomaly_score": 0.08, "threshold_used": 0.05, "is_anomaly": True},
        {"id": 1, "cycle": 1, "anomaly_score": -0.02, "threshold_used": 0.05, "is_anomaly": False},
    ]
    anom_fig = build_anomaly_score_chart(anoms)
    assert len(anom_fig.data) == 2  # line + flagged diamond markers

    devs = [{"sensor": "sensor_11", "z_score": 4.2}, {"sensor": "sensor_12", "z_score": -3.1}]
    assert isinstance(build_deviation_bar_chart(devs), go.Figure)

    readings = [
        {"cycle": 2, "sensors": {"sensor_2": 642.2}},
        {"cycle": 1, "sensors": {"sensor_2": 642.0}},
    ]
    trend_fig = build_sensor_trends_chart(readings, ["sensor_2"])
    assert list(trend_fig.data[0].x) == [1, 2]

    corr = {
        "sample_count": 10,
        "sensors": ["sensor_2", "sensor_4"],
        "matrix": {
            "sensor_2": {"sensor_2": 1.0, "sensor_4": 0.8},
            "sensor_4": {"sensor_2": 0.8, "sensor_4": 1.0},
        },
    }
    assert isinstance(build_correlation_heatmap(corr), go.Figure)

    eval_items = [{"actual_rul": 40.0, "predicted_rul": 38.0, "residual": -2.0}]
    off_scatter = build_offline_actual_vs_pred_chart(eval_items, "Official Last-Cycle")
    assert "Offline" in off_scatter.layout.title.text
    assert "NOT Live Data" in off_scatter.layout.title.text
    assert isinstance(build_offline_residual_chart(eval_items, "Official Last-Cycle"), go.Figure)

    bench_cands = [
        {
            "candidate_id": "xgboost__capped_125__inst",
            "target_strategy": "capped_125",
            "feature_mode": "instantaneous",
            "is_selected": True,
            "fold_near_eol_rmse_std": 1.29,
            "fold_rmse_std": 2.48,
            "near_eol_le_125": {"rmse": 20.75, "mae": 15.08, "r2": 0.6746},
            "overall_uncapped": {"rmse": 50.81, "mae": 34.38, "r2": 0.4558},
        },
        {
            "candidate_id": "ridge__raw_linear__inst",
            "target_strategy": "raw_linear",
            "feature_mode": "instantaneous",
            "is_selected": False,
            "fold_near_eol_rmse_std": 4.54,
            "fold_rmse_std": 2.91,
            "near_eol_le_125": {"rmse": 34.23, "mae": 27.23, "r2": 0.1145},
            "overall_uncapped": {"rmse": 44.32, "mae": 33.22, "r2": 0.586},
        },
    ]
    bench_fig = build_rul_cv_benchmark_chart(bench_cands, metric_scope="near_eol_le_125")
    assert list(bench_fig.data[0].y) == ["xgboost__capped_125__inst", "ridge__raw_linear__inst"]
    assert list(bench_fig.data[0].marker.color)[0].lower() == SEMANTIC["healthy"].lower()
    assert list(bench_fig.data[0].marker.color)[1].lower() == SEMANTIC["idle"].lower()


def test_donut_suppresses_labels_for_single_100pct_and_small_slices() -> None:
    single = build_health_distribution_donut(
        {"healthy": 100, "warning": 0, "critical": 0, "idle_no_data": 0}
    )
    assert list(single.data[0].text) == ["", "", "", ""]
    assert single.data[0].sort is False

    mixed = build_health_distribution_donut(
        {"healthy": 90, "warning": 5, "critical": 2, "idle_no_data": 3}
    )
    texts = list(mixed.data[0].text)
    assert texts[0] == "90<br>90%"
    assert texts[1:] == ["", "", ""]  # 5%, 2%, 3% suppressed (< 8%)


def test_rul_histogram_and_history_respect_configured_thresholds() -> None:
    machines = [
        {"machine_code": "FD001-E001", "latest_state": {"latest_predicted_rul": 40.0}},
        {"machine_code": "FD001-E002", "latest_state": {"latest_predicted_rul": 75.0}},
    ]
    hist = build_rul_distribution_histogram(machines, healthy_min=65.0, warning_min=32.5)
    vlines = [s for s in hist.layout.shapes if s.type == "line"]
    assert sorted(float(s.x0) for s in vlines) == [32.5, 65.0]
    ann_texts = [a.text for a in hist.layout.annotations]
    assert "Warning (65)" in ann_texts
    assert "Critical (32.5)" in ann_texts

    # Invalid inverted thresholds safely fall back to 50 / 20
    hist_fb = build_rul_distribution_histogram(machines, healthy_min=20.0, warning_min=50.0)
    vlines_fb = [s for s in hist_fb.layout.shapes if s.type == "line"]
    assert sorted(float(s.x0) for s in vlines_fb) == [20.0, 50.0]

    preds = [{"id": 1, "cycle": 1, "predicted_rul": 55.0}]
    rul_hist = build_rul_history_chart(preds, healthy_min=65.0, warning_min=32.5)
    hlines = [s for s in rul_hist.layout.shapes if s.type == "line"]
    assert sorted(float(s.y0) for s in hlines) == [32.5, 65.0]
    assert "Warning (65)" in [a.text for a in rul_hist.layout.annotations]
    assert "Critical (32.5)" in [a.text for a in rul_hist.layout.annotations]


def test_chart_module_uses_semantic_tokens_not_hardcoded_hex() -> None:
    import re
    from pathlib import Path

    src = Path(__file__).resolve().parents[2] / "dashboard/app/components/charts.py"
    hex_matches = re.findall(r"#[0-9A-Fa-f]{6}", src.read_text(encoding="utf-8"))
    assert hex_matches == []
