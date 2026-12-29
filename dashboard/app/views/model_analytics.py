"""Model Analytics view — registered versions, CV benchmark, and offline evaluations."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.app.api_client import ApiClientError
from dashboard.app.components.charts import (
    build_offline_actual_vs_pred_chart,
    build_offline_residual_chart,
    build_rul_cv_benchmark_chart,
)
from dashboard.app.components.feedback import (
    render_api_error,
    render_empty_state,
    render_sidebar_status,
)
from dashboard.app.components.styles import (
    apply_page_styles,
    cached_session_fetch,
    get_api_client,
)
from dashboard.app.design_system.components import (
    render_kpi_strip,
    render_page_header,
    render_themed_dataframe,
)
from dashboard.app.design_system.theme import get_theme_mode
from dashboard.app.design_system.tokens import SEMANTIC
from dashboard.app.formatting import fmt_number, fmt_utc


def render() -> None:
    apply_page_styles()
    theme_mode = get_theme_mode()
    client = get_api_client()
    render_sidebar_status(client)

    render_page_header(
        "Model Analytics",
        "Inspect frozen model manifests, train-only CV benchmarks, and offline test evaluation.",
        eyebrow="Intelligence · Governance & Benchmarks",
        badge_text="Offline Evaluation Only",
        badge_color=SEMANTIC["anomaly"],
    )
    st.warning(
        "OFFLINE EVALUATION ONLY — Actual RUL values shown on this page come strictly from "
        "isolated offline evaluation records and are NEVER exposed during live simulation."
    )

    with st.expander("Evaluation Scope Guide (Read This Before Comparing Metrics)", False):
        render_themed_dataframe(
            pd.DataFrame(
                [
                    {
                        "Scope": "Train-Only 5-Fold CV",
                        "Data Used": "train_FD001 (engine-grouped GroupKFold)",
                        "Ground Truth": "Uncapped training RUL",
                        "Purpose": "Model/feature selection before touching test set",
                    },
                    {
                        "Scope": "Official Final-Cycle Test",
                        "Data Used": "test final observed cycle (n=100 engines)",
                        "Ground Truth": "Isolated offline evaluation table (never live)",
                        "Purpose": "Headline comparable NASA benchmark score",
                    },
                    {
                        "Scope": "Diagnostic Full Trajectory",
                        "Data Used": "All test cycles (up to 13,096 rows)",
                        "Ground Truth": "Reconstructed offline RUL (includes >125 healthy cycles)",
                        "Purpose": "Diagnostic bias check only — NOT headline accuracy",
                    },
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

    try:
        models_resp = cached_session_fetch("models_list", client.get_models, ttl_seconds=60.0)
        active_resp = cached_session_fetch(
            "active_models", client.get_active_models, ttl_seconds=60.0
        )
    except ApiClientError as err:
        render_api_error(err, context="loading model registry metadata")
        return

    models = models_resp.get("items") or []
    if not models:
        render_empty_state("No model versions are registered in the backend.")
        return

    # --- Active Model Summary KPI Cards (full-width rows prevent mid-desktop wrapping) ---
    rul_active = active_resp.get("rul_model") or {}
    anom_active = active_resp.get("anomaly_model") or {}
    with st.container(border=True):
        st.markdown(f"#### Active RUL Model: `{rul_active.get('version', '—')}`")
        fc = rul_active.get("feature_config") or {}
        st.caption(
            f"Mode: `{fc.get('feature_mode', '—')}` · "
            f"Features: `{len(fc.get('output_columns') or [])}` · "
            f"Temporal History Required: `{fc.get('requires_temporal_history', False)}`"
        )
        rul_metrics = ((rul_active.get("metadata") or {}).get("metrics") or {}).get(
            "cv_metrics"
        ) or {}
        if rul_metrics:
            ne = rul_metrics.get("near_eol_le_125") or {}
            render_kpi_strip(
                [
                    {
                        "label": "CV Near-EOL RMSE",
                        "value": fmt_number(ne.get("rmse"), 2),
                        "accent_color": SEMANTIC["healthy"],
                        "mono": True,
                    },
                    {
                        "label": "CV Near-EOL MAE",
                        "value": fmt_number(ne.get("mae"), 2),
                        "accent_color": SEMANTIC["info"],
                        "mono": True,
                    },
                    {
                        "label": "CV Near-EOL R²",
                        "value": fmt_number(ne.get("r2"), 4),
                        "accent_color": SEMANTIC["info"],
                        "mono": True,
                    },
                ]
            )
    with st.container(border=True):
        st.markdown(f"#### Active Anomaly Model: `{anom_active.get('version', '—')}`")
        afc = anom_active.get("feature_config") or {}
        st.caption(
            f"Threshold: `{fmt_number(anom_active.get('threshold_used'), 5)}` · "
            f"Features: `{len(afc.get('output_columns') or [])}` · "
            "Score Direction: `higher = more anomalous`"
        )
        cv_diag = ((anom_active.get("metadata") or {}).get("metrics") or {}).get(
            "cv_diagnostics"
        ) or {}
        if cv_diag:
            render_kpi_strip(
                [
                    {
                        "label": "OOF Healthy",
                        "value": fmt_number(
                            (cv_diag.get("oof_healthy_flagged_rate") or 0) * 100, 1, "%"
                        ),
                        "accent_color": SEMANTIC["healthy"],
                        "mono": True,
                    },
                    {
                        "label": "OOF Mid (50–100)",
                        "value": fmt_number(
                            (cv_diag.get("oof_mid_life_50_100_flagged_rate") or 0) * 100, 1, "%"
                        ),
                        "accent_color": SEMANTIC["warning"],
                        "mono": True,
                    },
                    {
                        "label": "OOF Late (≤30)",
                        "value": fmt_number(
                            (cv_diag.get("oof_late_le_30_flagged_rate") or 0) * 100, 1, "%"
                        ),
                        "accent_color": SEMANTIC["anomaly"],
                        "mono": True,
                    },
                ]
            )
            st.caption(
                "Sensitivity sanity check only — FD001 has no ground-truth anomaly labels, so "
                "precision/recall/F1 are intentionally not reported."
            )

    # --- Registered Versions Table ---
    st.subheader("Registered Model Versions")
    render_themed_dataframe(
        pd.DataFrame(
            [
                {
                    "Version": m["version"],
                    "Type": m["model_type"],
                    "Subset": m["subset"],
                    "Algorithm": m["algorithm"],
                    "Target Strategy": m.get("target_strategy") or "unsupervised",
                    "Active": "Yes" if m.get("is_active") else "No",
                    "SHA-256 Prefix": str(m.get("artifact_sha256") or "")[:12],
                    "Trained (UTC)": fmt_utc(m.get("trained_at")),
                }
                for m in models
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )
    if sum(1 for m in models if m["model_type"] == "rul_regressor") <= 1:
        st.caption(
            "One frozen RUL model version is actively registered for inference. "
            "All 16 train-only CV benchmark candidates are served below via FastAPI."
        )

    # --- 16-Candidate Train-Only CV Benchmark ---
    st.divider()
    st.subheader("RUL Cross-Validation Benchmark (Train-Only, 5-Fold Engine-Grouped CV)")
    st.info(
        "CROSS-VALIDATION ONLY (train split) — All candidates below were scored against true "
        "uncapped training RUL using engine-grouped GroupKFold CV BEFORE touching the held-out "
        "test set. Contains no test-set predictions or ground-truth test labels."
    )

    bf1, bf2, bf3 = st.columns([1, 1, 1])
    bench_target_filter = bf1.selectbox(
        "Target Strategy Filter",
        options=["All", "capped_125", "raw_linear"],
        key="bench_target_filter",
    )
    bench_feat_filter = bf2.selectbox(
        "Feature Mode Filter",
        options=["All", "instantaneous", "causal_temporal"],
        key="bench_feat_filter",
    )
    bench_sort = bf3.selectbox(
        "Sort Candidates By",
        options=["near_eol_rmse", "overall_rmse", "near_eol_phm_mean", "candidate_id"],
        format_func=lambda k: {
            "near_eol_rmse": "Near-EOL RMSE (≤ 125)",
            "overall_rmse": "Overall Uncapped RMSE",
            "near_eol_phm_mean": "Near-EOL NASA PHM Mean",
            "candidate_id": "Candidate ID",
        }[k],
        key="bench_sort",
    )

    active_subset = str((models[0].get("subset") if models else None) or "FD001")
    try:
        bench_resp = cached_session_fetch(
            f"rul_benchmark_{active_subset}_{bench_sort}",
            lambda: client.get_rul_benchmark(subset=active_subset, sort_by=bench_sort),
            ttl_seconds=300.0,
        )
        sel_info = bench_resp.get("selection") or {}
        if sel_info.get("selected_candidate_id"):
            st.success(
                f"Selected Frozen Model: **`{sel_info.get('selected_model_version') or '—'}`** "
                f"(`{sel_info['selected_candidate_id']}`) · "
                f"Test set used in selection: `{sel_info.get('test_set_used_during_selection')}` · "
                f"Source: `{sel_info.get('selection_source')}`\n\n"
                f"{sel_info.get('selection_rationale') or ''}"
            )
        else:
            st.caption("No manifest-backed selection metadata matched this benchmark subset.")

        all_cands = bench_resp.get("candidates") or []
        filtered_cands = [
            c
            for c in all_cands
            if (bench_target_filter == "All" or c.get("target_strategy") == bench_target_filter)
            and (bench_feat_filter == "All" or c.get("feature_mode") == bench_feat_filter)
        ]

        if not filtered_cands:
            render_empty_state("No benchmark candidates match the selected filters.")
        else:
            st.caption(
                f"Showing {len(filtered_cands)} of "
                f"{bench_resp.get('candidate_count', len(all_cands))} "
                "candidate(s) · Green = selected frozen model · Blue = `capped_125` · "
                f"Slate = `raw_linear`. {bench_resp.get('evaluation_note', '')}"
            )
            bc1, bc2 = st.columns(2)
            with bc1:
                st.plotly_chart(
                    build_rul_cv_benchmark_chart(
                        filtered_cands,
                        metric_scope="near_eol_le_125",
                        title="CV Near-EOL RMSE (True RUL ≤ 125) — Lower Is Better",
                        theme_mode=theme_mode,
                    ),
                    use_container_width=True,
                )
            with bc2:
                st.plotly_chart(
                    build_rul_cv_benchmark_chart(
                        filtered_cands,
                        metric_scope="overall_uncapped",
                        title="CV Overall Uncapped RMSE (All Train Rows) — Lower Is Better",
                        theme_mode=theme_mode,
                    ),
                    use_container_width=True,
                )

            bench_rows = []
            for c in filtered_cands:
                ne = c.get("near_eol_le_125") or {}
                ov = c.get("overall_uncapped") or {}
                bench_rows.append(
                    {
                        "Selected": "★ Yes" if c.get("is_selected") else "No",
                        "Candidate ID": c["candidate_id"],
                        "Algorithm": c["algorithm"],
                        "Target": c["target_strategy"],
                        "Features": c["feature_mode"],
                        "Window": c["window_size"],
                        "Near-EOL RMSE": round(float(ne.get("rmse", 0.0)), 4),
                        "Near-EOL MAE": round(float(ne.get("mae", 0.0)), 4),
                        "Near-EOL R²": round(float(ne.get("r2", 0.0)), 4),
                        "Near-EOL PHM Mean": round(float(ne.get("nasa_phm_mean", 0.0)), 2),
                        "Fold Near-EOL (Mean±Std)": (
                            f"{float(c['fold_near_eol_rmse_mean']):.2f} ± "
                            f"{float(c['fold_near_eol_rmse_std']):.2f}"
                        ),
                        "Overall RMSE": round(float(ov.get("rmse", 0.0)), 4),
                        "Overall MAE": round(float(ov.get("mae", 0.0)), 4),
                        "Overall R²": round(float(ov.get("r2", 0.0)), 4),
                    }
                )
            render_themed_dataframe(
                pd.DataFrame(bench_rows), use_container_width=True, hide_index=True
            )

            unavailable = bench_resp.get("unavailable_fields") or []
            if unavailable:
                st.caption(
                    "Fields omitted (not recorded in benchmark artifact): "
                    f"`{', '.join(unavailable)}`."
                )
    except ApiClientError as err:
        render_api_error(err, context="loading RUL cross-validation benchmark")

    # --- Offline Evaluation Plots ---
    st.divider()
    rul_versions = [m["version"] for m in models if m["model_type"] == "rul_regressor"]
    selected_version = st.selectbox(
        "Select RUL Model Version for Offline Evaluation", options=rul_versions
    )

    tab_official, tab_diag = st.tabs(
        [
            "Official Final-Cycle Benchmark (T_obs, n=100)",
            "Diagnostic Full Trajectory (All Cycles, Uncapped)",
        ]
    )

    with tab_official:
        try:
            with st.spinner("Loading official last-cycle evaluation..."):
                eval_last = cached_session_fetch(
                    f"eval_{selected_version}_last",
                    lambda: client.get_model_evaluations(
                        selected_version, eval_split="test_final_last_cycle"
                    ),
                    ttl_seconds=300.0,
                )
            summary = (
                ((eval_last.get("summary_metrics") or {}).get("final_test_evaluation") or {})
                .get("test_evaluation_official_last_cycle", {})
                .get("overall_uncapped", {})
            )
            if summary:
                render_kpi_strip(
                    [
                        {
                            "label": "Test MAE",
                            "value": fmt_number(summary.get("mae"), 2),
                            "accent_color": SEMANTIC["info"],
                            "mono": True,
                        },
                        {
                            "label": "Test RMSE",
                            "value": fmt_number(summary.get("rmse"), 2),
                            "accent_color": SEMANTIC["healthy"],
                            "mono": True,
                        },
                        {
                            "label": "Test R²",
                            "value": fmt_number(summary.get("r2"), 4),
                            "accent_color": SEMANTIC["info"],
                            "mono": True,
                        },
                        {
                            "label": "NASA PHM Sum",
                            "value": fmt_number(summary.get("nasa_phm_score"), 2),
                            "accent_color": SEMANTIC["anomaly"],
                            "mono": True,
                        },
                        {
                            "label": "NASA PHM Mean",
                            "value": fmt_number(summary.get("nasa_phm_mean"), 2),
                            "accent_color": SEMANTIC["anomaly"],
                            "mono": True,
                        },
                    ]
                )
            items = eval_last.get("items") or []
            p1, p2 = st.columns(2)
            with p1:
                st.plotly_chart(
                    build_offline_actual_vs_pred_chart(
                        items, "Official Last-Cycle (T_obs)", theme_mode=theme_mode
                    ),
                    use_container_width=True,
                )
            with p2:
                st.plotly_chart(
                    build_offline_residual_chart(
                        items, "Official Last-Cycle (T_obs)", theme_mode=theme_mode
                    ),
                    use_container_width=True,
                )
        except ApiClientError as err:
            render_api_error(err, context="loading official offline evaluation")

    with tab_diag:
        st.caption(
            "Diagnostic only: includes early healthy cycles where true uncapped RUL > 125. "
            "A model trained with a 125-cycle cap intentionally incurs higher uncapped RMSE here."
        )
        if st.checkbox("Load full diagnostic trajectory (up to 13,096 rows)", value=False):
            try:
                with st.spinner("Loading diagnostic trajectory evaluation..."):
                    eval_traj = cached_session_fetch(
                        f"eval_{selected_version}_traj",
                        lambda: client.get_model_evaluations(
                            selected_version, eval_split="test_trajectory_diagnostic"
                        ),
                        ttl_seconds=300.0,
                    )
                summary = (
                    ((eval_traj.get("summary_metrics") or {}).get("final_test_evaluation") or {})
                    .get("test_evaluation_diagnostic_full_trajectory", {})
                    .get("overall_uncapped", {})
                )
                if summary:
                    render_kpi_strip(
                        [
                            {
                                "label": "Diag MAE",
                                "value": fmt_number(summary.get("mae"), 2),
                                "accent_color": SEMANTIC["info"],
                                "mono": True,
                            },
                            {
                                "label": "Diag RMSE",
                                "value": fmt_number(summary.get("rmse"), 2),
                                "accent_color": SEMANTIC["warning"],
                                "mono": True,
                            },
                            {
                                "label": "Diag R²",
                                "value": fmt_number(summary.get("r2"), 4),
                                "accent_color": SEMANTIC["info"],
                                "mono": True,
                            },
                            {
                                "label": "Diag PHM Mean",
                                "value": fmt_number(summary.get("nasa_phm_mean"), 2),
                                "accent_color": SEMANTIC["anomaly"],
                                "mono": True,
                            },
                        ]
                    )
                items = eval_traj.get("items") or []
                p1, p2 = st.columns(2)
                with p1:
                    st.plotly_chart(
                        build_offline_actual_vs_pred_chart(
                            items, "Diagnostic Full Trajectory", theme_mode=theme_mode
                        ),
                        use_container_width=True,
                    )
                with p2:
                    st.plotly_chart(
                        build_offline_residual_chart(
                            items, "Diagnostic Full Trajectory", theme_mode=theme_mode
                        ),
                        use_container_width=True,
                    )
            except ApiClientError as err:
                render_api_error(err, context="loading diagnostic trajectory evaluation")
