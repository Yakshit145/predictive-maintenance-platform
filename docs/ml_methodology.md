# Phase 3: ML Methodology, EDA & Evaluation Report (`FD001`)

> **Leakage Guarantee:** All EDA, healthy-baseline analysis, informative-column selection, scaling, RUL CV benchmarking, model selection, and anomaly-model fitting were executed **strictly on `train_FD001_validated.csv`**. `test_FD001` and `RUL_FD001.txt` were read **once**, only after both selected model artifacts (`rul-FD001-v1`, `anom-FD001-v1`) were frozen with SHA-256 manifests.

---

## 1. Train-Only EDA Findings

Source: `data/processed/eda_FD001/train_summary_stats.csv` (`20,631` rows, `100` run-to-failure engines, `0` missing values; engine lengths `128` min / `199.0` median / `362` max).

- **Constant / dropped columns (`std <= 1e-6`):** `op_setting_3`, `sensor_1`, `sensor_5`, `sensor_10`, `sensor_16`, `sensor_18`, `sensor_19` (7 total).
- **Near-constant / weak operating settings:** `op_setting_1` (`std = 0.00219`, `|Spearman r| = 0.0013`) and `op_setting_2` (`std = 0.000293`, `|Spearman r| = 0.0038`) are retained by the variance filter in RUL training (`std > 1e-6`) but carry minimal linear/rank signal in `FD001` (single sea-level condition).
- **Top informative sensors by `|Spearman r|` vs. `raw_rul`:** `sensor_11` (`-0.718`), `sensor_4` (`-0.702`), `sensor_12` (`+0.693`), `sensor_7` (`+0.679`), `sensor_15` (`-0.666`), `sensor_21` (`+0.657`), `sensor_20` (`+0.653`), `sensor_17` (`-0.629`), `sensor_2` (`-0.629`), `sensor_3` (`-0.606`), `sensor_8` (`-0.574`), `sensor_13` (`-0.573`).
- Physical sensor names/units are **not** invented because NASA's `readme.txt` does not define them.

**Generated EDA plots (`data/processed/eda_FD001/`, gitignored):**
- `01_engine_lifecycle_distribution.png`
- `02_sensor_degradation_trends.png`
- `03_sensor_correlation_heatmap.png`
- `04_healthy_baseline_drift_study.png`

---

## 2. Data-Driven Healthy-Baseline Justification

Reference pool: `train_FD001` cycles `1..10` (all 100 training engines). Drift measured across all 15 non-constant sensors using two-sample KS statistic and pooled Cohen's `d` (`data/processed/eda_FD001/healthy_baseline_study.json`).

| Candidate Band / Cutoff | Rows | Engines | Mean KS | Max KS | Mean Cohen's d | Max Cohen's d |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cycle 1–15` | 1,500 | 100 | 0.0122 | 0.0180 | 0.0109 | 0.0268 |
| `cycle 16–30` | 1,500 | 100 | 0.0310 | 0.0510 | 0.0350 | 0.0704 |
| `cycle 31–45` | 1,500 | 100 | 0.0441 | 0.0627 | 0.0792 | 0.1121 |
| `cycle 46–60` | 1,500 | 100 | 0.0678 | 0.0867 | 0.1496 | 0.2042 |
| `cycle <= 20` (cumulative) | 2,000 | 100 | 0.0147 | 0.0245 | 0.0126 | 0.0247 |
| **`cycle <= 30` (selected)** | **3,000** | **100** | **0.0188** | **0.0273** | **0.0229** | **0.0364** |
| `cycle <= 40` (cumulative) | 4,000 | 100 | 0.0234 | 0.0328 | 0.0356 | 0.0503 |
| `raw_rul > 125` | 8,031 | 100 | 0.0394 | 0.0695 | 0.0797 | 0.1573 |
| `raw_rul > 150` | 5,607 | 93 | 0.0246 | 0.0625 | 0.0281 | 0.1237 |
| `raw_rul > 175` | 3,537 | 75 | 0.0466 | 0.0809 | 0.0786 | 0.1518 |

**Selection rationale (`cycle_max = 30`):**
1. Negligible drift relative to early reference (`mean Cohen's d = 0.0229 << 0.20`, `max KS = 0.0273`).
2. Sits cleanly before measurable drift acceleration in `cycle 31–45` (`mean d` more than doubles from `0.0350` to `0.0792`).
3. Covers **100/100** training engines equally (30 cycles each), avoiding survivorship bias introduced by high-RUL cutoffs (`raw_rul > 150` drops 7 shorter-lived engines; `raw_rul > 175` drops 25).
4. Provides a stable `3,000 × 15` (`200:1` row-to-sensor) baseline sample for Isolation Forest and z-score statistics.

---

## 3. Feature Engineering & Leakage Safeguards

Implemented once in `ml/features/engineering.py` (reusable in Phase 4 FastAPI serving):
- **`FeatureSpec`** serializes `base_columns`, `feature_mode`, `window_size`, `include_cycle`, `output_columns`, `dropped_columns`, `min_std_threshold`, and `requires_temporal_history`.
- **No future leakage:** Temporal mode (`causal_temporal`, `window_size = 10`) computes strictly backward-looking per-engine `rolling(min_periods=1).mean()`, `rolling(min_periods=1).std(ddof=1).fillna(0.0)`, and `diff(1).fillna(0.0)`. Unit tests prove mutating `cycle > t` rows produces bit-identical features at `cycle <= t`.
- **No `cycle` index shortcut:** `include_cycle = False` in all benchmarked RUL and anomaly models.
- **No cross-fold leakage:** Both column variance filtering and `StandardScaler` fit strictly inside each `GroupKFold` training split.

---

## 4. RUL Benchmarking — 5-Fold Engine-Grouped CV (`train_FD001` Only)

All 16 candidates (2 targets × 2 feature sets × 4 algorithms) are evaluated strictly against **true uncapped `raw_rul`** with predictions clipped at `>= 0.0` (`data/processed/ml_reports/rul_cv_benchmark_FD001.csv`). Sorted by near-EOL (`raw_rul <= 125`) RMSE:

| Candidate | Target | Features | Overall RMSE | Overall MAE | Overall R² | Near-EOL RMSE | Near-EOL MAE | Near-EOL R² | Near-EOL PHM Mean | Fold Near-EOL RMSE (Mean ± Std) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`xgboost__capped_125__inst`** | `capped_125` | Inst (17) | 50.81 | 34.38 | 0.4558 | **20.75** | 15.08 | **0.6746** | 20.77 | 20.71 ± 1.29 |
| `hist_gbr__capped_125__inst` | `capped_125` | Inst (17) | 50.87 | 34.43 | 0.4546 | 20.80 | 15.09 | 0.6730 | 21.53 | 20.76 ± 1.26 |
| `random_forest__capped_125__inst` | `capped_125` | Inst (17) | 51.04 | 34.54 | 0.4508 | 20.80 | **15.06** | 0.6730 | 21.70 | 20.77 ± 1.19 |
| `ridge__capped_125__temp_w10` | `capped_125` | Temp w10 (68) | 51.67 | 36.00 | 0.4374 | 20.84 | 16.73 | 0.6718 | **11.70** | 20.76 ± 1.74 |
| `hist_gbr__capped_125__temp_w10` | `capped_125` | Temp w10 (68) | 50.70 | 34.34 | 0.4581 | 20.94 | 15.21 | 0.6685 | 22.06 | 20.91 ± 1.05 |
| `xgboost__capped_125__temp_w10` | `capped_125` | Temp w10 (68) | 50.71 | 34.38 | 0.4579 | 20.97 | 15.27 | 0.6676 | 22.02 | 20.94 ± 1.05 |
| `ridge__capped_125__inst` | `capped_125` | Inst (17) | 52.11 | 36.47 | 0.4277 | 21.22 | 17.21 | 0.6596 | 11.88 | 21.14 ± 1.78 |
| `random_forest__capped_125__temp_w10` | `capped_125` | Temp w10 (68) | 51.15 | 34.69 | 0.4485 | 21.33 | 15.42 | 0.6560 | 25.13 | 21.31 ± 1.02 |
| `xgboost__raw_linear__temp_w10` | `raw_linear` | Temp w10 (68) | 43.13 | 30.60 | 0.6079 | 33.51 | 23.82 | 0.1510 | 20,570.52 | 33.33 ± 3.50 |
| `xgboost__raw_linear__inst` | `raw_linear` | Inst (17) | **42.83** | 30.41 | **0.6134** | 33.63 | 24.20 | 0.1453 | 457.52 | 33.36 ± 4.20 |
| `hist_gbr__raw_linear__inst` | `raw_linear` | Inst (17) | 42.89 | 30.40 | 0.6123 | 33.66 | 24.15 | 0.1434 | 475.42 | 33.39 ± 4.26 |
| `hist_gbr__raw_linear__temp_w10` | `raw_linear` | Temp w10 (68) | 43.77 | 30.94 | 0.5962 | 33.68 | 23.67 | 0.1426 | 292,945.29 | 33.49 ± 3.57 |
| `random_forest__raw_linear__temp_w10` | `raw_linear` | Temp w10 (68) | 43.88 | 30.76 | 0.5941 | 33.75 | 23.48 | 0.1388 | 18,411.24 | 33.58 ± 3.45 |
| `random_forest__raw_linear__inst` | `raw_linear` | Inst (17) | 42.96 | **30.37** | 0.6111 | 33.85 | 24.20 | 0.1341 | 553.54 | 33.59 ± 4.14 |
| `ridge__raw_linear__temp_w10` | `raw_linear` | Temp w10 (68) | 43.75 | 32.71 | 0.5966 | 33.90 | 26.95 | 0.1315 | 179.39 | 33.67 ± 3.89 |
| `ridge__raw_linear__inst` | `raw_linear` | Inst (17) | 44.32 | 33.22 | 0.5860 | 34.23 | 27.23 | 0.1145 | 169.03 | 33.92 ± 4.54 |

### Key Analytical Takeaways & Selection Rationale
- **`raw_linear` vs `capped_125`:** `raw_linear` achieves lower overall uncapped RMSE (`42.83` vs `50.81`) solely because `capped_125` models intentionally cap early-life predictions at `125` where `raw_rul` reaches `361`. On **near-EOL (`raw_rul <= 125`)**, every `capped_125` model beats every `raw_linear` model by **~12.8 RMSE cycles** and orders of magnitude lower asymmetric PHM score.
- **Instantaneous vs. temporal (`w=10`):** Temporal features slightly improved `Ridge` (`21.22 → 20.84`) and overall RMSE for GBDTs (`50.81 → 50.70`), whereas instantaneous `xgboost__capped_125__inst` achieved the best near-EOL RMSE (`20.75`), best near-EOL R² (`0.6746`), lower near-EOL PHM than temporal GBDTs, and eliminates cold-start/what-if temporal-window constraints.
- **Tradeoff noted honestly:** `ridge__capped_125__temp_w10` achieved a lower near-EOL NASA PHM mean (`11.70` vs `20.77`) due to smaller rare late-overestimation outliers, at slightly higher MAE (`16.73` vs `15.08`).
- **Frozen selection:** **`xgboost__capped_125__inst` → `rul-FD001-v1`**, selected strictly from CV before touching `test_FD001`.

---

## 5. Final One-Time Test-Set Evaluation (Separated from CV)

Evaluated once using frozen, SHA-256-verified `rul-FD001-v1` (`data/processed/ml_reports/rul_test_evaluation_FD001.json`):

| Evaluation Scope | n | MAE | RMSE | R² | NASA PHM Sum | NASA PHM Mean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Official Last-Cycle (`T_obs`, all test engines)** | **100** | **13.26** | **18.19** | **0.8085** | **958.11** | **9.58** |
| Official Last-Cycle (`actual_rul <= 125` slice) | 89 | 12.38 | 17.72 | 0.7834 | 908.70 | 10.21 |
| Diagnostic Full Trajectory (uncapped, includes early life) | 13,096 | 44.27 | 59.36 | -0.0129 | 755,277,285.26 | 57,672.36 |
| Diagnostic Full Trajectory (`actual_rul <= 125` slice) | 5,144 | 16.44 | 22.39 | 0.4543 | 184,878.37 | 35.94 |

*(As expected for a `capped_125` model, early-life trajectory rows with `actual_rul > 125` inflate the full-trajectory uncapped RMSE and PHM sum.)*

---

## 6. Unsupervised Anomaly Detection (`anom-FD001-v1`)

- **Model:** `StandardScaler` + `IsolationForest(n_estimators=200, contamination="auto", random_state=42)` trained strictly on healthy `train_FD001` rows (`cycle <= 30`, `3,000` rows, `15` informative sensors).
- **Score convention:** `anomaly_score = -decision_function(x)` (**higher = more anomalous**).
- **Threshold:** `0.047792` (99th percentile of **out-of-fold** healthy validation scores from 5-fold engine-grouped CV).
- **Explanation proxy:** Top-5 univariate z-score deviations relative to healthy training baseline mean/std (explicitly **not** exact TreeSHAP attributions).

| Split / Band (Descriptive Sanity Check Only) | Rows | Flagged Rate | Mean Score |
| :--- | :---: | :---: | :---: |
| CV OOF Healthy (`cycle <= 30`) | 3,000 | 1.00% | -0.0534 |
| CV OOF Mid-Life (`50 < RUL <= 100`) | — | 20.10% | — |
| CV OOF Late-Life (`RUL <= 30`) | — | 98.81% | — |
| Test Trajectory (`RUL > 125`) | 7,952 | 0.72% | -0.0549 |
| Test Trajectory (`51 <= RUL <= 125`) | 4,258 | 6.95% | -0.0319 |
| Test Trajectory (`21 <= RUL <= 50`) | 763 | 67.10% | +0.0737 |
| Test Trajectory (`RUL <= 20`) | 123 | 100.00% | +0.1759 |

**Limitations:**
- `FD001` has **no ground-truth anomaly labels**; precision, recall, and F1 are intentionally **not** reported.
- Late-cycle degradation naturally shifts readings far from healthy envelopes; an anomaly flag indicates unusual behavior relative to healthy baseline, **not** a confirmed mechanical failure.

---

## 7. Versioned Artifacts (Local, Gitignored)

- **`artifacts/rul/rul-FD001-v1/`** (`model.joblib`, `preprocessor.joblib`, `manifest.json`)
  - `model.joblib` SHA-256: `dbbe694166229a2ea7bf355820eb5052ef6aef3576c0d4ced6fa7109e853ee56`
  - `preprocessor.joblib` SHA-256: `c192bf3949f58a0f11ec08c3e0ea1905fe2fe13b720f3635dda448b352f19fa9`
- **`artifacts/anomaly/anom-FD001-v1/`** (`model.joblib`, `preprocessor.joblib`, `baseline_stats.json`, `manifest.json`)
  - `model.joblib` SHA-256: `1f80dedb09ef1ff6939888b9028515883295b09f37b0fdd778bf942c22bead53`
  - `preprocessor.joblib` SHA-256: `52f48a5b3abe3bd6bfc2fea008fcac28a8501820a22c49b4df903449ea1190f2`
  - `baseline_stats.json` SHA-256: `85d5c484c6ca06ecde788cd851f1812b2e4919cae7a0f4bb6c642ae5073b8ebd`
