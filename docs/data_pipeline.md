# Phase 2: Data Pipeline Documentation

## Source Dataset

- **Dataset:** NASA C-MAPSS Turbofan Engine Degradation Simulation Data Set
- **Initial Subset:** `FD001` (architecture supports `FD002`–`FD004` via `configs/app_config.yaml`)
- **Official Repository:** https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/
- **NASA Open Data Portal:** https://data.nasa.gov/dataset/CMAPSS-Jet-Engine-Simulated-Data/ff5v-kuh6
- **Primary Archive URL (verified HTTP 200):** https://data.nasa.gov/docs/legacy/CMAPSSData.zip
- **Legacy S3 Archive URL (returned HTTP 403 AccessDenied on 2026-12-28):** https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip
- **Expected Raw Files:** `train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt`

> Physical meanings and engineering units of individual sensor columns are **not** invented or assumed beyond what the official dataset documentation specifies.

## Modules (`ml/data/`)

| Module | Responsibility |
| :--- | :--- |
| `config.py` | Loads `configs/app_config.yaml` with `.env` / environment overrides (`DATASET_RAW_DIR` > `DATASET_DIR` > YAML default for raw data; `DATASET_PROCESSED_DIR` independent); defines canonical 26-column schema and custom exceptions. |
| `download.py` | Streams NASA zip atomically, handles nested `.zip` archives, enforces Zip Slip path-traversal protection, extracts subset files and optional `readme.txt` atomically without overwriting non-empty files (`--force` required; 0-byte leftovers are replaced), cleans temp files. |
| `loader.py` | Validates whitespace-separated token count per non-empty line before DataFrame parsing (26 tokens for train/test, 1 token for RUL; rejects extra columns including literal `NaN`), tolerates trailing whitespace and blank lines, rejects missing/non-finite values, non-integers, duplicates, non-contiguous cycles, and test/RUL mismatches. |

### Directory Override Precedence

1. `DATASET_RAW_DIR` (if set and non-empty) overrides the raw dataset directory.
2. Otherwise, `DATASET_DIR` (if set and non-empty) overrides the raw dataset directory.
3. Otherwise, `dataset.raw_dir` from `configs/app_config.yaml` (`data/raw`) is used.
4. `DATASET_PROCESSED_DIR` is independent and overrides only `dataset.processed_dir` (`data/processed`).
| `targets.py` | Computes train `raw_rul` (and reference `capped_rul` without overwriting `raw_rul`), plus **separate** test last-cycle and full-trajectory offline evaluation label tables. |
| `preprocess.py` | Normalizes dtypes/sorting, tags `subset`, exports validated CSVs, computes SHA-256 checksums and descriptive **train-only** inspection stats (`validation_report_FD001.json`). |
| `prepare.py` | CLI entrypoint (`python -m ml.data.prepare`) failing with non-zero exit code on any error. |

## RUL Label Construction Rules

1. **Training (`train_FD001.txt`):** Trajectories run to simulated failure (`T_max`).
   - `raw_rul(t) = T_max - t` (final cycle has `raw_rul = 0`).
   - `capped_rul(t) = min(raw_rul(t), 125)` stored as an additional reference column for Phase 3 benchmarking.
2. **Test (`test_FD001.txt` + `RUL_FD001.txt`):** Trajectories are truncated **before** failure (`T_obs`).
   - `actual_rul(T_obs) = RUL_FD001[engine_id - 1]` (never assumed to be `0`).
   - `actual_rul(t) = actual_rul(T_obs) + (T_obs - t)` for `t <= T_obs`.

## Exported Files (`data/processed/`, gitignored)

- `train_FD001_validated.csv` — validated train trajectories + `raw_rul` + `capped_rul`.
- `test_FD001_validated.csv` — validated test trajectories **strictly without any RUL label column**.
- `rul_FD001_validated.csv` — validated `engine_id,final_rul` mapping.
- `test_FD001_last_cycle_labels.csv` — official offline benchmark labels (one row per test engine at `T_obs`).
- `test_FD001_trajectory_labels.csv` — offline diagnostic labels reconstructed for `t <= T_obs`.
- `validation_report_FD001.json` — SHA-256 checksums, row/engine counts, cycle stats, RUL ranges, and train-only constant column inspection.

## No-Leakage Guarantee

Phase 2 performs **zero** scaler fitting, **zero** feature selection/dropping, and **zero** model training. Constant sensors reported in `validation_report_FD001.json` are descriptive train-only findings for Phase 3 EDA and engine-grouped cross-validation.
