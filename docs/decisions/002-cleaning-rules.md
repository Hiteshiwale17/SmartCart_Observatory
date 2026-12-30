# ADR 002 — Data Cleaning Rules & v1-to-v2 Fixes

**Date:** 2026-12-30  
**Status:** Accepted

## Before (Legacy v1 Issues) vs After (Observatory v2)
| # | Issue in Legacy v1 | Fix in SmartCart Observatory v2 |
|---|---|---|
| 1 | `Age = 2026 - Year_Birth` (drifted ages by 12 years) | `Age = ref_year - Year_Birth` where `ref_year = max(Dt_Customer).year` (**2014**), matching data collection |
| 2 | Mixed final model (K-Means k=4 vs Agglomerative k=3) | Single documented selection across K-Means, Agglomerative, GMM, HDBSCAN (`k=2..10`) choosing one model + k |
| 3 | Diagram showed PCA clustering, code used scaled full space | Explicit empirical comparison of **scaled full features** vs **PCA-90% space** recorded in `artifacts/metrics.json` and `docs/decisions/model-selection.md` |
| 4 | Campaign response risked leaking into clustering | Hard exclusion list in `config/features.yaml` + automated pytest guard failing if `Response` or `AcceptedCmp*` enters clustering |
| 5 | Raw skewed money columns | Empirical comparison of `StandardScaler` (raw), `log1p + StandardScaler`, and `RobustScaler` |
| 6 | Unhandled rare/odd categories (`Alone`, `Absurd`, `YOLO`, `2n Cycle`) | Explicit mapping + `<10` rare-category fallback to `Other` |
| 7 | Non-reproducible ad-hoc preprocessing | Single saved `sklearn.pipeline.Pipeline` / `ColumnTransformer` applied identically to training, holdout, What-If, and uploaded CSVs |
| 8 | Constant columns & non-ID duplicates unchecked | Constant columns (`Z_CostContact`, `Z_Revenue`) dropped automatically; exact duplicates checked both with ID (0) and excluding ID (182) |
| 9 | Imputers/scalers risk seeing outliers | Outliers filtered first (every dropped row counted by reason); imputers/scalers fit strictly **after** filtering |

## Note on Duplicate Rows Excluding ID
We drop exact duplicate rows excluding `ID` (keeping first occurrence) because 182 rows share identical demographics, join date, spending, and campaign history. Dropping them prevents duplicated points from inflating bootstrap ARI stability and pulling centroids toward repeated profiles. The exact before/after row count is recorded in `artifacts/cleaning_report.json` and shown in the UI.
