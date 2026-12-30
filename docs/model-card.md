# Model Card — SmartCart Observatory

Every metric below comes verbatim from `artifacts/metrics.json` and `artifacts/cleaning_report.json`.

## Intended Use
- Educational portfolio & exploratory customer intelligence tool for retail / omnichannel segmentation.
- Answers five questions: who customers are, how stable segments are, why a customer is assigned to a segment, how targeting compares under explicit cost assumptions, and whether new batches have drifted.

## Out-of-Scope / Not Claimed
- **Not live production data:** Historical snapshot ending `2014-06-29`.
- **Not causal:** Clustering boundaries, SHAP explanations, and historical campaign response correlations do **not** prove what causes customer behaviour or incremental lift.
- **Not verified unit economics:** Campaign budget, contact cost, and revenue per response are user-editable assumptions.

## Dataset
- **Source:** Kaggle "Customer Personality Analysis" by Akash Patel (CC0 Public Domain).
- **Raw rows:** 2,240 × 29 (tab-separated, day-first `Dt_Customer`).
- **Cleaned rows:** 2,054 (186 dropped strictly before fitting imputers/scalers: 182 non-ID duplicates, 3 `Year_Birth < 1920`, 1 `Income > 200,000`).
- **Constant columns dropped:** `Z_CostContact`, `Z_Revenue`.
- **Missing values:** 24 missing `Income` imputed with median inside the saved `ColumnTransformer`.

## Selected Clustering Model
| Metric | Value | Source |
|---|---|---|
| Algorithm | `kmeans` (k = 3) | `artifacts/metrics.json` |
| Scaling | `log1p_standard` | `artifacts/metrics.json` |
| Feature Space | `full_scaled` (28 encoded dims) | `artifacts/metrics.json` |
| Silhouette | `0.1984` | `artifacts/metrics.json` |
| Davies-Bouldin | `1.7998` | `artifacts/metrics.json` |
| Calinski-Harabasz | `570.02` | `artifacts/metrics.json` |
| Bootstrap ARI (30 runs) | `0.9684` (95% CI: `0.6957` – `1.0000`) | `artifacts/metrics.json` |
| Null Test (column-permuted) | Real `0.1984` vs Null mean `0.0357` (p = `0.0909`, beats max null = `True`) | `artifacts/metrics.json` |
| Smallest Segment Share | `27.7%` (569 customers) | `artifacts/metrics.json` |
| Surrogate Tree Test Fidelity | `91.63%` | `artifacts/metrics.json` |
| Fence-Sitters (`conf < 0.70`) | `9` (`0.4%`) | `artifacts/metrics.json` |

## Leakage Safeguards
- Hard exclusion list in `config/features.yaml` + automated pytest guard block `ID`, `Dt_Customer`, `Year_Birth`, `AcceptedCmp1`–`5`, `Response`, `Complain`, `Z_CostContact`, and `Z_Revenue` from entering clustering.

## Supervised Response Model (Held-Out, n = 514)
| Model | PR-AUC | ROC-AUC | Brier | Top-20% Lift |
|---|---:|---:|---:|---:|
| `segment_average_baseline` | `0.2148` | `0.6339` | `0.1244` | `1.535×` |
| `logistic_regression` (selected) | `0.6529` | `0.9004` | `0.0799` | `3.455×` |
| `gradient_boosting` | `0.6175` | `0.8846` | `0.0867` | `3.327×` |
| `logistic_no_history_ablation` | `0.5310` | `0.8705` | `0.0947` | `2.879×` |

## Ethical Considerations & Fairness
- Personas are built strictly from measured purchasing, household, and spending traits.
- No sensitive traits (race, religion, health, gender) are inferred.
- Counterfactual recommendations modify only behavioural features (spending, purchases, web visits, recency), never age, education, or children.
