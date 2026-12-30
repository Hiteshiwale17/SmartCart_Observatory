# ✦ SmartCart Observatory

**Every customer is a star, every segment is a constellation.**  
An interactive, honesty-first customer intelligence app built with **Streamlit 1.69.0**, **Custom Components v2**, **scikit-learn**, **SHAP**, and **Plotly** on retail / omnichannel customer data.

> **Live Demo:** *(Add your Streamlit Community Cloud URL after deploying via [DEPLOY.md](DEPLOY.md). Free-tier apps sleep when idle — click the wake button if prompted.)*

---

## Five Questions SmartCart Observatory Answers
1. **Who are our customers?** — Interactive 3D Customer Galaxy, Persona Cards (SVG constellation avatars + flip-to-playbook), Customer DNA glyphs.
2. **How sure are we?** — Trust Lab with bootstrap ARI & Jaccard stability meters, column-shuffled null test, fence-sitter flags, and live "Break My Model" stress tester.
3. **Why is this customer in this segment?** — Shallow decision-tree surrogate rules, SHAP customer drivers, and What-If Studio behavioural counterfactuals.
4. **What should we do, and what might it cost and return?** — Campaign War Room with held-out targeting comparison, Beta-posterior Monte Carlo profit ranges, and Experiment Designer (power calculator + stratified split + z-test analyser).
5. **Has anything changed?** — Drift Radar with Population Stability Index (PSI), segment-mix shift tracking, and a labelled drift simulator.

Plus: **Clustering Theatre** (from-scratch step-by-step K-Means animation), **Algorithm Arena** (Sankey flows & disagreement explorer), **Ask SmartCart** (zero-code-exec validated NL filter with numeric grounding check), **Bring Your Own CSV** (session-only batch scoring), **Boardroom PDF Report**, and **Story Mode (90-second recruiter tour)**.

---

## Architecture

```mermaid
flowchart LR
    A["data/raw/marketing_campaign.csv"] --> B["scripts/train.py"]
    B --> C["src/smartcart/ (UI-free)\ndata · features · models · business · assistant · viz"]
    C --> D["artifacts/\nmetrics.json · manifest.json · model_bundle.joblib\ncustomers_scored.csv · response_holdout.csv"]
    D --> E["app.py + 14 pages/\n(never trains on page load)"]
    E --> F["app_ui/\nCustom Components v2 + Observatory theme"]
```

- `src/smartcart/` **never imports Streamlit** (enforced by `tests/test_architecture.py`).
- All preprocessing lives in one saved `sklearn` `ColumnTransformer` / `Pipeline`.
- **Zero API keys required.** Every feature works locally out of the box.

---

## Measured Results (from `artifacts/metrics.json`)

### Clustering Model Selection (`k = 2..10`, 4 algorithms)
- **Dataset:** 2,240 raw rows → **2,054** cleaned rows (186 dropped strictly before fitting imputers/scalers: 182 non-ID duplicates, 3 `Year_Birth < 1920`, 1 `Income > 200,000`).
- **Selected model:** **`kmeans` (k = 3)** · `log1p_standard` scaling · `full_scaled` space (28 dims)
- **Silhouette:** **`0.1984`** (column-permuted null mean: **`0.0357`**, `beats_null = True`, p = `0.0909`)
- **Bootstrap ARI (30 runs):** **`0.9684`** (95% CI: `0.6957` – `1.0000`)
- **Davies-Bouldin:** `1.7998` | **Calinski-Harabasz:** `570.02`
- **Surrogate tree held-out fidelity:** **`91.63%`**
- **Fence-sitters (`conf < 0.70`):** `9` (`0.4%`)
- **3D PCA Galaxy variance explained:** `57.57%`

| Segment | Persona | Count | Share | Avg Income | Avg Spend | Hist. Response | Jaccard |
|---|---|---:|---:|---:|---:|---:|---:|
| 0 | Deal-Sensitive Browsers | 569 | 27.7% | 28,690 | 72 | 11.1% | 0.976 |
| 1 | High-Spend Loyalists | 832 | 40.5% | 70,599 | 1,171 | 21.0% | 0.988 |
| 2 | Household Value Shoppers | 653 | 31.8% | 48,613 | 353 | 11.5% | 0.966 |

### Campaign Response Model (Held-Out, n = 514)
| Model | PR-AUC | ROC-AUC | Brier | Top-20% Lift |
|---|---:|---:|---:|---:|
| `segment_average_baseline` | `0.2148` | `0.6339` | `0.1244` | `1.535×` |
| **`logistic_regression` (selected)** | **`0.6529`** | **`0.9004`** | **`0.0799`** | **`3.455×`** |
| `gradient_boosting` | `0.6175` | `0.8846` | `0.0867` | `3.327×` |
| `logistic_no_history_ablation` | `0.5310` | `0.8705` | `0.0947` | `2.879×` |

---

## What Was Fixed From Version 1
| Issue in v1 | Fix in Observatory v2 |
|---|---|
| `Age = 2026 - Year_Birth` | Reference year from max `Dt_Customer` (**2014**); mean age shifted 57.1 → 45.1 yrs |
| K-Means k=4 vs Agglomerative k=3 mismatch | Single documented selection choosing `kmeans` (`k=3`) |
| Unverified PCA vs full-space clustering | Empirically compared (`full_scaled` won over `pca_90pct`) |
| Risk of campaign response leakage | Hard exclusion list + automated pytest leakage guard |
| Raw skewed money columns | Compared raw vs `log1p_standard` vs `robust` (`raw`/`robust` collapsed into 0.1% micro-clusters) |
| Rare/odd categories (`YOLO`, `Absurd`, `2n Cycle`) | Explicit config mapping + rare-category fallback |
| Ad-hoc preprocessing | Single saved `sklearn` `ColumnTransformer` applied identically everywhere |
| Unchecked constants & duplicates | Dropped `Z_CostContact`, `Z_Revenue` + 182 non-ID duplicates before fitting |

---

## Run Locally
```bash
git clone https://github.com/Hiteshiwale17/smartcart-customer-segmentation.git
cd smartcart-customer-segmentation
pip install -r requirements.txt
python scripts/train.py       # regenerates artifacts/ from data/raw/marketing_campaign.csv
streamlit run app.py
```

Run checks:
```bash
ruff check src scripts tests app_ui pages app.py
pytest --cov=src/smartcart --cov-report=term-missing
```

Deploy on Streamlit Community Cloud: see [DEPLOY.md](DEPLOY.md).

## Measured Performance & Footprint (`artifacts/benchmark.json`)
| Metric | Value |
|---|---|
| Total saved artifacts (`artifacts/`) | **`951.1 KB`** |
| Cold artifact load (first unpickle incl. `sklearn`) | **`5.34 s`** (`5,336.5 ms`) |
| Warm reload (cached/subsequent) | **`103.5 ms`** |
| Reload peak memory | **`3.18 MB`** |
| Scored records | **`2,054`** (`X_cluster`: `2054×28`, `X_2d`: `2054×2`) |

---

## Honest Limitations
- **Historical snapshot (2012–2014):** Not live production data.
- **No causal claims:** Segments, SHAP drivers, and historical response lift show correlations/model boundaries — not causation.
- **Editable financial assumptions:** Campaign budget, cost, and revenue inputs are assumptions (`Z_CostContact=3`, `Z_Revenue=11` in the raw file are constants, not verified economics).
- **3D PCA projection:** 42.4% of variance lies outside the 3 visible Galaxy axes.

## Dataset Credit
[Kaggle "Customer Personality Analysis"](https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis) by Akash Patel — **CC0: Public Domain**. Because the dataset contains `NumStorePurchases`, `NumCatalogPurchases`, and `NumWebPurchases`, it is framed accurately as **retail / omnichannel customer data**.
