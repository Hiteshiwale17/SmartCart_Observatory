# Resume Snippets — SmartCart Observatory

Every metric below is copied verbatim from measured artifact files in this repository.

## 2-Line Project Summary
**SmartCart Observatory** — Interactive Streamlit customer-intelligence app that turns retail/omnichannel transaction data into audited segments, surrogate SHAP explanations, drift monitoring, and a leak-checked campaign ROI simulator. Zero API keys required; fully tested with CI and reproducible artifacts.

## 4 Resume Bullets (with source files)
- Built and deployed a customer segmentation app on **2,054** cleaned records (from 2,240 raw), comparing **4** clustering methods (`k=2..10`); chosen `kmeans` (`k=3`, `log1p_standard`) reached silhouette **0.1984** (vs shuffled null **0.0357**) and bootstrap ARI **0.9684** (95% CI 0.6957–1.0000). *(Source: `artifacts/metrics.json`, `artifacts/cleaning_report.json`)*
- Added per-customer bootstrap confidence scores, fence-sitter flags, and shallow decision-tree/SHAP surrogate explanations achieving **91.6%** held-out fidelity while guarding against sensitive-trait or causal overclaims. *(Source: `artifacts/metrics.json`)*
- Built a held-out campaign simulator with Beta-posterior Monte Carlo profit ranges where calibrated logistic regression reached **0.6529** PR-AUC (vs **0.2148** baseline), **0.0799** Brier score, and **3.455×** lift in the top **20%** of held-out customers. *(Source: `artifacts/metrics.json`)*
- Engineered a reproducible `scikit-learn` pipeline, from-scratch K-Means animation engine, Drift Radar (PSI), Experiment Designer, validated rule-based NL query tool, and PDF report with **39** automated tests (unit + AppTest), **93.6%** coverage, ruff linting, and GitHub Actions CI. *(Source: `tests/`, `.github/workflows/ci.yml`)*
