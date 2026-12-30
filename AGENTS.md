# AGENTS.md — SmartCart Observatory

Working agreement, honesty rules, and architecture invariants for anyone (human or AI) contributing to SmartCart Observatory.

## Honesty Rules
1. **Every number comes from code.** Every metric in the UI, `README.md`, `docs/resume.md`, and PDF report is read directly from `artifacts/` or computed live from the loaded dataset. Never invent, round dishonestly, or hardcode results.
2. **Assumptions are explicit.** Costs, revenues, budgets, conversion assumptions, and MDE targets are editable inputs labelled **"assumption"** in the UI.
3. **Simulated or synthetic data is clearly labelled.** Tests/CI use a seeded synthetic generator (`src/smartcart/data/synthetic.py`). Drift simulations and synthetic demos display a clear on-screen banner and are never mixed into reported model metrics.
4. **No causal or live-data claims.** This is a historical snapshot of retail / omnichannel customer data. Clustering and surrogate SHAP explanations describe the **model**, not why people behave that way. Never claim causation, real-time streaming, or verified business impact.
5. **Show weak results plainly.** Low silhouette scores, unstable segments, fence-sitters, noise points, or response models close to baseline are surfaced directly without hiding them.

## Architecture Rules
1. `src/smartcart/` **never imports `streamlit`**. Keep ML, data, business logic, assistant parsing, and report generation completely UI-free and unit-testable.
2. **The app never trains on page load.** `scripts/train.py` produces versioned artifacts in `artifacts/` (`metrics.json`, `manifest.json`, saved pipelines/models, scored tables). Streamlit pages only load artifacts via `st.cache_resource` / `st.cache_data`.
3. **Fixed seeds everywhere.** `random_state=42` by default (configurable). `artifacts/manifest.json` records the raw CSV SHA-256 hash, config snapshot, key library versions, and git SHA.
4. **No leakage.** `Response`, `AcceptedCmp1`..`AcceptedCmp5`, `Complain`, `Z_CostContact`, `Z_Revenue`, `ID`, and `Dt_Customer` are **never** clustering inputs. Automated tests fail if any campaign column enters the clustering matrix.
5. **No code execution in Ask SmartCart.** Natural-language questions compile into a strict Pydantic filter schema executed with pandas only. Every numeric claim in an answer is verified against the computed result.
6. **Type hints and docstrings** on all public functions and classes.
7. **Secrets** live only in `.streamlit/secrets.toml` (git-ignored). The app must work fully with **zero API keys**.

## Working Agreement
- Never claim something works without running it (`pytest`, `ruff check`, live app/browser check).
- Never print or commit secrets.
- Ask before deleting user files or force-pushing.
- Keep explanations clear and approachable — this repo is a learning and portfolio showcase for a B.Tech CSE (AI/ML) student.
- Data credit: Kaggle "Customer Personality Analysis" by Akash Patel (CC0 Public Domain).
