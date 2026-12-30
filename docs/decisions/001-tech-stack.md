# ADR 001 — Tech Stack & Component Architecture

**Date:** 2026-12-30  
**Status:** Accepted

## Decisions
1. **Python & Packages:** Using host Python 3.14 with pinned `requirements.txt` covering `streamlit==1.69.0`, `pandas==2.3.3`, `numpy==2.3.4`, `scikit-learn==1.8.0`, `scipy==1.17.1`, `joblib==1.5.3`, `pydantic==2.12.3`, `plotly==7.3.0`, `shap==0.54.1`, `fpdf2==2.9.0`, `PyYAML==6.0.3`, `pytest==8.4.2`, `pytest-cov==7.1.0`, `ruff==0.17.8`.
2. **PDF Generation:** Chose `fpdf2` (pure Python, tiny footprint, zero native C dependencies like Cairo/WeasyPrint) so the Boardroom Report works reliably on Streamlit Community Cloud.
3. **Custom Components v2:** Using `st.components.v2.component(name, html=..., css=..., js=..., isolate_styles=True)` (no iframe overhead, inline HTML/CSS/JS, zero separate Node build). JS uses `export default function(component)` with `parentElement`, `data`, `setTriggerValue`, and `setStateValue`.
4. **3D Visualization:** Three.js loaded from a pinned jsDelivr CDN (`three@0.170.0`) inside our v2 component for the Customer Galaxy hero view, with an automatic Plotly 3D WebGL/canvas fallback toggle if the CDN or WebGL context fails (e.g., offline or restricted network).
5. **No Database / No Paid APIs:** All artifacts are stored as compact JSON/joblib/parquet-or-CSV files inside `artifacts/`. Ask SmartCart works 100% locally via a rule-based parser compiling to a Pydantic filter object. An optional OpenAI-compatible key in `.streamlit/secrets.toml` can map text to the exact same validated filter object.
6. **Theme & Accessibility:** Deep-space Observatory dark theme configured in `.streamlit/config.toml` plus an in-app Dark/Light theme switcher with WCAG-checked contrast tokens and a global "Reduce motion" toggle respecting `prefers-reduced-motion`.
