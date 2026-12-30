# Deployment Guide — Streamlit Community Cloud

Deploy **SmartCart Observatory** for free from a public GitHub repository with zero API keys required.

## Prerequisites
- Public GitHub repository: `Hiteshiwale17/smartcart-customer-segmentation`
- All prebuilt artifacts committed in `artifacts/` (`metrics.json`, `manifest.json`, `cleaning_report.json`, `customers_scored.csv`, `response_holdout.csv`, `model_bundle.joblib`, `X_cluster.npy`, `X_2d.npy`). The app never trains on page load.

## Click-by-Click Steps
1. Push the repository to GitHub:
   ```bash
   git remote add origin https://github.com/Hiteshiwale17/smartcart-customer-segmentation.git
   git push -u origin main
   ```
2. Visit [https://share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app** → choose:
   - **Repository:** `Hiteshiwale17/smartcart-customer-segmentation`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Open **Advanced settings** → pick **Python 3.12** (or latest supported 3.11+ version) and leave Secrets blank (the app runs 100% locally with no API keys).
5. Click **Deploy!** Wait 1–2 minutes for dependency installation.
6. Copy the live URL and paste it into `README.md`.

## Optional Secrets
Secrets belong only in `.streamlit/secrets.toml` locally (git-ignored) or inside Streamlit Cloud's **Settings → Secrets** box. No secret is required for any feature in SmartCart Observatory.

## Troubleshooting
- **Cold-start sleep:** Free Community Cloud apps sleep when idle. Visitors should click **"Yes, get this app back up!"** and wait ~30 seconds.
- **Missing artifacts error:** Run `python scripts/train.py` locally and commit the updated `artifacts/` folder.
- **Memory limit:** Our scored CSV is ~2,054 rows and the canvas samples 1,200 points cleanly, staying far below Streamlit Cloud limits.
- **Slow first plot:** Switch Customer Galaxy to the **Plotly 3D Fallback** toggle if a browser disables hardware acceleration.
