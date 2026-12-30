"""Page 4: Clustering Theatre — Animated step-by-step K-Means with centroid trails."""

from __future__ import annotations

import streamlit as st
from app_ui.components import THEATRE_COMPONENT
from app_ui.state import (
    get_reduce_motion,
    get_theme_mode,
    load_arrays,
    load_metrics,
    render_footer,
    render_page_header,
)

from smartcart.models.custom_kmeans import run_stepwise_kmeans
from smartcart.viz.theme import get_theme_tokens


def main() -> None:
    theme = get_theme_mode()
    reduce = get_reduce_motion()
    tokens = get_theme_tokens(theme)
    _, X_2d = load_arrays()
    metrics = load_metrics()

    render_page_header(
        "HOW CLUSTERING LEARNS",
        "Clustering Theatre",
        "Watch our from-scratch K-Means assign stars, pull centroids with glowing trails, and converge — compare k-means++ against bad initialisation.",
        """
        This page runs our own **step-by-step Lloyd's K-Means** (`src/smartcart/models/custom_kmeans.py`), unit-tested against `scikit-learn`.
        - **k-means++** spreads initial centroids apart, usually reaching lower inertia in fewer iterations.
        - **Bad random init** intentionally clusters starting centroids together so you can see how poor starts stall or trap local minima.
        - Points are projected to **2D PCA** strictly for visual clarity.
        """,
    )

    c1, c2, c3 = st.columns([1.0, 1.3, 1.0])
    with c1:
        k = st.slider("Number of clusters (k)", 2, 6, int(metrics["selected_model"]["k"]), key="theatre_k")
    with c2:
        init_mode = st.radio(
            "Initialisation strategy",
            ["k-means++", "Bad random init"],
            horizontal=True,
            key="theatre_init",
        )
    with c3:
        seed = st.number_input("Seed", min_value=1, max_value=999, value=42, step=1, key="theatre_seed")

    # Downsample cleanly for crisp 60 fps canvas playback
    import numpy as np

    rng = np.random.default_rng(int(seed))
    if len(X_2d) > 650:
        idx = rng.choice(len(X_2d), size=650, replace=False)
        pts = X_2d[idx]
        st.caption("Showing a seeded 650-customer sample on 2D PCA coordinates for smooth animation.")
    else:
        pts = X_2d

    strat = "kmeans++" if init_mode == "k-means++" else "bad_random"
    res = run_stepwise_kmeans(pts, k=k, init_strategy=strat, max_iter=20, seed=int(seed))
    alt_strat = "bad_random" if strat == "kmeans++" else "kmeans++"
    alt_res = run_stepwise_kmeans(pts, k=k, init_strategy=alt_strat, max_iter=20, seed=int(seed))

    m1, m2, m3 = st.columns(3)
    m1.metric(f"{init_mode} Inertia", f"{res['inertia']:,.1f}", f"{res['n_iter']} iterations")
    m2.metric(f"{'Bad init' if strat == 'kmeans++' else 'k-means++'} Inertia", f"{alt_res['inertia']:,.1f}", f"{alt_res['n_iter']} iterations")
    diff = float(res["inertia"]) - float(alt_res["inertia"])
    m3.metric("Inertia difference", f"{diff:+,.1f}", "lower is tighter")

    if reduce:
        st.info("Reduce motion is enabled — use the Step button below to advance one iteration at a time.")

    THEATRE_COMPONENT(
        data={
            "points": np.round(pts, 4).tolist(),
            "frames": res["frames"],
            "colors": tokens["segment_colors"],
            "theme": theme,
        },
        key=f"theatre_canvas_{k}_{strat}_{seed}",
    )

    render_footer()


if __name__ == "__main__":
    main()
