"""Unit tests for M2 clustering, custom K-Means, stability, explainers, and response model."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

from smartcart.config import load_features_config
from smartcart.data.cleaning import clean_raw_data
from smartcart.data.synthetic import make_synthetic_customers
from smartcart.features.engineering import build_features, get_clustering_columns
from smartcart.features.pipeline import build_preprocessor
from smartcart.models.clustering import (
    compute_centroids,
    compute_clustering_metrics,
    fit_algorithm,
    predict_with_centroids,
)
from smartcart.models.custom_kmeans import init_centroids, run_stepwise_kmeans
from smartcart.models.explain import (
    explain_single_customer,
    find_behavioural_counterfactual,
    fit_surrogate_explainer,
)
from smartcart.models.response import train_and_evaluate_response_models
from smartcart.models.selection import (
    ablate_candidate_features,
    compare_algorithms,
    compare_full_vs_pca,
    compare_scaling_modes,
    select_best_model,
)
from smartcart.models.stability import (
    align_labels_hungarian,
    bootstrap_stability,
    compute_segment_jaccards,
    run_null_test,
    stress_test_model,
)


def test_custom_kmeans_matches_sklearn():
    X, _ = make_blobs(n_samples=150, centers=3, cluster_std=0.6, random_state=42)
    init = init_centroids(X, 3, strategy="kmeans++", seed=42)
    ours = run_stepwise_kmeans(X, 3, initial_centers=init, max_iter=50, tol=1e-6, seed=42)
    sk = KMeans(n_clusters=3, init=init, n_init=1, max_iter=50, tol=1e-6, random_state=42).fit(X)

    assert adjusted_rand_score(sk.labels_, ours["labels"]) > 0.999
    assert np.isclose(sk.inertia_, ours["inertia"], rtol=1e-3)
    assert len(ours["frames"]) >= 2

    # Bad random init also runs cleanly and converges
    bad = run_stepwise_kmeans(X, 3, init_strategy="bad_random", max_iter=25, seed=7)
    assert len(bad["labels"]) == len(X)
    assert len(bad["frames"]) >= 2


def test_clustering_wrappers_and_metrics():
    X, _ = make_blobs(n_samples=120, centers=3, cluster_std=0.7, random_state=42)
    for algo in ("kmeans", "agglomerative", "gmm", "hdbscan"):
        lbls, _, _ = fit_algorithm(X, algo, k=3, seed=42, min_cluster_size=15)
        m = compute_clustering_metrics(X, lbls)
        assert "n_clusters" in m
        assert "noise_share" in m
        if m["n_clusters"] >= 2:
            assert m["silhouette"] is not None

    # Edge case: single cluster returns None for silhouette
    single = compute_clustering_metrics(X, np.zeros(len(X), dtype=int))
    assert single["silhouette"] is None

    lbls, _, _ = fit_algorithm(X, "kmeans", k=3, seed=42)
    centroids = compute_centroids(X, lbls)
    preds, second, margin = predict_with_centroids(X, centroids, [0, 1, 2])
    assert np.array_equal(preds, lbls)
    assert np.all((margin >= 0.0) & (margin <= 1.0))
    assert np.all(second != preds)


def test_hungarian_alignment_and_stability():
    ref = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    permuted = np.array([2, 2, 2, 0, 0, 0, 1, 1, 1])
    aligned = align_labels_hungarian(ref, permuted)
    assert np.array_equal(ref, aligned)
    jacc = compute_segment_jaccards(ref, aligned)
    assert all(v == 1.0 for v in jacc.values())

    X, _ = make_blobs(n_samples=120, centers=3, cluster_std=0.5, random_state=42)
    labels, _, _ = fit_algorithm(X, "kmeans", k=3, seed=42)
    stab = bootstrap_stability(X, labels, "kmeans", k=3, n_runs=6, seed=42)
    assert stab["ari_mean"] > 0.9
    assert len(stab["customer_confidence"]) == len(X)
    assert len(stab["second_segment"]) == len(X)

    null_res = run_null_test(X, "kmeans", k=3, n_runs=3, seed=42)
    assert null_res["beats_null"] is True

    for mode in ("add_noise", "remove_20pct"):
        st_res = stress_test_model(X, labels, "kmeans", k=3, mode=mode, seed=42)
        assert 0.0 <= st_res["ari"] <= 1.0
    st_drop = stress_test_model(X, labels, "kmeans", k=3, mode="drop_feature", drop_col_idx=0, seed=42)
    assert 0.0 <= st_drop["ari"] <= 1.0


def test_selection_comparisons_and_ablation():
    cfg = load_features_config()
    df = make_synthetic_customers(150, seed=42)
    clean_df, _ = clean_raw_data(df, cfg, is_training=True)
    feat_df, _ = build_features(clean_df, cfg)
    num_cols, cat_cols = get_clustering_columns(feat_df, cfg, include_candidates=[])
    pipe = build_preprocessor(num_cols, cat_cols, log1p_cols=cfg["clustering"]["log1p_cols"])
    X = pipe.fit_transform(feat_df[num_cols + cat_cols])

    cmp_df = compare_algorithms(X, [2, 3, 4], seed=42, hdbscan_min_sizes=[20])
    assert set(["kmeans", "agglomerative", "gmm", "hdbscan"]).issubset(set(cmp_df["algorithm"]))
    algo, k, shortlist = select_best_model(cmp_df, X, seed=42, bootstrap_runs=4)
    assert algo in ("kmeans", "agglomerative", "gmm")
    assert 2 <= k <= 6 and len(shortlist) >= 1

    sc_cmp = compare_scaling_modes(feat_df, num_cols, cat_cols, cfg["clustering"]["log1p_cols"], k=3, seed=42)
    assert len(sc_cmp) == 3

    pca_cmp = compare_full_vs_pca(X, k=3, seed=42)
    assert len(pca_cmp["comparison"]) == 2

    kept, report = ablate_candidate_features(feat_df, cfg, k=3, seed=42)
    assert isinstance(kept, list) and len(report) > 0


def test_surrogate_shap_and_counterfactual():
    cfg = load_features_config()
    df = make_synthetic_customers(180, seed=42)
    clean_df, _ = clean_raw_data(df, cfg, is_training=True)
    feat_df, _ = build_features(clean_df, cfg)
    num_cols, _ = get_clustering_columns(feat_df, cfg, include_candidates=[])
    pipe = build_preprocessor(num_cols, [], log1p_cols=cfg["clustering"]["log1p_cols"])
    X = pipe.fit_transform(feat_df[num_cols])
    labels, model, _ = fit_algorithm(X, "kmeans", k=3, seed=42)

    surrogate = fit_surrogate_explainer(feat_df[num_cols], labels, max_depth=3, seed=42)
    assert 0.5 <= surrogate["fidelity_test"] <= 1.0
    assert len(surrogate["segment_rules"]) >= 2

    cust = feat_df.iloc[0][num_cols].to_dict()
    drivers = explain_single_customer(surrogate, cust, target_segment=int(labels[0]), top_n=4)
    assert len(drivers) == 4
    assert all("shap_impact" in d for d in drivers)

    def _pred(cdict: dict[str, float]) -> int:
        row = feat_df.iloc[[0]][num_cols].copy()
        for k, v in cdict.items():
            row[k] = v
        # Keep spend components scaled proportionally when total_spend moves
        if "total_spend" in cdict:
            orig_total = max(float(feat_df.iloc[0]["total_spend"]), 1.0)
            ratio = float(cdict["total_spend"]) / orig_total
            for sc in ["MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts", "MntSweetProducts", "MntGoldProds"]:
                if sc in row.columns:
                    row[sc] = float(feat_df.iloc[0][sc]) * ratio
        return int(model.predict(pipe.transform(row))[0])

    # Find a target segment that differs by total_spend/Income
    target = (int(labels[0]) + 1) % 3
    cf = find_behavioural_counterfactual(
        _pred,
        cust,
        target,
        {
            "total_spend": (float(feat_df["total_spend"].min()), float(feat_df["total_spend"].max())),
            "Income": (float(feat_df["Income"].min()), float(feat_df["Income"].max())),
            "NumWebVisitsMonth": (0.0, 12.0),
        },
        n_steps=10,
    )
    if cf is not None:
        assert "not causal" in cf["disclaimer"].lower()
    # Confirm already-in-target returns clean flag
    same_cf = find_behavioural_counterfactual(_pred, cust, int(labels[0]), {"Income": (0.0, 100000.0)})
    assert same_cf is not None and same_cf["already_in_target"] is True


def test_response_model_and_missing_target():
    cfg = load_features_config()
    df = make_synthetic_customers(240, seed=42)
    clean_df, _ = clean_raw_data(df, cfg, is_training=True)
    feat_df, _ = build_features(clean_df, cfg)
    num_cols, _ = get_clustering_columns(feat_df, cfg, include_candidates=[])
    pipe = build_preprocessor(num_cols, [], log1p_cols=cfg["clustering"]["log1p_cols"])
    X = pipe.fit_transform(feat_df[num_cols])
    labels, _, _ = fit_algorithm(X, "kmeans", k=3, seed=42)

    res = train_and_evaluate_response_models(feat_df, labels, cfg, seed=42)
    assert res is not None
    assert len(res["metrics_table"]) == 4
    assert "logistic_no_history_ablation" in [r["model"] for r in res["metrics_table"]]
    assert len(res["cumulative_gain_model"]) == 10
    assert len(res["holdout_predictions"]) == res["holdout_size"]

    # When Response column is missing, returns None cleanly
    assert train_and_evaluate_response_models(feat_df.drop(columns=["Response"]), labels, cfg) is None
