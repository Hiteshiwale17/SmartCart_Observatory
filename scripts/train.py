"""Train SmartCart Observatory end-to-end and write reproducible artifacts.

Usage:
    python scripts/train.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pydantic
import scipy
import shap
import sklearn
import streamlit
from sklearn.decomposition import PCA

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from smartcart.business.personas import build_personas  # noqa: E402
from smartcart.config import (  # noqa: E402
    ARTIFACTS_DIR,
    DATA_RAW_DIR,
    DOCS_DIR,
    load_features_config,
    load_playbooks_config,
)
from smartcart.data.cleaning import clean_raw_data  # noqa: E402
from smartcart.data.loader import (  # noqa: E402
    audit_optional_columns,
    find_raw_csv,
    load_raw_dataset,
)
from smartcart.features.engineering import build_features, get_clustering_columns  # noqa: E402
from smartcart.features.pipeline import (  # noqa: E402
    build_preprocessor,
    compute_training_ranges,
)
from smartcart.models.clustering import (  # noqa: E402
    compute_centroids,
    compute_clustering_metrics,
    fit_algorithm,
    predict_with_centroids,
)
from smartcart.models.explain import fit_surrogate_explainer  # noqa: E402
from smartcart.models.response import train_and_evaluate_response_models  # noqa: E402
from smartcart.models.selection import (  # noqa: E402
    ablate_candidate_features,
    compare_algorithms,
    compare_full_vs_pca,
    compare_scaling_modes,
    select_best_model,
)
from smartcart.models.stability import (  # noqa: E402
    align_labels_hungarian,
    bootstrap_stability,
    run_null_test,
)


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def _write_model_selection_md(metrics: dict[str, Any]) -> None:
    """Generate `docs/decisions/model-selection.md` directly from measured metrics."""
    sel = metrics["selected_model"]
    shortlist = metrics["selection_shortlist"]
    lines = [
        "# Model Selection Decision",
        "",
        "Generated automatically by `scripts/train.py` from real measured outputs.",
        "",
        f"**Selected model:** `{sel['algorithm']}` with **k = {sel['k']}**  ",
        f"**Scaling mode:** `{sel['scaling_mode']}` | **Space:** `{sel['space']}`  ",
        f"**Silhouette:** `{sel['silhouette']}` | **Bootstrap ARI:** `{sel['bootstrap_ari_mean']}` (95% CI: `{sel['bootstrap_ari_ci_low']}` – `{sel['bootstrap_ari_ci_high']}`)  ",
        f"**Davies-Bouldin:** `{sel['davies_bouldin']}` | **Calinski-Harabasz:** `{sel['calinski_harabasz']}`  ",
        f"**Null test beats shuffled data:** `{metrics['null_test']['beats_null']}` (real `{metrics['null_test']['real_silhouette']}` vs null mean `{metrics['null_test']['null_silhouette_mean']}`, p = `{metrics['null_test']['p_value']}`)",
        "",
        "## Why This Model Won",
        "We evaluated K-Means, Agglomerative (Ward), Gaussian Mixture, and HDBSCAN across `k = 2..10`. "
        "Business-usable candidates (`k = 3..6`, smallest segment >= 5%) were ranked by a composite of "
        "`0.55 * bootstrap_ARI + 0.45 * max(silhouette, 0)` so stability and separation both count without forcing `k = 4`.",
        "",
        "## Top Shortlist Candidates",
        "| Algorithm | k | Silhouette | Davies-Bouldin | Bootstrap ARI | Min Seg Share | Composite |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in shortlist[:8]:
        lines.append(
            f"| `{row['algorithm']}` | {row['k']} | {row['silhouette']} | {row['davies_bouldin']} | "
            f"{row['bootstrap_ari']} | {row['smallest_cluster_share']:.1%} | {row['composite_score']} |"
        )
    lines.extend(
        [
            "",
            "## Scaling Mode Comparison (K-Means, k=4 baseline check)",
            "| Mode | Silhouette | Davies-Bouldin | Calinski-Harabasz | Bootstrap ARI |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in metrics["scaling_comparison"]:
        lines.append(
            f"| `{row['mode']}` | {row['silhouette']} | {row['davies_bouldin']} | "
            f"{row['calinski_harabasz']} | {row['bootstrap_ari']} |"
        )
    lines.extend(
        [
            "",
            "## Full Scaled Space vs PCA (90% variance) — v1 Mismatch Resolved",
            "| Space | Dims | Silhouette | Davies-Bouldin | Bootstrap ARI |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in metrics["pca_comparison"]["comparison"]:
        lines.append(
            f"| `{row['space']}` | {row['n_dims']} | {row['silhouette']} | "
            f"{row['davies_bouldin']} | {row['bootstrap_ari']} |"
        )
    lines.extend(
        [
            "",
            "## Honest Caveat",
            "Customer segments on real retail data overlap continuously rather than forming crisp balls. "
            "Moderate silhouette scores are expected and surfaced honestly alongside per-customer confidence "
            "and fence-sitter flags.",
        ]
    )
    out_path = DOCS_DIR / "decisions" / "model-selection.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    cfg = load_features_config()
    playbooks = load_playbooks_config()
    seed = int(cfg.get("random_seed", 42))
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print("1/8 Loading & auditing raw dataset...")
    csv_path = find_raw_csv(DATA_RAW_DIR)
    raw_df, raw_meta = load_raw_dataset(csv_path)
    opt_audit = audit_optional_columns(raw_df)
    print(f"    Loaded {raw_meta['file_name']}: {raw_meta['raw_rows']} rows x {raw_meta['raw_cols']} cols")

    print("2/8 Cleaning data & fixing v1 issues...")
    clean_df, clean_report = clean_raw_data(raw_df, cfg, is_training=True)
    clean_report.optional_columns = opt_audit
    feat_df, thresholds = build_features(clean_df, cfg)
    print(f"    Cleaned rows: {clean_report.cleaned_rows} (dropped {clean_report.dropped_rows})")

    print("3/8 Comparing scaling modes (raw vs log1p vs robust)...")
    all_num, cat_cols = get_clustering_columns(feat_df, cfg)
    log1p_cols = cfg["clustering"]["log1p_cols"]
    scaling_cmp = compare_scaling_modes(feat_df, all_num, cat_cols, log1p_cols, k=4, seed=seed)
    balanced_modes = [r for r in scaling_cmp if (r.get("smallest_cluster_share") or 0) >= 0.05]
    pool_modes = balanced_modes if balanced_modes else scaling_cmp
    best_mode_row = max(
        pool_modes, key=lambda r: (r["bootstrap_ari"] or 0) * 0.55 + (r["silhouette"] or 0) * 0.45
    )
    chosen_mode = best_mode_row["mode"]
    print(f"    Chosen scaling mode: {chosen_mode} (balanced candidates: {[r['mode'] for r in pool_modes]})")

    print("4/8 Running candidate engineered feature ablation...")
    kept_cands, ablation_report = ablate_candidate_features(
        feat_df,
        cfg,
        mode=chosen_mode,
        k=4,
        seed=seed,
        min_delta=float(cfg["clustering"].get("stability_ablation_min_delta", -0.005)),
    )
    num_cols, cat_cols = get_clustering_columns(feat_df, cfg, include_candidates=kept_cands)
    print(f"    Kept {len(kept_cands)} optional engineered features: {kept_cands}")

    preprocessor = build_preprocessor(num_cols, cat_cols, log1p_cols=log1p_cols, mode=chosen_mode)
    X_full = preprocessor.fit_transform(feat_df[num_cols + cat_cols])

    print("5/8 Comparing Full Scaled Space vs PCA-90% & sweeping algorithms (k=2..10)...")
    pca_cmp = compare_full_vs_pca(
        X_full,
        variance_target=float(cfg["clustering"].get("pca_variance_comparison", 0.90)),
        k=4,
        seed=seed,
    )
    space_rows = {r["space"]: r for r in pca_cmp["comparison"]}
    chosen_space = (
        "pca_90pct"
        if (space_rows["pca_90pct"]["bootstrap_ari"] * 0.55 + (space_rows["pca_90pct"]["silhouette"] or 0) * 0.45)
        > (space_rows["full_scaled"]["bootstrap_ari"] * 0.55 + (space_rows["full_scaled"]["silhouette"] or 0) * 0.45)
        else "full_scaled"
    )
    space_pca = None
    if chosen_space == "pca_90pct":
        space_pca = PCA(n_components=float(cfg["clustering"].get("pca_variance_comparison", 0.90)), random_state=seed)
        X_cluster = space_pca.fit_transform(X_full)
    else:
        X_cluster = X_full
    print(f"    Chosen clustering space: {chosen_space} (dims={X_cluster.shape[1]})")

    k_range = list(cfg["clustering"]["k_range"])
    algo_cmp_df = compare_algorithms(X_cluster, k_range, seed=seed)
    chosen_algo, chosen_k, shortlist = select_best_model(
        algo_cmp_df, X_cluster, seed=seed, bootstrap_runs=15
    )
    print(f"    Selected model: {chosen_algo} (k={chosen_k})")

    print("6/8 Fitting final model, bootstrap stability, confidence, null test & arena...")
    final_labels, final_model, final_extra = fit_algorithm(X_cluster, chosen_algo, k=chosen_k, seed=seed)
    final_metrics = compute_clustering_metrics(X_cluster, final_labels)
    stab = bootstrap_stability(
        X_cluster,
        final_labels,
        chosen_algo,
        k=chosen_k,
        n_runs=int(cfg["clustering"].get("bootstrap_runs", 30)),
        subsample_frac=float(cfg["clustering"].get("bootstrap_fraction", 0.85)),
        seed=seed,
    )
    null_res = run_null_test(X_cluster, chosen_algo, k=chosen_k, n_runs=10, seed=seed)

    # Nearest-centroid rule for consistent inductive scoring (and agreement check)
    cluster_ids = sorted(int(c) for c in np.unique(final_labels) if c >= 0)
    centroids = compute_centroids(X_cluster, final_labels)
    nc_preds, _, _ = predict_with_centroids(X_cluster, centroids, cluster_ids)
    centroid_agreement = round(float(np.mean(nc_preds == final_labels)), 4)

    # Algorithm Arena: compare K-Means, Agglomerative, GMM at chosen k (aligned via Hungarian)
    arena_labels: dict[str, list[int]] = {}
    for algo_name in ("kmeans", "agglomerative", "gmm"):
        if algo_name == chosen_algo:
            arena_labels[algo_name] = final_labels.tolist()
        else:
            lbls, _, _ = fit_algorithm(X_cluster, algo_name, k=chosen_k, seed=seed)
            aligned = align_labels_hungarian(final_labels, lbls)
            arena_labels[algo_name] = aligned.tolist()

    # 3D PCA strictly for Galaxy visualisation (explicitly labelled as projection)
    pca_3d = PCA(n_components=3, random_state=seed)
    coords_3d = pca_3d.fit_transform(X_full)
    pca_3d_var = [round(float(v), 4) for v in pca_3d.explained_variance_ratio_]

    # 2D PCA for Clustering Theatre
    pca_2d = PCA(n_components=2, random_state=seed)
    coords_2d = pca_2d.fit_transform(X_full)

    # Surrogate explainer on human-readable numeric features
    surrogate_cols = [c for c in num_cols if c in feat_df.columns]
    surrogate = fit_surrogate_explainer(
        feat_df[surrogate_cols],
        final_labels,
        max_depth=int(cfg["clustering"].get("surrogate_max_depth", 4)),
        seed=seed,
    )

    print("7/8 Building personas & training campaign response model...")
    personas = build_personas(
        feat_df,
        final_labels,
        stab["customer_confidence"],
        stab["segment_jaccard"],
        playbooks,
    )
    response_res = train_and_evaluate_response_models(feat_df, final_labels, cfg, seed=seed)

    # Save customer scored table (compact CSV for fast Streamlit startup)
    fence_thr = float(cfg["clustering"].get("fence_sitter_threshold", 0.70))
    scored = feat_df.copy()
    scored["segment"] = final_labels
    scored["confidence"] = np.round(stab["customer_confidence"], 4)
    scored["second_segment"] = stab["second_segment"]
    scored["is_fence_sitter"] = (scored["confidence"] < fence_thr).astype(bool)
    scored["pca_x"] = np.round(coords_3d[:, 0], 4)
    scored["pca_y"] = np.round(coords_3d[:, 1], 4)
    scored["pca_z"] = np.round(coords_3d[:, 2], 4)
    scored["t2d_x"] = np.round(coords_2d[:, 0], 4)
    scored["t2d_y"] = np.round(coords_2d[:, 1], 4)
    for algo_name, lbl_list in arena_labels.items():
        scored[f"algo_{algo_name}"] = lbl_list

    scored.to_csv(ARTIFACTS_DIR / "customers_scored.csv", index=False)
    np.save(ARTIFACTS_DIR / "X_cluster.npy", X_cluster.astype(np.float32))
    np.save(ARTIFACTS_DIR / "X_2d.npy", coords_2d.astype(np.float32))

    # Persist sklearn artifacts (compact joblib)
    bundle = {
        "preprocessor": preprocessor,
        "space_pca": space_pca,
        "final_model": final_model,
        "centroids": centroids,
        "cluster_ids": cluster_ids,
        "numeric_cols": num_cols,
        "categorical_cols": cat_cols,
        "surrogate": surrogate,
        "thresholds": thresholds,
        "training_ranges": compute_training_ranges(feat_df, num_cols),
        "chosen_algo": chosen_algo,
        "chosen_k": chosen_k,
        "chosen_mode": chosen_mode,
        "chosen_space": chosen_space,
        "centroid_agreement": centroid_agreement,
        "response_pipeline": response_res["best_pipeline"] if response_res else None,
        "response_feature_cols": response_res["feature_cols"] if response_res else [],
    }
    joblib.dump(bundle, ARTIFACTS_DIR / "model_bundle.joblib", compress=3)

    if response_res is not None:
        response_res["holdout_predictions"].to_csv(ARTIFACTS_DIR / "response_holdout.csv", index=False)

    print("8/8 Writing metrics.json, manifest.json, and model-selection.md...")
    clean_dict = clean_report.model_dump()
    _write_json(ARTIFACTS_DIR / "cleaning_report.json", clean_dict)

    metrics_payload: dict[str, Any] = {
        "dataset": {
            **raw_meta,
            "cleaned_rows": clean_report.cleaned_rows,
            "reference_date": clean_report.reference_date,
            "reference_year": clean_report.reference_year,
            "domain_label": opt_audit["domain_label"],
            "optional_columns": opt_audit,
        },
        "selected_model": {
            "algorithm": chosen_algo,
            "k": int(chosen_k),
            "scaling_mode": chosen_mode,
            "space": chosen_space,
            "n_features_clustering": int(X_cluster.shape[1]),
            "raw_num_features": num_cols,
            "raw_cat_features": cat_cols,
            "kept_candidate_features": kept_cands,
            **final_metrics,
            "inertia": round(final_extra["inertia"], 2) if final_extra["inertia"] is not None else None,
            "bic": round(final_extra["bic"], 2) if final_extra["bic"] is not None else None,
            "bootstrap_ari_mean": stab["ari_mean"],
            "bootstrap_ari_std": stab["ari_std"],
            "bootstrap_ari_ci_low": stab["ari_ci_low"],
            "bootstrap_ari_ci_high": stab["ari_ci_high"],
            "bootstrap_runs": stab["n_runs"],
            "centroid_rule_agreement": centroid_agreement,
            "fence_sitter_threshold": fence_thr,
            "fence_sitter_count": int(scored["is_fence_sitter"].sum()),
            "fence_sitter_pct": round(float(scored["is_fence_sitter"].mean() * 100.0), 1),
        },
        "stability": {
            "ari_runs": stab["ari_runs"],
            "segment_jaccard": stab["segment_jaccard"],
            "coassignment_matrix": stab["coassignment_matrix"],
        },
        "null_test": null_res,
        "pca_3d": {
            "explained_variance_ratio": pca_3d_var,
            "total_explained_variance": round(float(sum(pca_3d_var)), 4),
        },
        "scaling_comparison": scaling_cmp,
        "pca_comparison": pca_cmp,
        "feature_ablation": ablation_report,
        "algorithm_comparison": algo_cmp_df.replace({np.nan: None}).to_dict(orient="records"),
        "selection_shortlist": shortlist,
        "surrogate": {
            "fidelity_test": surrogate["fidelity_test"],
            "fidelity_train": surrogate["fidelity_train"],
            "rules_text": surrogate["rules_text"],
            "segment_rules": surrogate["segment_rules"],
            "global_importance": surrogate["global_importance"],
            "disclaimer": surrogate["disclaimer"],
        },
        "personas": personas,
        "response_model": (
            {
                "best_model_name": response_res["best_model_name"],
                "metrics_table": response_res["metrics_table"],
                "holdout_size": response_res["holdout_size"],
                "train_size": response_res["train_size"],
                "base_response_rate_holdout": response_res["base_response_rate_holdout"],
                "calibration": response_res["calibration"],
                "cumulative_gain_model": response_res["cumulative_gain_model"],
                "cumulative_gain_segment": response_res["cumulative_gain_segment"],
                "leakage_audit": response_res["leakage_audit"],
            }
            if response_res
            else None
        ),
    }
    _write_json(ARTIFACTS_DIR / "metrics.json", metrics_payload)

    manifest = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "git_sha": _git_sha(),
        "random_seed": seed,
        "data_file": raw_meta["file_name"],
        "data_sha256": raw_meta["sha256"],
        "config": cfg,
        "library_versions": {
            "python": sys.version.split()[0],
            "streamlit": streamlit.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit-learn": sklearn.__version__,
            "scipy": scipy.__version__,
            "pydantic": pydantic.__version__,
            "shap": shap.__version__,
            "joblib": joblib.__version__,
        },
    }
    _write_json(ARTIFACTS_DIR / "manifest.json", manifest)
    _write_model_selection_md(metrics_payload)
    print(f"DONE! Saved artifacts to {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
