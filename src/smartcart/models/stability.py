"""Bootstrap stability, Hungarian alignment, per-customer confidence, and null test."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, silhouette_score

from smartcart.models.clustering import AlgorithmName, fit_algorithm


def align_labels_hungarian(ref_labels: np.ndarray, cand_labels: np.ndarray) -> np.ndarray:
    """Align candidate cluster IDs to reference cluster IDs via maximum overlap."""
    ref_ids = sorted(int(c) for c in np.unique(ref_labels) if c >= 0)
    cand_ids = sorted(int(c) for c in np.unique(cand_labels) if c >= 0)
    if not ref_ids or not cand_ids:
        return cand_labels.copy()

    matrix = np.zeros((len(ref_ids), len(cand_ids)), dtype=int)
    for i, r in enumerate(ref_ids):
        r_mask = ref_labels == r
        for j, c in enumerate(cand_ids):
            matrix[i, j] = int(np.sum(r_mask & (cand_labels == c)))

    row_ind, col_ind = linear_sum_assignment(-matrix)
    mapping: dict[int, int] = {}
    for r_i, c_j in zip(row_ind, col_ind, strict=True):
        mapping[cand_ids[c_j]] = ref_ids[r_i]
    # Unmatched labels stay shifted away
    next_id = max(ref_ids) + 1
    for c in cand_ids:
        if c not in mapping:
            mapping[c] = next_id
            next_id += 1
    return np.asarray([mapping.get(int(lbl), int(lbl)) for lbl in cand_labels], dtype=int)


def compute_segment_jaccards(ref_labels: np.ndarray, aligned_labels: np.ndarray) -> dict[int, float]:
    """Compute Jaccard similarity for each reference segment."""
    out: dict[int, float] = {}
    for seg in sorted(int(c) for c in np.unique(ref_labels) if c >= 0):
        a = ref_labels == seg
        b = aligned_labels == seg
        union = int(np.sum(a | b))
        inter = int(np.sum(a & b))
        out[seg] = float(inter / union) if union > 0 else 0.0
    return out


def bootstrap_stability(
    X: np.ndarray,
    ref_labels: np.ndarray,
    algorithm: AlgorithmName,
    k: int,
    *,
    n_runs: int = 30,
    subsample_frac: float = 0.85,
    seed: int = 42,
    min_cluster_size: int = 30,
) -> dict[str, Any]:
    """Evaluate clustering stability across bootstrap subsamples.

    Returns ARI summary/CI, per-segment Jaccard summary/CI, and per-customer
    confidence (fraction of appearances aligned to the customer's reference segment).
    """
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    m = max(int(round(n * subsample_frac)), k + 2)
    ref_ids = sorted(int(c) for c in np.unique(ref_labels) if c >= 0)
    n_k = len(ref_ids)
    id_to_col = {cid: idx for idx, cid in enumerate(ref_ids)}

    ari_scores: list[float] = []
    jaccard_history: dict[int, list[float]] = {cid: [] for cid in ref_ids}
    appearances = np.zeros(n, dtype=float)
    segment_votes = np.zeros((n, max(n_k, 1)), dtype=float)
    confusion = np.zeros((max(n_k, 1), max(n_k, 1)), dtype=float)

    for run_idx in range(n_runs):
        sample_idx = rng.choice(n, size=m, replace=False)
        boot_labels, _, _ = fit_algorithm(
            X[sample_idx],
            algorithm,
            k=k,
            seed=seed + run_idx + 1,
            min_cluster_size=min_cluster_size,
        )
        aligned = align_labels_hungarian(ref_labels[sample_idx], boot_labels)
        ari = float(adjusted_rand_score(ref_labels[sample_idx], aligned))
        ari_scores.append(ari)

        jacc = compute_segment_jaccards(ref_labels[sample_idx], aligned)
        for cid, val in jacc.items():
            jaccard_history[cid].append(val)

        for local_i, global_i in enumerate(sample_idx):
            appearances[global_i] += 1.0
            assigned = int(aligned[local_i])
            if assigned in id_to_col:
                col_idx = id_to_col[assigned]
                segment_votes[global_i, col_idx] += 1.0
                ref_lbl = int(ref_labels[global_i])
                if ref_lbl in id_to_col:
                    confusion[id_to_col[ref_lbl], col_idx] += 1.0

    # Per-customer confidence & second-most-common bootstrap segment
    safe_app = np.where(appearances > 0, appearances, 1.0)
    vote_probs = segment_votes / safe_app[:, None]
    customer_conf = np.zeros(n, dtype=float)
    second_seg = np.full(n, -1, dtype=int)
    for i in range(n):
        ref_lbl = int(ref_labels[i])
        if ref_lbl in id_to_col:
            c_idx = id_to_col[ref_lbl]
            customer_conf[i] = float(vote_probs[i, c_idx])
            other_probs = vote_probs[i].copy()
            other_probs[c_idx] = -1.0
            if n_k > 1:
                second_seg[i] = ref_ids[int(np.argmax(other_probs))]
        else:
            customer_conf[i] = 0.0

    ari_arr = np.asarray(ari_scores, dtype=float)
    seg_jaccard_summary: dict[str, dict[str, float]] = {}
    for cid, vals in jaccard_history.items():
        arr = np.asarray(vals, dtype=float)
        seg_jaccard_summary[str(cid)] = {
            "mean": round(float(arr.mean()), 4),
            "ci_low": round(float(np.quantile(arr, 0.025)), 4),
            "ci_high": round(float(np.quantile(arr, 0.975)), 4),
        }

    row_sums = confusion.sum(axis=1, keepdims=True)
    coassign_matrix = np.where(row_sums > 0, confusion / np.where(row_sums > 0, row_sums, 1.0), 0.0)

    return {
        "n_runs": int(n_runs),
        "subsample_frac": float(subsample_frac),
        "ari_mean": round(float(ari_arr.mean()), 4),
        "ari_std": round(float(ari_arr.std(ddof=0)), 4),
        "ari_ci_low": round(float(np.quantile(ari_arr, 0.025)), 4),
        "ari_ci_high": round(float(np.quantile(ari_arr, 0.975)), 4),
        "ari_runs": [round(float(x), 4) for x in ari_arr],
        "segment_jaccard": seg_jaccard_summary,
        "coassignment_matrix": np.round(coassign_matrix, 4).tolist(),
        "customer_confidence": customer_conf,
        "second_segment": second_seg,
        "vote_probs": vote_probs,
    }


def run_null_test(
    X: np.ndarray,
    algorithm: AlgorithmName,
    k: int,
    *,
    n_runs: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare real silhouette against column-permuted random data (no true structure)."""
    rng = np.random.default_rng(seed)
    real_labels, _, _ = fit_algorithm(X, algorithm, k=k, seed=seed)
    valid = real_labels >= 0
    real_sil = (
        float(silhouette_score(X[valid], real_labels[valid]))
        if len(np.unique(real_labels[valid])) >= 2
        else 0.0
    )

    null_sils: list[float] = []
    for run in range(n_runs):
        X_perm = X.copy()
        for col in range(X_perm.shape[1]):
            rng.shuffle(X_perm[:, col])
        p_labels, _, _ = fit_algorithm(X_perm, algorithm, k=k, seed=seed + 100 + run)
        p_valid = p_labels >= 0
        if len(np.unique(p_labels[p_valid])) >= 2 and p_valid.sum() > len(np.unique(p_labels[p_valid])):
            null_sils.append(float(silhouette_score(X_perm[p_valid], p_labels[p_valid])))

    null_arr = np.asarray(null_sils, dtype=float) if null_sils else np.array([0.0])
    p_value = float((np.sum(null_arr >= real_sil) + 1) / (len(null_arr) + 1))
    return {
        "real_silhouette": round(real_sil, 4),
        "null_silhouette_mean": round(float(null_arr.mean()), 4),
        "null_silhouette_std": round(float(null_arr.std(ddof=0)), 4),
        "null_runs": [round(float(x), 4) for x in null_arr],
        "p_value": round(p_value, 4),
        "beats_null": bool(real_sil > float(null_arr.max())),
    }


def stress_test_model(
    X: np.ndarray,
    ref_labels: np.ndarray,
    algorithm: AlgorithmName,
    k: int,
    *,
    mode: str,
    noise_level: float = 0.35,
    drop_col_idx: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run 'Break My Model' perturbation and return ARI & segment size shift."""
    from sklearn.metrics import adjusted_rand_score

    rng = np.random.default_rng(seed)
    X_mod = X.copy()
    mask = np.ones(len(X), dtype=bool)
    description = ""

    if mode == "add_noise":
        col_std = np.std(X_mod, axis=0, ddof=0)
        X_mod = X_mod + rng.normal(0.0, noise_level * np.where(col_std > 0, col_std, 1.0), size=X_mod.shape)
        description = f"Added Gaussian noise (sigma = {noise_level:.2f} × feature std)."
    elif mode == "drop_feature" and drop_col_idx is not None:
        keep = [i for i in range(X_mod.shape[1]) if i != drop_col_idx]
        X_mod = X_mod[:, keep]
        description = f"Dropped feature column index {drop_col_idx}."
    elif mode == "remove_20pct":
        keep_n = max(int(round(len(X) * 0.80)), k + 2)
        keep_idx = np.sort(rng.choice(len(X), size=keep_n, replace=False))
        mask = np.zeros(len(X), dtype=bool)
        mask[keep_idx] = True
        X_mod = X[mask]
        description = "Removed 20% of customers at random."
    else:
        raise ValueError(f"Unknown stress test mode: {mode}")

    pert_labels, _, _ = fit_algorithm(X_mod, algorithm, k=k, seed=seed)
    aligned = align_labels_hungarian(ref_labels[mask], pert_labels)
    ari = float(adjusted_rand_score(ref_labels[mask], aligned))

    orig_sizes = {
        str(int(c)): int(np.sum(ref_labels[mask] == c))
        for c in sorted(np.unique(ref_labels))
        if c >= 0
    }
    new_sizes = {
        str(int(c)): int(np.sum(aligned == c))
        for c in sorted(np.unique(ref_labels))
        if c >= 0
    }
    return {
        "mode": mode,
        "description": description,
        "ari": round(ari, 4),
        "orig_sizes": orig_sizes,
        "new_sizes": new_sizes,
    }
