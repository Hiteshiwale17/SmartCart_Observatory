"""Surrogate decision tree explanations, SHAP drivers, and behavioural counterfactuals."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text


def fit_surrogate_explainer(
    X_raw_df: pd.DataFrame,
    labels: np.ndarray,
    *,
    max_depth: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit a shallow interpretable DecisionTree predicting segment labels.

    NOTE: Explains the clustering *model*, NOT why people behave that way.
    """
    feature_names = list(X_raw_df.columns)
    X_mat = X_raw_df.apply(pd.to_numeric, errors="coerce").fillna(X_raw_df.median(numeric_only=True))
    # Ensure no NaNs remain if a column was all-null
    X_mat = X_mat.fillna(0.0)

    X_train, X_test, y_train, y_test = train_test_split(
        X_mat,
        labels,
        test_size=0.25,
        random_state=seed,
        stratify=labels if len(np.unique(labels)) > 1 and np.min(np.bincount(labels[labels >= 0])) >= 2 else None,
    )
    tree = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=15, random_state=seed)
    tree.fit(X_train, y_train)
    fidelity = float(accuracy_score(y_test, tree.predict(X_test)))
    train_fidelity = float(accuracy_score(y_train, tree.predict(X_train)))
    rules_text = export_text(tree, feature_names=feature_names, max_depth=max_depth)

    # Extract top readable rules per segment from leaves
    segment_rules = extract_segment_rules(tree, feature_names)

    # Precompute SHAP explainer (TreeExplainer works cleanly on sklearn DecisionTreeClassifier)
    explainer = shap.TreeExplainer(tree)
    shap_values = explainer.shap_values(X_mat.values)
    # Normalise SHAP output across shap versions: list[array] OR 3D array (n, f, c)
    classes = [int(c) for c in tree.classes_]
    mean_abs_by_feature: dict[str, float] = {}
    if isinstance(shap_values, list):
        stacked = np.mean([np.abs(sv) for sv in shap_values], axis=0)
    elif shap_values.ndim == 3:
        stacked = np.mean(np.abs(shap_values), axis=2)
    else:
        stacked = np.abs(shap_values)
    for j, name in enumerate(feature_names):
        mean_abs_by_feature[name] = round(float(stacked[:, j].mean()), 4)
    ranked_global = dict(sorted(mean_abs_by_feature.items(), key=lambda kv: kv[1], reverse=True))

    return {
        "tree": tree,
        "feature_names": feature_names,
        "classes": classes,
        "fidelity_test": round(fidelity, 4),
        "fidelity_train": round(train_fidelity, 4),
        "rules_text": rules_text,
        "segment_rules": segment_rules,
        "global_importance": ranked_global,
        "disclaimer": "These rules and SHAP values explain the clustering model's boundaries, not why customers behave that way.",
    }


def extract_segment_rules(tree: DecisionTreeClassifier, feature_names: list[str]) -> dict[str, list[str]]:
    """Convert root-to-leaf decision paths into plain-English rules grouped by predicted segment."""
    t = tree.tree_
    rules_by_seg: dict[str, list[tuple[int, str]]] = {}

    def walk(node: int, conds: list[str]) -> None:
        if t.feature[node] != -2:
            name = feature_names[t.feature[node]]
            thr = float(t.threshold[node])
            walk(int(t.children_left[node]), [*conds, f"{name} <= {thr:,.1f}"])
            walk(int(t.children_right[node]), [*conds, f"{name} > {thr:,.1f}"])
        else:
            counts = t.value[node][0]
            seg = str(int(tree.classes_[int(np.argmax(counts))]))
            n_samples = int(t.n_node_samples[node])
            rule = " AND ".join(conds) if conds else "All customers"
            rules_by_seg.setdefault(seg, []).append((n_samples, f"{rule} (n={n_samples})"))

    walk(0, [])
    return {
        seg: [r for _, r in sorted(items, key=lambda x: x[0], reverse=True)[:3]]
        for seg, items in sorted(rules_by_seg.items())
    }


def explain_single_customer(
    surrogate: dict[str, Any],
    customer_features: dict[str, float],
    target_segment: int,
    *,
    top_n: int = 6,
) -> list[dict[str, Any]]:
    """Return top SHAP feature contributions pushing a customer toward/away from `target_segment`."""
    tree: DecisionTreeClassifier = surrogate["tree"]
    feat_names: list[str] = surrogate["feature_names"]
    classes: list[int] = surrogate["classes"]
    row_vec = np.array([[float(customer_features.get(f, 0.0)) for f in feat_names]], dtype=float)

    explainer = shap.TreeExplainer(tree)
    sv = explainer.shap_values(row_vec)
    class_idx = classes.index(int(target_segment)) if int(target_segment) in classes else 0
    if isinstance(sv, list):
        contrib = np.asarray(sv[class_idx][0], dtype=float)
    elif sv.ndim == 3:
        contrib = np.asarray(sv[0, :, class_idx], dtype=float)
    else:
        contrib = np.asarray(sv[0], dtype=float)

    drivers = [
        {
            "feature": feat_names[i],
            "value": round(float(row_vec[0, i]), 2),
            "shap_impact": round(float(contrib[i]), 4),
        }
        for i in range(len(feat_names))
    ]
    drivers.sort(key=lambda d: abs(d["shap_impact"]), reverse=True)
    return drivers[:top_n]


def find_behavioural_counterfactual(
    predict_fn,
    base_customer: dict[str, Any],
    target_segment: int,
    editable_bounds: dict[str, tuple[float, float]],
    *,
    n_steps: int = 12,
) -> dict[str, Any] | None:
    """Find the smallest 1- or 2-feature *behavioural* change that moves a customer to `target_segment`.

    NEVER alters age, education, marital status, or children. Model behaviour only, not causal advice.
    """
    current_seg = int(predict_fn(base_customer))
    if current_seg == int(target_segment):
        return {
            "already_in_target": True,
            "changes": [],
            "disclaimer": "Customer is already assigned to this segment (model behaviour, not causal advice).",
        }

    # Try single-feature moves first (smallest normalised step)
    best_single: dict[str, Any] | None = None
    best_cost = float("inf")
    for feat, (lo, hi) in editable_bounds.items():
        if feat not in base_customer or hi <= lo:
            continue
        orig = float(base_customer[feat])
        span = hi - lo
        for val in np.linspace(lo, hi, n_steps):
            trial = dict(base_customer)
            trial[feat] = float(val)
            if int(predict_fn(trial)) == int(target_segment):
                cost = abs(float(val) - orig) / span
                if cost < best_cost:
                    best_cost = cost
                    best_single = {
                        "already_in_target": False,
                        "cost": round(cost, 4),
                        "changes": [
                            {
                                "feature": feat,
                                "from": round(orig, 2),
                                "to": round(float(val), 2),
                                "delta": round(float(val) - orig, 2),
                            }
                        ],
                        "disclaimer": "Shows how the clustering model responds to behavioural changes — not causal advice.",
                    }
    if best_single is not None:
        return best_single

    # Fall back to coordinated 2-feature move toward target quantile/extremes
    keys = [k for k in editable_bounds if k in base_customer]
    best_pair: dict[str, Any] | None = None
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            f1, f2 = keys[i], keys[j]
            lo1, hi1 = editable_bounds[f1]
            lo2, hi2 = editable_bounds[f2]
            o1, o2 = float(base_customer[f1]), float(base_customer[f2])
            s1, s2 = max(hi1 - lo1, 1e-6), max(hi2 - lo2, 1e-6)
            for alpha in np.linspace(0.1, 1.0, 10):
                for v1 in (o1 + alpha * (hi1 - o1), o1 + alpha * (lo1 - o1)):
                    for v2 in (o2 + alpha * (hi2 - o2), o2 + alpha * (lo2 - o2)):
                        trial = dict(base_customer)
                        trial[f1] = float(np.clip(v1, lo1, hi1))
                        trial[f2] = float(np.clip(v2, lo2, hi2))
                        if int(predict_fn(trial)) == int(target_segment):
                            cost = abs(trial[f1] - o1) / s1 + abs(trial[f2] - o2) / s2
                            if cost < best_cost:
                                best_cost = cost
                                best_pair = {
                                    "already_in_target": False,
                                    "cost": round(cost, 4),
                                    "changes": [
                                        {
                                            "feature": f1,
                                            "from": round(o1, 2),
                                            "to": round(trial[f1], 2),
                                            "delta": round(trial[f1] - o1, 2),
                                        },
                                        {
                                            "feature": f2,
                                            "from": round(o2, 2),
                                            "to": round(trial[f2], 2),
                                            "delta": round(trial[f2] - o2, 2),
                                        },
                                    ],
                                    "disclaimer": "Shows how the clustering model responds to behavioural changes — not causal advice.",
                                }
    return best_pair
