"""Campaign targeting simulator with Beta posterior Monte Carlo profit ranges."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def simulate_campaign(
    holdout_df: pd.DataFrame,
    *,
    budget: float,
    contact_cost: float,
    revenue_per_response: float,
    target_segments: list[int] | None = None,
    n_sim: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare Random, Segment, and Model targeting on held-out response data.

    ALL monetary inputs are user-supplied **assumptions**. Uncertainty uses a
    conjugate Beta(1 + positives, 1 + negatives) posterior on observed held-out
    response rates. Never claims real-world causal lift.
    """
    if contact_cost <= 0:
        raise ValueError("contact_cost must be positive.")
    if budget < 0:
        raise ValueError("budget cannot be negative.")
    if revenue_per_response < 0:
        raise ValueError("revenue_per_response cannot be negative.")

    df = holdout_df.copy()
    n_total = len(df)
    max_contacts = min(int(budget // contact_cost), n_total)
    rng = np.random.default_rng(seed)

    # 1. Random targeting expected values (average across dataset rate)
    random_pool = df.sample(n=max_contacts, random_state=seed) if max_contacts > 0 else df.iloc[:0]

    # 2. Segment targeting: restrict to selected segments, ordered randomly inside them
    seg_df = df[df["segment"].isin(target_segments)] if target_segments else df
    seg_n = min(max_contacts, len(seg_df))
    seg_pool = seg_df.sample(n=seg_n, random_state=seed) if seg_n > 0 else df.iloc[:0]

    # 3. Model targeting: highest predicted probabilities first
    model_pool = (
        df.sort_values("p_model", ascending=False).iloc[:max_contacts]
        if max_contacts > 0
        else df.iloc[:0]
    )

    def _eval_strategy(name: str, pool: pd.DataFrame) -> dict[str, Any]:
        contacts = int(len(pool))
        spend = float(contacts * contact_cost)
        if contacts == 0:
            return {
                "strategy": name,
                "contacts": 0,
                "responses": 0,
                "response_rate": 0.0,
                "cost": 0.0,
                "expected_revenue": 0.0,
                "expected_profit": 0.0,
                "profit_p05": 0.0,
                "profit_p50": 0.0,
                "profit_p95": 0.0,
                "roi_pct": 0.0,
                "prob_profitable": 0.0,
                "profit_samples": [0.0],
            }
        y = pool["y_true"].to_numpy(dtype=int)
        pos = int(y.sum())
        neg = contacts - pos
        rate = float(pos / contacts)
        rev = float(pos * revenue_per_response)
        profit = float(rev - spend)
        roi = (profit / spend * 100.0) if spend > 0 else 0.0

        # Beta(1 + pos, 1 + neg) posterior over response rate for Monte Carlo uncertainty
        p_draws = rng.beta(1.0 + pos, 1.0 + neg, size=n_sim)
        sim_responses = rng.binomial(contacts, p_draws)
        sim_profits = sim_responses * revenue_per_response - spend

        return {
            "strategy": name,
            "contacts": contacts,
            "responses": pos,
            "response_rate": round(rate, 4),
            "cost": round(spend, 2),
            "expected_revenue": round(rev, 2),
            "expected_profit": round(profit, 2),
            "profit_p05": round(float(np.quantile(sim_profits, 0.05)), 2),
            "profit_p50": round(float(np.quantile(sim_profits, 0.50)), 2),
            "profit_p95": round(float(np.quantile(sim_profits, 0.95)), 2),
            "roi_pct": round(roi, 1),
            "prob_profitable": round(float(np.mean(sim_profits > 0)), 4),
            "profit_samples": [round(float(x), 2) for x in sim_profits[:400]],
        }

    strategies = [
        _eval_strategy("Random", random_pool),
        _eval_strategy("Segment", seg_pool),
        _eval_strategy("Model", model_pool),
    ]

    # Build cumulative profit curve for model targeting across contact count 1..N
    sorted_df = df.sort_values("p_model", ascending=False).reset_index(drop=True)
    cum_pos = sorted_df["y_true"].cumsum().to_numpy(dtype=float)
    steps = np.arange(1, len(sorted_df) + 1, dtype=float)
    cum_profit = cum_pos * revenue_per_response - steps * contact_cost
    # Break-even response rate = contact_cost / revenue_per_response
    break_even_rate = (contact_cost / revenue_per_response) if revenue_per_response > 0 else 1.0

    # Random expected curve
    base_rate = float(df["y_true"].mean()) if n_total > 0 else 0.0
    rand_profit = steps * (base_rate * revenue_per_response - contact_cost)

    curve = [
        {
            "contacts": int(steps[i]),
            "model_profit": round(float(cum_profit[i]), 2),
            "random_profit": round(float(rand_profit[i]), 2),
        }
        for i in range(0, len(sorted_df), max(len(sorted_df) // 60, 1))
    ]
    if len(sorted_df) > 0 and (len(sorted_df) - 1) % max(len(sorted_df) // 60, 1) != 0:
        curve.append(
            {
                "contacts": int(steps[-1]),
                "model_profit": round(float(cum_profit[-1]), 2),
                "random_profit": round(float(rand_profit[-1]), 2),
            }
        )

    best_idx = int(np.argmax(cum_profit)) if len(cum_profit) else 0
    return {
        "max_contacts": max_contacts,
        "holdout_n": n_total,
        "break_even_response_rate": round(float(break_even_rate), 4),
        "optimal_contacts_in_sample": int(steps[best_idx]) if len(steps) else 0,
        "optimal_profit_in_sample": round(float(cum_profit[best_idx]), 2) if len(cum_profit) else 0.0,
        "strategies": strategies,
        "profit_curve": curve,
        "assumption_note": "Budget, contact cost, and revenue per response are user-entered assumptions, not verified business data.",
    }
