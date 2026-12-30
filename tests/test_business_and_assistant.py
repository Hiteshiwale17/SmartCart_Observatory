"""Unit tests for business logic (campaign, experiment, drift, personas) and Ask SmartCart."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from smartcart.assistant.grounding import build_grounded_answer, verify_numeric_grounding
from smartcart.assistant.parser import (
    FilterCondition,
    execute_customer_query,
    parse_question_to_query,
)
from smartcart.business.campaign import simulate_campaign
from smartcart.business.drift import (
    compute_psi,
    evaluate_batch_drift,
    psi_status,
    simulate_drifted_batch,
)
from smartcart.business.experiment import (
    analyze_experiment_outcomes,
    calculate_sample_size,
    make_treatment_holdout_split,
)
from smartcart.business.personas import build_personas
from smartcart.config import load_features_config, load_playbooks_config
from smartcart.data.cleaning import clean_raw_data
from smartcart.data.synthetic import make_synthetic_customers
from smartcart.features.engineering import build_features


def test_campaign_arithmetic_exact():
    holdout = pd.DataFrame(
        {
            "ID": [1, 2, 3, 4, 5, 6],
            "segment": [0, 0, 1, 1, 2, 2],
            "y_true": [1, 1, 0, 1, 0, 0],
            "p_model": [0.9, 0.8, 0.5, 0.4, 0.2, 0.1],
            "p_segment_baseline": [0.8, 0.8, 0.4, 0.4, 0.1, 0.1],
        }
    )
    res = simulate_campaign(
        holdout,
        budget=20.0,
        contact_cost=10.0,
        revenue_per_response=40.0,
        target_segments=[0],
        n_sim=200,
        seed=42,
    )
    assert res["max_contacts"] == 2
    model_strat = next(s for s in res["strategies"] if s["strategy"] == "Model")
    assert model_strat["contacts"] == 2
    assert model_strat["responses"] == 2
    assert model_strat["cost"] == 20.0
    assert model_strat["expected_revenue"] == 80.0
    assert model_strat["expected_profit"] == 60.0
    assert model_strat["roi_pct"] == 300.0
    assert res["break_even_response_rate"] == 0.25

    with pytest.raises(ValueError):
        simulate_campaign(holdout, budget=10, contact_cost=0, revenue_per_response=20)


def test_experiment_power_split_and_analysis():
    power = calculate_sample_size(0.15, 20.0, alpha=0.05, power=0.80)
    assert power["n_per_arm"] > 500
    assert power["total_sample_needed"] == power["n_per_arm"] * 2

    df = pd.DataFrame({"ID": range(100), "segment": [0, 1] * 50})
    split_a = make_treatment_holdout_split(df, holdout_frac=0.20, seed=42)
    split_b = make_treatment_holdout_split(df, holdout_frac=0.20, seed=42)
    assert (split_a["experiment_group"] == split_b["experiment_group"]).all()
    assert set(split_a["experiment_group"]) == {"treatment", "holdout"}

    rng = np.random.default_rng(42)
    outcomes = split_a.copy()
    outcomes["converted"] = np.where(
        outcomes["experiment_group"] == "treatment",
        rng.binomial(1, 0.40, size=100),
        rng.binomial(1, 0.10, size=100),
    )
    stats = analyze_experiment_outcomes(outcomes)
    assert "p_value" in stats
    assert stats["ci95_low_pp"] < stats["lift_abs_pp"] < stats["ci95_high_pp"]


def test_psi_and_drift_detection():
    rng = np.random.default_rng(42)
    ref = rng.normal(50000, 10000, size=1000)
    same = rng.normal(50000, 10000, size=1000)
    shifted = rng.normal(85000, 10000, size=1000)

    psi_same = compute_psi(ref, same)
    psi_shift = compute_psi(ref, shifted)
    assert psi_same < 0.10
    assert psi_status(psi_same) == "stable"
    assert psi_shift >= 0.25
    assert psi_status(psi_shift) == "major_drift"

    cfg = load_features_config()
    df = make_synthetic_customers(200, seed=7)
    clean_df, _ = clean_raw_data(df, cfg, is_training=True)
    feat_df, _ = build_features(clean_df, cfg)
    sim = simulate_drifted_batch(feat_df, income_shift_pct=45.0, spend_shift_pct=-30.0, seed=7)
    report = evaluate_batch_drift(
        feat_df,
        sim,
        ["Income", "total_spend", "Recency"],
        ref_segments=np.zeros(len(feat_df), dtype=int),
        new_segments=np.zeros(len(sim), dtype=int),
    )
    assert report["overall_status"] == "major_drift"
    assert len(report["features"]) == 3


def test_personas_builder():
    cfg = load_features_config()
    playbooks = load_playbooks_config()
    df = make_synthetic_customers(120, seed=42)
    clean_df, _ = clean_raw_data(df, cfg, is_training=True)
    feat_df, _ = build_features(clean_df, cfg)
    segs = np.array([0, 1, 2] * (len(feat_df) // 3) + [0] * (len(feat_df) % 3))
    confs = np.full(len(feat_df), 0.85)
    jacc = {str(i): {"mean": 0.8, "ci_low": 0.7, "ci_high": 0.9} for i in range(3)}
    personas = build_personas(feat_df, segs, confs, jacc, playbooks)
    assert len(personas) == 3
    assert all("primary_action" in p and "radar_vs_avg" in p for p in personas)


def test_ask_smartcart_filter_validation_and_grounding():
    df = pd.DataFrame(
        {
            "ID": [1, 2, 3, 4],
            "segment": [0, 1, 2, 2],
            "Income": [80000, 40000, 90000, 30000],
            "total_spend": [1200, 100, 50, 80],
            "confidence": [0.9, 0.5, 0.8, 0.4],
            "total_children": [0, 1, 0, 2],
            "Response": [1, 0, 0, 0],
            "Education": ["PhD", "Basic", "Graduation", "Master"],
            "Marital_Status": ["Single", "Partnered", "Single", "Partnered"],
        }
    )

    with pytest.raises(ValueError):
        FilterCondition(column="__import__('os')", op="eq", value=1)

    q = parse_question_to_query("high income but low spending in segment 2", df)
    matched, stats = execute_customer_query(df, q)
    assert len(matched) == 1
    assert int(matched.iloc[0]["ID"]) == 3

    cond_nums = [float(c.value) for c in q.conditions if isinstance(c.value, (int, float))]
    answer, allowed = build_grounded_answer(q.summary_label, stats, filter_numbers=cond_nums)
    assert verify_numeric_grounding(answer, allowed) is True
    assert verify_numeric_grounding("There are 999999 fake customers.", allowed) is False

    # Fence-sitter query + extra parser branches for thorough coverage
    qf = parse_question_to_query("show uncertain fence-sitters", df, fence_threshold=0.70)
    mf, _ = execute_customer_query(df, qf)
    assert len(mf) == 2

    q_num = parse_question_to_query("PhD Single customers with no kids income > 50k spending > 100", df)
    assert len(q_num.conditions) >= 4
    q_lt = parse_question_to_query("low income spending < 200 non-responders", df)
    assert len(q_lt.conditions) >= 3
    q_fam = parse_question_to_query("families with high spend who responded", df)
    assert len(q_fam.conditions) >= 3
