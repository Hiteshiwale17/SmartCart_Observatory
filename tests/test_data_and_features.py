"""Unit tests for M1 data loading, cleaning, feature engineering, and pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from smartcart.config import load_features_config
from smartcart.data.cleaning import clean_raw_data
from smartcart.data.loader import audit_optional_columns, detect_delimiter, find_raw_csv
from smartcart.data.synthetic import make_synthetic_customers
from smartcart.features.engineering import (
    LEAKAGE_COLUMNS,
    build_features,
    get_clustering_columns,
)
from smartcart.features.pipeline import (
    build_preprocessor,
    check_out_of_range,
    compute_training_ranges,
)


def test_find_raw_csv_guards(tmp_path):
    """Empty dir raises FileNotFoundError; multiple CSVs raise ValueError."""
    with pytest.raises(FileNotFoundError):
        find_raw_csv(tmp_path)
    (tmp_path / "a.csv").write_text("x\t1\n", encoding="utf-8")
    assert find_raw_csv(tmp_path).name == "a.csv"
    (tmp_path / "b.csv").write_text("x,1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        find_raw_csv(tmp_path)


def test_detect_delimiter_tab_and_comma(tmp_path):
    tab_file = tmp_path / "tab.csv"
    tab_file.write_text("A\tB\tC\n1\t2\t3\n", encoding="utf-8")
    assert detect_delimiter(tab_file) == "\t"

    csv_file = tmp_path / "comma.csv"
    csv_file.write_text("A,B,C\n1,2,3\n", encoding="utf-8")
    assert detect_delimiter(csv_file) == ","


def test_audit_optional_columns_identifies_omnichannel():
    df = make_synthetic_customers(20, seed=1)
    audit = audit_optional_columns(df)
    assert audit["has_response"] is True
    assert audit["is_omnichannel"] is True
    assert "omnichannel" in audit["domain_label"]
    assert len(audit["campaign_cols"]) == 5


def test_cleaning_counts_every_dropped_row():
    cfg = load_features_config()
    df = make_synthetic_customers(40, seed=7)
    # Inject bad birth year, extreme income, negative income, odd marital, non-ID duplicate
    df.loc[0, "Year_Birth"] = 1893
    df.loc[1, "Income"] = 666666.0
    df.loc[2, "Income"] = -500.0
    df.loc[3, "Marital_Status"] = "YOLO"
    df.loc[4, "Income"] = np.nan
    dup_row = df.loc[10].copy()
    dup_row["ID"] = 99999
    df = pd.concat([df, pd.DataFrame([dup_row])], ignore_index=True)

    cleaned, report = clean_raw_data(df, cfg, is_training=True)
    assert report.dropped_bad_birth_year == 1
    assert report.dropped_extreme_income == 1
    assert report.dropped_negative_income == 1
    assert report.duplicates_excl_id >= 1
    assert report.dropped_duplicates_excl_id >= 1
    assert "Z_CostContact" in report.constant_columns_dropped
    assert "Z_Revenue" in report.constant_columns_dropped
    assert report.cleaned_rows == report.raw_rows - report.dropped_rows
    assert "YOLO" not in cleaned["Marital_Status"].values
    assert report.reference_year == int(report.reference_date[:4])


def test_feature_engineering_zero_safe():
    cfg = load_features_config()
    df = make_synthetic_customers(15, seed=3)
    df.loc[0, "Income"] = 0.0
    df.loc[0, ["MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts", "MntSweetProducts", "MntGoldProds"]] = 0
    df.loc[0, ["NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases", "NumDealsPurchases"]] = 0

    cleaned, _ = clean_raw_data(df, cfg, is_training=False)
    feat_df, thresholds = build_features(cleaned, cfg)
    assert feat_df.loc[0, "total_spend"] == 0.0
    assert feat_df.loc[0, "spend_to_income"] == 0.0
    assert feat_df.loc[0, "share_wines"] == 0.0
    assert feat_df.loc[0, "web_purchase_share"] == 0.0
    assert feat_df.loc[0, "deal_share"] == 0.0
    assert not feat_df[["spend_to_income", "share_wines", "share_meat", "share_gold", "share_fresh"]].isna().any().any()
    assert "income_q75" in thresholds and "spend_q25" in thresholds


def test_no_leakage_columns_in_clustering():
    cfg = load_features_config()
    df = make_synthetic_customers(30, seed=5)
    cleaned, _ = clean_raw_data(df, cfg, is_training=True)
    feat_df, _ = build_features(cleaned, cfg)
    num_cols, cat_cols = get_clustering_columns(feat_df, cfg)
    all_cluster_cols = set(num_cols + cat_cols)

    forbidden = all_cluster_cols & LEAKAGE_COLUMNS
    assert not forbidden, f"Forbidden columns leaked into clustering: {forbidden}"
    assert "Response" not in all_cluster_cols
    assert not any(c.startswith("AcceptedCmp") for c in all_cluster_cols)


@pytest.mark.parametrize("mode", ["log1p_standard", "robust", "raw_standard"])
def test_pipeline_consistency_and_out_of_range(mode):
    cfg = load_features_config()
    df = make_synthetic_customers(60, seed=11)
    cleaned, _ = clean_raw_data(df, cfg, is_training=True)
    feat_df, thresholds = build_features(cleaned, cfg)
    num_cols, cat_cols = get_clustering_columns(feat_df, cfg)

    pipe = build_preprocessor(
        num_cols,
        cat_cols,
        log1p_cols=cfg["clustering"]["log1p_cols"],
        mode=mode,
    )
    X_fit = pipe.fit_transform(feat_df[num_cols + cat_cols])
    X_again = pipe.transform(feat_df[num_cols + cat_cols])
    assert np.allclose(X_fit, X_again, atol=1e-12)
    assert np.isfinite(X_fit).all()

    # Check single customer round-trip
    one_row = feat_df.iloc[[0]].copy()
    feat_one, _ = build_features(one_row, cfg, **thresholds)
    X_one = pipe.transform(feat_one[num_cols + cat_cols])
    assert np.allclose(X_fit[0], X_one[0], atol=1e-12)

    ranges = compute_training_ranges(feat_df, num_cols)
    warnings = check_out_of_range({"Income": 999999.0, "age": 40.0}, ranges)
    assert any(w["feature"] == "Income" for w in warnings)
    assert not any(w["feature"] == "age" for w in warnings)
