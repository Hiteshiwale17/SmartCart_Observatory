"""Load and audit raw customer CSV files without modifying them."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Any

import pandas as pd


def find_raw_csv(raw_dir: Path) -> Path:
    """Return the single CSV file in `raw_dir`.

    Raises FileNotFoundError if none exists, or ValueError if more than one exists,
    per project data integrity rules.
    """
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw data directory does not exist: {raw_dir}")
    csv_files = sorted(raw_dir.glob("*.csv"))
    if len(csv_files) == 0:
        raise FileNotFoundError(
            f"No CSV found in {raw_dir}. Place marketing_campaign.csv or smartcart_customers.csv there."
        )
    if len(csv_files) > 1:
        names = ", ".join(p.name for p in csv_files)
        raise ValueError(f"Expected exactly 1 CSV in {raw_dir}, found {len(csv_files)}: {names}")
    return csv_files[0]


def detect_delimiter(path: Path) -> str:
    """Inspect the header line to detect tab, comma, or semicolon delimiter."""
    with path.open("r", encoding="utf-8-sig", errors="replace") as fh:
        sample = fh.read(4096)
    first_line = sample.splitlines()[0] if sample else ""
    if "\t" in first_line:
        return "\t"
    try:
        dialect = csv.Sniffer().sniff(first_line, delimiters=",;\t|")
        return str(dialect.delimiter)
    except csv.Error:
        return ","


def file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_raw_dataset(path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load raw CSV with auto-detected delimiter and return basic ingestion metadata."""
    delimiter = detect_delimiter(path)
    df = pd.read_csv(path, sep=delimiter)
    df.columns = [str(c).strip() for c in df.columns]
    meta = {
        "file_name": path.name,
        "file_bytes": path.stat().st_size,
        "sha256": file_sha256(path),
        "delimiter": repr(delimiter),
        "raw_rows": int(len(df)),
        "raw_cols": int(df.shape[1]),
        "columns": list(df.columns),
    }
    return df, meta


def audit_optional_columns(df: pd.DataFrame) -> dict[str, Any]:
    """Check which optional Kaggle columns are present and frame dataset domain."""
    cols = set(df.columns)
    purchase_cols = [
        c
        for c in [
            "NumDealsPurchases",
            "NumWebPurchases",
            "NumCatalogPurchases",
            "NumStorePurchases",
            "NumWebVisitsMonth",
        ]
        if c in cols
    ]
    campaign_cols = [f"AcceptedCmp{i}" for i in range(1, 6) if f"AcceptedCmp{i}" in cols]
    has_response = "Response" in cols
    has_complain = "Complain" in cols
    z_cols = [c for c in ["Z_CostContact", "Z_Revenue"] if c in cols]
    is_omnichannel = ("NumStorePurchases" in cols) or ("NumCatalogPurchases" in cols)
    return {
        "purchase_cols": purchase_cols,
        "campaign_cols": campaign_cols,
        "has_response": has_response,
        "has_complain": has_complain,
        "z_cols": z_cols,
        "is_omnichannel": is_omnichannel,
        "domain_label": "retail / omnichannel customer data"
        if is_omnichannel
        else "e-commerce customer data",
    }
