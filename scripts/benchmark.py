"""Measure real artifact sizes, cold-start load time, and peak memory footprint."""

from __future__ import annotations

import json
import sys
import time
import tracemalloc
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from smartcart.config import ARTIFACTS_DIR  # noqa: E402


def main() -> None:
    artifact_bytes = sum(p.stat().st_size for p in ARTIFACTS_DIR.glob("*") if p.is_file())

    # 1. Measure real wall-clock cold artifact load (no tracemalloc overhead)
    t0 = time.perf_counter()
    with (ARTIFACTS_DIR / "metrics.json").open("r", encoding="utf-8") as fh:
        metrics = json.load(fh)
    df = pd.read_csv(ARTIFACTS_DIR / "customers_scored.csv")
    bundle = joblib.load(ARTIFACTS_DIR / "model_bundle.joblib")
    x_cl = np.load(ARTIFACTS_DIR / "X_cluster.npy")
    x_2d = np.load(ARTIFACTS_DIR / "X_2d.npy")
    load_ms = (time.perf_counter() - t0) * 1000.0

    # 2. Measure steady-state warm reload & memory footprint
    tracemalloc.start()
    t1 = time.perf_counter()
    _ = pd.read_csv(ARTIFACTS_DIR / "customers_scored.csv")
    _ = joblib.load(ARTIFACTS_DIR / "model_bundle.joblib")
    warm_ms = (time.perf_counter() - t1) * 1000.0
    cur_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    report = {
        "artifacts_total_kb": round(artifact_bytes / 1024.0, 1),
        "cold_load_ms": round(load_ms, 1),
        "warm_load_ms": round(warm_ms, 1),
        "reload_peak_mb": round(peak_mem / (1024 * 1024), 2),
        "reload_current_mb": round(cur_mem / (1024 * 1024), 2),
        "rows_scored": int(len(df)),
        "bundle_keys": len(bundle),
        "x_cluster_shape": list(x_cl.shape),
        "x_2d_shape": list(x_2d.shape),
        "selected_model": f"{metrics['selected_model']['algorithm']} (k={metrics['selected_model']['k']})",
    }
    out = ARTIFACTS_DIR / "benchmark.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
