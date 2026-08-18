#!/usr/bin/env python
"""
Runs the entire project end to end:
  1. loads + splits the modeling dataset
  2. trains and cross-validates all 4 models
  3. evaluates each on the held-out test set (regression + classification metrics)
  4. picks the best model by test RMSE, computes SHAP values and a calibration curve
  5. saves every figure to figures/ and the results table to results/results_table.csv
  6. runs the separate Opportunity Insights evidence analysis

One command: `python run_analysis.py`. Assumes `python src/download_data.py`
has already been run once (see README).
"""

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import evidence_analysis, models, visuals
from src.data import BINARY_THRESHOLD, class_balance_note, load_raw, load_split
from src.evaluate import run_all

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def main() -> None:
    t0 = time.time()

    print("=" * 70)
    print("1. Loading data")
    print("=" * 70)
    df = load_raw()
    X_train, X_test, y_train, y_test, y_train_bin, y_test_bin = load_split()
    print(f"  {len(df)} rows total -> {len(X_train)} train / {len(X_test)} test")
    print(f"  Train class balance: {class_balance_note(y_train_bin)}")
    print(f"  Test class balance:  {class_balance_note(y_test_bin)}")

    print("\n" + "=" * 70)
    print("2. Training + cross-validating 4 models")
    print("=" * 70)
    model_dict = models.build_models()
    results, predictions = run_all(model_dict, X_train, X_test, y_train, y_test)
    results = results.sort_values("Test RMSE")
    print(results.round(4).to_string())
    results.round(4).to_csv(RESULTS_DIR / "results_table.csv")
    print(f"\n  Saved results/results_table.csv")

    best_name = results.index[0]
    print(f"\n  Best model by held-out RMSE: {best_name}")

    print("\n" + "=" * 70)
    print("3. Visuals")
    print("=" * 70)
    visuals.plot_model_comparison(results)
    print("  Saved figures/model_comparison.png")

    visuals.plot_correlation_heatmap(df)
    print("  Saved figures/correlation_heatmap.png")

    best_pred = predictions[best_name]
    y_test_bin_final = (y_test >= BINARY_THRESHOLD).astype(int)
    visuals.plot_calibration(y_test_bin_final, best_pred)
    print("  Saved figures/calibration_curve.png")

    best_pipeline = model_dict[best_name]
    shap_values = visuals.compute_shap_values(best_pipeline, X_train, X_test)
    visuals.plot_shap_summary(shap_values, best_name)
    print("  Saved figures/shap_summary.png")

    print("\n" + "=" * 70)
    print("4. Evidence analysis (Opportunity Insights Mobility Report Cards)")
    print("=" * 70)
    merged = evidence_analysis.load_merged()
    evidence_analysis.plot_test_scores_vs_income_access(merged)
    print("  Saved figures/evidence_selectivity_vs_income_access.png")
    print(f"  {evidence_analysis.summarize(merged)}")

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.1f}s. See README.md for how to read all of this.")


if __name__ == "__main__":
    main()
