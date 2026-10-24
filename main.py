#!/usr/bin/env python3
"""
BIM466 Fuzzy Logic Course Project - CLI Entry Point
Executes Mamdani and Sugeno Fuzzy Inference Systems on Combined Cycle Power Plant data.

Usage:
    python main.py [--config experiments/01_baseline.json] [--fit-sugeno] [--order 0|1]
"""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from core.membership import MembershipFunction
from core.mamdani import MamdaniFIS
from core.sugeno import SugenoFIS
from core.metrics import calculate_metrics, benchmark_execution_time
from core.visualizer import (
    plot_membership_functions,
    plot_actual_vs_predicted,
    plot_residuals,
    plot_3d_surfaces,
    generate_sample_comparison_table,
)
from tools.preprocess import preprocess_data


def parse_args():
    parser = argparse.ArgumentParser(description="BIM466 Fuzzy Logic Evaluation Runner")
    parser.add_argument(
        "--config",
        type=str,
        default="experiments/01_baseline.json",
        help="Path to experiment JSON config",
    )
    parser.add_argument(
        "--fit-sugeno",
        action="store_true",
        help="Calibrate Sugeno consequents on training data",
    )
    parser.add_argument(
        "--sugeno-order",
        type=int,
        default=None,
        choices=[0, 1],
        help="Sugeno consequent order (0 for constant, 1 for linear)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory to save generated plots and tables",
    )
    return parser.parse_args()


def load_membership_functions(mfs_dict: dict) -> dict:
    """Instantiates MembershipFunction objects from dictionary definitions."""
    instantiated = {}
    for var_name, terms in mfs_dict.items():
        instantiated[var_name] = {}
        for term_name, mf_data in terms.items():
            instantiated[var_name][term_name] = MembershipFunction(
                name=mf_data["name"],
                mf_type=mf_data["type"],
                params=mf_data["params"],
            )
    return instantiated


def main():
    args = parse_args()
    project_root = Path(__file__).resolve().parent

    # 1. Ensure Data is Preprocessed
    train_path = project_root / "data" / "processed" / "train.csv"
    test_path = project_root / "data" / "processed" / "test.csv"
    stats_path = project_root / "data" / "processed" / "summary_stats.json"

    if not (train_path.exists() and test_path.exists() and stats_path.exists()):
        print("Processed data not found. Running preprocessor...")
        preprocess_data()

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    with open(stats_path, "r", encoding="utf-8") as f:
        summary_stats = json.load(f)

    # 2. Load Experiment Configuration
    config_path = project_root / args.config
    if not config_path.exists():
        raise FileNotFoundError(f"Experiment config not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    print(f"\n=======================================================")
    print(f" Loaded Experiment: {config.get('experiment_name', args.config)}")
    print(f" Description: {config.get('description', '')}")
    print(f"=======================================================\n")

    # 3. Build Fuzzy Inference Systems
    input_mfs = load_membership_functions(config["input_mfs"])
    output_mfs = {
        name: MembershipFunction(name=data["name"], mf_type=data["type"], params=data["params"])
        for name, data in config["output_mfs"].items()
    }
    rules = config["rules"]
    output_range = tuple(config.get("output_range", [415.0, 505.0]))
    disc_pts = config.get("discretization_points", 500)

    # Mamdani
    mamdani = MamdaniFIS(
        input_mfs=input_mfs,
        output_mfs=output_mfs,
        rules=rules,
        output_range=output_range,
        discretization_points=disc_pts,
    )

    # Sugeno
    sugeno_order = args.sugeno_order if args.sugeno_order is not None else config["sugeno"].get("order", 0)
    sugeno_consequents = config["sugeno"].get("consequents")

    sugeno = SugenoFIS(
        input_mfs=input_mfs,
        rules=rules,
        consequents=sugeno_consequents,
        order=sugeno_order,
    )

    if args.fit_sugeno or sugeno_consequents is None:
        print(f"Calibrating Sugeno consequents (Order {sugeno_order}) strictly on training set ({len(train_df):,} samples)...")
        sugeno.fit(train_df, target_col="PE", order=sugeno_order)

    # 4. Run Predictions on Test Set (30% split, 2,871 samples)
    y_true = test_df["PE"].to_numpy(dtype=float)
    X_test = test_df[["AT", "AP", "RH"]]

    print(f"Running predictions on {len(test_df):,} test samples...")

    # Mamdani Evaluation & Timing
    mamdani_time_total, mamdani_time_sample = benchmark_execution_time(mamdani.predict, X_test, n_runs=3)
    mamdani_pred = mamdani.predict(X_test)
    mamdani_metrics = calculate_metrics(y_true, mamdani_pred)

    # Sugeno Evaluation & Timing
    sugeno_time_total, sugeno_time_sample = benchmark_execution_time(sugeno.predict, X_test, n_runs=3)
    sugeno_pred = sugeno.predict(X_test)
    sugeno_metrics = calculate_metrics(y_true, sugeno_pred)

    # 5. Display Formatted Results Table (Required by Section 4.1)
    results_table = pd.DataFrame({
        "Evaluation Metric": [
            "MAE (MW)",
            "RMSE (MW)",
            "R squared (R2)",
            "Average Execution Time (per sample)",
            "Total Batch Time (2,871 samples)",
        ],
        "Mamdani": [
            f"{mamdani_metrics['MAE']:.4f}",
            f"{mamdani_metrics['RMSE']:.4f}",
            f"{mamdani_metrics['R2']:.4f}",
            f"{mamdani_time_sample:.2f} us",
            f"{mamdani_time_total:.2f} ms",
        ],
        "Sugeno": [
            f"{sugeno_metrics['MAE']:.4f}",
            f"{sugeno_metrics['RMSE']:.4f}",
            f"{sugeno_metrics['R2']:.4f}",
            f"{sugeno_time_sample:.2f} us",
            f"{sugeno_time_total:.2f} ms",
        ],
    })

    print("\n----------------- REQUIRED RESULTS TABLE (Section 4.1) -----------------")
    print(results_table.to_string(index=False))
    print("------------------------------------------------------------------------\n")

    # 6. Sample Comparison Table (Required by Section 3.5)
    sample_table = generate_sample_comparison_table(test_df, mamdani_pred, sugeno_pred, num_samples=12, target_col="PE")
    print("----------- REPRESENTATIVE TEST SAMPLES COMPARISON (Section 3.5) -----------")
    print(sample_table.to_string(index=False))
    print("----------------------------------------------------------------------------\n")

    # 7. Generate & Save Artifacts/Plots
    output_dir = project_root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Generating required visualization graphs...")
    plot_membership_functions(input_mfs, output_mfs, save_path=output_dir / "membership_functions.png", target_name="PE")
    plot_actual_vs_predicted(y_true, mamdani_pred, sugeno_pred, save_path=output_dir / "actual_vs_predicted.png", target_name="PE", unit="MW")
    plot_residuals(y_true, mamdani_pred, sugeno_pred, save_path=output_dir / "residuals.png", target_name="PE", unit="MW")

    median_conditions = {
        "AT": summary_stats["AT"]["median"],
        "AP": summary_stats["AP"]["median"],
        "RH": summary_stats["RH"]["median"],
    }
    plot_3d_surfaces(mamdani, "Mamdani FIS", median_conditions, save_path=output_dir / "mamdani_surfaces.png", target_name="PE")
    plot_3d_surfaces(sugeno, "Sugeno FIS", median_conditions, save_path=output_dir / "sugeno_surfaces.png", target_name="PE")

    # Save summary tables to disk
    sample_table.to_csv(output_dir / "sample_comparison.csv", index=False)
    results_summary = {
        "experiment": config.get("experiment_name", args.config),
        "test_samples": len(test_df),
        "mamdani": {
            **mamdani_metrics,
            "avg_time_per_sample_us": mamdani_time_sample,
            "total_time_ms": mamdani_time_total,
        },
        "sugeno": {
            **sugeno_metrics,
            "order": sugeno.order,
            "avg_time_per_sample_us": sugeno_time_sample,
            "total_time_ms": sugeno_time_total,
        },
    }
    with open(output_dir / "results_summary.json", "w", encoding="utf-8") as f:
        json.dump(results_summary, f, indent=4)

    print(f"All outputs and figures successfully saved to '{output_dir.relative_to(project_root)}/'")


if __name__ == "__main__":
    main()
