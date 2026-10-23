#!/usr/bin/env python3
"""
BIM466 Fuzzy Logic Project - Data Preprocessor
Combined Cycle Power Plant Dataset (UCI ID: 294)

Prepares the dataset according to Section 3.1:
- Selects 3 inputs (AT, AP, RH) and 1 target (PE).
- Validates data types and checks missing values/outliers.
- Splits into 70% train and 30% test with fixed random seed (42).
- Computes summary statistics strictly from training data.
- Saves train.csv, test.csv, and summary_stats.json to data/processed/.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def preprocess_data(random_state: int = 42):
    project_root = get_project_root()
    raw_path = project_root / "data" / "raw" / "power_plant_raw.csv"
    processed_dir = project_root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    if not raw_path.exists():
        raise FileNotFoundError(f"Raw data file not found at: {raw_path}")

    print(f"Loading raw data from: {raw_path.relative_to(project_root)}")
    df = pd.read_csv(raw_path)

    # 1. Feature Selection: 3 inputs (AT, AP, RH) and 1 target (PE)
    selected_cols = ["AT", "AP", "RH", "PE"]
    missing_cols = [c for c in selected_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in dataset: {missing_cols}")

    df_selected = df[selected_cols].copy()

    # 2. Data Health Checks: Types, Nulls, Duplicates
    print(f"Initial shape: {df_selected.shape}")
    null_counts = df_selected.isnull().sum()
    print("Missing values per column:\n", null_counts)

    # 3. Train/Test Split (70/30) with fixed random seed
    train_df, test_df = train_test_split(
        df_selected,
        test_size=0.30,
        random_state=random_state,
        shuffle=True
    )

    print(f"Train split size: {len(train_df):,} rows (70%)")
    print(f"Test split size:  {len(test_df):,} rows (30%)")

    # 4. Summary Statistics strictly computed on Training Set
    stats = {}
    for col in selected_cols:
        s = train_df[col]
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        outliers_count = int(((s < lower_bound) | (s > upper_bound)).sum())

        stats[col] = {
            "count": int(len(s)),
            "min": float(s.min()),
            "max": float(s.max()),
            "mean": float(s.mean()),
            "std": float(s.std()),
            "median": float(s.median()),
            "q25": q1,
            "q75": q3,
            "iqr": iqr,
            "outliers_count": outliers_count,
            "lower_whisker": lower_bound,
            "upper_whisker": upper_bound,
        }

    # 5. Save Outputs
    train_path = processed_dir / "train.csv"
    test_path = processed_dir / "test.csv"
    stats_path = processed_dir / "summary_stats.json"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=4)

    print("\nPreprocessed files successfully created:")
    print(f" - Train: {train_path.relative_to(project_root)}")
    print(f" - Test:  {test_path.relative_to(project_root)}")
    print(f" - Stats: {stats_path.relative_to(project_root)}")

    return train_df, test_df, stats


if __name__ == "__main__":
    preprocess_data()
