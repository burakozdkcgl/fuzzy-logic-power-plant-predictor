#!/usr/bin/env python3
"""
BIM466 Fuzzy Logic Project - Raw Dataset Fetcher
UCI Machine Learning Repository: Combined Cycle Power Plant (ID: 294)

Fetches the dataset and saves it to 'data/raw/power_plant_raw.csv'.
"""

import sys
from pathlib import Path
import pandas as pd
from ucimlrepo import fetch_ucirepo


def get_project_root() -> Path:
    """Dynamically resolves the project root directory."""
    return Path(__file__).resolve().parent.parent


def main():
    dataset_id = 294
    project_root = get_project_root()
    output_dir = project_root / "data" / "raw"
    output_file = output_dir / "power_plant_raw.csv"

    print(f"Fetching Combined Cycle Power Plant dataset (UCI ID: {dataset_id})...")

    try:
        dataset = fetch_ucirepo(id=dataset_id)
    except Exception as exc:
        print(f"Error fetching dataset: {exc}")
        sys.exit(1)

    features = dataset.data.features
    targets = dataset.data.targets

    if features is None or targets is None:
        print("Error: Features or target variable not found in fetched data.")
        sys.exit(1)

    # Combine into a single raw DataFrame
    raw_df = pd.concat([features, targets], axis=1)

    # Save to data/raw/power_plant_raw.csv
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(output_file, index=False)

    rel_path = output_file.relative_to(project_root)
    print(f"Successfully saved {len(raw_df):,} rows to '{rel_path}'.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nAborted.")
        sys.exit(130)
