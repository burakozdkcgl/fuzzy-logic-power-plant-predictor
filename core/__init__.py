"""
Generic Fuzzy Logic Core Engine.
Domain-agnostic Mamdani and Sugeno Fuzzy Inference Systems for numerical prediction.
"""

import json
from pathlib import Path
from typing import Dict, Tuple, Union

from .membership import MembershipFunction, trimf, trapmf, gaussmf, infer_universe_range, instantiate_mfs
from .mamdani import MamdaniFIS
from .sugeno import SugenoFIS
from .metrics import calculate_metrics, benchmark_execution_time
from .visualizer import (
    plot_membership_functions,
    plot_actual_vs_predicted,
    plot_residuals,
    plot_3d_surfaces,
    generate_sample_comparison_table,
)


def load_fuzzy_systems(config_source: Union[dict, str, Path]) -> Tuple[MamdaniFIS, SugenoFIS, dict]:
    """Factory function to instantiate MamdaniFIS and SugenoFIS from config dict or JSON path."""
    if isinstance(config_source, (str, Path)):
        with open(config_source, "r", encoding="utf-8") as f:
            config = json.load(f)
    else:
        config = config_source

    input_mfs = {var: instantiate_mfs(terms) for var, terms in config["input_mfs"].items()}
    output_mfs = instantiate_mfs(config["output_mfs"])
    rules = config["rules"]
    output_range = tuple(config.get("output_range", [415.0, 505.0]))
    disc_pts = config.get("discretization_points", 500)

    mamdani = MamdaniFIS(
        input_mfs=input_mfs,
        output_mfs=output_mfs,
        rules=rules,
        output_range=output_range,
        discretization_points=disc_pts,
    )

    sugeno_order = config.get("sugeno", {}).get("order", 0)
    sugeno_consequents = config.get("sugeno", {}).get("consequents")
    sugeno = SugenoFIS(
        input_mfs=input_mfs,
        rules=rules,
        consequents=sugeno_consequents,
        order=sugeno_order,
    )

    return mamdani, sugeno, config


__all__ = [
    "MembershipFunction",
    "trimf",
    "trapmf",
    "gaussmf",
    "infer_universe_range",
    "instantiate_mfs",
    "MamdaniFIS",
    "SugenoFIS",
    "load_fuzzy_systems",
    "calculate_metrics",
    "benchmark_execution_time",
    "plot_membership_functions",
    "plot_actual_vs_predicted",
    "plot_residuals",
    "plot_3d_surfaces",
    "generate_sample_comparison_table",
]
