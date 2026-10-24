"""
Generic Fuzzy Logic Core Engine.
Domain-agnostic Mamdani and Sugeno Fuzzy Inference Systems for numerical prediction.
"""

from .membership import MembershipFunction, trimf, trapmf, gaussmf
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

__all__ = [
    "MembershipFunction",
    "trimf",
    "trapmf",
    "gaussmf",
    "MamdaniFIS",
    "SugenoFIS",
    "calculate_metrics",
    "benchmark_execution_time",
    "plot_membership_functions",
    "plot_actual_vs_predicted",
    "plot_residuals",
    "plot_3d_surfaces",
    "generate_sample_comparison_table",
]
