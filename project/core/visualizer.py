"""Visualization utilities for membership functions, predictions, residuals, and surfaces."""

from pathlib import Path
from typing import Dict, Optional, Tuple
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from .membership import infer_universe_range


def plot_membership_functions(
    input_mfs: Dict[str, Dict[str, any]],
    output_mfs: Optional[Dict[str, any]] = None,
    save_path: Optional[Path] = None,
    ranges: Optional[Dict[str, Tuple[float, float]]] = None,
    target_name: str = "Target",
):
    """Plots input and output membership functions."""
    all_groups = list(input_mfs.items()) + ([(target_name, output_mfs)] if output_mfs else [])
    fig, axes = plt.subplots(len(all_groups), 1, figsize=(9, 3.2 * len(all_groups)))
    if len(all_groups) == 1:
        axes = [axes]

    ranges_dict = ranges or {}
    for idx, (var_name, mfs) in enumerate(all_groups):
        ax = axes[idx]
        x_min, x_max = ranges_dict[var_name] if var_name in ranges_dict else infer_universe_range(mfs)
        x = np.linspace(x_min, x_max, 500)
        for term_name, mf in mfs.items():
            ax.plot(x, mf.evaluate(x), linewidth=2, label=term_name)
        prefix = "Output" if var_name == target_name and output_mfs else "Input"
        ax.set_title(f"{prefix} Membership Functions: {var_name}", fontsize=11, fontweight="bold")
        ax.set_xlabel(f"{var_name}")
        ax.set_ylabel("Degree of Membership")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(loc="upper right")

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300)
    plt.close()


def plot_actual_vs_predicted(
    y_true: np.ndarray,
    mamdani_pred: np.ndarray,
    sugeno_pred: np.ndarray,
    save_path: Optional[Path] = None,
    subset_n: int = 150,
    target_name: str = "Target",
    unit: Optional[str] = None,
):
    """Plots line comparison for test subset and parity scatter plot."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    unit_str = f" ({unit})" if unit else ""
    n_points = min(subset_n, len(y_true))

    ax1.plot(np.arange(n_points), y_true[:n_points], "k-", label=f"Actual {target_name}", linewidth=1.8, alpha=0.85)
    ax1.plot(np.arange(n_points), mamdani_pred[:n_points], "r--", label="Mamdani", linewidth=1.4)
    ax1.plot(np.arange(n_points), sugeno_pred[:n_points], "b-.", label="Sugeno", linewidth=1.4)
    ax1.set_title(f"Actual vs. Predicted (First {n_points} Samples)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Sample Index")
    ax1.set_ylabel(f"{target_name}{unit_str}")
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend(loc="best")

    min_val = min(y_true.min(), mamdani_pred.min(), sugeno_pred.min()) - 2
    max_val = max(y_true.max(), mamdani_pred.max(), sugeno_pred.max()) + 2
    ax2.scatter(y_true, mamdani_pred, color="red", alpha=0.25, s=15, label="Mamdani")
    ax2.scatter(y_true, sugeno_pred, color="blue", alpha=0.25, s=15, label="Sugeno")
    ax2.plot([min_val, max_val], [min_val, max_val], "k--", linewidth=1.5, label="Ideal (y = x)")
    ax2.set_xlim(min_val, max_val)
    ax2.set_ylim(min_val, max_val)
    ax2.set_title("Parity Plot: Actual vs. Predicted", fontsize=11, fontweight="bold")
    ax2.set_xlabel(f"Actual {target_name}{unit_str}")
    ax2.set_ylabel(f"Predicted {target_name}{unit_str}")
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend(loc="upper left")

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300)
    plt.close()


def plot_residuals(
    y_true: np.ndarray,
    mamdani_pred: np.ndarray,
    sugeno_pred: np.ndarray,
    save_path: Optional[Path] = None,
    target_name: str = "Target",
    unit: Optional[str] = None,
):
    """Plots prediction residuals vs target and residual error distributions."""
    mamdani_res = y_true - mamdani_pred
    sugeno_res = y_true - sugeno_pred
    unit_str = f" ({unit})" if unit else ""

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    for res, color, label in [(mamdani_res, "red", "Mamdani"), (sugeno_res, "blue", "Sugeno")]:
        ax1.scatter(y_true, res, color=color, alpha=0.25, s=15, label=label)
        ax2.hist(res, bins=40, density=True, alpha=0.5, color=color, label=label)

    ax1.axhline(0, color="black", linestyle="--", linewidth=1.2)
    ax1.set_title(f"Residuals vs. Actual {target_name}", fontsize=11, fontweight="bold")
    ax1.set_xlabel(f"Actual {target_name}{unit_str}")
    ax1.set_ylabel(f"Residual Error{unit_str}")
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend(loc="upper left")

    ax2.axvline(0, color="black", linestyle="--", linewidth=1.2)
    ax2.set_title("Residual Error Distribution", fontsize=11, fontweight="bold")
    ax2.set_xlabel(f"Residual Error{unit_str}")
    ax2.set_ylabel("Density")
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend(loc="best")

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300)
    plt.close()


def plot_3d_surfaces(
    model,
    model_name: str,
    fixed_values: Optional[Dict[str, float]] = None,
    save_path: Optional[Path] = None,
    grid_res: int = 30,
    input_ranges: Optional[Dict[str, Tuple[float, float]]] = None,
    var_names: Optional[Tuple[str, str, str]] = None,
    target_name: Optional[str] = None,
):
    """Generates two 3D surface graphs: (v1, v2 -> target) and (v1, v3 -> target)."""
    fig = plt.figure(figsize=(15, 6))
    fixed_dict = fixed_values or {}
    resolved_target = target_name or getattr(model, "target_name", None) or "Target"
    v1, v2, v3 = var_names if var_names else (model.input_names[:3] if hasattr(model, "input_names") else ("Input1", "Input2", "Input3"))

    def get_var_range(var_name: str) -> Tuple[float, float]:
        if input_ranges and var_name in input_ranges:
            return input_ranges[var_name]
        if hasattr(model, "input_mfs") and var_name in model.input_mfs:
            return infer_universe_range(model.input_mfs[var_name], margin=0.0)
        return (0.0, 1.0)

    ranges = {v: get_var_range(v) for v in (v1, v2, v3)}
    grids = {v: np.linspace(ranges[v][0], ranges[v][1], grid_res) for v in (v1, v2, v3)}
    v2_fixed = fixed_dict.get(v2, float(np.mean(ranges[v2])))
    v3_fixed = fixed_dict.get(v3, float(np.mean(ranges[v3])))

    specs = [
        (121, v1, v2, v3, v3_fixed, grids[v1], grids[v2], "viridis"),
        (122, v1, v3, v2, v2_fixed, grids[v1], grids[v3], "plasma"),
    ]

    for sub_idx, vx, vy, vz_fix_name, vz_fix_val, gx, gy, cmap in specs:
        ax = fig.add_subplot(sub_idx, projection="3d")
        GX, GY = np.meshgrid(gx, gy)
        df_pts = pd.DataFrame({
            vx: GX.ravel(),
            vy: GY.ravel(),
            vz_fix_name: np.full(GX.size, vz_fix_val),
        })
        target_grid = model.predict(df_pts).reshape(GX.shape)
        surf = ax.plot_surface(GX, GY, target_grid, cmap=cmap, edgecolor="none", alpha=0.9)
        ax.set_title(f"{model_name}: {vx} & {vy} vs {resolved_target}\n({vz_fix_name} = {vz_fix_val:.1f})", fontsize=10, fontweight="bold")
        ax.set_xlabel(vx)
        ax.set_ylabel(vy)
        ax.set_zlabel(resolved_target)
        fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300)
    plt.close()


def generate_sample_comparison_table(
    test_df: pd.DataFrame,
    mamdani_pred: np.ndarray,
    sugeno_pred: np.ndarray,
    num_samples: int = 12,
    random_seed: int = 42,
    target_col: Optional[str] = None,
) -> pd.DataFrame:
    """Generates comparison table for representative test samples."""
    np.random.seed(random_seed)
    chosen_indices = np.linspace(0, len(test_df) - 1, num_samples, dtype=int)
    target = target_col or test_df.columns[-1]

    samples = test_df.iloc[chosen_indices].copy().reset_index(drop=True)
    samples[f"Mamdani_{target}"] = np.round(mamdani_pred[chosen_indices], 2)
    samples[f"Sugeno_{target}"] = np.round(sugeno_pred[chosen_indices], 2)
    samples["Mamdani_Error"] = np.round(np.abs(samples[target] - samples[f"Mamdani_{target}"]), 2)
    samples["Sugeno_Error"] = np.round(np.abs(samples[target] - samples[f"Sugeno_{target}"]), 2)
    return samples
