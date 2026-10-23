"""
BIM466 Fuzzy Logic - Visualization Module
Generates all mandatory plots required by Section 3.5:
1. Input and Output Membership Functions
2. Actual vs Predicted Output Graphs
3. Prediction Residual / Error Graphs
4. 3D Input-Output Surface Graphs (AT vs AP -> PE, AT vs RH -> PE)
5. Representative 10+ Test Samples Comparison Table
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


def _detect_variable_range(mfs: Dict[str, any], margin: float = 0.05) -> Tuple[float, float]:
    """Auto-detects plot range from membership function parameters."""
    all_points = []
    for mf in mfs.values():
        params = getattr(mf, "params", [])
        mf_type = getattr(mf, "mf_type", "").lower()
        if mf_type == "gaussmf" and len(params) >= 2:
            mean, sigma = params[0], params[1]
            all_points.extend([mean - 3.0 * sigma, mean + 3.0 * sigma])
        elif params:
            all_points.extend([params[0], params[-1]])

    if not all_points:
        return (0.0, 1.0)

    p_min, p_max = min(all_points), max(all_points)
    span = p_max - p_min if p_max > p_min else 1.0
    return (p_min - margin * span, p_max + margin * span)


def plot_membership_functions(
    input_mfs: Dict[str, Dict[str, any]],
    output_mfs: Optional[Dict[str, any]] = None,
    save_path: Optional[Path] = None,
    ranges: Optional[Dict[str, Tuple[float, float]]] = None,
    target_name: str = "PE",
):
    """Plots all input and output membership functions with parametric or auto-detected ranges."""
    n_plots = len(input_mfs) + (1 if output_mfs else 0)
    fig, axes = plt.subplots(n_plots, 1, figsize=(9, 3.2 * n_plots))
    if n_plots == 1:
        axes = [axes]

    ranges_dict = ranges or {}

    # Input MFs
    for idx, (var_name, mfs) in enumerate(input_mfs.items()):
        ax = axes[idx]
        if var_name in ranges_dict:
            x_min, x_max = ranges_dict[var_name]
        else:
            x_min, x_max = _detect_variable_range(mfs)

        x = np.linspace(x_min, x_max, 500)
        for term_name, mf in mfs.items():
            y = mf.evaluate(x)
            ax.plot(x, y, linewidth=2, label=term_name)
        ax.set_title(f"Input Membership Functions: {var_name}", fontsize=12, fontweight="bold")
        ax.set_xlabel(f"{var_name} Value")
        ax.set_ylabel("Degree of Membership")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(loc="upper right")

    # Output MFs (for Mamdani)
    if output_mfs:
        ax = axes[-1]
        if target_name in ranges_dict:
            x_min, x_max = ranges_dict[target_name]
        else:
            x_min, x_max = _detect_variable_range(output_mfs)

        x = np.linspace(x_min, x_max, 500)
        for term_name, mf in output_mfs.items():
            y = mf.evaluate(x)
            ax.plot(x, y, linewidth=2, label=term_name)
        ax.set_title(f"Output Membership Functions: {target_name}", fontsize=12, fontweight="bold")
        ax.set_xlabel(f"{target_name} Value")
        ax.set_ylabel("Degree of Membership")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(loc="upper right")

    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300)
        print(f"Saved MF plot to: {save_path}")
    plt.close()


def plot_actual_vs_predicted(
    y_true: np.ndarray,
    mamdani_pred: np.ndarray,
    sugeno_pred: np.ndarray,
    save_path: Optional[Path] = None,
    subset_n: int = 150,
):
    """
    Plots Actual vs. Predicted comparison:
    1. Line plot comparing predictions over a subset of ordered test points.
    2. Scatter plot with parity line (y = x) for both models.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # 1. Line plot for subset
    indices = np.arange(subset_n)
    ax1.plot(indices, y_true[:subset_n], "k-", label="Actual PE", linewidth=1.8, alpha=0.85)
    ax1.plot(indices, mamdani_pred[:subset_n], "r--", label="Mamdani Predicted", linewidth=1.4)
    ax1.plot(indices, sugeno_pred[:subset_n], "b-.", label="Sugeno Predicted", linewidth=1.4)
    ax1.set_title(f"Actual vs. Predicted PE (First {subset_n} Test Samples)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Sample Index")
    ax1.set_ylabel("Electrical Energy Output (PE - MW)")
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend(loc="best")

    # 2. Scatter plot with 45-degree parity line
    min_val = min(y_true.min(), mamdani_pred.min(), sugeno_pred.min()) - 2
    max_val = max(y_true.max(), mamdani_pred.max(), sugeno_pred.max()) + 2

    ax2.scatter(y_true, mamdani_pred, color="red", alpha=0.25, s=15, label="Mamdani")
    ax2.scatter(y_true, sugeno_pred, color="blue", alpha=0.25, s=15, label="Sugeno")
    ax2.plot([min_val, max_val], [min_val, max_val], "k--", linewidth=1.5, label="Ideal Line (y = x)")
    ax2.set_xlim(min_val, max_val)
    ax2.set_ylim(min_val, max_val)
    ax2.set_title("Parity Plot: Actual vs. Predicted PE", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Actual PE (MW)")
    ax2.set_ylabel("Predicted PE (MW)")
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend(loc="upper left")

    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300)
        print(f"Saved Actual vs. Predicted plot to: {save_path}")
    plt.close()


def plot_residuals(
    y_true: np.ndarray,
    mamdani_pred: np.ndarray,
    sugeno_pred: np.ndarray,
    save_path: Optional[Path] = None,
):
    """Plots residual distributions and residual vs actual values."""
    mamdani_res = y_true - mamdani_pred
    sugeno_res = y_true - sugeno_pred

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # 1. Residuals vs Actual PE
    ax1.scatter(y_true, mamdani_res, color="red", alpha=0.25, s=15, label=f"Mamdani (mean={np.mean(mamdani_res):.2f})")
    ax1.scatter(y_true, sugeno_res, color="blue", alpha=0.25, s=15, label=f"Sugeno (mean={np.mean(sugeno_res):.2f})")
    ax1.axhline(0, color="black", linestyle="--", linewidth=1.2)
    ax1.set_title("Residuals vs. Actual PE", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Actual PE (MW)")
    ax1.set_ylabel("Residual Error (Actual - Predicted)")
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend(loc="upper left")

    # 2. Residual Histogram / Distribution
    ax2.hist(mamdani_res, bins=40, density=True, alpha=0.5, color="red", label="Mamdani Residuals")
    ax2.hist(sugeno_res, bins=40, density=True, alpha=0.5, color="blue", label="Sugeno Residuals")
    ax2.axvline(0, color="black", linestyle="--", linewidth=1.2)
    ax2.set_title("Residual Error Distribution", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Residual Error (MW)")
    ax2.set_ylabel("Density")
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend(loc="best")

    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300)
        print(f"Saved Residuals plot to: {save_path}")
    plt.close()


def plot_3d_surfaces(
    model,
    model_name: str,
    fixed_values: Dict[str, float],
    save_path: Optional[Path] = None,
    grid_res: int = 30,
    input_ranges: Optional[Dict[str, Tuple[float, float]]] = None,
    var_names: Optional[Tuple[str, str, str]] = None,
    target_name: str = "PE",
):
    """
    Generates two 3D surface graphs parametrically:
    1. v1 vs v2 -> target (v3 held at fixed value)
    2. v1 vs v3 -> target (v2 held at fixed value)
    """
    fig = plt.figure(figsize=(15, 6))

    # Identify variable names
    if var_names is None:
        if hasattr(model, "input_mfs") and len(model.input_mfs) >= 3:
            v_keys = list(model.input_mfs.keys())
            v1, v2, v3 = v_keys[0], v_keys[1], v_keys[2]
        else:
            v1, v2, v3 = "AT", "AP", "RH"
    else:
        v1, v2, v3 = var_names

    # Determine input ranges
    def get_var_range(var_name: str, default_min: float, default_max: float) -> Tuple[float, float]:
        if input_ranges and var_name in input_ranges:
            return input_ranges[var_name]
        if hasattr(model, "input_mfs") and var_name in model.input_mfs:
            return _detect_variable_range(model.input_mfs[var_name], margin=0.0)
        return (default_min, default_max)

    r_v1 = get_var_range(v1, 2.0, 36.0)
    r_v2 = get_var_range(v2, 995.0, 1032.0)
    r_v3 = get_var_range(v3, 25.0, 100.0)

    v1_range = np.linspace(r_v1[0], r_v1[1], grid_res)
    v2_range = np.linspace(r_v2[0], r_v2[1], grid_res)
    v3_range = np.linspace(r_v3[0], r_v3[1], grid_res)

    v2_fixed = fixed_values.get(v2, (r_v2[0] + r_v2[1]) / 2.0)
    v3_fixed = fixed_values.get(v3, (r_v3[0] + r_v3[1]) / 2.0)

    # Surface 1: v1 vs v2
    ax1 = fig.add_subplot(121, projection="3d")
    V1_grid1, V2_grid = np.meshgrid(v1_range, v2_range)

    df_pts1 = pd.DataFrame({
        v1: V1_grid1.ravel(),
        v2: V2_grid.ravel(),
        v3: np.full(V1_grid1.size, v3_fixed),
    })
    target_grid1 = model.predict(df_pts1).reshape(V1_grid1.shape)

    surf1 = ax1.plot_surface(V1_grid1, V2_grid, target_grid1, cmap="viridis", edgecolor="none", alpha=0.9)
    ax1.set_title(f"{model_name} Surface: {v1} & {v2} vs {target_name}\n({v3} fixed = {v3_fixed:.1f})", fontsize=11, fontweight="bold")
    ax1.set_xlabel(f"{v1}")
    ax1.set_ylabel(f"{v2}")
    ax1.set_zlabel(f"{target_name}")
    fig.colorbar(surf1, ax=ax1, shrink=0.5, aspect=10)

    # Surface 2: v1 vs v3
    ax2 = fig.add_subplot(122, projection="3d")
    V1_grid2, V3_grid = np.meshgrid(v1_range, v3_range)

    df_pts2 = pd.DataFrame({
        v1: V1_grid2.ravel(),
        v2: np.full(V1_grid2.size, v2_fixed),
        v3: V3_grid.ravel(),
    })
    target_grid2 = model.predict(df_pts2).reshape(V1_grid2.shape)

    surf2 = ax2.plot_surface(V1_grid2, V3_grid, target_grid2, cmap="plasma", edgecolor="none", alpha=0.9)
    ax2.set_title(f"{model_name} Surface: {v1} & {v3} vs {target_name}\n({v2} fixed = {v2_fixed:.1f})", fontsize=11, fontweight="bold")
    ax2.set_xlabel(f"{v1}")
    ax2.set_ylabel(f"{v3}")
    ax2.set_zlabel(f"{target_name}")
    fig.colorbar(surf2, ax=ax2, shrink=0.5, aspect=10)

    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300)
        print(f"Saved 3D surface plot to: {save_path}")
    plt.close()


def generate_sample_comparison_table(
    test_df: pd.DataFrame,
    mamdani_pred: np.ndarray,
    sugeno_pred: np.ndarray,
    num_samples: int = 12,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Creates a comparison table containing representative test samples as required by Section 3.5."""
    np.random.seed(random_seed)
    chosen_indices = np.linspace(0, len(test_df) - 1, num_samples, dtype=int)

    samples = test_df.iloc[chosen_indices].copy().reset_index(drop=True)
    samples["Mamdani_PE"] = np.round(mamdani_pred[chosen_indices], 2)
    samples["Sugeno_PE"] = np.round(sugeno_pred[chosen_indices], 2)
    samples["Mamdani_Error"] = np.round(np.abs(samples["PE"] - samples["Mamdani_PE"]), 2)
    samples["Sugeno_Error"] = np.round(np.abs(samples["PE"] - samples["Sugeno_PE"]), 2)

    return samples
