"""
Generic Evaluation Metrics for Fuzzy Inference Systems.
Computes:
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Coefficient of Determination (R-squared)
- Prediction Execution Time Benchmarks
"""

import time
from typing import Callable, Dict, Tuple
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Computes MAE, RMSE, and R2 score."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    rmse = float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr)))
    r2 = float(r2_score(y_true_arr, y_pred_arr))

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
    }


def benchmark_execution_time(
    predict_func: Callable[[np.ndarray], np.ndarray],
    data: np.ndarray,
    n_runs: int = 5,
) -> Tuple[float, float]:
    """
    Benchmarks prediction execution time.
    Returns:
        avg_total_time_ms: float (average total execution time in milliseconds)
        avg_per_sample_us: float (average time per sample in microseconds)
    """
    # Warm-up run
    _ = predict_func(data)

    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        _ = predict_func(data)
        t1 = time.perf_counter()
        times.append(t1 - t0)

    avg_time_sec = float(np.mean(times))
    n_samples = len(data)

    avg_total_time_ms = avg_time_sec * 1000.0
    avg_per_sample_us = (avg_time_sec / n_samples) * 1_000_000.0 if n_samples > 0 else 0.0

    return avg_total_time_ms, avg_per_sample_us
