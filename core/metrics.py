"""Evaluation metrics and runtime benchmarking."""

import time
from typing import Callable, Dict, Tuple
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Computes MAE, RMSE, and R2 score."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    return {
        "MAE": float(mean_absolute_error(y_t, y_p)),
        "RMSE": float(np.sqrt(mean_squared_error(y_t, y_p))),
        "R2": float(r2_score(y_t, y_p)),
    }


def benchmark_execution_time(
    predict_func: Callable[[np.ndarray], np.ndarray],
    data: np.ndarray,
    n_runs: int = 5,
) -> Tuple[float, float]:
    """Measures total execution time (ms) and average time per sample (us)."""
    _ = predict_func(data)  # Warm-up

    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        _ = predict_func(data)
        times.append(time.perf_counter() - t0)

    avg_sec = float(np.mean(times))
    n_samples = len(data)
    total_ms = avg_sec * 1000.0
    per_sample_us = (avg_sec / n_samples) * 1_000_000.0 if n_samples > 0 else 0.0

    return total_ms, per_sample_us
