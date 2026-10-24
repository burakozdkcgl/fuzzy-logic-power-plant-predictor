"""Sugeno Fuzzy Inference System (Zero-Order and First-Order)."""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from .membership import MembershipFunction


class SugenoFIS:
    """Generic Sugeno Fuzzy Inference System."""

    def __init__(
        self,
        input_mfs: Dict[str, Dict[str, MembershipFunction]],
        rules: List[Dict[str, str]],
        consequents: Optional[List[Union[float, List[float]]]] = None,
        order: int = 0,
        default_val: Optional[float] = None,
        target_name: Optional[str] = None,
    ):
        self.input_mfs = input_mfs
        self.rules = rules
        self.order = int(order)
        self.consequents = consequents
        self.input_names = list(input_mfs.keys())
        self.default_val = default_val
        self.target_name = target_name

    def _get_fallback_value(self) -> float:
        if self.default_val is not None:
            return float(self.default_val)
        if self.consequents:
            return float(np.mean(self.consequents if self.order == 0 else [c[0] for c in self.consequents]))
        return 0.0

    def evaluate_rule_weights(self, *args: np.ndarray, **kwargs: np.ndarray) -> np.ndarray:
        """Computes firing weights of all rules. Shape: (n_samples, n_rules)."""
        var_arrays = dict(kwargs)
        for idx, arr in enumerate(args):
            if idx < len(self.input_names):
                var_arrays[self.input_names[idx]] = np.asarray(arr, dtype=float)

        first_var = self.input_names[0]
        n_samples = len(var_arrays[first_var])
        weights = np.empty((n_samples, len(self.rules)), dtype=float)

        evals = {
            var: {t: mf.evaluate(var_arrays[var]) for t, mf in self.input_mfs[var].items()}
            for var in self.input_names
        }

        for r_idx, rule in enumerate(self.rules):
            firings = [evals[var][rule[var]] for var in self.input_names if var in rule]
            weights[:, r_idx] = np.minimum.reduce(firings) if firings else 1.0

        return weights

    def predict_one(self, *inputs: float, **kw_inputs: float) -> Tuple[float, np.ndarray, np.ndarray]:
        """Evaluates a single sample. Returns (pred_value, rule_consequents_z, rule_weights_w)."""
        if self.consequents is None:
            raise ValueError("Sugeno consequents are not set. Provide consequents or call fit() first.")

        input_floats = [float(kw_inputs[name]) for name in self.input_names] if kw_inputs else [float(v) for v in inputs]
        arrs = [np.array([v], dtype=float) for v in input_floats]
        w = self.evaluate_rule_weights(*arrs)[0]

        if self.order == 0:
            z = np.array(self.consequents, dtype=float)
        else:
            z = np.array([float(c[0]) + sum(float(c[j + 1]) * input_floats[j] for j in range(len(input_floats))) for c in self.consequents], dtype=float)

        w_sum = np.sum(w)
        pred = float(np.sum(w * z) / w_sum) if w_sum > 1e-9 else (float(np.mean(z)) if len(z) > 0 else self._get_fallback_value())
        return pred, z, w

    def predict(self, data: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Vectorized batch prediction."""
        if self.consequents is None:
            raise ValueError("Sugeno consequents are not set. Provide consequents or call fit() first.")

        input_arrays = [data[col].to_numpy(dtype=float) for col in self.input_names] if isinstance(data, pd.DataFrame) else [
            data[:, i].astype(float) for i in range(len(self.input_names))
        ]

        weights = self.evaluate_rule_weights(*input_arrays)
        n_samples = len(input_arrays[0])

        if self.order == 0:
            numerator = np.dot(weights, np.array(self.consequents, dtype=float))
        else:
            X = np.column_stack([np.ones(n_samples)] + input_arrays)
            z = np.dot(X, np.array(self.consequents, dtype=float).T)
            numerator = np.sum(weights * z, axis=1)

        denominator = np.sum(weights, axis=1)
        zero_mask = denominator <= 1e-9
        denominator[zero_mask] = 1.0

        predictions = numerator / denominator
        if np.any(zero_mask):
            predictions[zero_mask] = self._get_fallback_value()
        return predictions

    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Optional[Union[pd.Series, np.ndarray]] = None,
        order: Optional[int] = None,
        alpha_reg: float = 1e-3,
        target_col: Optional[str] = None,
    ):
        """Fits consequent parameters using regularized least-squares on training data."""
        if order is not None:
            self.order = int(order)

        if y is None:
            if isinstance(X, pd.DataFrame) and target_col is not None:
                y_arr = X[target_col].to_numpy(dtype=float)
                feature_cols = [c for c in self.input_names if c in X.columns] or [c for c in X.columns if c != target_col]
                input_arrays = [X[col].to_numpy(dtype=float) for col in feature_cols]
            else:
                raise ValueError("Must provide target vector 'y' or specify 'target_col' within DataFrame 'X'.")
        else:
            y_arr = np.asarray(y, dtype=float)
            input_arrays = [X[col].to_numpy(dtype=float) for col in self.input_names] if isinstance(X, pd.DataFrame) else [
                X[:, i].astype(float) for i in range(len(self.input_names))
            ]

        self.default_val = float(np.mean(y_arr))
        weights = self.evaluate_rule_weights(*input_arrays)
        w_sums = np.sum(weights, axis=1, keepdims=True)
        w_sums[w_sums < 1e-9] = 1.0
        norm_weights = weights / w_sums
        n_rules = weights.shape[1]

        if self.order == 0:
            A = norm_weights
            c = np.linalg.solve(A.T @ A + alpha_reg * np.eye(n_rules), A.T @ y_arr)
            self.consequents = [float(val) for val in c]
        else:
            A_blocks = [
                np.column_stack([norm_weights[:, r : r + 1]] + [norm_weights[:, r : r + 1] * arr[:, np.newaxis] for arr in input_arrays])
                for r in range(n_rules)
            ]
            A = np.hstack(A_blocks)
            theta = np.linalg.solve(A.T @ A + alpha_reg * np.eye(A.shape[1]), A.T @ y_arr)
            n_coefs = len(self.input_names) + 1
            self.consequents = [
                [float(v) for v in theta[r * n_coefs : (r + 1) * n_coefs]]
                for r in range(n_rules)
            ]

    fit_consequents = fit
