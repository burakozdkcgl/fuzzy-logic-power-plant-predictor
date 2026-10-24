"""
Generic Sugeno Fuzzy Inference System (FIS).
Supports arbitrary input dimensions, Zero-Order (constant) and First-Order (affine linear) consequents.
Defuzzification: Weighted Average.
Consequent parameter fitting: Globally regularized least-squares strictly on training data.
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from .membership import MembershipFunction


class SugenoFIS:
    """Generic Sugeno Fuzzy Inference System for numerical prediction problems."""

    def __init__(
        self,
        input_mfs: Dict[str, Dict[str, MembershipFunction]],
        rules: List[Dict[str, str]],
        consequents: Optional[List[Union[float, List[float]]]] = None,
        order: int = 0,
        default_val: Optional[float] = None,
        target_name: Optional[str] = None,
    ):
        """
        input_mfs: {var_name: {term_name: MembershipFunction, ...}, ...}
        rules: [{var_1: term_1, var_2: term_2, ...}, ...]
        consequents:
            - Order 0: list of scalars [c_1, c_2, ..., c_R]
            - Order 1: list of vectors [[p_0, p_1, ..., p_m], ...]
        order: 0 (Zero-Order) or 1 (First-Order)
        default_val: Fallback prediction when firing sum is near zero.
        target_name: Optional label for the target variable.
        """
        self.input_mfs = input_mfs
        self.rules = rules
        self.order = int(order)
        self.consequents = consequents
        self.input_names = list(input_mfs.keys())
        self.default_val = default_val
        self.target_name = target_name

    def _get_fallback_value(self) -> float:
        """Determines fallback prediction when no rules fire."""
        if self.default_val is not None:
            return float(self.default_val)
        if self.consequents is not None and len(self.consequents) > 0:
            if self.order == 0:
                return float(np.mean(self.consequents))
            elif isinstance(self.consequents[0], (list, tuple, np.ndarray)):
                return float(np.mean([c[0] for c in self.consequents]))
        return 0.0

    def evaluate_rule_weights(self, *args: np.ndarray, **kwargs: np.ndarray) -> np.ndarray:
        """
        Computes rule firing weights for each sample.
        Accepts positional arrays (aligned with self.input_names) or kwargs (var_name -> array).
        Returns: np.ndarray of shape (n_samples, n_rules)
        """
        var_arrays = {}
        if kwargs:
            var_arrays.update(kwargs)
        for idx, arr in enumerate(args):
            if idx < len(self.input_names):
                var_arrays[self.input_names[idx]] = np.asarray(arr, dtype=float)

        first_var = self.input_names[0]
        n_samples = len(var_arrays[first_var])
        n_rules = len(self.rules)
        weights = np.empty((n_samples, n_rules), dtype=float)

        # Precompute input memberships dynamically for each input variable
        evals = {}
        for var in self.input_names:
            evals[var] = {}
            arr = var_arrays[var]
            for term, mf in self.input_mfs[var].items():
                evals[var][term] = mf.evaluate(arr)

        for r_idx, rule in enumerate(self.rules):
            rule_firings = [evals[var][rule[var]] for var in self.input_names if var in rule]
            if len(rule_firings) == 1:
                weights[:, r_idx] = rule_firings[0]
            elif len(rule_firings) > 1:
                w = rule_firings[0]
                for next_w in rule_firings[1:]:
                    w = np.minimum(w, next_w)
                weights[:, r_idx] = w
            else:
                weights[:, r_idx] = 1.0

        return weights

    def predict_one(self, *inputs: float, **kw_inputs: float) -> Tuple[float, np.ndarray, np.ndarray]:
        """
        Evaluates a single sample.
        Returns:
            predicted_value: float
            rule_outputs (z): np.ndarray of shape (n_rules,)
            rule_weights (w): np.ndarray of shape (n_rules,)
        """
        if kw_inputs:
            input_floats = [float(kw_inputs[name]) for name in self.input_names]
        else:
            input_floats = [float(v) for v in inputs]

        arrs = [np.array([v], dtype=float) for v in input_floats]
        w = self.evaluate_rule_weights(*arrs)[0]
        n_rules = len(self.rules)
        z = np.empty(n_rules, dtype=float)

        for i, c in enumerate(self.consequents):
            if self.order == 0:
                z[i] = float(c)
            else:
                p0 = float(c[0])
                z[i] = p0 + sum(float(c[j + 1]) * input_floats[j] for j in range(len(input_floats)))

        w_sum = np.sum(w)
        if w_sum > 1e-9:
            pred = float(np.sum(w * z) / w_sum)
        else:
            pred = float(np.mean(z)) if len(z) > 0 else self._get_fallback_value()

        return pred, z, w

    def predict(self, data: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Vectorized batch prediction over multiple samples."""
        if isinstance(data, pd.DataFrame):
            input_arrays = [data[col].to_numpy(dtype=float) for col in self.input_names]
        else:
            input_arrays = [data[:, i].astype(float) for i in range(len(self.input_names))]

        weights = self.evaluate_rule_weights(*input_arrays)  # (N, R)
        n_samples, n_rules = weights.shape

        if self.order == 0:
            z = np.array(self.consequents, dtype=float)  # (R,)
            numerator = np.dot(weights, z)
        else:
            params = np.array(self.consequents, dtype=float)  # (R, n_vars + 1)
            X = np.column_stack([np.ones(n_samples)] + input_arrays)
            z = np.dot(X, params.T)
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
        """
        Fits Sugeno consequent parameters using only training data via
        globally regularized least-squares over normalized rule firings.
        Completely domain-agnostic: accepts (X, y) or (train_df, target_col=...).
        """
        if order is not None:
            self.order = int(order)

        # Handle (train_df, target_col) or (X, y) input flexibly
        if y is None:
            if isinstance(X, pd.DataFrame) and target_col is not None:
                y_arr = X[target_col].to_numpy(dtype=float)
                feature_cols = [c for c in self.input_names if c in X.columns] or [c for c in X.columns if c != target_col]
                input_arrays = [X[col].to_numpy(dtype=float) for col in feature_cols]
            else:
                raise ValueError("Must provide target vector 'y' or specify 'target_col' within DataFrame 'X'.")
        else:
            y_arr = np.asarray(y, dtype=float)
            if isinstance(X, pd.DataFrame):
                input_arrays = [X[col].to_numpy(dtype=float) for col in self.input_names]
            else:
                input_arrays = [X[:, i].astype(float) for i in range(len(self.input_names))]

        self.default_val = float(np.mean(y_arr))

        weights = self.evaluate_rule_weights(*input_arrays)  # (N, R)
        w_sums = np.sum(weights, axis=1, keepdims=True)
        w_sums[w_sums < 1e-9] = 1.0
        norm_weights = weights / w_sums  # beta_ir: (N, R)

        n_samples, n_rules = weights.shape

        if self.order == 0:
            A = norm_weights
            ATA = A.T @ A + alpha_reg * np.eye(n_rules)
            ATy = A.T @ y_arr
            c = np.linalg.solve(ATA, ATy)
            self.consequents = [float(val) for val in c]
        else:
            A_blocks = []
            for r in range(n_rules):
                beta_r = norm_weights[:, r : r + 1]
                block_cols = [beta_r] + [beta_r * arr[:, np.newaxis] for arr in input_arrays]
                A_blocks.append(np.column_stack(block_cols))

            A = np.hstack(A_blocks)
            n_features = A.shape[1]
            ATA = A.T @ A + alpha_reg * np.eye(n_features)
            ATy = A.T @ y_arr
            theta = np.linalg.solve(ATA, ATy)

            n_coefs = len(self.input_names) + 1
            self.consequents = []
            for r in range(n_rules):
                idx = r * n_coefs
                self.consequents.append([float(v) for v in theta[idx : idx + n_coefs]])

    # Alias for backwards compatibility
    fit_consequents = fit
