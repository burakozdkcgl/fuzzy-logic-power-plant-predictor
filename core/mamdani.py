"""
BIM466 Fuzzy Logic - Mamdani Fuzzy Inference System
Generic, domain-agnostic implementation supporting arbitrary input dimensions,
linguistic terms, and output universes of discourse.
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from .membership import MembershipFunction


def _infer_target_name(rules: List[Dict[str, str]], input_names: List[str]) -> str:
    """Infers the target/consequent variable name from the rule base."""
    if not rules:
        return "target"
    first_rule = rules[0]
    possible_targets = [k for k in first_rule.keys() if k not in input_names]
    if possible_targets:
        return possible_targets[0]
    return "target"


def _infer_output_range(output_mfs: Dict[str, MembershipFunction], margin: float = 0.05) -> Tuple[float, float]:
    """Infers the output universe range from output membership function parameters."""
    all_points = []
    for mf in output_mfs.values():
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


class MamdaniFIS:
    """
    Generic Mamdani Fuzzy Inference System.
    Operates on any numerical dataset without hardcoded feature names or universe bounds.
    """

    def __init__(
        self,
        input_mfs: Dict[str, Dict[str, MembershipFunction]],
        output_mfs: Dict[str, MembershipFunction],
        rules: List[Dict[str, str]],
        output_range: Optional[Tuple[float, float]] = None,
        discretization_points: int = 500,
        target_name: Optional[str] = None,
    ):
        """
        input_mfs: {
            'var1': {'Low': MF, 'Medium': MF, 'High': MF},
            'var2': {'Low': MF, 'Medium': MF, 'High': MF}, ...
        }
        output_mfs: {'Low': MF, 'Medium': MF, 'High': MF, ...}
        rules: [
            {'var1': 'Low', 'var2': 'High', ..., 'target_var': 'High'},
            ...
        ]
        output_range: Tuple of (min, max) for defuzzification universe. If None, inferred from output_mfs.
        discretization_points: Discretization resolution for centroid defuzzification.
        target_name: Name of consequent key in rules. If None, auto-inferred.
        """
        self.input_mfs = input_mfs
        self.output_mfs = output_mfs
        self.rules = rules
        self.input_names = list(input_mfs.keys())
        self.target_name = target_name or _infer_target_name(rules, self.input_names)

        if output_range is not None:
            self.output_range = (float(output_range[0]), float(output_range[1]))
        else:
            self.output_range = _infer_output_range(output_mfs)

        self.discretization_points = discretization_points

        # Precompute output universe and pre-evaluated output MFs
        self.y_universe = np.linspace(self.output_range[0], self.output_range[1], discretization_points)
        self.output_mf_curves = {
            name: mf.evaluate(self.y_universe)
            for name, mf in self.output_mfs.items()
        }

    def evaluate_firing_strengths(self, *args: float, **kwargs: float) -> np.ndarray:
        """
        Calculates firing strengths for all rules for a single sample.
        Accepts inputs either as positional floats (matching self.input_names order)
        or keyword arguments (variable name -> float).
        """
        if kwargs:
            val_map = {name: float(kwargs[name]) for name in self.input_names if name in kwargs}
        else:
            val_map = {self.input_names[i]: float(args[i]) for i in range(min(len(args), len(self.input_names)))}

        strengths = np.empty(len(self.rules), dtype=float)
        for i, rule in enumerate(self.rules):
            firings = []
            for var in self.input_names:
                if var in rule and var in val_map:
                    term = rule[var]
                    mf = self.input_mfs[var][term]
                    firings.append(mf.evaluate(val_map[var]))
            if firings:
                strengths[i] = min(firings)
            else:
                strengths[i] = 1.0

        return strengths

    def predict_one(self, *args: float, **kwargs: float) -> Tuple[float, np.ndarray, np.ndarray]:
        """
        Evaluates a single sample dynamically.
        Returns:
            predicted_value: float
            aggregated_curve: np.ndarray (for plotting)
            firing_strengths: np.ndarray (for rule analysis)
        """
        strengths = self.evaluate_firing_strengths(*args, **kwargs)
        aggregated = np.zeros_like(self.y_universe)

        for i, rule in enumerate(self.rules):
            alpha = strengths[i]
            if alpha > 0.0:
                out_term = rule.get(self.target_name)
                if out_term is not None and out_term in self.output_mf_curves:
                    out_curve = self.output_mf_curves[out_term]
                    clipped = np.minimum(alpha, out_curve)
                    aggregated = np.maximum(aggregated, clipped)

        denom = np.sum(aggregated)
        if denom > 1e-9:
            centroid = float(np.sum(self.y_universe * aggregated) / denom)
        else:
            centroid = float(np.mean(self.output_range))

        return centroid, aggregated, strengths

    def predict(self, data: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """
        Vectorized batch evaluation for arbitrary input dimensions and dataset structures.
        Accepts DataFrame with matching feature columns or 2D array of shape (N, n_features).
        """
        if isinstance(data, pd.DataFrame):
            input_arrays = [data[col].to_numpy(dtype=float) for col in self.input_names]
        else:
            arr_data = np.asarray(data, dtype=float)
            input_arrays = [arr_data[:, i] for i in range(len(self.input_names))]

        n_samples = len(input_arrays[0])

        # Precompute membership evaluations dynamically for each input variable
        input_evals = {var: {} for var in self.input_names}
        for idx, var in enumerate(self.input_names):
            arr = input_arrays[idx]
            for term, mf in self.input_mfs[var].items():
                input_evals[var][term] = mf.evaluate(arr)

        # Compute firing strengths for all rules: shape (n_samples, n_rules)
        n_rules = len(self.rules)
        weights = np.empty((n_samples, n_rules), dtype=float)
        rule_output_terms = []

        for r_idx, rule in enumerate(self.rules):
            rule_firings = [input_evals[var][rule[var]] for var in self.input_names if var in rule]
            if len(rule_firings) == 1:
                weights[:, r_idx] = rule_firings[0]
            elif len(rule_firings) > 1:
                w = rule_firings[0]
                for next_w in rule_firings[1:]:
                    w = np.minimum(w, next_w)
                weights[:, r_idx] = w
            else:
                weights[:, r_idx] = 1.0

            out_term = rule.get(self.target_name, list(self.output_mfs.keys())[0])
            rule_output_terms.append(out_term)

        # Group rules by output term for fast vector aggregation
        unique_terms = list(self.output_mfs.keys())
        term_max_weights = {term: np.zeros(n_samples, dtype=float) for term in unique_terms}

        for r_idx, out_term in enumerate(rule_output_terms):
            if out_term in term_max_weights:
                term_max_weights[out_term] = np.maximum(term_max_weights[out_term], weights[:, r_idx])

        # Centroid defuzzification for each sample across output universe
        predictions = np.empty(n_samples, dtype=float)
        default_val = float(np.mean(self.output_range))

        term_curve_matrix = np.array([self.output_mf_curves[t] for t in unique_terms])  # (K, M)

        for i in range(n_samples):
            alphas = np.array([term_max_weights[t][i] for t in unique_terms])[:, np.newaxis]
            clipped = np.minimum(alphas, term_curve_matrix)
            agg = np.max(clipped, axis=0)
            denom = np.sum(agg)
            if denom > 1e-9:
                predictions[i] = np.sum(self.y_universe * agg) / denom
            else:
                predictions[i] = default_val

        return predictions
