"""Mamdani Fuzzy Inference System with Min-Max inference and Centroid defuzzification."""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from .membership import MembershipFunction, infer_universe_range


def _infer_target_name(rules: List[Dict[str, str]], input_names: List[str]) -> str:
    """Infers consequent variable name from rule keys."""
    if not rules:
        return "target"
    for k in rules[0].keys():
        if k not in input_names:
            return k
    return "target"


class MamdaniFIS:
    """Generic Mamdani Fuzzy Inference System."""

    def __init__(
        self,
        input_mfs: Dict[str, Dict[str, MembershipFunction]],
        output_mfs: Dict[str, MembershipFunction],
        rules: List[Dict[str, str]],
        output_range: Optional[Tuple[float, float]] = None,
        discretization_points: int = 500,
        target_name: Optional[str] = None,
    ):
        self.input_mfs = input_mfs
        self.output_mfs = output_mfs
        self.rules = rules
        self.input_names = list(input_mfs.keys())
        self.target_name = target_name or _infer_target_name(rules, self.input_names)
        self.output_range = tuple(float(x) for x in output_range) if output_range else infer_universe_range(output_mfs)
        self.discretization_points = int(discretization_points)
        self.y_universe = np.linspace(self.output_range[0], self.output_range[1], self.discretization_points)
        self.output_mf_curves = {name: mf.evaluate(self.y_universe) for name, mf in self.output_mfs.items()}

    def evaluate_firing_strengths(self, *args: float, **kwargs: float) -> np.ndarray:
        """Calculates rule firing strengths for a single sample."""
        val_map = {name: float(kwargs[name]) for name in self.input_names if name in kwargs} if kwargs else {
            self.input_names[i]: float(args[i]) for i in range(min(len(args), len(self.input_names)))
        }
        strengths = np.empty(len(self.rules), dtype=float)
        for i, rule in enumerate(self.rules):
            firings = [self.input_mfs[v][rule[v]].evaluate(val_map[v]) for v in self.input_names if v in rule and v in val_map]
            strengths[i] = min(firings) if firings else 1.0
        return strengths

    def predict_one(self, *args: float, **kwargs: float) -> Tuple[float, np.ndarray, np.ndarray]:
        """Evaluates a single sample. Returns (centroid, aggregated_curve, firing_strengths)."""
        strengths = self.evaluate_firing_strengths(*args, **kwargs)
        aggregated = np.zeros_like(self.y_universe)

        for i, rule in enumerate(self.rules):
            alpha = strengths[i]
            if alpha > 0.0:
                out_term = rule.get(self.target_name)
                if out_term in self.output_mf_curves:
                    aggregated = np.maximum(aggregated, np.minimum(alpha, self.output_mf_curves[out_term]))

        denom = np.sum(aggregated)
        centroid = float(np.sum(self.y_universe * aggregated) / denom) if denom > 1e-9 else float(np.mean(self.output_range))
        return centroid, aggregated, strengths

    def predict(self, data: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Vectorized batch prediction."""
        input_arrays = [data[col].to_numpy(dtype=float) for col in self.input_names] if isinstance(data, pd.DataFrame) else [
            np.asarray(data, dtype=float)[:, i] for i in range(len(self.input_names))
        ]
        n_samples = len(input_arrays[0])
        input_evals = {
            var: {term: mf.evaluate(input_arrays[idx]) for term, mf in self.input_mfs[var].items()}
            for idx, var in enumerate(self.input_names)
        }

        n_rules = len(self.rules)
        weights = np.empty((n_samples, n_rules), dtype=float)
        rule_output_terms = []

        for r_idx, rule in enumerate(self.rules):
            firings = [input_evals[var][rule[var]] for var in self.input_names if var in rule]
            weights[:, r_idx] = np.minimum.reduce(firings) if firings else 1.0
            rule_output_terms.append(rule.get(self.target_name, list(self.output_mfs.keys())[0]))

        unique_terms = list(self.output_mfs.keys())
        term_max_weights = {
            term: np.max(weights[:, [i for i, ot in enumerate(rule_output_terms) if ot == term]], axis=1)
            if any(ot == term for ot in rule_output_terms) else np.zeros(n_samples, dtype=float)
            for term in unique_terms
        }

        predictions = np.empty(n_samples, dtype=float)
        default_val = float(np.mean(self.output_range))
        term_curve_matrix = np.array([self.output_mf_curves[t] for t in unique_terms])

        for i in range(n_samples):
            alphas = np.array([term_max_weights[t][i] for t in unique_terms])[:, np.newaxis]
            agg = np.max(np.minimum(alphas, term_curve_matrix), axis=0)
            denom = np.sum(agg)
            predictions[i] = np.sum(self.y_universe * agg) / denom if denom > 1e-9 else default_val

        return predictions
