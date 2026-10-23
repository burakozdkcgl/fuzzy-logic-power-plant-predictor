"""
BIM466 Fuzzy Logic - Mamdani Fuzzy Inference System
Features:
- 3 inputs (AT, AP, RH) with linguistic terms (Low, Medium, High).
- Complete 27-rule structure.
- Antecedent operator: Minimum (AND).
- Implication operator: Minimum (Mamdani min).
- Aggregation operator: Maximum.
- Defuzzification: Centroid over output universe of discourse.
- Optimized for single-sample inference and batch prediction.
"""

from typing import Dict, List, Tuple, Union
import numpy as np
import pandas as pd
from .membership import MembershipFunction


class MamdaniFIS:
    """Mamdani Fuzzy Inference System for Power Plant Energy Output (PE) prediction."""

    def __init__(
        self,
        input_mfs: Dict[str, Dict[str, MembershipFunction]],
        output_mfs: Dict[str, MembershipFunction],
        rules: List[Dict[str, str]],
        output_range: Tuple[float, float] = (420.0, 500.0),
        discretization_points: int = 500,
    ):
        """
        input_mfs: {
            'AT': {'Low': MF, 'Medium': MF, 'High': MF},
            'AP': {'Low': MF, 'Medium': MF, 'High': MF},
            'RH': {'Low': MF, 'Medium': MF, 'High': MF}
        }
        output_mfs: {'Very_Low': MF, 'Low': MF, 'Medium': MF, 'High': MF, 'Very_High': MF} (or Low, Medium, High)
        rules: [
            {'AT': 'Low', 'AP': 'High', 'RH': 'Low', 'PE': 'High'},
            ...
        ]
        """
        self.input_mfs = input_mfs
        self.output_mfs = output_mfs
        self.rules = rules
        self.output_range = output_range
        self.discretization_points = discretization_points

        # Precompute output universe and pre-evaluated output MFs
        self.y_universe = np.linspace(output_range[0], output_range[1], discretization_points)
        self.output_mf_curves = {
            name: mf.evaluate(self.y_universe)
            for name, mf in self.output_mfs.items()
        }

    def evaluate_firing_strengths(self, at: float, ap: float, rh: float) -> np.ndarray:
        """Calculates firing strengths for all rules for a single sample."""
        strengths = np.empty(len(self.rules), dtype=float)
        for i, rule in enumerate(self.rules):
            mu_at = self.input_mfs["AT"][rule["AT"]].evaluate(at)
            mu_ap = self.input_mfs["AP"][rule["AP"]].evaluate(ap)
            mu_rh = self.input_mfs["RH"][rule["RH"]].evaluate(rh)
            strengths[i] = min(mu_at, mu_ap, mu_rh)
        return strengths

    def predict_one(self, at: float, ap: float, rh: float) -> Tuple[float, np.ndarray, np.ndarray]:
        """
        Evaluates one data point.
        Returns:
            predicted_pe: float
            aggregated_curve: np.ndarray (for plotting)
            firing_strengths: np.ndarray (for rule analysis)
        """
        strengths = self.evaluate_firing_strengths(at, ap, rh)
        aggregated = np.zeros_like(self.y_universe)

        for i, rule in enumerate(self.rules):
            alpha = strengths[i]
            if alpha > 0.0:
                out_term = rule["PE"]
                out_curve = self.output_mf_curves[out_term]
                clipped = np.minimum(alpha, out_curve)
                aggregated = np.maximum(aggregated, clipped)

        denom = np.sum(aggregated)
        if denom > 1e-9:
            centroid = float(np.sum(self.y_universe * aggregated) / denom)
        else:
            # Fallback to center of output universe
            centroid = float(np.mean(self.output_range))

        return centroid, aggregated, strengths

    def predict(self, data: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """
        Vectorized batch evaluation for high performance on large test sets.
        Accepts DataFrame with ['AT', 'AP', 'RH'] or 2D array of shape (N, 3).
        """
        if isinstance(data, pd.DataFrame):
            at_vals = data["AT"].to_numpy(dtype=float)
            ap_vals = data["AP"].to_numpy(dtype=float)
            rh_vals = data["RH"].to_numpy(dtype=float)
        else:
            at_vals = data[:, 0]
            ap_vals = data[:, 1]
            rh_vals = data[:, 2]

        n_samples = len(at_vals)

        # Precompute membership evaluations for all inputs
        # Dict: input_name -> term -> array of shape (N,)
        input_evals = {"AT": {}, "AP": {}, "RH": {}}
        for term, mf in self.input_mfs["AT"].items():
            input_evals["AT"][term] = mf.evaluate(at_vals)
        for term, mf in self.input_mfs["AP"].items():
            input_evals["AP"][term] = mf.evaluate(ap_vals)
        for term, mf in self.input_mfs["RH"].items():
            input_evals["RH"][term] = mf.evaluate(rh_vals)

        # Compute firing strengths for all rules: shape (n_samples, n_rules)
        n_rules = len(self.rules)
        weights = np.empty((n_samples, n_rules), dtype=float)
        rule_output_terms = []

        for r_idx, rule in enumerate(self.rules):
            w_at = input_evals["AT"][rule["AT"]]
            w_ap = input_evals["AP"][rule["AP"]]
            w_rh = input_evals["RH"][rule["RH"]]
            weights[:, r_idx] = np.minimum(np.minimum(w_at, w_ap), w_rh)
            rule_output_terms.append(rule["PE"])

        # Group rules by output term for fast aggregation
        # unique terms -> max firing weight for that term per sample: shape (n_samples,)
        unique_terms = list(self.output_mfs.keys())
        term_max_weights = {term: np.zeros(n_samples, dtype=float) for term in unique_terms}

        for r_idx, out_term in enumerate(rule_output_terms):
            term_max_weights[out_term] = np.maximum(term_max_weights[out_term], weights[:, r_idx])

        # Centroid defuzzification for each sample
        # aggregated curve for sample i: max_term (min(alpha_i_term, curve_term))
        # Vectorized across universe points
        predictions = np.empty(n_samples, dtype=float)
        default_val = float(np.mean(self.output_range))

        # Shape of term curves: (len(terms), n_points)
        term_curve_matrix = np.array([self.output_mf_curves[t] for t in unique_terms])  # (K, M)

        for i in range(n_samples):
            # alphas for sample i: shape (K, 1)
            alphas = np.array([term_max_weights[t][i] for t in unique_terms])[:, np.newaxis]
            # clipped curves: shape (K, M)
            clipped = np.minimum(alphas, term_curve_matrix)
            # max over terms: shape (M,)
            agg = np.max(clipped, axis=0)
            denom = np.sum(agg)
            if denom > 1e-9:
                predictions[i] = np.sum(self.y_universe * agg) / denom
            else:
                predictions[i] = default_val

        return predictions
