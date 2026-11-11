"""
BIM466 Fuzzy Logic - Experiment Generator
Generates:
- experiments/01_baseline.json: Expert-derived Mamdani & Sugeno (Zero-order) rules based on gas turbine thermodynamics.
- experiments/02_first_order_sugeno.json: Calibrated first-order Sugeno system using training data.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd


def generate_experiment_configs():
    project_root = Path(__file__).resolve().parent.parent
    exp_dir = project_root / "experiments"
    exp_dir.mkdir(parents=True, exist_ok=True)

    # 1. Membership Function definitions (Justified by training data distribution)
    # AT: min ~1.8, median ~20.3, max ~35.6
    input_mfs = {
        "AT": {
            "Low": {"name": "Low", "type": "trimf", "params": [0.0, 1.8, 16.0]},
            "Medium": {"name": "Medium", "type": "trimf", "params": [10.0, 20.3, 28.0]},
            "High": {"name": "High", "type": "trimf", "params": [22.0, 32.0, 40.0]},
        },
        "AP": {
            "Low": {"name": "Low", "type": "trimf", "params": [990.0, 995.0, 1012.0]},
            "Medium": {"name": "Medium", "type": "trimf", "params": [1008.0, 1013.0, 1020.0]},
            "High": {"name": "High", "type": "trimf", "params": [1016.0, 1026.0, 1036.0]},
        },
        "RH": {
            "Low": {"name": "Low", "type": "trimf", "params": [20.0, 30.0, 60.0]},
            "Medium": {"name": "Medium", "type": "trimf", "params": [50.0, 75.0, 88.0]},
            "High": {"name": "High", "type": "trimf", "params": [80.0, 95.0, 105.0]},
        },
    }

    # Output MFs for Mamdani (PE: min ~420, mean ~454, max ~495)
    output_mfs = {
        "Very_Low": {"name": "Very_Low", "type": "trimf", "params": [415.0, 425.0, 438.0]},
        "Low": {"name": "Low", "type": "trimf", "params": [432.0, 444.0, 456.0]},
        "Medium": {"name": "Medium", "type": "trimf", "params": [448.0, 458.0, 468.0]},
        "High": {"name": "High", "type": "trimf", "params": [464.0, 474.0, 484.0]},
        "Very_High": {"name": "Very_High", "type": "trimf", "params": [478.0, 490.0, 502.0]},
    }

    # Complete 27-rule table mapping (AT, AP, RH) -> PE
    # Thermodynamic logic:
    # AT has dominant negative impact on power output.
    # AP has positive impact on power output.
    # RH has slight positive impact.
    at_terms = ["Low", "Medium", "High"]
    ap_terms = ["Low", "Medium", "High"]
    rh_terms = ["Low", "Medium", "High"]

    # Qualitative mapping function based on thermodynamic principles:
    def determine_output_term(at: str, ap: str, rh: str) -> str:
        # AT score: Low = +2, Med = 0, High = -2
        # AP score: Low = -1, Med = 0, High = +1
        # RH score: Low = -0.5, Med = 0, High = +0.5
        score_at = {"Low": 2.0, "Medium": 0.0, "High": -2.0}[at]
        score_ap = {"Low": -1.0, "Medium": 0.0, "High": 1.0}[ap]
        score_rh = {"Low": -0.3, "Medium": 0.0, "High": 0.3}[rh]
        total = score_at + score_ap + score_rh

        if total >= 2.2:
            return "Very_High"
        elif total >= 0.8:
            return "High"
        elif total >= -0.8:
            return "Medium"
        elif total >= -2.2:
            return "Low"
        else:
            return "Very_Low"

    rules = []
    for at in at_terms:
        for ap in ap_terms:
            for rh in rh_terms:
                pe_term = determine_output_term(at, ap, rh)
                rules.append({
                    "AT": at,
                    "AP": ap,
                    "RH": rh,
                    "PE": pe_term,
                })

    # Zero-order Sugeno consequents corresponding to output linguistic sets centers
    term_centers = {
        "Very_Low": 426.0,
        "Low": 444.0,
        "Medium": 458.0,
        "High": 474.0,
        "Very_High": 490.0,
    }
    zero_order_consequents = [term_centers[r["PE"]] for r in rules]

    baseline_config = {
        "experiment_name": "01_baseline",
        "description": "Baseline Mamdani and Zero-Order Sugeno FIS with 27 rules based on thermodynamic principles.",
        "input_mfs": input_mfs,
        "output_mfs": output_mfs,
        "output_range": [415.0, 502.0],
        "discretization_points": 500,
        "rules": rules,
        "sugeno": {
            "order": 0,
            "consequents": zero_order_consequents,
        },
    }

    with open(exp_dir / "01_baseline.json", "w", encoding="utf-8") as f:
        json.dump(baseline_config, f, indent=4)
    print("Created experiments/01_baseline.json")


if __name__ == "__main__":
    generate_experiment_configs()
