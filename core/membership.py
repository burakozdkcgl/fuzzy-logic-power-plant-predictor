"""Fuzzy membership functions (Triangular, Trapezoidal, Gaussian) and universe utilities."""

from typing import Dict, List, Tuple, Union
import numpy as np


def trimf(x: Union[float, np.ndarray], params: List[float]) -> Union[float, np.ndarray]:
    """Triangular membership function with parameters [a, b, c]."""
    a, b, c = [float(p) for p in params]
    x_arr = np.asarray(x, dtype=float)
    y = np.zeros_like(x_arr)

    if b > a:
        left = (a <= x_arr) & (x_arr <= b)
        y[left] = (x_arr[left] - a) / (b - a)
    else:
        y[x_arr <= b] = 1.0

    if c > b:
        right = (b <= x_arr) & (x_arr <= c)
        y[right] = (c - x_arr[right]) / (c - b)
    else:
        y[x_arr >= b] = 1.0

    y[x_arr == b] = 1.0
    return float(y.item()) if np.isscalar(x) else y


def trapmf(x: Union[float, np.ndarray], params: List[float]) -> Union[float, np.ndarray]:
    """Trapezoidal membership function with parameters [a, b, c, d]."""
    a, b, c, d = [float(p) for p in params]
    x_arr = np.asarray(x, dtype=float)
    y = np.zeros_like(x_arr)

    if b > a:
        y[(a <= x_arr) & (x_arr < b)] = (x_arr[(a <= x_arr) & (x_arr < b)] - a) / (b - a)
    else:
        y[x_arr <= b] = 1.0

    y[(b <= x_arr) & (x_arr <= c)] = 1.0

    if d > c:
        y[(c < x_arr) & (x_arr <= d)] = (d - x_arr[(c < x_arr) & (x_arr <= d)]) / (d - c)
    else:
        y[x_arr >= c] = 1.0

    return float(y.item()) if np.isscalar(x) else y


def gaussmf(x: Union[float, np.ndarray], params: List[float]) -> Union[float, np.ndarray]:
    """Gaussian membership function with parameters [mean, sigma]."""
    mean, sigma = float(params[0]), float(params[1])
    if sigma <= 0:
        raise ValueError(f"Gaussian sigma must be positive, got {sigma}")
    x_arr = np.asarray(x, dtype=float)
    y = np.exp(-0.5 * ((x_arr - mean) / sigma) ** 2)
    return float(y.item()) if np.isscalar(x) else y


def infer_universe_range(mfs: Dict[str, any], margin: float = 0.05) -> Tuple[float, float]:
    """Infers plot/universe range from a dictionary of membership functions."""
    all_points = []
    for mf in mfs.values():
        params = getattr(mf, "params", []) if not isinstance(mf, dict) else mf.get("params", [])
        mf_type = (getattr(mf, "mf_type", "") if not isinstance(mf, dict) else mf.get("type", "")).lower()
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


def instantiate_mfs(mfs_dict: Dict[str, dict]) -> Dict[str, "MembershipFunction"]:
    """Builds a dict of MembershipFunction objects from config sub-dictionary."""
    return {
        name: MembershipFunction(data["name"], data["type"], data["params"])
        for name, data in mfs_dict.items()
    }


class MembershipFunction:
    """Named membership function wrapper."""

    def __init__(self, name: str, mf_type: str, params: List[float]):
        self.name = str(name)
        self.mf_type = str(mf_type).lower()
        self.params = [float(p) for p in params]

        if self.mf_type not in ("trimf", "trapmf", "gaussmf"):
            raise ValueError(f"Unsupported membership function type: {mf_type}")

    def evaluate(self, x: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        if self.mf_type == "trimf":
            return trimf(x, self.params)
        elif self.mf_type == "trapmf":
            return trapmf(x, self.params)
        elif self.mf_type == "gaussmf":
            return gaussmf(x, self.params)
        raise ValueError(f"Unknown MF type: {self.mf_type}")

    def to_dict(self) -> dict:
        return {"name": self.name, "type": self.mf_type, "params": self.params}

    @classmethod
    def from_dict(cls, data: dict) -> "MembershipFunction":
        return cls(name=data["name"], mf_type=data["type"], params=data["params"])

    def __repr__(self) -> str:
        return f"MembershipFunction(name='{self.name}', type='{self.mf_type}', params={self.params})"
