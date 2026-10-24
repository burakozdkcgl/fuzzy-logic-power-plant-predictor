"""Fuzzy membership functions (Triangular, Trapezoidal, Gaussian)."""

from typing import List, Union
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

    # Left slope
    if b > a:
        left = (a <= x_arr) & (x_arr < b)
        y[left] = (x_arr[left] - a) / (b - a)
    else:
        y[x_arr <= b] = 1.0

    # Plateau
    plateau = (b <= x_arr) & (x_arr <= c)
    y[plateau] = 1.0

    # Right slope
    if d > c:
        right = (c < x_arr) & (x_arr <= d)
        y[right] = (d - x_arr[right]) / (d - c)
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
