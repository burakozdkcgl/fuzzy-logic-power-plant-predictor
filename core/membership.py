"""
BIM466 Fuzzy Logic - Membership Functions
Supports Triangular, Trapezoidal, and Gaussian membership functions.
Both scalar and vectorized (NumPy array) inputs are supported.
"""

from typing import List, Union
import numpy as np


def trimf(x: Union[float, np.ndarray], params: List[float]) -> Union[float, np.ndarray]:
    """
    Triangular membership function.
    params: [a, b, c] where a <= b <= c
    """
    a, b, c = params
    x_arr = np.asarray(x, dtype=float)
    y = np.zeros_like(x_arr)

    # Left slope
    if b > a:
        left_mask = (a <= x_arr) & (x_arr <= b)
        y[left_mask] = (x_arr[left_mask] - a) / (b - a)
    else:
        y[x_arr == b] = 1.0

    # Right slope
    if c > b:
        right_mask = (b <= x_arr) & (x_arr <= c)
        y[right_mask] = (c - x_arr[right_mask]) / (c - b)
    else:
        y[x_arr == b] = 1.0

    # Peak
    y[x_arr == b] = 1.0

    if np.isscalar(x):
        return float(y.item())
    return y


def trapmf(x: Union[float, np.ndarray], params: List[float]) -> Union[float, np.ndarray]:
    """
    Trapezoidal membership function.
    params: [a, b, c, d] where a <= b <= c <= d
    """
    a, b, c, d = params
    x_arr = np.asarray(x, dtype=float)
    y = np.zeros_like(x_arr)

    # Left slope
    if b > a:
        left_mask = (a <= x_arr) & (x_arr < b)
        y[left_mask] = (x_arr[left_mask] - a) / (b - a)
    elif b == a:
        y[x_arr <= a] = 1.0

    # Plateau
    plateau_mask = (b <= x_arr) & (x_arr <= c)
    y[plateau_mask] = 1.0

    # Right slope
    if d > c:
        right_mask = (c < x_arr) & (x_arr <= d)
        y[right_mask] = (d - x_arr[right_mask]) / (d - c)
    elif d == c:
        y[x_arr >= d] = 1.0

    if np.isscalar(x):
        return float(y.item())
    return y


def gaussmf(x: Union[float, np.ndarray], params: List[float]) -> Union[float, np.ndarray]:
    """
    Gaussian membership function.
    params: [mean, sigma]
    """
    mean, sigma = params
    if sigma <= 0:
        raise ValueError(f"Gaussian sigma must be positive, got {sigma}")
    x_arr = np.asarray(x, dtype=float)
    y = np.exp(-0.5 * ((x_arr - mean) / sigma) ** 2)
    if np.isscalar(x):
        return float(y.item())
    return y


class MembershipFunction:
    """Wrapper class for a named fuzzy membership function."""

    def __init__(self, name: str, mf_type: str, params: List[float]):
        self.name = name
        self.mf_type = mf_type.lower()
        self.params = [float(p) for p in params]

        if self.mf_type not in ["trimf", "trapmf", "gaussmf"]:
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
        return {
            "name": self.name,
            "type": self.mf_type,
            "params": self.params,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "MembershipFunction":
        return cls(name=data["name"], mf_type=data["type"], params=data["params"])

    def __repr__(self) -> str:
        return f"MembershipFunction(name='{self.name}', type='{self.mf_type}', params={self.params})"
