"""Regular Increasing Monotone (RIM) quantifiers for Quantifier-Guided Closeness."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import numpy as np


class Quantifier(ABC):
    """Abstract base class for a RIM quantifier Q: [0, 1] -> [0, 1]."""

    name: str

    @abstractmethod
    def eval(self, r: np.ndarray) -> np.ndarray:
        """Evaluate Q(r) elementwise for r in [0, 1]."""

    @abstractmethod
    def deriv(self, r: np.ndarray) -> np.ndarray:
        """Evaluate derivative Q'(r) (or subgradient) elementwise."""

    @property
    @abstractmethod
    def orness(self) -> float:
        """Orness = integral_0^1 Q(r) dr."""

    @property
    def andness(self) -> float:
        """Andness = 1 - orness."""
        return 1.0 - self.orness

    @abstractmethod
    def modulus(self, h: np.ndarray) -> np.ndarray:
        """Global modulus of continuity omega_Q(h) = sup_{|x-y|<=h} |Q(x) - Q(y)|."""

    def local_modulus(self, r: np.ndarray, h: np.ndarray) -> np.ndarray:
        """Exact localized upper bound max(|Q(min(1, r+h)) - Q(r)|, |Q(r) - Q(max(0, r-h))|)."""
        r = np.asarray(r, dtype=np.float64)
        h = np.asarray(h, dtype=np.float64)
        q_r = self.eval(r)
        q_hi = self.eval(np.minimum(1.0, r + h))
        q_lo = self.eval(np.maximum(0.0, r - h))
        return np.maximum(np.abs(q_hi - q_r), np.abs(q_r - q_lo))

    @property
    def is_concave(self) -> bool:
        return False

    @property
    def is_convex(self) -> bool:
        return False


@dataclass(frozen=True)
class PowerQuantifier(Quantifier):
    """Power quantifier Q_p(r) = r^p for p > 0.

    - p < 1: concave (or-like, andness < 0.5)
    - p = 1: linear (neutral, andness = 0.5; recovers harmonic/decay closeness)
    - p > 1: convex (and-like, andness > 0.5)
    """

    p: float

    def __post_init__(self) -> None:
        if self.p <= 0:
            raise ValueError(f"Power exponent p must be > 0, got {self.p}")

    @property
    def name(self) -> str:
        if self.p == 1.0:
            return "linear (p=1)"
        return f"r^{self.p:g}"

    def eval(self, r: np.ndarray) -> np.ndarray:
        r_arr = np.clip(np.asarray(r, dtype=np.float64), 0.0, 1.0)
        return np.power(r_arr, self.p)

    def deriv(self, r: np.ndarray) -> np.ndarray:
        r_arr = np.clip(np.asarray(r, dtype=np.float64), 0.0, 1.0)
        if self.p == 1.0:
            return np.ones_like(r_arr)
        if self.p < 1.0:
            with np.errstate(divide="ignore"):
                return self.p * np.power(r_arr, self.p - 1.0)
        return self.p * np.power(r_arr, self.p - 1.0)

    @property
    def orness(self) -> float:
        return 1.0 / (self.p + 1.0)

    def modulus(self, h: np.ndarray) -> np.ndarray:
        h_arr = np.clip(np.asarray(h, dtype=np.float64), 0.0, 1.0)
        if self.p <= 1.0:
            # Concave: supremum attained at x=0, y=h -> h^p
            return np.power(h_arr, self.p)
        # Convex: supremum attained at x=1-h, y=1 -> 1 - (1-h)^p <= p*h
        return 1.0 - np.power(1.0 - h_arr, self.p)

    def lipschitz_bound(self, h: np.ndarray) -> np.ndarray:
        """Standard Lipschitz bound p*h (valid for p >= 1) or h^p (for p < 1)."""
        h_arr = np.clip(np.asarray(h, dtype=np.float64), 0.0, 1.0)
        if self.p >= 1.0:
            return np.minimum(1.0, self.p * h_arr)
        return np.power(h_arr, self.p)

    @property
    def is_concave(self) -> bool:
        return self.p <= 1.0

    @property
    def is_convex(self) -> bool:
        return self.p >= 1.0


@dataclass(frozen=True)
class ExponentialQuantifier(Quantifier):
    """Smooth exponential quantifier Q_c(r) = (exp(c*r) - 1) / (exp(c) - 1).

    Bounded positive derivative everywhere on [0, 1].
    - c < 0: concave (or-like)
    - c = 0: linear
    - c > 0: convex (and-like)
    """

    c: float

    @property
    def name(self) -> str:
        return f"exp({self.c:g})"

    def eval(self, r: np.ndarray) -> np.ndarray:
        r_arr = np.clip(np.asarray(r, dtype=np.float64), 0.0, 1.0)
        if abs(self.c) < 1e-12:
            return r_arr.copy()
        return np.expm1(self.c * r_arr) / np.expm1(self.c)

    def deriv(self, r: np.ndarray) -> np.ndarray:
        r_arr = np.clip(np.asarray(r, dtype=np.float64), 0.0, 1.0)
        if abs(self.c) < 1e-12:
            return np.ones_like(r_arr)
        return (self.c * np.exp(self.c * r_arr)) / np.expm1(self.c)

    @property
    def orness(self) -> float:
        if abs(self.c) < 1e-12:
            return 0.5
        return (np.expm1(self.c) / self.c - 1.0) / np.expm1(self.c)

    def modulus(self, h: np.ndarray) -> np.ndarray:
        h_arr = np.clip(np.asarray(h, dtype=np.float64), 0.0, 1.0)
        if abs(self.c) < 1e-12:
            return h_arr.copy()
        if self.c < 0:
            # Concave: max jump at r=0
            return self.eval(h_arr)
        # Convex: max jump at r=1-h
        return 1.0 - self.eval(1.0 - h_arr)

    @property
    def is_concave(self) -> bool:
        return self.c <= 0.0

    @property
    def is_convex(self) -> bool:
        return self.c >= 0.0


@dataclass(frozen=True)
class PiecewiseLinearQuantifier(Quantifier):
    """Yager's piecewise linear RIM quantifier Q_{a,b}(r) = clip((r - a)/(b - a), 0, 1)."""

    a: float = 0.3
    b: float = 0.8
    label: str | None = None

    def __post_init__(self) -> None:
        if not (0.0 <= self.a < self.b <= 1.0):
            raise ValueError(f"Require 0 <= a < b <= 1, got a={self.a}, b={self.b}")

    @property
    def name(self) -> str:
        if self.label is not None:
            return self.label
        return f"yager({self.a:g},{self.b:g})"

    def eval(self, r: np.ndarray) -> np.ndarray:
        r_arr = np.asarray(r, dtype=np.float64)
        return np.clip((r_arr - self.a) / (self.b - self.a), 0.0, 1.0)

    def deriv(self, r: np.ndarray) -> np.ndarray:
        r_arr = np.asarray(r, dtype=np.float64)
        slope = 1.0 / (self.b - self.a)
        return np.where((r_arr >= self.a) & (r_arr <= self.b), slope, 0.0)

    @property
    def orness(self) -> float:
        return 1.0 - 0.5 * (self.a + self.b)

    def modulus(self, h: np.ndarray) -> np.ndarray:
        h_arr = np.clip(np.asarray(h, dtype=np.float64), 0.0, 1.0)
        return np.minimum(1.0, h_arr / (self.b - self.a))

    @property
    def is_concave(self) -> bool:
        return self.a == 0.0

    @property
    def is_convex(self) -> bool:
        return self.b == 1.0


@dataclass(frozen=True)
class StepQuantifier(Quantifier):
    """Step / quantile quantifier Q_alpha(r) = 1[r >= alpha]."""

    alpha: float = 0.5

    def __post_init__(self) -> None:
        if not (0.0 < self.alpha <= 1.0):
            raise ValueError(f"Require 0 < alpha <= 1, got {self.alpha}")

    @property
    def name(self) -> str:
        return f"step({self.alpha:g})"

    def eval(self, r: np.ndarray) -> np.ndarray:
        r_arr = np.asarray(r, dtype=np.float64)
        return (r_arr >= self.alpha).astype(np.float64)

    def deriv(self, r: np.ndarray) -> np.ndarray:
        return np.zeros_like(np.asarray(r, dtype=np.float64))

    @property
    def orness(self) -> float:
        return 1.0 - self.alpha

    def modulus(self, h: np.ndarray) -> np.ndarray:
        h_arr = np.asarray(h, dtype=np.float64)
        return np.where(h_arr > 0.0, 1.0, 0.0)


def standard_power_quantifiers() -> list[PowerQuantifier]:
    """Canonical sweep of power quantifiers spanning orness ~0.91 to andness ~0.86."""
    return [PowerQuantifier(p) for p in (0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)]


def full_quantifier_suite() -> list[Quantifier]:
    """Full suite including power, smooth exponential, Yager 'most', and median step."""
    return [
        *standard_power_quantifiers(),
        ExponentialQuantifier(-3.0),
        ExponentialQuantifier(3.0),
        PiecewiseLinearQuantifier(0.3, 0.8, label="yager_most"),
        StepQuantifier(0.5),
    ]
