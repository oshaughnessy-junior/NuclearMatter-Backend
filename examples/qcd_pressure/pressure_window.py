"""Strong-sector pressure bounds at mu_Q = mu_S = 0, arXiv:2612.33592v1."""

from dataclasses import dataclass
from math import isfinite
from typing import Iterable


@dataclass(frozen=True)
class State:
    """T and full mu_B in MeV, densities in fm^-3, pressure in MeV fm^-3."""

    temperature: float
    mu_b: float
    entropy_density: float
    baryon_density: float
    pressure: float

    def __post_init__(self):
        if not all(isfinite(value) for value in vars(self).values()):
            raise ValueError("Non-finite thermodynamic input")
        if min(self.temperature, self.mu_b, self.entropy_density, self.baryon_density) < 0:
            raise ValueError("Only nonnegative T, mu_B, s and n_B are supported")
        if not 0 < self.enthalpy < float("inf"):
            raise ValueError("Bounds require finite positive enthalpy density")

    @property
    def enthalpy(self) -> float:
        return self.entropy_density * self.temperature + self.baryon_density * self.mu_b


def _increment(anchor: State, target: State) -> float:
    """Eq. (1) minus anchor pressure, with the difference of squares factored."""
    shift = (
        anchor.entropy_density * (target.temperature - anchor.temperature)
        + anchor.baryon_density * (target.mu_b - anchor.mu_b)
    )
    result = shift * (1 + shift / (2 * anchor.enthalpy))
    if not isfinite(result):
        raise ValueError("Non-finite pressure increment")
    return result


def pressure_window(target: State, boundary: Iterable[State]) -> tuple[float, float]:
    """Intersect bounds within one realization. Lower > upper means an empty window."""
    lower, upper = -float("inf"), float("inf")
    for anchor in boundary:
        lower = max(lower, anchor.pressure + _increment(anchor, target))
        upper = min(upper, anchor.pressure - _increment(target, anchor))
    if not isfinite(lower) or not isfinite(upper):
        raise ValueError("A nonempty boundary with finite bounds is required")
    return lower, upper
