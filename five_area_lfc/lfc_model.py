"""Parameterized LFC plant from Ma et al. (2025), Eqs. (1)-(5).

The coefficient wind_power_gain is X_3 * omega_opt, so
delta_Pw = wind_power_gain * delta_iqr.
State: [delta_f, delta_Pm, delta_Pv, delta_iqr, delta_Ptie] per area.
Inputs: [delta_Pref, delta_Vqr] per area; disturbance: delta_PL per area.
"""

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm


@dataclass(frozen=True)
class AreaParameters:
    inertia: float
    damping: float
    turbine_time: float
    governor_time: float
    droop: float
    wind_time: float
    wind_input_gain: float
    wind_power_gain: float

    def __post_init__(self):
        values = np.asarray(list(vars(self).values()), dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Physical parameters must be finite.")
        positive = (self.inertia, self.turbine_time, self.governor_time, self.droop, self.wind_time)
        if min(positive) <= 0 or self.damping < 0:
            raise ValueError(
                "Time constants, inertia and droop must be positive; damping nonnegative."
            )


@dataclass(frozen=True)
class EconomicWeights:
    frequency: float
    tie_line: float
    thermal_quadratic: float
    thermal_absolute: float
    constant: float
    wind_absolute: float

    def __post_init__(self):
        values = np.asarray(list(vars(self).values()), dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Economic weights must be finite.")
        if (values < 0).any():
            raise ValueError("Economic weights must be nonnegative.")


def continuous_matrices(
    areas: Sequence[AreaParameters], tie_coefficients: NDArray
) -> tuple[NDArray, NDArray, NDArray]:
    """Assemble A, B, F from the differential equations, including coupling.

    tie_coefficients[i,j] is T_ij, nonnegative with zero diagonal.
    The matrix uses the supplied directional coefficients. Conservation of the
    unweighted sum of tie-line states requires a common power base and symmetric T_ij.
    """
    n = len(areas)
    if n == 0:
        raise ValueError("At least one area is required.")
    ties = np.asarray(tie_coefficients, dtype=float)
    if ties.shape != (n, n) or not np.isfinite(ties).all():
        raise ValueError("Tie coefficients must be a finite n by n matrix.")
    if np.any(ties < 0) or np.any(np.diag(ties) != 0):
        raise ValueError("Tie coefficients must be nonnegative, with zero diagonal.")
    a = np.zeros((5 * n, 5 * n))
    b = np.zeros((5 * n, 2 * n))
    f = np.zeros((5 * n, n))
    for i, p in enumerate(areas):
        s = 5 * i
        a[s, s : s + 5] = [
            -p.damping / p.inertia,
            1 / p.inertia,
            0,
            p.wind_power_gain / p.inertia,
            -1 / p.inertia,
        ]
        a[s + 1, s + 1 : s + 3] = [-1 / p.turbine_time, 1 / p.turbine_time]
        a[s + 2, s] = -1 / (p.governor_time * p.droop)
        a[s + 2, s + 2] = -1 / p.governor_time
        a[s + 3, s + 3] = -1 / p.wind_time
        b[s + 2, 2 * i] = 1 / p.governor_time
        b[s + 3, 2 * i + 1] = p.wind_input_gain / p.wind_time
        f[s, i] = -1 / p.inertia
        a[s + 4, s] = 2 * np.pi * ties[i].sum()
        for j in range(n):
            if j != i:
                a[s + 4, 5 * j] = -2 * np.pi * ties[i, j]
    return a, b, f


def discretize_zoh(
    a: NDArray, b: NDArray, f: NDArray, sample_seconds: float
) -> tuple[NDArray, NDArray, NDArray]:
    """Exact sampled transition for input and load held constant over each step."""
    a, b, f = (np.asarray(m, dtype=float) for m in (a, b, f))
    if a.ndim != 2 or a.shape[0] == 0 or a.shape[0] != a.shape[1]:
        raise ValueError("A must be a nonempty square matrix.")
    n = a.shape[0]
    if b.ndim != 2 or f.ndim != 2 or b.shape[0] != n or f.shape[0] != n:
        raise ValueError("B and F must have the same state dimension as A.")
    if not all(np.isfinite(m).all() for m in (a, b, f)):
        raise ValueError("Transition matrices must be finite.")
    if not np.isfinite(sample_seconds) or sample_seconds <= 0:
        raise ValueError("Sampling time must be finite and positive.")
    m, q = b.shape[1], f.shape[1]
    lifted = np.zeros((n + m + q, n + m + q))
    lifted[:n, :n] = a
    lifted[:n, n : n + m] = b
    lifted[:n, n + m :] = f
    transition = expm(lifted * sample_seconds)
    return transition[:n, :n], transition[:n, n : n + m], transition[:n, n + m :]


def input_bounds(area_count: int) -> tuple[NDArray, NDArray]:
    """Per-unit input limits specified with Eq. (6) of Ma et al. (2025)."""
    if not isinstance(area_count, (int, np.integer)) or area_count < 1:
        raise ValueError("A positive integer area count is required.")
    return (np.tile([-0.2, -0.25], area_count), np.tile([0.2, 0.25], area_count))


def economic_stage_cost(
    state: NDArray, areas: Sequence[AreaParameters], weights: EconomicWeights
) -> float:
    """Sum the regional economic cost rates from Eq. (8) of Ma et al. (2025)."""
    x = np.asarray(state, dtype=float)
    if not areas or x.shape != (5 * len(areas),) or not np.isfinite(x).all():
        raise ValueError("One finite five-state vector per area is required.")
    rows = x.reshape(-1, 5)
    frequency, pm, _, iqr, tie = rows.T
    pw = np.array([p.wind_power_gain for p in areas]) * iqr
    value = (
        weights.frequency * frequency**2
        + weights.tie_line * tie**2
        + weights.thermal_quadratic * pm**2
        + weights.thermal_absolute * np.abs(pm)
        + weights.constant
        + weights.wind_absolute * np.abs(pw)
    )
    return float(value.sum())
