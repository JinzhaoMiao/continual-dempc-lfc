"""Operating limits and independent ODE cross-checks."""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import block_diag
from .lfc_model import economic_stage_cost


def physical_margins(xx, spec, areas):
    source = spec["area_source_parameters"]
    shares = spec["unit_capacity_shares"]
    frequencies = np.max(np.abs(xx[:, 0::5]), axis=0)
    margins = [
        600 * np.asarray(shares[i])
        - 200 * np.asarray(source["participation"][i])
        - 1000 * frequencies[i] / np.asarray(source["R_Hz_per_pu"][i])
        for i in range(len(areas))
    ]
    return dict(
        minimum_unit_reserve_margin_mw=float(min(np.min(m) for m in margins)),
        minimum_thermal_headroom_mw=float(600 - 1000 * np.max(np.abs(xx[:, 1::5]))),
        minimum_wind_headroom_mw=float(
            50 - 1000 * np.max(np.abs(xx[:, 3::5]) * np.array([a.wind_power_gain for a in areas]))
        ),
    )


def integrate_continuous_interval(a, b, f, areas, weights, x0, held, load, h, dt, controller):
    """Integrate the plant with the continuous input u(t) = K x(t) + correction."""
    k = block_diag(*[node.k for node in controller.nodes])
    correction = np.asarray(held) - k @ x0

    def rhs(t, y):
        x = y[:-1]
        u = k @ x + correction
        return np.r_[
            a @ x + b @ u + f @ (load(t) if callable(load) else load),
            economic_stage_cost(x, areas, weights),
        ]

    grid = np.linspace(0, h, round(h / dt) + 1)
    sol = solve_ivp(
        rhs, (0, h), np.r_[x0, 0.0], rtol=2e-10, atol=2e-13, max_step=dt, dense_output=True
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    yy = sol.sol(grid).T
    states = yy[:, :-1]
    inputs = states @ k.T + correction
    checks = sol.y[:-1].T @ k.T + correction
    violation = max(
        0.0,
        float(np.max(np.abs(checks) - np.tile([0.2, 0.25], len(areas)))),
        float(np.max(np.abs(inputs) - np.tile([0.2, 0.25], len(areas)))),
    )
    return states, inputs, yy[:, -1], [], violation


def integrate_interval(a, b, f, areas, weights, x0, held, load, h, dt):
    """Integrate a baseline interval with its command held at the sampled value."""
    def rhs(t, y):
        x = y[:-1]
        return np.r_[
            a @ x + b @ held + f @ (load(t) if callable(load) else load),
            economic_stage_cost(x, areas, weights),
        ]

    grid = np.linspace(0.0, h, round(h / dt) + 1)
    sol = solve_ivp(
        rhs, (0.0, h), np.r_[x0, 0.0], rtol=2e-10, atol=2e-13, max_step=dt, dense_output=True
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    yy = sol.sol(grid).T
    inputs = np.tile(held, (len(grid), 1))
    peak = max(0.0, float(np.max(np.abs(held) - np.tile([0.2, 0.25], len(areas)))))
    return yy[:, :-1], inputs, yy[:, -1], [], peak
