"""Local economic problem, causal residual reconstruction and certified first correction."""

import warnings

import numpy as np
import cvxpy as cp
from .lfc_model import discretize_zoh
from .reduced_local_prediction import ReducedCumulativePredictor


SOLVER_TOLERANCE = 1e-9


class LocalRegion:
    def __init__(self, spec, area, weights, cfg, mode="learned"):
        for name, value in spec.items():
            setattr(
                self, name, np.asarray(value).copy() if isinstance(value, np.ndarray) else value
            )
        self.h = cfg["experiment"]["sample_seconds"]
        self.n = cfg["experiment"]["prediction_steps"]
        self.nq = cfg["proposed"]["economic_substeps"]
        self.mode = mode
        self.solver_max_iter = cfg["proposed"]["solver_max_iter"]
        self.weights = weights
        self.wind = area.wind_power_gain
        self.predictor = ReducedCumulativePredictor(
            np.zeros((cfg["proposed"]["innovation_memory"], 5)),
            self.scale,
            cfg["proposed"]["ridge_lambda"],
        )
        self.flows = [(np.eye(5), np.zeros((5, 2)))] + [
            discretize_zoh(self.c, self.b, np.zeros((5, 0)), self.h * l / self.nq)[:2]
            for l in range(1, self.nq + 1)
        ]
        self.phi, self.gamma = self.flows[-1]
        self.last_x = np.zeros(5)
        self.last_alpha = np.zeros(2)
        self.last_u = np.zeros(2)
        # Affine sensitivities to corrections, in physical input coordinates.
        z = np.zeros((5, 2 * self.n))
        maps = []
        for j in range(self.n):
            selector = np.zeros((2, 2 * self.n))
            selector[:, 2 * j : 2 * j + 2] = np.eye(2)
            for l, (ph, ga) in enumerate(self.flows):
                if j and l == 0:
                    continue
                maps.append(ph @ z + ga @ selector)
            z = self.phi @ z + self.gamma @ selector
        self.maps = np.array(maps)
        self.quad = np.full(self.n * self.nq + 1, self.h / self.nq)
        self.quad[[0, -1]] *= 0.5
        self.statuses = []
        self.variable = cp.Variable(2 * self.n)
        self.base_parameter = cp.Parameter((len(self.quad), 5))
        self.map_parameters = [cp.Parameter((len(self.quad), 2 * self.n)) for _ in range(5)]
        z = [
            self.base_parameter[:, j] + self.map_parameters[j] @ self.variable for j in range(5)
        ]
        w = self.weights
        objective = cp.sum(
            cp.multiply(
                self.quad,
                w.frequency * cp.square(z[0])
                + w.tie_line * cp.square(z[4])
                + w.thermal_quadratic * cp.square(z[1]),
            )
        )
        self.absolute_scale = cp.Parameter(nonneg=True)
        objective += self.absolute_scale * cp.sum(
            cp.multiply(
                self.quad,
                w.thermal_absolute * cp.abs(z[1])
                + w.wind_absolute * abs(self.wind) * cp.abs(z[3]),
            )
        )
        self.problem = cp.Problem(
            cp.Minimize(objective),
            [cp.sum_squares(self.variable[2 * j : 2 * j + 2]) <= 1 for j in range(self.n)],
        )

    def offset(self, x, forecast):
        z = x.copy()
        points = []
        for j in range(self.n):
            for l, (ph, ga) in enumerate(self.flows):
                if j and l == 0:
                    continue
                points.append(ph @ z + l / self.nq * forecast[j])
            z = self.phi @ z + forecast[j]
        return np.array(points)

    def cost_value(self, y, base, maps):
        z = base + np.einsum("tab,b->ta", maps, y)
        w = self.weights
        rate = (
            w.frequency * z[:, 0] ** 2
            + w.tie_line * z[:, 4] ** 2
            + w.thermal_quadratic * z[:, 1] ** 2
            + w.thermal_absolute * np.abs(z[:, 1])
            + w.constant
            + w.wind_absolute * np.abs(self.wind * z[:, 3])
        )
        return float(self.quad @ rate)

    def observe(self, next_x):
        next_x = np.asarray(next_x)
        if next_x.shape != (5,):
            raise ValueError("Local observation only")
        residual = next_x - self.phi @ self.last_x - self.gamma @ self.last_alpha
        self.predictor.update(residual, self.mode == "learned")
        return dict(
            composite_residual=residual.tolist(),
            forecast_error=self.predictor.last["squared_error"],
            context=self.predictor.context(),
            updates=self.predictor.completed,
        )


class DirectionalRegion(LocalRegion):
    def __init__(self, spec, area, weights, cfg, mode="learned"):
        super().__init__(spec, area, weights, cfg, mode)

        self.first_only = bool(cfg["proposed"].get("local_first_only", False))
        self.radius_form = self.directional_R + self.directional_L @ np.linalg.solve(
            self.directional_H, self.directional_L.T
        )
        if np.any(self.k[1]) or np.any(self.c[3, [0, 1, 2, 4]]) or self.b[3, 0] != 0:
            raise ValueError("Wind residual reduction requires the isolated wind channel")
        self.command_offset = cp.Parameter(2 * self.n)
        self.command_map = cp.Parameter((2 * self.n, 2 * self.n))
        command = self.command_offset + self.command_map @ self.variable
        self.problem = cp.Problem(
            self.problem.objective,
            ([self.problem.constraints[0]] if self.first_only else self.problem.constraints)
            + [command <= np.tile(self.box, self.n), command >= -np.tile(self.box, self.n)],
        )

    def solve(self, x):
        x = np.asarray(x, dtype=float)
        if x.shape != (5,):
            raise ValueError("Local state only")
        H = self.directional_H
        L = self.directional_L
        center = -np.linalg.solve(H, L.T @ x)
        budget = float(x @ self.directional_R @ x)
        rad2 = max(0.0, budget + center @ H @ center)
        rad = np.sqrt(rad2)
        transform = rad * self.directional_transform
        forecast = self.predictor.forecast(self.n)
        base = self.offset(x, forecast)

        def value_of(v):
            return self.cost_value(v, base, self.maps)

        # Scale the objective by the zero-plan cost.
        initial = value_of(np.zeros(2 * self.n))
        selected = initial
        alpha = np.zeros((self.n, 2))
        statuses = []
        accepted = 0
        if rad > 0:
            off = np.tile(center, self.n)
            mapping = np.kron(np.eye(self.n), transform)
            if self.first_only:
                off[2:] = 0.0
                # Future moves have physical box bounds. Use the residual forecast
                # to scale their coordinates when the sampled state is near zero.
                forecast_radii_sq = np.sum((forecast @ self.radius_form) * forecast, axis=1)
                forecast_radius = np.sqrt(max(0.0, float(np.max(forecast_radii_sq))))
                # Limit the disparity of squared coordinate scales in the objective.
                if rad < SOLVER_TOLERANCE**0.25 * forecast_radius:
                    mapping[2:, 2:] = np.kron(
                        np.eye(self.n - 1), forecast_radius * self.directional_transform
                    )
            adjusted = base + np.einsum("tab,b->ta", self.maps, off)
            maps = self.maps @ mapping
            root = np.sqrt(max(initial, 1e-12))
            self.base_parameter.value = adjusted / root
            for j in range(5):
                self.map_parameters[j].value = maps[:, j, :] / root
            self.absolute_scale.value = 1.0 / root
            self.command_offset.value = off
            self.command_map.value = mapping
            self.variable.value = np.linalg.solve(mapping, -off)
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                self.problem.solve(
                    solver="CLARABEL",
                    warm_start=False,
                    max_iter=self.solver_max_iter,
                    tol_gap_abs=SOLVER_TOLERANCE,
                    tol_gap_rel=SOLVER_TOLERANCE,
                    tol_feas=SOLVER_TOLERANCE,
                )
            statuses.append(self.problem.status)
            if (self.problem.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE)
                    and self.variable.value is not None and np.isfinite(self.variable.value).all()):
                candidate = (off + mapping @ self.variable.value).reshape(self.n, 2)
                for j, v in enumerate(candidate):
                    aa = float(v @ H @ v)
                    bb = float(x @ L @ v)
                    cc = budget
                    bound = 1.0
                    if aa > 0 and (not self.first_only or j == 0):
                        # Positive boundary root along the ray from the feasible origin.
                        root_t = (-bb + np.sqrt(max(0.0, bb * bb + aa * cc))) / aa
                        bound = min(bound, root_t)
                    nonzero = np.abs(v) > 0
                    if np.any(nonzero):
                        bound = min(bound, float(np.min(self.box[nonzero] / np.abs(v[nonzero]))))
                    candidate[j] *= max(0.0, bound) * (1 - 1e-10)
                value = value_of(candidate.reshape(-1))
                gaps = (
                    np.einsum("ti,ij,tj->t", candidate, H, candidate)
                    + 2 * candidate @ (L.T @ x)
                    - budget
                )
                cost_tol = SOLVER_TOLERANCE * max(1.0, abs(initial))
                if (np.isfinite(value) and value <= initial + cost_tol
                        and np.max(gaps[:1] if self.first_only else gaps) <= 0
                        and np.all(np.abs(candidate) <= self.box)):
                    alpha = candidate
                    accepted = 1
                    selected = value
        self.last_x = x.copy()
        self.last_alpha = alpha[0].copy()
        self.last_u = self.k @ x + alpha[0]
        ratios = (
            np.einsum("ti,ij,tj->t", alpha - center, H, alpha - center) / rad2
            if rad2
            else np.zeros(self.n)
        )
        record = dict(
            local_constraint_ratio=float(np.max(ratios[:1] if self.first_only else ratios)),
            initial_cost=initial,
            selected_cost=selected,
            statuses=statuses,
            accepted=accepted,
            correction_norm=float(np.linalg.norm(alpha[0])),
            allowance=rad,
            first_quadratic_gap=float(alpha[0] @ H @ alpha[0] + 2 * x @ L @ alpha[0] - budget),
            first_box_ratio=float(np.max(np.abs(alpha[0]) / self.box)),
        )
        return self.last_u.copy(), record
