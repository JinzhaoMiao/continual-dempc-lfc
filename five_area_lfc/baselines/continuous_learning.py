"""Frozen encoder/predictor inference and stochastic transformation optimization."""

from pathlib import Path
from copy import deepcopy
import numpy as np

SCALE = np.array([0.2, 0.2, 0.2, 0.5, 0.2])
UCAP = np.array([0.2, 0.25])


def forward(layers, x):
    for name, w, b in layers:
        if name == "Linear":
            x = x @ w.T + b
        elif name == "Tanh":
            x = np.tanh(x)
        else:
            x = np.where(x >= 0, x, 0.01 * x)
    return x


def sta(fun, start, rng, settings):
    dim = len(start)
    best = np.clip(start, -1, 1)
    # The published rotation divides by norm(x); exactly zero is undefined and
    # is also absorbing for expansion/axesion. Initialize it inside the range.
    if np.linalg.norm(best) < 1e-12:
        best = rng.uniform(-0.01, 0.01, dim)
    value = float(fun(best[None])[0])
    count = 1
    se = settings["search_enforcement"]
    alpha = settings["alpha_max"]
    pool = rng.uniform(-1.0, 1.0, (se, dim))
    pool = np.vstack([best, pool])
    values = fun(pool)
    count += len(pool)
    at = int(np.argmin(values))
    best = pool[at].copy()
    value = float(values[at])
    for iteration in range(settings["iterations"]):
        if alpha < settings["alpha_min"]:
            alpha = settings["alpha_max"]
        for operator in ("expansion", "rotation", "axesion"):
            old = best.copy()
            if operator == "expansion":
                candidates = best + settings["gamma"] * rng.normal(size=(se, dim)) * best
            elif operator == "rotation":
                rotation = rng.uniform(-1, 1, (se, dim, dim))
                candidates = best + alpha / (dim * max(np.linalg.norm(best), 1e-15)) * np.einsum(
                    "bij,j->bi", rotation, best
                )
            else:
                perturb = np.zeros((se, dim))
                idx = rng.integers(dim, size=se)
                perturb[np.arange(se), idx] = rng.normal(size=se) * best[idx]
                candidates = best + settings["delta"] * perturb
            candidates = np.clip(candidates, -1, 1)
            values = fun(candidates)
            count += se
            at = int(np.argmin(values))
            if values[at] < value:
                best = candidates[at].copy()
                value = float(values[at])
                direction = best - old
                translated = np.clip(
                    best
                    + settings["beta"]
                    * rng.uniform(size=(se, 1))
                    * direction
                    / max(np.linalg.norm(direction), 1e-15),
                    -1,
                    1,
                )
                values = fun(translated)
                count += se
                at = int(np.argmin(values))
                if values[at] < value:
                    best = translated[at].copy()
                    value = float(values[at])
        alpha /= settings["fc"]
    return best, value, count


class HanController:
    def __init__(self, areas, ties, cfg, options):
        self.n = options["prediction_steps"]
        self.nc = options["control_steps"]
        if type(self.n) is not int or self.n < 2:
            raise ValueError("CL-MPC prediction_steps must be an integer of at least 2 for the three-sample update.")
        if type(self.nc) is not int or not 1 <= self.nc <= self.n:
            raise ValueError("CL-MPC control_steps must be an integer between 1 and prediction_steps.")
        if not (np.array_equal(options["normalization_state"], SCALE)
                and np.array_equal(options["normalization_input"], UCAP)):
            raise ValueError("CL-MPC normalization must match the supplied trained weights.")
        self.options = deepcopy(options)
        self.areas = areas
        self.rng = np.random.default_rng(options["optimizer_seed"])
        self.models = []
        with np.load(
            Path(__file__).resolve().parents[2] / "data" / "cl_mpc_weights.npz", allow_pickle=False
        ) as archive:
            for area in range(5):
                layers = []
                for index, activation in enumerate(options["inference_layers"]):
                    if activation == "Linear":
                        layers.append(
                            (
                                activation,
                                archive[f"area{area}_w{index}"],
                                archive[f"area{area}_b{index}"],
                            )
                        )
                    else:
                        layers.append((activation, None, None))
                self.models.append(layers)
        self.raw = np.zeros((5, 3, 5))
        self.history = self.raw.copy()
        self.previous = np.zeros((5, 2))
        self.first = True
        self.plans = np.zeros((len(areas), self.nc, 2))
        self.q = np.asarray(options["tracking_q"])
        self.r = np.asarray(options["increment_r"])
        self.output_caps = np.array(
            [
                [f, 0.6, np.inf, 50 / (1000 * a.wind_power_gain), np.inf]
                for f, a in zip([0.432, 0.448, 0.432, 0.432, 0.432], areas)
            ]
        )
        margins = np.asarray(
            options.get("output_residual_margin_by_area", np.zeros((5, 5))), dtype=float
        )
        self.output_caps -= margins
        if np.any(self.output_caps <= 0):
            raise ValueError("Historical prediction margin leaves no output set")
        self.certificate = dict(
            kind="Pretrained autoencoder and predictor with STA control",
            extra_training_seconds=options["campaigns"] * options["campaign_samples"] * 0.5,
            nominal_output_caps=[
                [float(v) if np.isfinite(v) else None for v in row] for row in self.output_caps
            ],
            empirical_prediction_margins=margins.tolist(),
            terminal_constraint="Squared terminal-state penalty of 1e6 in the finite STA search",
            information="Each controller uses its local state and input histories during evaluation.",
            model_parameters_updated=False,
        )
        self.last_predictions = None
        self.trigger_count = np.zeros(5, dtype=int)

    def rollout(self, area, plans):
        count = len(plans)
        hist = np.broadcast_to(self.history[area] / SCALE, (count, 3, 5)).copy()
        prev = np.broadcast_to(self.previous[area] / UCAP, (count, 2)).copy()
        predicted = []
        for j in range(self.n + 1):
            u = plans[:, min(j, self.nc - 1)]
            features = np.concatenate([hist.reshape(count, -1), u, prev], axis=1)
            y = forward(self.models[area], features)
            predicted.append(y * SCALE)
            hist = np.concatenate([y[:, None, :], hist[:, :2]], axis=1)
            prev = u
        return np.stack(predicted, axis=1)

    def objective(self, area, flat, details=False):
        plans = flat.reshape(-1, self.nc, 2)
        u = plans * UCAP
        pred = self.rollout(area, plans)
        delta = np.diff(
            np.concatenate([np.broadcast_to(self.previous[area], (len(u), 1, 2)), u], axis=1),
            axis=1,
        )
        tracking = np.sum(pred[:, : self.n] ** 2 * self.q, axis=(1, 2)) + np.sum(
            delta**2 * self.r, axis=(1, 2)
        )
        violation = np.maximum(0, abs(pred) - self.output_caps[area])
        du = np.maximum(0, abs(delta) - self.options["increment_bounds"])
        terminal = np.sum(pred[:, -1] ** 2, axis=1)
        penalty = self.options["constraint_penalty"] * (
            np.sum(violation**2, axis=(1, 2)) + np.sum(du**2, axis=(1, 2)) + terminal
        )
        if details:
            return pred, dict(
                tracking_objective=float(tracking[0]),
                penalized_objective=float((tracking + penalty)[0]),
                predicted_output_excess=float(np.max(violation[0])),
                terminal_max_abs=float(np.max(abs(pred[0, -1]))),
                increment_excess=float(np.max(du[0])),
            )
        return tracking + penalty

    def solve(self, x):
        if self.first:
            self.raw = np.repeat(x.reshape(5, 1, 5), 3, axis=1)
            self.history = self.raw.copy()
            self.first = False
        logs = []
        u = []
        predictions = []
        for area in range(5):
            start = np.vstack([self.plans[area, 1:], self.plans[area, -1:]]).ravel()
            best, value, count = sta(
                lambda z: self.objective(area, z), start, self.rng, self.options["sta"]
            )
            self.plans[area] = best.reshape(self.nc, 2)
            pred, log = self.objective(area, best[None], True)
            predictions.append(pred[0])
            u.append(self.plans[area, 0] * UCAP)
            log.update(
                area=area,
                status="finite_STA_penalty_search",
                candidate_evaluations=count,
            )
            logs.append(log)
        self.last_predictions = np.asarray(predictions)
        self.previous = np.asarray(u)
        return self.previous.ravel(), dict(regions=logs)

    def observe(self, next_x):
        corrected = self.history.copy()
        triggers = []
        # Correction is applied to the next network-input history, after the current action.
        for area in range(5):
            raw = self.raw[area]
            forecast = self.last_predictions[area]
            threshold = np.max(abs(np.diff(raw, axis=0)), axis=0)
            error = forecast[:3] - raw[::-1]
            # All adjacent pairs in the m=3 window, corresponding to j=2,...,m.
            # The latest qualifying j replaces the correction for that component.
            for j in range(2, 4):
                hit = (error[j - 2] > threshold) & (error[j - 1] > threshold)
                if np.any(hit):
                    increment = np.mean(abs(forecast[j - 1] - raw[: 4 - j]), axis=0)
                    for component in np.flatnonzero(hit):
                        corrected[area, 1:, component] = raw[1:, component] + increment[component]
                    self.trigger_count[area] += 1
                    triggers.append(
                        dict(
                            area=area,
                            j=j,
                            components=np.flatnonzero(hit).tolist(),
                            increment=increment.tolist(),
                        )
                    )
        self.raw = np.concatenate([next_x.reshape(5, 1, 5), self.raw[:, :2]], axis=1)
        self.history = np.concatenate([next_x.reshape(5, 1, 5), corrected[:, :2]], axis=1)
        error = next_x.reshape(5, 5) - self.last_predictions[:, 0]
        return dict(
            correction_triggers=triggers,
            one_step_prediction_error=error.tolist(),
        )
