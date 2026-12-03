"""Exact trajectories about the shared revisit state and local memory initialization."""

import hashlib

import numpy as np
from scipy.linalg import expm
from .experiment import DATA, check_power_base, predictor_settings, read
from .reduced_local_prediction import ReducedCumulativePredictor


def read_prefix(path=None):
    if path is None:
        state = np.load(DATA / "revisit_initial_state.npy", allow_pickle=False)
        with np.load(DATA / "revisit_observations.npz", allow_pickle=False) as archive:
            history = archive["prefix"]
    else:
        with np.load(path, allow_pickle=False) as archive:
            state, history = archive["initial_state"], archive["prefix"]
    if (state.shape != (25,) or history.shape != (1560, 5, 5)
            or not np.isfinite(state).all() or not np.isfinite(history).all()):
        raise ValueError("Expected a finite five-area state and 1560 prefix observations")
    return state, history


def revisit_predictor_settings(cfg, scales, prefix):
    """Identify the fitted predictor and the ordered observations used to initialize it."""
    return {
        **predictor_settings(cfg, scales),
        "prefix_sha256": hashlib.sha256(np.ascontiguousarray(prefix, dtype="<f8")).hexdigest(),
    }


class Flow:
    def __init__(self, dynamics, inputs, h, dt):
        n, m = inputs.shape
        augmented = np.zeros((n + m, n + m))
        augmented[:n, :n], augmented[:n, n:] = dynamics, inputs
        step = expm(dt * augmented)
        self.substeps = round(h / dt)
        assert abs(self.substeps * dt - h) < 1e-12
        flow = np.eye(n + m)
        samples = [flow[:n].copy()]
        for _ in range(self.substeps):
            flow = step @ flow
            samples.append(flow[:n].copy())
        self.matrices = np.asarray(samples)
        np.testing.assert_allclose(flow, expm(h * augmented), atol=1e-12, rtol=1e-12)

    def path(self, initial, correction):
        return self.matrices @ np.r_[initial, correction]


class PulseSchedule:
    def __init__(self, config, name):
        profile = read("load_profiles.json")["profiles"][config["source_profile"]]
        self.base_mw = profile["power_base_MW"]
        check_power_base(self.base_mw)
        self.times = np.asarray(profile["knot_times_s"])
        mw = np.array(profile["area_loads_MW"])
        assert config["region"] == 1 and not np.any(mw[:, 1:])
        self.pulse = mw[:, 0] / self.base_mw
        # Drop the final plateau endpoint only. Interpolation beyond the last retained knot is zero.
        end_zero = np.flatnonzero(self.pulse)[-1] + 1
        self.times, self.pulse = self.times[: end_zero + 1], self.pulse[: end_zero + 1]
        gaps = (
            [config["regular_gap_s"]] * (config["pulses"] - 1)
            if name == "regular"
            else config["onset_intervals_s"][name]
        )
        self.starts = np.r_[0, np.cumsum(gaps)]
        assert (
            len(self.starts) == config["pulses"]
            and self.starts[-1] + config["tail_s"] == config["duration_s"]
        )
        assert not self.pulse[0] and not self.pulse[-1] and self.times[-1] <= min(gaps)
        assert max(abs(self.pulse)) <= 0.148 + 1e-12

    def load(self, t):
        t = np.asarray(t)
        event = np.searchsorted(self.starts, t, side="right") - 1
        return np.interp(
            t - self.starts[np.maximum(event, 0)], self.times, self.pulse, left=0.0, right=0.0
        )


class PulsePlant:
    """Exact continuous-feedback flow with constant correction and piecewise affine forcing."""

    def __init__(self, rep, schedule):
        self.rep = rep
        self.schedule = schedule
        ticks = schedule.times / rep.dt
        np.testing.assert_allclose(ticks, np.rint(ticks), atol=1e-9, rtol=0)
        np.testing.assert_allclose(
            schedule.starts / rep.h, np.rint(schedule.starts / rep.h), atol=1e-9, rtol=0
        )
        aug = np.zeros((27, 27))
        aug[:25, :25], aug[:25, 25], aug[25, 26] = rep.ac, rep.f[:, 0], 1.0
        step = expm(rep.dt * aug)
        self.pulse_blocks = []
        for block in range(int(np.ceil(schedule.times[-1] / rep.h))):
            time = block * rep.h + np.arange(rep.stride + 1) * rep.dt
            w = np.interp(time, schedule.times, schedule.pulse, right=0.0)
            drive = w[:-1, None] * step[:25, 25] + np.diff(w)[:, None] * (step[:25, 26] / rep.dt)
            field = np.zeros((rep.stride + 1, 25))
            for j, term in enumerate(drive):
                field[j + 1] = step[:25, :25] @ field[j] + term
            self.pulse_blocks.append(field)

    def interval(self, k, x, alpha):
        rep = self.rep
        t = k * rep.h
        i = np.searchsorted(self.schedule.starts, t, side="right") - 1
        block = round((t - self.schedule.starts[i]) / rep.h)
        dense = rep.flow.path(x, alpha)
        if block < len(self.pulse_blocks):
            dense += self.pulse_blocks[block]
        return dense


def seed_model(node, observations, first_b, variant):
    if variant not in ("both", "only_B"):
        raise ValueError("Expected both or only_B history.")
    model = node.predictor
    gram = model.g.copy()
    cross = np.zeros_like(model.theta)
    all_gram, all_cross = gram.copy(), cross.copy()
    for k, residual in enumerate(observations):
        v = model.history.ravel()
        weight = model.activation()[:, None, None]
        g = weight * np.outer(v, v)
        b = weight * np.outer(v, residual[ReducedCumulativePredictor.coordinates] / model.scale)
        all_gram += g
        all_cross += b
        if variant == "both" or k >= first_b:
            gram += g
            cross += b
        model.update(residual)
    np.testing.assert_allclose(model.g, all_gram, atol=1e-10)
    np.testing.assert_allclose(
        model.theta, np.linalg.solve(all_gram, all_cross), atol=1e-9, rtol=1e-8
    )
    if variant != "both":
        model.g = gram
        model.theta = np.linalg.solve(gram, cross)
