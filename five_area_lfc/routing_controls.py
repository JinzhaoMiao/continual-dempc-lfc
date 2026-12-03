"""Capacity-matched history allocation controls for the frozen five-area predictor."""

import numpy as np
from .reduced_local_prediction import ReducedCumulativePredictor


METHODS = ("full", "magnitude")


class AllocationControl(ReducedCumulativePredictor):
    def __init__(self, history, scale, ridge, warmup_steps):
        super().__init__(history, scale, ridge)
        self.warmup_remaining = warmup_steps
        self.amplitude_cross = 0.0

    def context(self):
        if self.warmup_remaining > 0:
            return super().context()
        return self.amplitude_cross / (self.energy_regularizer + self.context_energy)

    def update(self, w, learn=True):
        previous_norm = np.linalg.norm(self.history[0])
        current_norm = np.linalg.norm(np.asarray(w)[self.coordinates] / self.scale)
        super().update(w, learn)
        # Each observation counts toward warm-up, even when regression updates are disabled.
        self.warmup_remaining = max(0, self.warmup_remaining - 1)
        self.amplitude_cross = 0.9 * self.amplitude_cross + 0.1 * previous_norm * current_norm


def make_routing_predictor(method, cfg, scale):
    p = cfg["proposed"]
    args = (np.zeros((p["innovation_memory"], 5)), scale, p["ridge_lambda"])
    if method == "full":
        return ReducedCumulativePredictor(*args)
    if method not in METHODS:
        raise ValueError(f"Unknown allocation rule: {method}")
    return AllocationControl(*args, cfg["experiment"]["prediction_steps"] + 1)
