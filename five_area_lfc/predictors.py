"""Predictor ablations used with the same regional controller."""

import numpy as np
from .reduced_local_prediction import ReducedCumulativePredictor


class PooledPredictor(ReducedCumulativePredictor):
    def __init__(self, history, scale, ridge):
        super().__init__(history, scale, ridge)
        self.g = self.g[:1].copy()
        self.theta = self.theta[:1].copy()

    def activation(self):
        return np.ones(1)


class Persistence:
    def __init__(self, scale):
        self.scale = np.asarray(scale)[ReducedCumulativePredictor.coordinates]
        self.recent = np.zeros(5)
        self.completed = 0
        self.last = None

    def forecast(self, horizon):
        return np.tile(self.recent, (horizon, 1))

    def update(self, residual, learn=True):
        observed = np.asarray(residual)[ReducedCumulativePredictor.coordinates]
        error = (observed - self.recent[ReducedCumulativePredictor.coordinates]) / self.scale
        self.last = {"squared_error": float(error @ error)}
        self.recent[ReducedCumulativePredictor.coordinates] = observed
        self.completed += 1

    def context(self):
        # The shared observation logger requests this field. Persistence has no routing.
        return 0.0
