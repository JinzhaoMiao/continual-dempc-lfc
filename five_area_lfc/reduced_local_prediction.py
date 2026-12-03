"""Four learned residual coordinates, fixed compact cumulative memory."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve


class ReducedCumulativePredictor:
    coordinates = np.array([0, 1, 2, 4])
    energy_regularizer = 1e-8

    def __init__(self, history, scale, ridge=0.1):
        history = np.asarray(history, dtype=float)
        scale = np.asarray(scale, dtype=float)
        if history.ndim != 2 or history.shape[1] != 5 or scale.shape != (5,):
            raise ValueError("Expected five physical coordinates")
        self.scale = scale[self.coordinates].copy()
        self.history = history[:, self.coordinates].copy()
        self.centers = np.linspace(-1.0, 1.0, 5)
        self.spacing = 0.5
        d = self.history.size
        self.g = np.tile(ridge * np.eye(d), (5, 1, 1))
        self.theta = np.zeros((5, d, 4))
        self.context_cross = 0.0
        self.context_energy = 0.0
        self.completed = 0
        self.last = None

    def context(self):
        return self.context_cross / (self.energy_regularizer + self.context_energy)

    def activation(self):
        return np.maximum(1.0 - np.abs(self.context() - self.centers) / self.spacing, 0.0)

    def forecast(self, n):
        history = self.history.copy()
        out = np.zeros((n, 5))
        theta = np.einsum("r,rab->ab", self.activation(), self.theta)
        for j in range(n):
            y = theta.T @ history.reshape(-1)
            out[j, self.coordinates] = self.scale * y
            history[1:] = history[:-1].copy()
            history[0] = y
        return out

    def update(self, w, learn=True):
        w = np.asarray(w, dtype=float)
        if w.shape != (5,) or not np.isfinite(w).all():
            raise ValueError("Local finite residual required")
        y = w[self.coordinates] / self.scale
        v = self.history.reshape(-1).copy()
        rho = self.activation()
        prediction = np.einsum("r,rab->ab", rho, self.theta).T @ v
        self.last = dict(squared_error=float(np.sum((y - prediction) ** 2)), context=self.context())
        previous = self.history[0].copy()
        if learn:
            outer = np.outer(v, v)
            for r in np.flatnonzero(rho):
                weight = rho[r]
                self.g[r] += weight * outer
                gain = cho_solve(cho_factor(self.g[r]), weight * v)
                self.theta[r] += np.outer(gain, y - self.theta[r].T @ v)
            self.completed += 1
        self.history[1:] = self.history[:-1].copy()
        self.history[0] = y
        self.context_cross = 0.9 * self.context_cross + 0.1 * float(previous @ y)
        self.context_energy = 0.9 * self.context_energy + 0.05 * float(previous @ previous + y @ y)
