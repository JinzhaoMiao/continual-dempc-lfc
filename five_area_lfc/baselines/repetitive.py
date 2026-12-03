"""Disturbance observer and fixed thermal/wind allocation."""

import numpy as np
from scipy.linalg import solve_discrete_are
from scipy.signal import ss2tf
from ..lfc_model import continuous_matrices, discretize_zoh


class WangObserver:
    def observe(self, x):
        self.kstep += 1
        for i, node in enumerate(self.nodes):
            xx, u, tilde = node["last"]
            enext = x[5 * i] + self.opt["tie_output_weight"] * x[5 * i + 4]
            cb = node["bm"][0]
            res = enext - node["am"][0] @ xx - cb * u
            node["p"] = node["Ad"] @ node["p"] + node["L"] * (res - cb * node["p"][0])
            node["residuals"].append(float(res / cb))
            node["y"] = np.r_[enext, node["y"][:-1]]
            node["utilde"] = np.r_[tilde, node["utilde"][:-1]]
            if self.kstep == 120:
                signal = np.asarray(node["residuals"])
                spectrum = abs(np.fft.rfft(signal - signal.mean()))
                freq = np.fft.rfftfreq(len(signal), 0.5)
                spectrum[0] = 0
                # A low-order internal model, selected from measured spectral peaks only.
                indices = np.argsort(spectrum[1:-1])[-self.opt["harmonics"] :] + 1
                frequencies = sorted(freq[indices])
                poly = np.array([1.0, -1.0])
                for hz in frequencies:
                    poly = np.convolve(poly, [1.0, -2 * np.cos(2 * np.pi * hz * 0.5), 1.0])
                n = len(poly) - 1
                ad = np.zeros((n, n))
                ad[0] = -poly[1:]
                ad[1:, :-1] = np.eye(n - 1)
                cd = np.zeros((1, n))
                cd[0, 0] = cb
                # Dual DARE implements the original stable observer design.
                rr = self.opt["observer_r"]
                radius = self.opt["observer_radius"]
                pp = solve_discrete_are(ad.T / radius, cd.T / radius, np.eye(n), np.array([[rr]]))
                ll = np.linalg.solve(
                    np.array([[rr]]) + cd @ pp @ cd.T / radius**2, cd @ pp @ ad.T / radius**2
                ).T[:, 0]
                rho = max(abs(np.linalg.eigvals(ad - np.outer(ll, cd[0]))))
                if rho >= 1:
                    raise ValueError("Observer is not Schur")
                node.update(
                    Ad=ad,
                    L=ll,
                    p=np.repeat(node["p"][0], n),
                    frequencies=[float(v) for v in frequencies],
                )
        if self.kstep == 120:
            self.certificate["selected_frequency_hz_by_area"] = [
                v["frequencies"] for v in self.nodes
            ]
        return dict(frequency_identification_complete=self.kstep >= 120)


class WangWindController(WangObserver):
    def __init__(self, areas, ties, cfg, options):
        self.opt = options
        self.kstep = 0
        self.nodes = []
        rho = float(options["wind_power_share"])
        if not 0 < rho < 1:
            raise ValueError("Require a nonzero fixed share below one")
        a, b, f = continuous_matrices(areas, ties)
        h = cfg["experiment"]["sample_seconds"]
        for i, area in enumerate(areas):
            # The allocation converts the wind share of power reference v to voltage.
            g = np.array([1 - rho, rho / (area.wind_power_gain * area.wind_input_gain)])
            limit = float(np.min(np.array([0.2, 0.25]) / abs(g)))
            ix = np.arange(5 * i, 5 * i + 5)
            aa, bb, _ = discretize_zoh(
                a[np.ix_(ix, ix)], b[np.ix_(ix, [2 * i, 2 * i + 1])] @ g[:, None], f[ix], h
            )
            c = np.array([[1.0, 0.0, 0.0, 0.0, options["tie_output_weight"]]])
            numerator, den = ss2tf(aa, bb, c, np.zeros((1, 1)))
            num = numerator[0, 1:]
            n = len(den) - 1
            am = np.zeros((2 * n - 1, 2 * n - 1))
            bm = np.zeros((2 * n - 1, 1))
            am[0, :n] = -den[1:]
            am[0, n:] = num[1:]
            am[1:n, : n - 1] = np.eye(n - 1)
            bm[0, 0] = num[0]
            bm[n, 0] = 1.0
            am[n + 1 :, n:-1] = np.eye(n - 2)
            if abs(bm[0, 0]) < 1e-12:
                raise ValueError("Unobservable scalar disturbance channel")
            rad = options["feedback_radius"]
            r = options["feedback_r"]
            p = solve_discrete_are(am / rad, bm / rad, np.eye(2 * n - 1), [[r]])
            gain = np.linalg.solve([[r]] + bm.T @ p @ bm / rad**2, bm.T @ p @ am / rad**2)
            closed = float(max(abs(np.linalg.eigvals(am - bm @ gain))))
            if closed >= 1:
                raise ValueError("Local feedback not Schur")
            self.nodes.append(
                dict(
                    am=am,
                    bm=bm[:, 0],
                    K=gain[0],
                    y=np.zeros(n),
                    utilde=np.zeros(n - 1),
                    p=np.zeros(1),
                    Ad=np.ones((1, 1)),
                    L=np.array([options["observer_rate"] / bm[0, 0]]),
                    residuals=[],
                    frequencies=[],
                    last=None,
                    allocation=g,
                    limit=limit,
                    feedback_rho=closed,
                    physical_a=aa,
                    physical_b=bb,
                    physical_c=c,
                )
            )
        self.certificate = dict(
            source_doi="10.1109/TCST.2022.3202299",
            observer_update="After each completed sampling interval",
            equations="(2),(4),(10)-(13), Section III actual-input anti-windup",
            wind_power_share=rho,
            allocation=[n["allocation"].tolist() for n in self.nodes],
            virtual_input_bounds=[n["limit"] for n in self.nodes],
            local_feedback_radii=[n["feedback_rho"] for n in self.nodes],
            selected_frequency_hz_by_area=[],
            adaptations=[
                "Fixed thermal/wind allocation forms one virtual SISO actuator per area.",
                "The DC allocation converts the wind power reference to voltage using wind_power_gain * wind_input_gain.",
                "Full five-state isolated model, exact ZOH; physical coupling retained in the plant.",
                "The observer uses the saturated scalar input before allocation.",
                "Frequencies identified from completed first 60 s residuals, then frozen.",
            ],
        )

    def solve(self, x):
        u = np.zeros(10)
        logs = []
        for i, node in enumerate(self.nodes):
            node["y"][0] = x[5 * i] + self.opt["tie_output_weight"] * x[5 * i + 4]
            xx = np.r_[node["y"], node["utilde"]]
            tilde = -float(node["K"] @ xx)
            mu = float(node["p"][0])
            raw = tilde - mu
            actual = float(np.clip(raw, -node["limit"], node["limit"]))
            u[2 * i : 2 * i + 2] = node["allocation"] * actual
            node["last"] = (xx.copy(), actual, tilde)
            logs.append(
                dict(
                    area=i,
                    status="Wang_NMSS_DOB_fixed_power_allocation",
                    intermediate_input=tilde,
                    estimated_input_disturbance=mu,
                    raw_input=raw,
                    executed_virtual_input=actual,
                    saturated=abs(raw) > node["limit"],
                    observer_frequencies_hz=node["frequencies"],
                )
            )
        return u, dict(regions=logs)
