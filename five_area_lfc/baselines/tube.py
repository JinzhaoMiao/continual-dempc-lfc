"""Tube-based distributed predictive control on the five-area plant."""

import numpy as np
import cvxpy as cp
from scipy.linalg import block_diag, null_space, expm, solve_discrete_are, solve_discrete_lyapunov
from ..lfc_model import continuous_matrices, discretize_zoh


class ComparatorFailure(RuntimeError):
    def __init__(self, message, details=None):
        super().__init__(message)
        self.details = details or {}


def lifted_nominal(a, b, h, steps, substeps=1):
    """Exact held-control map, including every quadrature node.

    x(t_j) = E[j] x0 + D[j] vec(U), where vec uses time-major order.
    """
    n, m = b.shape
    ph, ga, _ = discretize_zoh(a, b, np.zeros((n, 0)), h / substeps)
    e, d = [np.eye(n)], [np.zeros((n, steps * m))]
    for j in range(steps * substeps):
        dj = ph @ d[-1]
        dj[:, (j // substeps) * m : (j // substeps + 1) * m] += ga
        e.append(ph @ e[-1])
        d.append(dj)
    return np.asarray(e), np.asarray(d)


class ReachableSupport:
    """Support of sum_{j>=0} A^j E[-1,1], finite sum + block-norm tail.

    Pick r with rho=||A^r||_2<1. After J terms, each row h has tail <=
    ||h A^J||_2/(1-rho) * sum_{s=0}^{r-1} sum_l ||A^s E_l||_2.
    The finite sum and tail bound use floating-point matrix powers.
    """

    def __init__(self, A, E, terms=500):
        self.A = A
        self.E = E
        self.terms = terms
        if max(abs(np.linalg.eigvals(A))) >= 1:
            raise ComparatorFailure("Reachable-set dynamics not Schur")
        self.P = solve_discrete_lyapunov(A.T, np.eye(len(A)))
        self.P = (self.P + self.P.T) / 2
        self.residual = float(np.linalg.norm(self.P - A.T @ self.P @ A - np.eye(len(A)), 2))
        self.block = 1
        power = A.copy()
        while np.linalg.norm(power, 2) >= 0.5 and self.block < 4096:
            power = power @ power
            self.block *= 2
        self.rho = float(np.linalg.norm(power, 2))
        if self.rho >= 1:
            raise ComparatorFailure("Could not bound stable matrix tail")
        self.maps = []
        term = E.copy()
        tail_sum = 0.0
        for j in range(max(terms, self.block)):
            if j < terms:
                self.maps.append(term)
            if j < self.block:
                tail_sum += np.sum(np.linalg.norm(term, axis=0))
            term = A @ term
        self.maps = np.concatenate(self.maps, axis=1)
        self.last_power = np.linalg.matrix_power(A, terms)
        self.tail_factor = float(tail_sum / (1 - self.rho))

    def bound(self, H):
        H = np.atleast_2d(H)
        return (
            np.sum(abs(H @ self.maps), axis=1)
            + np.linalg.norm(H @ self.last_power, axis=1) * self.tail_factor
        )


def continuous_disturbance_generators(A, F, Z, h, dmax, panels=50):
    """Enclose arbitrary componentwise bounded continuous loads during a hold.

    On each midpoint panel |exp(A*s)-I| <= exp(|A|*width/2)-I.
    A generator represents the unknown average load on that panel. A box covers
    the remainder, projected to physical coordinates.
    """
    width = h / panels
    remainder = np.zeros(len(A))
    pieces = []
    inflation = expm(abs(A) * (width / 2)) - np.eye(len(A))
    for j in range(panels):
        m = expm(A * ((j + 0.5) * width)) @ F
        pieces.append(Z.T @ m * (width * dmax))
        remainder += width * dmax * (inflation @ abs(m)).sum(axis=1)
    G = np.concatenate(pieces + [np.diag(abs(Z.T) @ remainder)], axis=1)
    return G


class LiuTubeAdapted:
    def __init__(self, areas, ties, cfg, options):
        self.A, self.B, self.F = continuous_matrices(areas, ties)
        self.h = cfg["experiment"]["sample_seconds"]
        self.M = cfg["experiment"]["prediction_steps"]
        self.nc = options["control_steps"]
        self.n = len(areas)
        n = 5 * self.n
        m = 2 * self.n
        self.phi, self.gamma, self.W = discretize_zoh(self.A, self.B, self.F, self.h)
        ct = np.zeros((1, n))
        ct[0, 4::5] = 1.0
        self.Z = null_space(ct)
        self.local = []
        L = []
        Ld = []
        K = []
        Kcross = np.zeros((m, n))
        for i in range(self.n):
            si = slice(5 * i, 5 * i + 5)
            ui = slice(2 * i, 2 * i + 2)
            aa, bb, ff = discretize_zoh(
                self.A[si, si], self.B[si, ui], self.F[si, i : i + 1], self.h
            )
            Q = np.diag(options["q_diagonal"])
            R = np.diag(options["r_diagonal"])
            p = solve_discrete_are(aa, bb, Q, R)
            ki = -np.linalg.solve(R + bb.T @ p @ bb, bb.T @ p @ aa)
            for j in range(self.n):
                if j != i and ties[i, j] > 0:
                    Kcross[ui, 5 * j : 5 * j + 5] = -np.linalg.solve(
                        R + bb.T @ p @ bb, bb.T @ p @ self.phi[si, 5 * j : 5 * j + 5]
                    )
            E, D = lifted_nominal(self.A[si, si], self.B[si, ui], self.h, self.M, 1)
            T = np.zeros((2 * self.M, 2 * self.nc))
            for j in range(self.M):
                T[2 * j : 2 * j + 2, 2 * min(j, self.nc - 1) : 2 * min(j, self.nc - 1) + 2] = (
                    np.eye(2)
                )
            D = D @ T
            Dd = np.zeros((self.M + 1, 5, 1))
            for j in range(self.M):
                Dd[j + 1] = aa @ Dd[j] + ff
            H = np.einsum("jni,nr,jrp->ip", D[1:], Q, D[1:]) + np.kron(np.eye(self.nc), R)
            Cx = np.einsum("jni,nr,jrp->ip", D[1:], Q, E[1:])
            Cd = np.einsum("jni,nr,jrp->ip", D[1:], Q, Dd[1:])
            gx = -np.linalg.solve(H, Cx)
            gd = -np.linalg.solve(H, Cd)
            self.local.append(
                dict(a=aa, b=bb, f=ff, k=ki, H=H, Cx=Cx, Cd=Cd, gx=gx, gd=gd, T=T, E=E, D=D, Dd=Dd)
            )
            L.append(gx[:2])
            Ld.append(gd[:2])
            K.append(ki)
        self.Kcross = Kcross
        self.L = block_diag(*L) + Kcross
        self.Ld = block_diag(*Ld)
        nx = self.Z.shape[1]
        self.Xmap = np.hstack([self.Z, np.zeros((n, self.n))])
        self.Umap = np.hstack([self.L @ self.Z, self.Ld])
        self.Dmap = np.hstack([np.zeros((self.n, nx)), np.eye(self.n)])
        self.observer = np.linalg.pinv(self.W)
        aug = np.block(
            [
                [
                    self.Z.T @ (self.phi + self.gamma @ self.L) @ self.Z,
                    self.Z.T @ self.gamma @ self.Ld,
                ],
                [np.zeros((self.n, nx)), np.zeros((self.n, self.n))],
            ]
        )
        G = continuous_disturbance_generators(self.A, self.F, self.Z, self.h, options["load_bound"])
        forcing = np.vstack([G, self.observer @ self.Z @ G])
        self.reach = ReachableSupport(aug, forcing, terms=options["support_terms"])
        self.state_support = self.reach.bound(self.Xmap)
        self.input_support = self.reach.bound(self.Umap)
        self.load_support = self.reach.bound(self.Dmap)
        self.tubes = []
        design = []
        for i, loc in enumerate(self.local):
            si = slice(5 * i, 5 * i + 5)
            ui = slice(2 * i, 2 * i + 2)
            state_pick = np.zeros((5, n))
            state_pick[:, si] = np.eye(5)
            input_pick = np.zeros((2, m))
            input_pick[:, ui] = np.eye(2)
            errmap = (self.phi[si] - loc["a"] @ state_pick) @ self.Xmap
            errmap += (self.gamma[si] - loc["b"] @ input_pick) @ self.Umap
            errmap += loc["b"] @ Kcross[ui] @ self.Xmap - loc["f"] @ self.Dmap[i : i + 1]
            wb = self.reach.bound(errmap) + np.sum(abs(self.Z[si] @ G), axis=1)
            tube = ReachableSupport(
                loc["a"] + loc["b"] @ loc["k"], np.diag(wb), terms=options["support_terms"]
            )
            reserve = tube.bound(loc["k"]) + self.reach.bound(Kcross[ui] @ self.Xmap)
            tightened = np.array([0.2, 0.25]) - reserve
            if min(tightened) <= 0:
                raise ComparatorFailure(
                    "Empty tightened tube input set", dict(area=i, reserve=reserve.tolist())
                )
            planmap = loc["gx"] @ self.Xmap[si] + loc["gd"] @ self.Dmap[i : i + 1]
            nominal_support = self.reach.bound(planmap)
            gap = float(max(nominal_support - np.tile(tightened, self.nc)))
            if gap >= 0:
                raise ComparatorFailure(
                    "Nominal optimizer can leave tightened set on certified domain",
                    dict(area=i, gap=gap),
                )
            loc["tightened"] = tightened
            loc["error_map"] = errmap
            loc["w_bound"] = wb
            self.tubes.append(tube)
            design.append(
                dict(
                    area=i,
                    disturbance_box=wb.tolist(),
                    tube_state_support=tube.bound(np.eye(5)).tolist(),
                    feedback_reserve=reserve.tolist(),
                    tightened_bounds=tightened.tolist(),
                    nominal_plan_support=nominal_support.tolist(),
                    certified_inactivity_margin=-gap,
                    tube_rho=tube.rho,
                    tube_tail_factor=tube.tail_factor,
                )
            )
        self.load_estimate = np.zeros(self.n)
        self.last = None
        self.certificate = dict(
            source="Liu 2024 eqs 20-27 with explicit same-plant adaptation",
            physical_augmented_spectral_radius=float(max(abs(np.linalg.eigvals(aug)))),
            reachability_rho=self.reach.rho,
            reachability_lyapunov_residual=self.reach.residual,
            reachable_tail_factor=self.reach.tail_factor,
            state_support=self.state_support.tolist(),
            input_support=self.input_support.tolist(),
            load_estimate_support=self.load_support.tolist(),
            local_tubes=design,
            current_load="The load estimate starts at zero and uses the preceding completed transition's innovation projected onto the load channel.",
            nominal_reset="The nominal state is reset to the sampled regional state (Liu et al., Eq. 21c).",
            sample_local_error=[0.0] * 5,
            neighbour_gain="One-step feedforward from neighboring states using the local Riccati matrix.",
            state_constraints="Unconstrained regional state; tube bounds use reachable coupling disturbances.",
            horizon=dict(
                prediction_steps=self.M,
                control_steps=self.nc,
                tail="hold last move",
                input_penalty="Applied to the free control moves.",
            ),
            q_diagonal=options["q_diagonal"],
            r_diagonal=options["r_diagonal"],
            guarantee_scope=f"Floating-point reachable-set certificate for the fixed nominal plant with x0=0 and |d_i(t)|<={options['load_bound']}.",
        )

    def solve(self, x):
        u = np.zeros(2 * self.n)
        logs = []
        for i, loc in enumerate(self.local):
            xi = x[5 * i : 5 * i + 5]
            ld = self.load_estimate[i : i + 1]
            plan = loc["gx"] @ xi + loc["gd"] @ ld
            bound = np.tile(loc["tightened"], self.nc)
            status = "analytic_feasible_quadratic_minimum"
            if max(abs(plan) - bound) > 1e-9:
                v = cp.Variable(len(plan))
                hh = loc["H"]
                scale = np.linalg.norm(hh, 2)
                prob = cp.Problem(
                    cp.Minimize(
                        cp.quad_form(v, cp.psd_wrap(hh / scale))
                        + 2 * ((loc["Cx"] @ xi + loc["Cd"] @ ld) / scale) @ v
                    ),
                    [v <= bound, v >= -bound],
                )
                prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-11, tol_feas=1e-11, tol_gap_rel=1e-11)
                if v.value is None:
                    raise ComparatorFailure(
                        "Liu nominal QP failed", dict(area=i, status=prob.status)
                    )
                plan = v.value
                status = prob.status
            neighbour = self.Kcross[2 * i : 2 * i + 2] @ x
            u[2 * i : 2 * i + 2] = plan[:2] + neighbour
            logs.append(
                dict(
                    area=i,
                    status=status,
                    nominal_plan=plan.tolist(),
                    nominal_input_residual=float(max(abs(plan) - bound)),
                    neighbor_correction=neighbour.tolist(),
                )
            )
        self.last = (x.copy(), u.copy(), self.load_estimate.copy())
        return u, dict(
            regions=logs,
            load_estimate=self.load_estimate.tolist(),
            input_residual=float(max(abs(u) - np.tile([0.2, 0.25], self.n))),
        )

    def observe(self, next_x):
        x, u, ld = self.last
        innovation = next_x - self.phi @ x - self.gamma @ u
        res = []
        for i, loc in enumerate(self.local):
            nominal = (
                loc["a"] @ x[5 * i : 5 * i + 5]
                + loc["b"] @ (u[2 * i : 2 * i + 2] - self.Kcross[2 * i : 2 * i + 2] @ x)
                + loc["f"][:, 0] * ld[i]
            )
            actual_error = next_x[5 * i : 5 * i + 5] - nominal
            res.append(float(max(abs(actual_error) - loc["w_bound"])))
        self.load_estimate = self.observer @ innovation
        return dict(
            error_box_residuals=res,
            state_support_residual=float(max(abs(x) - self.state_support)),
            estimated_completed_load=self.load_estimate.tolist(),
        )
