"""Numerical certificate checks for the supplied five-area design."""

import numpy as np
from scipy.integrate import quad_vec
from scipy.linalg import block_diag, cholesky, expm, null_space


Z = null_space(np.eye(25)[4::5].sum(0)[None, :])


def theorem_check(plant, c, specs, arrays):
    """Check continuous dissipation, sampled matrix conditions and input margins.

    The numerical certificate uses all five load channels, floating-point
    matrix arithmetic and numerical quadrature.
    """
    a, b, f = plant["a"], plant["b"], plant["f"]
    p = arrays["storage"]
    k = arrays["feedback"]
    h = 0.5
    assert f.shape == (25, 5) and len(specs) == 5
    assert np.allclose(p, block_diag(*[s["p"] for s in specs]), atol=1e-12, rtol=0)
    assert np.allclose(k, block_diag(*[s["k"] for s in specs]), atol=1e-12, rtol=0)
    assert np.max(abs(p - p.T)) < 1e-8 and np.linalg.eigvalsh(p)[0] > 0
    ac = a + b @ k
    s = cholesky(Z.T @ p @ Z)
    si = np.linalg.inv(s)
    at = s @ Z.T @ ac @ Z @ si
    ft = s @ Z.T @ f
    diss = float(np.linalg.eigvalsh(-(at.T + at) / 2)[0])
    assert diss > 0
    gh, err = quad_vec(
        lambda t: np.linalg.norm(expm(at * t) @ ft, 2), 0, h, epsabs=1e-8, epsrel=1e-10
    )
    assert gh + err < c["g_h_upper"] and abs(c["delta"] - 0.148 * c["g_h_upper"]) < 1e-8
    aug = np.zeros((35, 35))
    aug[:25, :25] = ac
    aug[:25, 25:] = b
    flow = expm(h * aug)
    g = flow[:25, :25]
    d = flow[:25, 25:]
    H = block_diag(*[v["directional_H"] for v in specs])
    L = block_diag(*[v["directional_L"] for v in specs])
    U = block_diag(*[v["directional_R"] for v in specs])
    assert np.linalg.eigvalsh(H)[0] > 0 and np.linalg.eigvalsh(U)[0] > 0
    defect = np.block(
        [
            [Z.T @ (c["q"] ** 2 * p - g.T @ p @ g - U) @ Z, Z.T @ (L - g.T @ p @ d)],
            [(L - g.T @ p @ d).T @ Z, H - d.T @ p @ d],
        ]
    )
    normal = block_diag(si, np.linalg.inv(cholesky(H)))
    defect = normal.T @ defect @ normal
    mm = float(np.linalg.eigvalsh((defect + defect.T) / 2)[0])
    assert mm > 1e-9
    boxes = np.concatenate([v["box"] for v in specs])
    assert min(boxes) > 0
    eta2 = sum(
        max(
            np.linalg.norm(cholesky(v["p"]) @ v["b"] @ np.array([x, y])) ** 2
            for x in [-v["box"][0], v["box"][0]]
            for y in [-v["box"][1], v["box"][1]]
        )
        for v in specs
    )
    eta = h * np.sqrt(eta2) * (1 + 1e-10)
    support = np.linalg.norm(k @ Z @ si, axis=1) * (1 + 1e-10)
    cap = np.tile([0.2, 0.25], 5)
    margins = cap - boxes - support * (c["radius"] + c["delta"] + eta)
    inv = (1 - c["q"]) * c["radius"] - c["delta"]
    exist = cap - support * (2 - c["q"]) * c["delta"] / (1 - c["q"])
    assert 0 < c["q"] < 1 and c["radius"] > 0 and inv > 0 and min(margins) > 0 and min(exist) > 0
    c.update(
        h_B_box_norm=float(eta),
        input_support=support.tolist(),
        directional_input_margin=margins.tolist(),
        invariance_margin=float(inv),
    )
    return dict(
        full_F_columns=5,
        global_load_norm_bound=0.148,
        storage_minimum=float(np.linalg.eigvalsh(p)[0]),
        continuous_dissipation_normalized=diss,
        local_matrix_minimum_normalized=mm,
        input_margin_minimum=float(min(margins)),
        input_existence_minimum=float(min(exist)),
        invariance_margin=float(inv),
        independent_integral=float(gh),
        quadrature_error_estimate=float(err),
        prescribed_integral_upper=c["g_h_upper"],
        h_B_box_norm=float(eta),
    )
