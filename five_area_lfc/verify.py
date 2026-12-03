"""Recompute the certificate and the reported comparisons from the enclosed data."""

import numpy as np
from scipy.linalg import block_diag

from .experiment import check_power_base, read, read_settings
from .kernels import theorem_check
from .lfc_model import AreaParameters, continuous_matrices
from .revisit_table import check_table


def check_certificate():
    read_settings()
    design = read("design.json")
    areas = [AreaParameters(**area) for area in design["area_parameters"]]
    a, b, f = continuous_matrices(areas, design["tie_coefficients"])
    plant = {"a": a, "b": b, "f": f}
    matrices = []
    key_map = {
        "P": "p",
        "K": "k",
        "H": "directional_H",
        "L": "directional_L",
        "U": "directional_R",
        "correction_box": "box",
    }
    for i, region in enumerate(design["regions"]):
        assert region["area"] == i + 1
        local = {dest: np.asarray(region[key]) for key, dest in key_map.items()}
        local["b"] = b[5 * i : 5 * i + 5, 2 * i : 2 * i + 2]
        matrices.append(local)
    p = block_diag(*(local["p"] for local in matrices))
    k = block_diag(*(local["k"] for local in matrices))
    parameters = design["certificate_parameters"].copy()
    checked = theorem_check(plant, parameters, matrices, {"storage": p, "feedback": k})
    for field in (
        "continuous_dissipation_normalized",
        "local_matrix_minimum_normalized",
        "input_existence_minimum",
        "input_margin_minimum",
        "invariance_margin",
    ):
        np.testing.assert_allclose(
            checked[field], design["reference_margins"][field], rtol=1e-5, atol=1e-10
        )
        print(f"{field}: {checked[field]:.10g}")
    expected = [value for area in design["regions"] for value in area["input_margins"]]
    np.testing.assert_allclose(
        parameters["directional_input_margin"], expected, rtol=1e-5, atol=1e-10
    )
    scales = [design["load_scale_pu"] / (area.damping + 1 / area.droop) for area in areas]
    np.testing.assert_allclose(scales, design["frequency_scales_Hz"])
    print(f"Frequency scale: {scales[0]:.8f} Hz")
    return p


def check_loads():
    profiles = read("load_profiles.json")["profiles"]
    a, b = profiles["s1_sps"], profiles["s4_staggered"]
    for profile in (a, b):
        check_power_base(profile["power_base_MW"])
    times = np.asarray(b["knot_times_s"])
    curve = np.asarray(a["area_loads_MW"])[:, 0]
    predicted = np.zeros((len(times), 5))
    for area, amplitude, stretch, delay in [(0, 90, 1, 0), (2, 80, 5 / 6, 2), (4, 70, 1 / 2, 4)]:
        phase = ((times - delay) * stretch) % a["period_s"]
        predicted[:, area] = amplitude / 148 * np.interp(phase, a["knot_times_s"], curve)
    np.testing.assert_allclose(predicted, b["area_loads_MW"], rtol=0, atol=1e-8)
    print(f"Scenario B load profile: checked all {len(times)} knots")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run verification with standard Python assertions enabled.")
    check_certificate()
    check_loads()
    check_table()
