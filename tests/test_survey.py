"""Tests of the parameter-survey code (Section 8, Figures 9-12).

* bitwise agreement of every numba kernel with its pure-Python twin
  (kernels/reference_survey.py) on short runs;
* FMA-free compiled code (and a positive control for the one opt-in FMA kernel);
* equality of the state updates with model.maps;
* matrix constructors, grids and index maps;
* classification rules, status codes and the seeded stratified draw;
* short legacy regressions against content hashes stored in the workflows'
  reference_values.json files.
"""

import hashlib
import json
import math
import platform

import numpy as np
import pytest

from rmsprop_dynamics import constants
from rmsprop_dynamics.diagnostics import survey as S
from rmsprop_dynamics.ensemble import block_extension as BE
from rmsprop_dynamics.errors import RmspropError
from rmsprop_dynamics.io.manifest import sha256_array
from rmsprop_dynamics.kernels import atlases as AT
from rmsprop_dynamics.kernels import lowdim as LD
from rmsprop_dynamics.kernels import orientation as OR
from rmsprop_dynamics.kernels import reference_survey as R
from rmsprop_dynamics.kernels._jit import fma_instructions
from rmsprop_dynamics.model.maps import rmsprop_jacobian, rmsprop_step
from rmsprop_dynamics.model.matrices import (EulerGrid, a2_matrix, block_extension_matrix, euler_grid_matrices,
                                         euler_orientation_matrix, stability_threshold)
from rmsprop_dynamics.model.spec import RMSPropMapSpec, load_exact_model
from rmsprop_dynamics.paths import printed_values_file, script_file, setup_project_paths

PATHS = setup_project_paths()
FLOOR = OR.MEMORY_FLOOR
Q98 = constants.ONE_MINUS_BETA_RUNTIME


def reference(folder):
    return json.loads(printed_values_file(PATHS, folder).read_text())


@pytest.fixture(scope="module")
def model():
    return load_exact_model(PATHS.frozen / "model" / "exact_model.json")


T6 = (1.0 / math.sqrt(6.0),) * 6
Z0 = constants.START_Z0
C_EULER = 1e-7 / 3e-6


# --------------------------------------------------------------------- twins

def test_tangent_step_matches_twin():
    a = euler_orientation_matrix(-60, 30, 12)
    z, t = np.array(Z0), np.array(T6)
    zn, tn = np.empty(6), np.empty(6)
    zl, tl = list(Z0), list(T6)
    for _ in range(50):
        g = OR.tangent_step(z, t, a, 0.98, Q98, C_EULER, FLOOR, zn, tn)
        zl, tl, gl = R.tangent_step(zl, tl, a.tolist(), 0.98, Q98, C_EULER)
        assert g == gl
    assert z.tolist() == zl and t.tolist() == tl


@pytest.mark.parametrize("angles", [(-180, -90, -180), (-60, -30, 48), (84, 30, -126)])
@pytest.mark.parametrize("scale_max", [True, False])
def test_euler_sample_matches_twin(angles, scale_max):
    a = euler_orientation_matrix(*angles)
    out = np.zeros(10)
    OR.euler_sample(a, np.array(Z0), np.array(T6), 0.98, Q98, C_EULER, FLOOR, 300, 200, 64, scale_max, 2e-4, 1e-7,
                    1e-5, out)
    twin = R.euler_sample(a.tolist(), Z0, T6, 0.98, Q98, C_EULER, 300, 200, 64, scale_max)
    assert out.tolist() == list(twin)


def test_long_window_sample_matches_twin():
    a = euler_orientation_matrix(-6, -30, 120)
    for through in (True, False):
        out = np.zeros(4 + 4 + 6 + 1)
        OR.long_window_sample(a, np.array(Z0), np.array(T6), 3e-6, 0.98, Q98, 1e-7, OR.DBL_MIN, 2100, 800, 64, 4,
                              through, out)
        twin = R.long_window_sample(a.tolist(), Z0, T6, 3e-6, 0.98, Q98, 1e-7, 2100, 800, 64, 4, through)
        assert out.tolist() == twin


@pytest.mark.parametrize("h,beta", [(1.06e-6, 0.98), (0.12e-6, 0.98), (2.5e-6, 0.6), (3e-6, 0.0)])
@pytest.mark.parametrize("first_index", [1, 2])
def test_atlas_cell_matches_twin(model, h, beta, first_index):
    out = np.zeros(5)
    AT.atlas_cell(model.a, h, beta, 1e-7, np.array(Z0), np.array(T6), FLOOR, 600, 400, 32, first_index, 1e-3, 1e-6,
                  out)
    twin = R.atlas_cell(model.a.tolist(), h, beta, 1e-7, Z0, T6, 600, 400, 32, first_index)
    assert out.tolist() == [float(v) for v in twin]


def test_atlas_underflow_cell_status(model):
    """An origin cell whose tangent norm underflows to 0 is stopped with status 1 (legacy output unchanged)."""
    h, beta, cells = AT.h_beta_grid()
    k = int(np.flatnonzero((cells[:, 0] == h[1]) & (cells[:, 1] == beta[51]))[0])  # h ~ 1.151e-7, beta ~ 0.318
    out = np.zeros(5)
    AT.atlas_cell(model.a, cells[k, 0], cells[k, 1], 1e-7, np.array(Z0), np.array(T6), FLOOR, 12000, 8000, 128, 2,
                  1e-3, 1e-6, out)
    twin = R.atlas_cell(model.a.tolist(), cells[k, 0], cells[k, 1], 1e-7, Z0, T6, 12000, 8000, 128, 2)
    assert out.tolist() == [float(v) for v in twin] == [0.0, 0.0, 0.0, 4.0, float(OR.STATUS_UNDERFLOW)]
    assert S.legacy_relabel_other(np.array([4]), out[2:3], np.array([OR.STATUS_UNDERFLOW])).tolist() == [0]


def test_atlas_nonfinite_cell_status(model):
    """An overflowing start is stopped with status 2 and is not relabelled."""
    start = np.array([1e300, 1e300, 1e300, 0.2, 0.2, 0.2])
    out = np.zeros(5)
    AT.atlas_cell(model.a, 1e-6, 0.5, 1e-7, start, np.array(T6), FLOOR, 10, 10, 8, 2, 1e-3, 1e-6, out)
    twin = R.atlas_cell(model.a.tolist(), 1e-6, 0.5, 1e-7, start.tolist(), T6, 10, 10, 8, 2)
    assert out.tolist() == [float(v) for v in twin] == [0.0, 0.0, 0.0, 4.0, float(OR.STATUS_NONFINITE)]
    assert S.legacy_relabel_other(np.array([4]), out[2:3], np.array([OR.STATUS_NONFINITE])).tolist() == [4]


def test_atlas_kind_equals_classify_two_parameter(model):
    """The five-class rule inside the atlas kernel equals diagnostics.survey.classify_two_parameter."""
    h, beta, cells = AT.h_beta_grid(h_linspace=(0.1e-6, 3e-6, 30), h_extra=(), beta_linspace=(0.0, 0.999, 12))
    result = AT.h_beta_atlas(model.a, cells[:, 0], cells[:, 1], AT.HBetaAtlasOptions(burn=1500, measure=1000))
    finished = result.status == OR.STATUS_FINITE
    assert finished.sum() > 300 and len(set(result.kind[finished].tolist())) >= 3
    assert np.array_equal(result.kind[finished],
                          S.classify_two_parameter(result.ftle, result.e1, result.e2)[finished])
    assert result.kind.dtype == np.int64 and not result.status.flags.writeable


@pytest.mark.parametrize("dim", [1, 2])
def test_lowdim_kernels_match_twins(dim):
    a = np.array([[0.8]]) if dim == 1 else a2_matrix()
    beta = 0.98 if dim == 1 else 0.5
    h = 15 * 2.5e-7
    z0 = LD.lowdim_initial(a, h)
    t0 = np.full(2 * dim, 1 / math.sqrt(2.0 * dim))
    cloud = np.zeros(7)
    ftle = LD.lowdim_sample(a, z0, t0, beta, 1.0 - beta, 1e-7 / h, FLOOR, 900, 300, 7, cloud)
    tf, tc = R.lowdim_sample(a.tolist(), z0.tolist(), t0.tolist(), beta, 1.0 - beta, 1e-7 / h, 900, 300, 7)
    assert ftle == tf and cloud.tolist() == tc
    states, growth = np.zeros((40, 2 * dim)), np.zeros(40)
    LD.lowdim_orbit(a, z0, np.full(2 * dim, 0.5), beta, 1.0 - beta, constants.C_PERIOD2, FLOOR, 500, 460, states,
                    growth)
    ts, tg = R.lowdim_orbit(a.tolist(), z0.tolist(), [0.5] * (2 * dim), beta, 1.0 - beta, constants.C_PERIOD2, 500,
                            460)
    assert states.tolist() == ts and growth.tolist() == tg


@pytest.mark.parametrize("d", [4, 5])
def test_block_sweep_matches_twin(model, d):
    a = block_extension_matrix(model.a, d)
    options = BE.BlockSweepOptions(h_linspace=(0.9e-6, 1.1e-6, 2), h_extra=(), burn=0, measure=37, cloud=37)
    result = BE.block_extension_sweep(a, options)
    assert result.state_order == tuple(f"X{i + 1}" for i in range(d)) + tuple(f"W{i + 1}" for i in range(d))
    for row, h in enumerate(result.h):
        x = [0.3, 0.4, -0.3] + list(options.x_tail_d4 if d == 4 else options.x_tail_d5)
        w = [0.2, 0.2, 0.2] + [1e-5] * (d - 3)
        tx = [1.0 / np.sqrt(2 * d)] * d
        tw = list(tx)
        logs = 0.0
        cloud = []
        for _ in range(37):
            x, w, tx, tw, norm = R.block_step(x, w, tx, tw, a.tolist(), 0.98, 0.02, 1e-7 / h)
            logs += math.log(norm)
            cloud.append(x[0])
        assert result.cloud[row].tolist() == cloud
        assert result.ftle[row] == logs / 37


@pytest.mark.parametrize("d", [4, 5])
def test_einsum_lane_matvec_matches_exact_twin(model, d):
    a = block_extension_matrix(model.a, d)
    x = np.random.default_rng(d).normal(size=(40, d))
    out = np.empty((40, d))
    BE.einsum_lane_matvec(a, x, out)
    assert out.tolist() == R.einsum_lane_matvec(a.tolist(), x.tolist())


@pytest.mark.skipif(platform.system() != "Darwin" or platform.machine() != "arm64",
                    reason="the lane pattern was identified for NumPy 2.1 einsum on arm64")
@pytest.mark.parametrize("d", [3, 4, 5])
def test_einsum_lane_matvec_matches_numpy_einsum_here(d):
    rng = np.random.default_rng(10 + d)
    a, x = rng.normal(size=(d, d)), rng.normal(size=(200, d))
    out = np.empty((200, d))
    BE.einsum_lane_matvec(a, x, out)
    assert np.array_equal(out, np.einsum("ij,kj->ki", a, x, optimize=False))


# --------------------------------------------------- equality with model.maps

def test_state_updates_equal_model_maps(model):
    """The state part of every survey step is model.maps.rmsprop_step, bit for bit."""
    a = euler_orientation_matrix(-60, 30, 12)
    spec = RMSPropMapSpec(a=a, beta=0.98, one_minus_beta=Q98, epsilon=1e-7, label="Euler")
    z, t, zn, tn = np.array(Z0), np.array(T6), np.empty(6), np.empty(6)
    expected = np.array(Z0)
    for _ in range(20):
        OR.tangent_step(z, t, a, 0.98, Q98, C_EULER, FLOOR, zn, tn)
        expected = rmsprop_step(expected, 3e-6, spec)
    assert np.array_equal(z, expected)
    # guarded Jacobian step: state and Jacobian equal maps when W' > DBL_MIN
    zg, jac = np.array(Z0), np.zeros((6, 6))
    OR.guarded_jacobian_step(zg, 3e-6, 0.98, Q98, 1e-7, a, OR.DBL_MIN, jac, True)
    assert np.array_equal(zg, rmsprop_step(np.array(Z0), 3e-6, spec))
    assert np.array_equal(jac, rmsprop_jacobian(np.array(Z0), 3e-6, spec))
    # d = 2 orbit with c = 1/37.5 = eps/h for eps = c, h = 1
    a2 = a2_matrix()
    spec2 = RMSPropMapSpec(a=a2, beta=0.5, one_minus_beta=0.5, epsilon=constants.C_PERIOD2, label="A_2")
    record = LD.record_orbit(a2, np.array([0.4, -0.4, 0.3, 0.3]), 0.5, constants.C_PERIOD2, 30, 0)
    z2 = np.array([0.4, -0.4, 0.3, 0.3])
    for k in range(30):
        z2 = rmsprop_step(z2, 1.0, spec2)
        assert np.array_equal(record.states[k], z2)
    assert record.state_order == ("X1", "X2", "W1", "W2")


@pytest.mark.parametrize("d", [4, 5])
def test_block_sweep_one_step_equals_model_maps(model, d):
    a = block_extension_matrix(model.a, d)
    options = BE.BlockSweepOptions(h_linspace=(0.9e-6, 1.1e-6, 3), h_extra=(), burn=0, measure=1, cloud=1)
    result = BE.block_extension_sweep(a, options)
    spec = RMSPropMapSpec(a=a, beta=0.98, one_minus_beta=0.02, epsilon=1e-7, label="A_d")
    z0 = np.r_[0.3, 0.4, -0.3, (options.x_tail_d4 if d == 4 else options.x_tail_d5), [0.2] * 3, [1e-5] * (d - 3)]
    for row, h in enumerate(result.h):
        assert result.cloud[row, 0] == rmsprop_step(z0, h, spec)[0]


def test_portrait_orbit_equals_legacy_formula(model):
    """portrait_orbit (via model.maps) equals the legacy NumPy loop of plot_asym_h_beta_atlas.py."""
    got = AT.portrait_orbit(model.a, 1.06e-6, 0.98, burn=300, keep=200)
    x, w = np.array([0.3, 0.4, -0.3]), np.array([0.2, 0.2, 0.2])
    rows = []
    for k in range(500):
        g = np.array([model.a[i, 0] * x[0] + model.a[i, 1] * x[1] + model.a[i, 2] * x[2] for i in range(3)])
        w = np.sqrt(0.98 * w * w + (1 - 0.98) * g * g)
        x = x - g / (w + 1e-7 / 1.06e-6)
        if k >= 300:
            rows.append(x[:2].copy())
    assert np.array_equal(got, np.array(rows))


def test_period_two_multipliers_use_exact_c():
    a = a2_matrix()
    spec = RMSPropMapSpec(a=a, beta=0.5, one_minus_beta=0.5, epsilon=constants.C_PERIOD2, label="A_2")
    assert spec.epsilon / 1.0 == constants.C_PERIOD2
    record = LD.record_orbit(a, np.array([0.4, -0.4, 0.3, 0.3]), 0.5, constants.C_PERIOD2, 30_000, 29_998)
    values = LD.period_two_multipliers(record.states[0], a, 0.5, constants.C_PERIOD2)
    audit = reference("fig11_d2_coexistence")["legacy_audit"]
    assert abs(abs(values[0]) - audit["period2_Floquet_radius"]) < 1e-12


# ----------------------------------------------------------------- FMA

def test_no_fma_in_survey_kernels(model):
    """Every FMA-free survey kernel, called directly so it has a compiled signature, has no FMA."""
    a = euler_orientation_matrix(0, 0, 0)
    OR.euler_sweep(a[None], OR.EulerSweepOptions(burn=10, measure=10, tail=8))
    OR.long_window_check(a[None], OR.LongWindowOptions(burn=10, measure=16, tail=8, blocks=2))
    AT.h_beta_atlas(model.a, np.array([1e-6]), np.array([0.9]), AT.HBetaAtlasOptions(burn=10, measure=10, tail=8))
    LD.rho_sweep(a2_matrix(), 0.5, LD.RhoSweepOptions(count=2, steps=20, measure=5, cloud=5))
    LD.record_orbit(a2_matrix(), np.array([0.4, -0.4, 0.3, 0.3]), 0.5, constants.C_PERIOD2, 20, 10)
    z, t, zn, tn = np.array(Z0), np.array(T6), np.empty(6), np.empty(6)
    OR.tangent_step(z, t, a, 0.98, Q98, C_EULER, FLOOR, zn, tn)
    OR.median_of(np.array([3.0, 1.0, 2.0]))
    OR.euler_sample(a, np.array(Z0), np.array(T6), 0.98, Q98, C_EULER, FLOOR, 10, 10, 8, True, 2e-4, 1e-7, 1e-5,
                    np.zeros(10))
    OR.guarded_jacobian_step(np.array(Z0), 3e-6, 0.98, Q98, 1e-7, a, OR.DBL_MIN, np.zeros((6, 6)), True)
    OR._propagate(np.eye(6), np.array(T6), np.empty(6), OR.DBL_MIN)
    OR.long_window_sample(a, np.array(Z0), np.array(T6), 3e-6, 0.98, Q98, 1e-7, OR.DBL_MIN, 10, 16, 8, 2, True,
                          np.zeros(4 + 2 + 7))
    AT.atlas_cell(model.a, 1e-6, 0.9, 1e-7, np.array(Z0), np.array(T6), FLOOR, 10, 10, 8, 2, 1e-3, 1e-6, np.zeros(5))
    LD.lowdim_sample(a2_matrix(), np.array([0.4, -0.4, 0.3, 0.3]), np.full(4, 0.5), 0.5, 0.5, 1.0, FLOOR, 20, 5, 5,
                     np.zeros(5))
    LD.lowdim_orbit(a2_matrix(), np.array([0.4, -0.4, 0.3, 0.3]), np.full(4, 0.5), 0.5, 0.5, 1.0, FLOOR, 20, 10,
                    np.zeros((10, 4)), np.zeros(10))
    kernels = (OR.tangent_step, OR.median_of, OR.euler_sample, OR._euler_all, OR.guarded_jacobian_step,
               OR._propagate, OR.long_window_sample, OR._long_all, AT.atlas_cell, AT._atlas_all,
               LD.lowdim_sample, LD._sweep_all, LD.lowdim_orbit)
    for kernel in kernels:
        assert fma_instructions(kernel) == [], kernel.__name__


def test_einsum_lane_matvec_contains_fma(model):
    """Positive control: the opt-in legacy kernel does contain fused multiply-adds."""
    BE.einsum_lane_matvec(np.eye(4), np.ones((2, 4)), np.empty((2, 4)))
    assert fma_instructions(BE.einsum_lane_matvec)


# ---------------------------------------------------------------- matrices

def test_euler_grid_index_map():
    grid = EulerGrid()
    assert grid.size == 111_600
    angles = grid.all_angles()
    assert angles[0].tolist() == [-180, -90, -180] and angles[-1].tolist() == [174, 90, 174]
    for k in (0, 1, 59, 60, 1859, 1860, 2594, 111_599):
        assert grid.angles(k) == tuple(angles[k])
        assert grid.index_of(*grid.angles(k)) == k
    assert sha256_array(angles) == reference("fig09_hessian_orientation_atlas")["legacy_sweep"]["angles_sha256"]
    with pytest.raises(RmspropError, match="OffGrid"):
        grid.index_of(1, 0, 0)


def test_euler_matrix_properties():
    a = euler_orientation_matrix(0, 0, 0)
    assert np.array_equal(a, np.diag([0.5, 0.8, 1.18]))
    b = euler_orientation_matrix(60, -60, -144)
    assert np.allclose(np.linalg.eigvalsh(b), [0.5, 0.8, 1.18], atol=1e-14)
    assert np.allclose(b, b.T, atol=1e-16)


@pytest.mark.skipif(platform.system() != "Darwin", reason="__sincos_stret is an Apple libm entry point")
def test_sincos_stret_agrees_on_the_grid():
    """The legacy C++ used __sincos_stret; on the 6-degree grid it equals separate sin/cos bit for bit."""
    import ctypes

    class SinCos(ctypes.Structure):
        _fields_ = [("s", ctypes.c_double), ("c", ctypes.c_double)]

    lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    stret = lib.__sincos_stret
    stret.restype, stret.argtypes = SinCos, [ctypes.c_double]
    r = math.acos(-1.0) / 180
    for k in range(-180, 181, 6):
        v = stret(k * r)
        assert v.s == math.sin(k * r) and v.c == math.cos(k * r), k
    v = stret(0.84975)
    assert v.s == math.sin(0.84975) and v.c == math.cos(0.84975)


def test_a2_matrix_matches_printed_values():
    a = a2_matrix()
    assert a[0, 1] == a[1, 0]
    printed = reference("fig11_d2_coexistence")["printed"]["A2"]
    for i in range(2):
        for j in range(2):
            assert f"{a[i, j]:.12f}" == printed[i][j]
    assert np.allclose(np.linalg.eigvalsh(a), [0.5, 0.8], atol=1e-15)
    assert abs(stability_threshold(a) - 2.5e-7) <= 1e-12 * 2.5e-7


@pytest.mark.parametrize("d", [4, 5])
def test_block_extension_matrix_matches_legacy(model, d):
    a = block_extension_matrix(model.a, d)
    ref = reference("fig12_d4_d5")
    assert [[float(v).hex() for v in row] for row in a] == ref[f"legacy_d{d}"]["A_hex"]
    assert np.array_equal(a, a.T) and np.linalg.eigvalsh(a)[0] > 0
    assert stability_threshold(a) == ref["legacy_receipt"]["hstar"][f"d{d}"]
    assert np.array_equal(a[:3, :3], model.a)


def test_h_beta_grid_is_the_legacy_input():
    h, beta, cells = AT.h_beta_grid()
    assert (h.size, beta.size, cells.shape) == (196, 161, (31_556, 2))
    legacy = reference("fig10_h_beta_atlas")["legacy_output"]
    assert hashlib.sha256(cells.tobytes()).hexdigest() == legacy["input_bin_sha256"]
    assert cells[0].tolist() == [h[0], 0.0] and cells[196].tolist() == [h[0], beta[1]]


# ------------------------------------------------------ classification rules

def test_two_parameter_classification():
    ftle = np.array([-0.01, -0.01, 0.0005, 0.01, -0.01, 0.0005, np.nan])
    e1 = np.array([1e-7, 1e-3, 1e-3, 1e-3, 1e-3, 1e-7, 1.0])
    e2 = np.array([1e-7, 1e-7, 1e-3, 1e-3, 1e-3, 1e-3, 1.0])
    assert S.classify_two_parameter(ftle, e1, e2).tolist() == [0, 1, 2, 3, 4, 4, 4]
    relabeled = S.legacy_relabel_other(np.array([4, 4, 4, 1, 4]), np.array([0.0, 1e-7, 1.0, 0.0, 0.0]),
                                       np.array([1, 0, 0, 0, 2]))
    assert relabeled.tolist() == [0, 1, 4, 1, 4]


def test_euler_classification_boundaries():
    lle = np.array([-0.01, -0.01, 1e-5, 0.01, -0.01, 2e-4, np.nan])
    e1 = np.array([5e-8, 1e-7, 1e-7, 1e-3, 1e-3, 1e-3, 1.0])
    e2 = np.array([5e-8, 5e-8, 1e-7, 1e-3, 1e-3, 1e-3, 1.0])
    assert S.classify_euler(lle, e1, e2).tolist() == ["fixed point", "period two", "near-zero FTLE",
                                                      "positive FTLE", "unresolved", "near-zero FTLE", "unresolved"]


def test_stratified_draw_is_deterministic_and_sized():
    labels = ["b"] * 50 + ["a"] * 1500 + ["c"] * 7
    first = S.stratified_draw(labels, [20260926, 12])
    assert first == S.stratified_draw(labels, [20260926, 12])
    assert {k: len(v) for k, v in first.items()} == {"a": 150, "b": 50, "c": 7}
    assert all(labels[i] == k for k, v in first.items() for i in v)
    assert sorted(S.EULER_LEGACY_STRATUM_NAMES.values())[0] == "chaotic"


def test_recurrence_errors_match_kernel_definition():
    """NumPy eq:recurrence-error on a recorded tail agrees with the twin's recurrence to rounding level."""
    a = euler_orientation_matrix(-60, -30, 48)
    z, t = list(Z0), list(T6)
    tail = []
    for k in range(500):
        z, t, _ = R.tangent_step(z, t, a.tolist(), 0.98, Q98, C_EULER)
        if k >= 500 - 64:
            tail.append(z)
    twin = R.euler_sample(a.tolist(), Z0, T6, 0.98, Q98, C_EULER, 300, 200, 64)
    errors = S.recurrence_errors(np.array(tail))
    assert errors[1] == pytest.approx(twin[1], rel=1e-12) and errors[2] == pytest.approx(twin[2], rel=1e-12)


def test_euler_sweep_status_and_dtypes():
    result = OR.euler_sweep(euler_grid_matrices(EulerGrid().all_angles()[:3]),
                            OR.EulerSweepOptions(burn=100, measure=100, tail=16))
    assert result.status.tolist() == [OR.STATUS_FINITE] * 3
    assert result.kernel_code.dtype == np.int64 and not result.kernel_code.flags.writeable


# ------------------------------------------------------------ options checks

def test_options_validation():
    with pytest.raises(RmspropError, match="BadTail"):
        OR.EulerSweepOptions(burn=0, measure=100, tail=1024)
    with pytest.raises(RmspropError, match="BadScale"):
        OR.EulerSweepOptions(recurrence_scale="mean")
    with pytest.raises(RmspropError, match="BadBlocks"):
        OR.LongWindowOptions(measure=2048, blocks=7)
    with pytest.raises(RmspropError, match="BadFirstIndex"):
        AT.HBetaAtlasOptions(recurrence_first_index=0)
    with pytest.raises(RmspropError, match="BadMatvec"):
        BE.BlockSweepOptions(matvec="blas")
    with pytest.raises(RmspropError, match="BadDimension"):
        block_extension_matrix(np.eye(3), 6)
    with pytest.raises(RmspropError, match="NonIntegerAngle"):
        euler_orientation_matrix(0.5, 0, 0)
    with pytest.raises(RmspropError, match="WrongShape"):
        LD.record_orbit(np.ones((2, 3)), np.zeros(4), 0.5, constants.C_PERIOD2, 10, 0)
    with pytest.raises(RmspropError, match="NonFinite"):
        LD.record_orbit(a2_matrix(), np.array([1e300, 1e300, 0.3, 0.3]), 0.5, constants.C_PERIOD2, 10, 0)


# ------------------------------------------------------ legacy regressions

def test_euler_first_samples_bitwise():
    """Full protocol (50,000 + 50,000 steps) on the first grid samples equals the legacy CSV columns."""
    ref = reference("fig09_hessian_orientation_atlas")["quick_first"]
    result = OR.euler_sweep(euler_grid_matrices(EulerGrid().all_angles()[:ref["rows"]]))
    for name in ("lle", "e1", "e2", "spread", "scale_max", "scale_median", "median_d1", "median_d2"):
        assert sha256_array(getattr(result, name)) == ref["column_sha256"][name], name


def test_euler_median_scale_reproduces_the_20260905_kernel():
    """recurrence_scale='median' gives the 2026-09-05 kernel's e1, e2, spread bit for bit."""
    ref = reference("fig09_hessian_orientation_atlas")["legacy_20260905_first"]
    result = OR.euler_sweep(euler_grid_matrices(EulerGrid().all_angles()[:ref["rows"]]),
                            OR.EulerSweepOptions(recurrence_scale="median"))
    for name in ("lle", "e1", "e2", "spread"):
        assert sha256_array(getattr(result, name)) == ref["column_sha256"][name], name


def test_d2_portrait_bitwise():
    """The 600,000-step d = 2 portrait of low_dimensional_xw.cpp is reproduced bit for bit."""
    ref = reference("fig11_d2_coexistence")["legacy_portrait"]
    a = a2_matrix()
    record = LD.record_orbit(a, LD.lowdim_initial(a, 3.75e-6), 0.5, constants.C_D2_PORTRAIT, 600_000, 500_000)
    assert sha256_array(record.states) == ref["states_sha256"]
    assert sha256_array(record.log_growth) == ref["log_growth_sha256"]


def test_transient_first_record_bitwise():
    """One long-window rerun (5,000,000 + 2^20 steps) equals the legacy check_fig12.json record."""
    ref = reference("fig09_hessian_orientation_atlas")["transient"]["first_record"]
    a = euler_orientation_matrix(*EulerGrid().angles(ref["index"]))
    result = OR.long_window_check(a[None])
    assert [result.lle[0].hex(), result.e1[0].hex(), result.e2[0].hex()] == [ref["lle_hex"], ref["e1_hex"],
                                                                             ref["e2_hex"]]
