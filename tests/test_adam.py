"""Tests of the autonomous-Adam map, kernels (bitwise twins, no FMA) and circle solver."""

import hashlib
import json

import numpy as np
import pytest

from rmsprop_dynamics import constants
from rmsprop_dynamics.circles import adam_circle as AC
from rmsprop_dynamics.circles.fourier import centered_to_grid
from rmsprop_dynamics.diagnostics import clouds as C
from rmsprop_dynamics.errors import RmspropError
from rmsprop_dynamics.io.checkpoints import CirclePair
from rmsprop_dynamics.kernels import adam as K
from rmsprop_dynamics.kernels import reference_adam as R
from rmsprop_dynamics.kernels._jit import fma_instructions
from rmsprop_dynamics.model.adam import (AdamMapSpec, adam_jacobian, adam_return_with_derivatives, adam_step,
                                     adam_sym_spec, origin_threshold_beta1, origin_threshold_h)
from rmsprop_dynamics.model.maps import rmsprop_step
from rmsprop_dynamics.model.spec import a_sym_spec, load_exact_model
from rmsprop_dynamics.paths import setup_project_paths, workflow_folder

START = np.array(K.ADAM_START)
Q2 = constants.ONE_MINUS_BETA_RUNTIME
EPS = constants.EPSILON
BETA2 = constants.BETA


@pytest.fixture(scope="module")
def model():
    return load_exact_model(setup_project_paths().frozen / "model" / "exact_model.json")


@pytest.fixture(scope="module")
def spec(model):
    return adam_sym_spec(model)


def _states(n=5, seed=4):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 9)) * 0.4
    z[:, 6:] = np.abs(z[:, 6:]) + 0.05
    return z


# ---------------------------------------------------------------------------
# map
# ---------------------------------------------------------------------------
def test_step_matches_kernel_bitwise(model, spec):
    for z0 in _states():
        for h, beta1 in ((1.92e-6, 0.0), (1.05e-6, 0.27), (3e-6, 0.9)):
            z, t = z0.copy(), np.zeros(9)
            K.adam_step9(z, t, beta1, h, model.a, BETA2, Q2, EPS, 1e-300, False)
            assert np.array_equal(z, adam_step(z0, h, beta1, spec))


def test_beta1_zero_is_rmsprop(model, spec):
    rms = a_sym_spec(model, "runtime")
    for z in _states():
        out = adam_step(z, 1.06e-6, 0.0, spec)
        reference = rmsprop_step(np.concatenate([z[:3], z[6:]]), 1.06e-6, rms)
        assert np.array_equal(np.concatenate([out[:3], out[6:]]), reference)
        assert np.array_equal(out[3:6], np.array([model.a[i, 0] * z[0] + model.a[i, 1] * z[1] + model.a[i, 2] * z[2]
                                                  for i in range(3)]))


def test_jacobian_and_beta1_column_match_finite_differences(spec):
    h, beta1 = 1.3e-6, 0.21
    for z in _states(3):
        jac, dbeta1 = adam_jacobian(z, h, beta1, spec)
        step = 1e-7
        fd = np.column_stack([(adam_step(z + step * e, h, beta1, spec) - adam_step(z - step * e, h, beta1, spec))
                              / (2 * step) for e in np.eye(9)])
        assert np.allclose(jac, fd, atol=1e-6, rtol=1e-6)
        fd_beta1 = (adam_step(z, h, beta1 + step, spec) - adam_step(z, h, beta1 - step, spec)) / (2 * step)
        assert np.allclose(dbeta1, fd_beta1, atol=1e-6, rtol=1e-6)


def test_kernel_tangent_is_the_jacobian_vector_product(model, spec):
    h, beta1 = 1.92e-6, 0.3
    rng = np.random.default_rng(1)
    for z0 in _states(3):
        t0 = rng.normal(size=9)
        z, t = z0.copy(), t0.copy()
        K.adam_step9(z, t, beta1, h, model.a, BETA2, Q2, EPS, 1e-300, True)
        jac, _ = adam_jacobian(z0, h, beta1, spec)
        assert np.allclose(t, jac @ t0, rtol=1e-12, atol=1e-12)


def test_return_derivatives_match_chain_rule(spec):
    z = _states(4)
    image, jac, dbeta1 = adam_return_with_derivatives(z, 1.1e-6, 0.1, spec)
    step = 1e-7
    fd = (adam_step(adam_step(z, 1.1e-6, 0.1 + step, spec), 1.1e-6, 0.1 + step, spec)
          - adam_step(adam_step(z, 1.1e-6, 0.1 - step, spec), 1.1e-6, 0.1 - step, spec)) / (2 * step)
    assert np.allclose(dbeta1, fd, atol=1e-6, rtol=1e-6)
    assert np.array_equal(image, adam_step(adam_step(z, 1.1e-6, 0.1, spec), 1.1e-6, 0.1, spec))


def test_origin_threshold(model):
    lam = float(np.linalg.eigvalsh(model.a).max())
    beta1_star = origin_threshold_beta1(1.05e-6, lam)
    assert f"{beta1_star:.5f}" == "0.72203"
    assert abs(origin_threshold_h(beta1_star, lam) - 1.05e-6) < 1e-20
    # the legacy dashed curve 2e-7 (1+b)/((1-b) 1.18) is reproduced bit for bit
    b = np.linspace(0, 0.9, 181)
    assert np.array_equal(origin_threshold_h(b, 1.18, 1e-7), 2e-7 * (1 + b) / ((1 - b) * 1.18))


def test_spec_validation(model):
    with pytest.raises(RmspropError, match="BadMatrix"):
        AdamMapSpec(a=np.array([[1.0, 2.0, 0], [0, 1, 0], [0, 0, 1]]))
    with pytest.raises(RmspropError, match="BadBeta1"):
        adam_step(START, 1e-6, 1.0, adam_sym_spec(model))


# ---------------------------------------------------------------------------
# kernels: twins, guards, grids, layouts, FMA
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("h,beta1", [(0.5e-6, 0.3), (1.92e-6, 0.0), (1.05e-6, 0.272), (3e-6, 0.9)])
def test_atlas_cell_matches_twin(model, h, beta1):
    out = np.zeros(5)
    args = (BETA2, Q2, EPS, 1e-300, 1e-300, 200, 300, 16, 1e-3, 1e-6)
    K.atlas_cell(START, beta1, h, model.a, *args, out)
    twin = R.atlas_cell(list(START), beta1, h, model.a.tolist(), *args)
    assert tuple(out[:3]) == twin[:3] and int(out[3]) == twin[3] and int(out[4]) == twin[4]


def test_gallery_orbit_and_ftle_match_twins(model):
    out = np.zeros((40, 2))
    K.gallery_orbit(START, 0.02, 1.92e-6, model.a, BETA2, Q2, EPS, 1e-300, 150, 120, 40, out)
    assert np.array_equal(out, np.array(R.gallery_orbit(list(START), 0.02, 1.92e-6, model.a.tolist(), BETA2, Q2, EPS,
                                                        1e-300, 150, 120, 40)))
    value = K.ftle_gallery_guard(START, 0.3, 1.05e-6, model.a, BETA2, Q2, EPS, 1e-300, 100, 250)
    assert value == R.ftle_gallery_guard(list(START), 0.3, 1.05e-6, model.a.tolist(), BETA2, Q2, EPS, 1e-300, 100, 250)
    windows = np.zeros(3)
    K.ftle_windows(START, 0.01, 1.92e-6, model.a, BETA2, Q2, EPS, 1e-300, 1e-300, 50, 70, windows)
    assert np.array_equal(windows, np.array(R.ftle_windows(list(START), 0.01, 1.92e-6, model.a.tolist(), BETA2, Q2,
                                                           EPS, 1e-300, 1e-300, 50, 70, 3)))


def test_first_window_equals_atlas_exponent(model):
    out = np.zeros(5)
    K.atlas_cell(START, 0.01, 1.92e-6, model.a, BETA2, Q2, EPS, 1e-300, 1e-300, 120, 200, 16, 1e-3, 1e-6, out)
    windows = K.adam_ftle_windows(model.a, 1.92e-6, 0.01, 120, 200, 2)
    assert windows[0] == out[0]


def test_norm_guards_differ_as_in_legacy():
    zero = np.zeros(9)
    assert K._guard_atlas(0.0, zero.copy(), 1e-300) == (1e-300, 0)      # atlas floors a zero norm
    assert R.renormalize_atlas(list(zero), 1e-300)[0] == 1e-300
    t = zero.copy()
    assert K._guard_gallery(0.0, t) == 1.0 and t[0] == 1.0             # gallery resets to e_1
    assert R.renormalize_gallery(list(zero)) == (1.0, [1.0] + [0.0] * 8)
    t = np.full(9, np.inf)
    assert K._guard_atlas(np.inf, t, 1e-300) == (1.0, 1) and t[0] == 1.0 and not t[1:].any()   # reset flagged
    assert R.renormalize_atlas([np.inf] * 9, 1e-300)[2] == 1
    t = np.full(9, np.inf)
    assert K._guard_gallery(np.inf, t) == 1.0 and t[0] == 1.0 and not t[1:].any()


def test_median_twin():
    from rmsprop_dynamics.kernels.orientation import median_of
    rng = np.random.default_rng(2)
    for n in (5, 6, 126):
        v = rng.normal(size=n)
        assert median_of(v) == R.median(list(v))


def test_grids_follow_legacy_operation_order():
    options = K.AdamAtlasOptions()
    hs = options.h_grid()
    legacy = [(.10 + (3.20 - .10) * i / 192) * 1e-6 for i in range(193)] + [1.92e-6, 3.00e-6]
    assert np.array_equal(hs, np.array(legacy))
    betas = options.beta1_grid()
    assert np.array_equal(betas, np.array([.9 * k / 180 for k in range(181)]))
    assert betas[2] == 0.01 and betas[4] == 0.02
    assert np.array_equal(K.AdamFtleScanOptions().beta1_grid(), np.array([k * .01 for k in range(81)]))
    assert len(K.AdamGalleryOptions().entries()) == 46


def test_options_validation():
    with pytest.raises(RmspropError, match="BadWindow"):
        K.AdamAtlasOptions(measure=100, tail=128)
    with pytest.raises(RmspropError, match="BadWindow"):
        K.AdamGalleryOptions(measure=10, kept=50)
    with pytest.raises(RmspropError, match="BadGrid"):
        K.AdamFtleScanOptions(count=200)


def test_small_atlas_layout_and_lookup(model):
    options = K.AdamAtlasOptions(h_intervals=4, beta1_intervals=3, burn=100, measure=200, tail=16)
    result = K.adam_atlas(model.a, options)
    assert len(result.legacy_bytes()) == 48 * result.kind.shape[0] == 48 * 7 * 4
    row = result.cell(1.92e-6, 0.3)
    out = np.zeros(5)
    K.atlas_cell(START, 0.3, 1.92e-6, model.a, BETA2, Q2, EPS, 1e-300, 1e-300, 100, 200, 16, 1e-3, 1e-6, out)
    assert result.ftle[row] == out[0] and result.kind[row] == int(out[3])
    h_sorted, _, kind_map = result.kind_map()
    assert np.all(np.diff(h_sorted) > 0) and kind_map.shape == (4, 7)


def test_small_gallery_and_scan(model):
    options = K.AdamGalleryOptions(burn=100, measure=300, kept=50, measure_overrides=((1.05e-6, 60),))
    gallery = K.adam_gallery(model.a, options)
    assert gallery.xy.shape == (46, 50, 2)
    assert len(gallery.legacy_bytes()) == 46 * (40 + 50 * 16)
    assert np.array_equal(gallery.panel(1.05e-6, 0.272), gallery.xy[list(gallery.beta1).index(0.272)])
    with pytest.raises(RmspropError, match="NoSuchPanel"):
        gallery.panel(1.05e-6, 0.5555)
    scan = K.adam_ftle_scan(model.a, K.AdamFtleScanOptions(burn=100, measure=100))
    assert scan.ftle.shape == (81,) and len(scan.legacy_bytes()) == 81 * 16


def test_cloud_statistics_known_answers():
    """Known-answer tests of the statistics that decide the gallery checks (diagnostics.clouds)."""
    # two clouds with known means and standard deviations
    xy = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 4.0], [2.0, 4.0]])
    stats = C.cloud_statistics(xy)
    assert stats == dict(mean_x1=1.0, mean_x2=2.0, std_x1=1.0, std_x2=2.0, scale=2.0)
    shifted = xy + np.array([0.1, -0.3])                  # mean moves by (0.1, -0.3), std unchanged
    assert abs(C.cloud_deviation(shifted, stats) - 0.3 / 2.0) < 1e-15
    wider = np.column_stack([xy[:, 0] * 1.5 - 0.5, xy[:, 1]])   # std_x1 1 -> 1.5, mean_x1 unchanged
    assert abs(C.cloud_deviation(wider, stats) - 0.5 / 2.0) < 1e-15
    point = np.zeros((10, 2))
    assert C.cloud_deviation(point, C.cloud_statistics(point)) == 0.0     # scale floor, no division by 0
    # occupancy: a line through a 10 x 10 grid occupies 10 cells, a filled square 100
    box = ((0.0, 0.0), (1.0, 1.0))
    t = (np.arange(1000) + 0.5) / 1000
    line = np.column_stack([t, np.full(1000, 0.55)])
    square = np.array([[(i + 0.5) / 10, (j + 0.5) / 10] for i in range(10) for j in range(10)])
    assert C.cloud_occupancy(line, box, bins=10) == 10
    assert C.cloud_occupancy(square, box, bins=10) == 100
    assert C.cloud_occupancy(np.array([[-5.0, 7.0]]), box, bins=10) == 1   # clipped into a boundary cell
    reference = dict(C.cloud_statistics(square), box=[list(box[0]), list(box[1])], occupancy=100)
    comparison = C.panel_comparison(line, reference, bins=10)
    assert comparison["occupancy"] == 10 and comparison["ratio"] == 0.1      # curve vs area: ratio 1/10
    at_origin = dict(C.cloud_statistics(point), box=[[0.0, 0.0], [0.0, 0.0]], occupancy=1)
    assert C.panel_comparison(point, at_origin)["ratio"] is None              # point-like reference


def test_gallery_matches_fma_free_rebuild_of_legacy_source(model):
    """IEEE-deterministic without FMA: equals the -ffp-contract=off rebuild of asym_adam_gallery.cpp."""
    reference = json.loads((workflow_folder(setup_project_paths(), "adam_gallery") / "reference_values.json").read_text())
    gallery = K.adam_gallery(model.a)
    assert hashlib.sha256(gallery.legacy_bytes()).hexdigest() == reference["gallery_fma_free_sha256"]


@pytest.mark.slow
def test_atlas_matches_fma_free_rebuild_of_legacy_source(model):
    """Platform-dependent (libm log); holds on the arm64 build platform."""
    reference = json.loads((workflow_folder(setup_project_paths(), "adam_atlas") / "reference_values.json").read_text())
    atlas = K.adam_atlas(model.a)
    assert hashlib.sha256(atlas.legacy_bytes()).hexdigest() == reference["fma_free_sha256"]
    assert atlas.counts() == {int(k): v for k, v in reference["fma_free_counts"].items()}


def test_no_fma_in_compiled_kernels(model):
    """Every kernel, called once so that it has a compiled signature, is FMA-free."""
    a = model.a
    z, t = START.copy(), np.zeros(9)
    K.adam_step9(z, t, 0.1, 1e-6, a, BETA2, Q2, EPS, 1e-300, True)
    K._reset_tangent(np.zeros(9))
    K._guard_atlas(1.0, np.ones(9), 1e-300)
    K._guard_gallery(1.0, np.ones(9))
    K._sum_squares(np.ones(9))
    tail = np.ones((8, 9))
    K._max_state_norm(tail)
    K._tail_recurrence(tail, 1.0)
    K._classify(0.1, 1.0, 1.0, 1e-3, 1e-6)
    K._state_status(np.ones(9), tail)
    K._finish_cell(0.0, 20, np.ones(9), tail, 1.0, 0, 1e-3, 1e-6, np.zeros(5))
    out = np.zeros(5)
    K.atlas_cell(START, 0.1, 1e-6, a, BETA2, Q2, EPS, 1e-300, 1e-300, 10, 20, 8, 1e-3, 1e-6, out)
    K._atlas_all(np.array([1e-6]), np.array([0.1]), START, a, BETA2, Q2, EPS, 1e-300, 1e-300, 10, 20, 8, 1e-3, 1e-6,
                 np.zeros((1, 5)))
    xy = np.zeros((5, 2))
    K.gallery_orbit(START, 0.1, 1e-6, a, BETA2, Q2, EPS, 1e-300, 10, 20, 5, xy)
    K._gallery_all(np.array([1e-6]), np.array([0.1]), np.array([20]), START, a, BETA2, Q2, EPS, 1e-300, 10, 5,
                   np.zeros((1, 5, 2)))
    K.ftle_gallery_guard(START, 0.1, 1e-6, a, BETA2, Q2, EPS, 1e-300, 10, 20)
    K._ftle_scan_all(np.array([0.1]), 1e-6, START, a, BETA2, Q2, EPS, 1e-300, 10, 20, np.zeros(1))
    K.ftle_windows(START, 0.1, 1e-6, a, BETA2, Q2, EPS, 1e-300, 1e-300, 10, 20, np.zeros(2))
    for kernel in (K.adam_step9, K._reset_tangent, K._guard_atlas, K._guard_gallery, K._sum_squares,
                   K._max_state_norm, K._tail_recurrence, K._classify, K._state_status, K._finish_cell,
                   K.atlas_cell, K._atlas_all, K.gallery_orbit, K._gallery_all, K.ftle_gallery_guard,
                   K._ftle_scan_all, K.ftle_windows):
        assert fma_instructions(kernel) == [], kernel.__name__


# ---------------------------------------------------------------------------
# circles
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def seed_pair():
    """A-0055 PALC record (an A_old solution; used here only as a test initial guess) on 64 nodes."""
    data = np.load(setup_project_paths().frozen / "primary_circles" / "palc_records.npz")
    k1, k2 = centered_to_grid(data["A_0055_Gamma"], 64)
    return CirclePair(k1, k2, float(data["A_0055_omega"]), float(data["A_0055_h"]), "A-0055 (A_old record)")


def test_lift_satisfies_the_beta1_zero_identity(spec, seed_pair):
    seed = AC.lift_rmsprop_pair(seed_pair, spec, 49)
    assert seed.k.shape == (49, 9) and seed.delta == 2 * seed_pair.omega
    image = adam_step(seed.k, seed_pair.h, 0.0, spec)
    shifted = AC.interpolate(seed.k2, AC.grid(49) + seed_pair.omega)
    # A_old circle evaluated under A_sym: the identity holds to the pair's own residual (~1e-9)
    assert np.max(np.abs(image - shifted)) < 1e-8


def test_newton_system_jacobian_matches_finite_differences(spec, seed_pair):
    seed = AC.lift_rmsprop_pair(seed_pair, spec, 9 * 2 + 1)
    k, delta, beta1, h = seed.k, seed.delta, 0.05, seed_pair.h
    residual, jac, beta1_column = AC.invariance_system(k, delta, beta1, h, spec, k)
    rng = np.random.default_rng(3)
    direction = rng.normal(size=k.size + 1) * 1e-7
    dk, dd = direction[:-1].reshape(k.shape), direction[-1]
    plus = AC.invariance_residual(k + dk, delta + dd, beta1, h, spec, k)
    minus = AC.invariance_residual(k - dk, delta - dd, beta1, h, spec, k)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):  # spurious Accelerate matmul flags
        predicted = jac @ direction
    assert np.allclose((plus - minus) / 2, predicted, atol=1e-13, rtol=1e-6)
    db = 1e-7
    fd = (AC.invariance_residual(k, delta, beta1 + db, h, spec, k)
          - AC.invariance_residual(k, delta, beta1 - db, h, spec, k)) / (2 * db)
    assert np.allclose(fd, beta1_column, atol=1e-7)


def test_short_continuation_and_small_momentum_correction(spec, seed_pair):
    seed = AC.lift_rmsprop_pair(seed_pair, spec, 49)
    options = AC.AdamContinuationOptions(max_nodes=4, diagnostics=False)
    branch = AC.continue_adam_circle(seed, spec, options)
    assert branch.count == 4 and np.all(np.diff(branch.beta1) > 0)
    assert branch.beta1[1] == 0.005
    for record in branch.nodes:
        assert record["newton_residual_max"] < 2e-11 and record["offgrid_P_defect"] < 1e-8
    # legacy A_old branch: 0.015235955146863262 and 0.027651127829113647 (A_sym differs by ~1e-12)
    assert abs(branch.beta1[2] - 0.015235955146863262) < 1e-8
    result, record = AC.correct_at_beta1(branch, 0.01, spec, options)
    assert result.converged and record["offgrid_P_defect"] < 1e-8
    with pytest.raises(RmspropError, match="OutOfRange"):
        AC.correct_at_beta1(branch, 0.5, spec, options)


def test_continuation_options_validation():
    with pytest.raises(RmspropError, match="BadGrid"):
        AC.AdamContinuationOptions(nodes=48)
    with pytest.raises(RmspropError, match="BadBounds"):
        AC.AdamNewtonOptions(beta1_bounds=(0.5, 0.1))


# ---------------------------------------------------------------------------
# fp_contract='legacy_clang': fused twins, FMA positive control, legacy bytes
# ---------------------------------------------------------------------------
ARM64 = __import__("platform").machine() in ("arm64", "aarch64")


def test_clang_step_matches_fused_twin(model):
    rng = np.random.default_rng(8)
    for z0 in _states(4):
        t0 = rng.normal(size=9)
        for tangent in (False, True):
            z, t = z0.copy(), t0.copy()
            K.adam_step9_clang(z, t, 0.27, 1.05e-6, model.a, BETA2, Q2, EPS, 1e-300, tangent)
            zt, tt = R.adam_step9(list(z0), list(t0), 0.27, 1.05e-6, model.a.tolist(), BETA2, Q2, EPS, 1e-300, tangent,
                                  fused=True)
            assert np.array_equal(z, np.array(zt))
            if tangent:
                assert np.array_equal(t, np.array(tt))


@pytest.mark.parametrize("h,beta1", [(1.05e-6, 0.272), (1.92e-6, 0.01)])
def test_clang_kernels_match_fused_twins(model, h, beta1):
    args = (BETA2, Q2, EPS, 1e-300, 1e-300, 150, 250, 16, 1e-3, 1e-6)
    out = np.zeros(5)
    K.atlas_cell_clang(START, beta1, h, model.a, *args, out)
    twin = R.atlas_cell(list(START), beta1, h, model.a.tolist(), *args, fused=True)
    assert tuple(out[:3]) == twin[:3] and int(out[3]) == twin[3] and int(out[4]) == twin[4]
    xy = np.zeros((30, 2))
    K.gallery_orbit_clang(START, beta1, h, model.a, BETA2, Q2, EPS, 1e-300, 120, 90, 30, xy)
    assert np.array_equal(xy, np.array(R.gallery_orbit(list(START), beta1, h, model.a.tolist(), BETA2, Q2, EPS, 1e-300,
                                                       120, 90, 30, fused=True)))
    value = K.ftle_gallery_guard_clang(START, beta1, h, model.a, BETA2, Q2, EPS, 1e-300, 80, 160)
    assert value == R.ftle_gallery_guard(list(START), beta1, h, model.a.tolist(), BETA2, Q2, EPS, 1e-300, 80, 160,
                                         fused=True)


def test_contract_modes_differ_and_are_validated(model):
    plain = K.adam_gallery(model.a, K.AdamGalleryOptions(burn=200, measure=100, kept=20,
                                                         measure_overrides=((1.05e-6, 20),)))
    fused = K.adam_gallery(model.a, K.AdamGalleryOptions(burn=200, measure=100, kept=20,
                                                         measure_overrides=((1.05e-6, 20),), fp_contract="legacy_clang"))
    assert not np.array_equal(plain.xy, fused.xy)
    assert "fused multiply-adds of the legacy" in fused.arithmetic and "no FMA" in plain.arithmetic
    for options in (K.AdamAtlasOptions, K.AdamGalleryOptions, K.AdamFtleScanOptions):
        with pytest.raises(RmspropError, match="BadContract"):
            options(fp_contract="on")
    assert K.data_file("adam_atlas", "off") == "adam_atlas.npz"
    assert K.data_file("adam_atlas", "legacy_clang") == "adam_atlas_legacy_clang.npz"


@pytest.mark.skipif(not ARM64, reason="positive control needs a hardware fmadd (arm64)")
def test_clang_kernels_do_contain_fma(model):
    """Positive control for the FMA detector: the legacy_clang kernels are fused by design."""
    a = model.a
    z, t = START.copy(), np.ones(9)
    K.adam_step9_clang(z, t, 0.1, 1e-6, a, BETA2, Q2, EPS, 1e-300, True)
    K._sum_squares_clang(np.ones(9))
    K._max_state_norm_clang(np.ones((8, 9)))
    K.atlas_cell_clang(START, 0.1, 1e-6, a, BETA2, Q2, EPS, 1e-300, 1e-300, 10, 20, 8, 1e-3, 1e-6, np.zeros(5))
    K._atlas_all_clang(np.array([1e-6]), np.array([0.1]), START, a, BETA2, Q2, EPS, 1e-300, 1e-300, 10, 20, 8, 1e-3,
                       1e-6, np.zeros((1, 5)))
    K.gallery_orbit_clang(START, 0.1, 1e-6, a, BETA2, Q2, EPS, 1e-300, 10, 20, 5, np.zeros((5, 2)))
    K._gallery_all_clang(np.array([1e-6]), np.array([0.1]), np.array([20]), START, a, BETA2, Q2, EPS, 1e-300, 10, 5,
                         np.zeros((1, 5, 2)))
    K.ftle_gallery_guard_clang(START, 0.1, 1e-6, a, BETA2, Q2, EPS, 1e-300, 10, 20)
    K._ftle_scan_all_clang(np.array([0.1]), 1e-6, START, a, BETA2, Q2, EPS, 1e-300, 10, 20, np.zeros(1))
    for kernel in (K.adam_step9_clang, K._sum_squares_clang, K._max_state_norm_clang, K.atlas_cell_clang,
                   K._atlas_all_clang, K.gallery_orbit_clang, K._gallery_all_clang, K.ftle_gallery_guard_clang,
                   K._ftle_scan_all_clang):
        assert fma_instructions(kernel) != [], kernel.__name__


def _references():
    paths = setup_project_paths()
    return (json.loads((workflow_folder(paths, "adam_gallery") / "reference_values.json").read_text()),
            json.loads((workflow_folder(paths, "adam_atlas") / "reference_values.json").read_text()))


def test_legacy_clang_reproduces_legacy_gallery_and_scan_bytes(model):
    """Positive control: the legacy_clang kernels give the legacy A_sym_adam_gallery.bin and
    A_sym_adam_h105_ftle.bin bytes (hashes stored in workflows/adam/adam_gallery/reference_values.json)."""
    gallery_reference, _ = _references()
    gallery = K.adam_gallery(model.a, K.AdamGalleryOptions(fp_contract="legacy_clang"))
    assert hashlib.sha256(gallery.legacy_bytes()).hexdigest() == gallery_reference["gallery_legacy_sha256"]
    scan = K.adam_ftle_scan(model.a, K.AdamFtleScanOptions(fp_contract="legacy_clang"))
    assert hashlib.sha256(scan.legacy_bytes()).hexdigest() == gallery_reference["ftle_scan"]["legacy_sha256"]
    # the rounding-sensitive orbits, by content hash
    from rmsprop_dynamics.io.manifest import sha256_array
    for panel in gallery_reference["panels"]:
        if (panel["h"], panel["beta1"]) in C.ROUNDING_SENSITIVE_PANELS:
            assert sha256_array(gallery.panel(panel["h"], panel["beta1"])) == panel["content_sha256"]


@pytest.mark.slow
def test_legacy_clang_reproduces_legacy_atlas_bytes_and_printed_numbers(model):
    _, atlas_reference = _references()
    atlas = K.adam_atlas(model.a, K.AdamAtlasOptions(fp_contract="legacy_clang"))
    assert hashlib.sha256(atlas.legacy_bytes()).hexdigest() == atlas_reference["legacy_sha256"]
    assert atlas.counts() == {int(k): v for k, v in atlas_reference["printed_counts"].items()}
    for beta1, printed in zip((0.0, 0.01, 0.02), atlas_reference["printed_fig16_ftle"]):
        assert f"{atlas.ftle[atlas.cell(1.92e-6, beta1)]:.5f}" == printed


def test_panel_checks_warn_only_at_rounding_sensitive_panels(model):
    options = K.AdamGalleryOptions(groups=((1.05e-6, (0.0, 0.3)),), burn=100, measure=300, kept=200)
    gallery = K.adam_gallery(model.a, options)
    xy0 = gallery.panel(1.05e-6, 0.0)
    fake = dict(C.cloud_statistics(xy0), box=[list(xy0.min(0)), list(xy0.max(0))], occupancy=1, h=1.05e-6, beta1=0.0,
                content_sha256="0" * 64)
    other = dict(fake, h=1.05e-6, beta1=0.3)
    other.update(C.cloud_statistics(gallery.panel(1.05e-6, 0.3)))
    checks, _ = C.gallery_panel_checks(gallery, [fake, other], "test")
    status = {c.key: c.status for c in checks}
    assert status["h=1.05e-06 beta1=0 cloud occupancy ratio"] == "warn"       # sensitive: downgraded
    assert status["h=1.05e-06 beta1=0.3 cloud occupancy ratio"] == "fail"     # not sensitive: decisive
    bitwise, _ = C.gallery_panel_checks(gallery, [fake], "test", fp_contract="legacy_clang")
    assert bitwise[0].mode == "bitwise" and bitwise[0].status == "fail"


# ---------------------------------------------------------------------------
# review follow-up: status, classification rule, validation, branch semantics
# ---------------------------------------------------------------------------
def test_atlas_status_flags_a_diverged_orbit(model):
    """A non-finite state keeps a finite exponent (tangent resets add log 1 = 0); the status records it."""
    bad = START.copy()
    bad[0] = np.nan
    out = np.zeros(5)
    K.atlas_cell(bad, 0.1, 1e-6, model.a, BETA2, Q2, EPS, 1e-300, 1e-300, 10, 40, 8, 1e-3, 1e-6, out)
    assert np.isfinite(out[0]) and int(out[3]) == 4
    assert int(out[4]) == K.STATUS_NONFINITE_STATE + K.STATUS_TANGENT_RESET
    twin = R.atlas_cell(list(bad), 0.1, 1e-6, model.a.tolist(), BETA2, Q2, EPS, 1e-300, 1e-300, 10, 40, 8, 1e-3, 1e-6)
    assert twin[4] == int(out[4]) and twin[3] == 4
    good = np.zeros(5)
    K.atlas_cell(START, 0.1, 1e-6, model.a, BETA2, Q2, EPS, 1e-300, 1e-300, 10, 40, 8, 1e-3, 1e-6, good)
    assert int(good[4]) == 0


def test_atlas_classes_equal_the_survey_rule(model):
    """The kernel classification equals diagnostics.survey.classify_two_parameter (same five-class rule)."""
    from rmsprop_dynamics.diagnostics.survey import classify_two_parameter
    options = K.AdamAtlasOptions(h_intervals=24, beta1_intervals=18, burn=3000, measure=2000)
    atlas = K.adam_atlas(model.a, options)
    assert len(set(atlas.kind.tolist())) >= 3          # the grid exercises several classes
    assert np.array_equal(classify_two_parameter(atlas.ftle, atlas.e1, atlas.e2, options.ftle_threshold,
                                                 options.recurrence_threshold), atlas.kind)
    assert not atlas.kind.flags.writeable and not atlas.status.flags.writeable
    assert atlas.diverged() == 0


def test_entry_points_validate_the_hessian_and_grids(model):
    for call in (lambda a: K.adam_gallery(a, K.AdamGalleryOptions(burn=1, measure=2, kept=1,
                                                                  measure_overrides=((1.05e-6, 1),))),
                 lambda a: K.adam_ftle_scan(a, K.AdamFtleScanOptions(burn=1, measure=1)),
                 lambda a: K.adam_ftle_windows(a, 1e-6, 0.1, 1, 1, 1),
                 lambda a: K.adam_atlas(a, K.AdamAtlasOptions(h_intervals=1, beta1_intervals=1, burn=1, measure=8,
                                                              tail=4))):
        with pytest.raises(RmspropError, match="WrongShape"):
            call(np.eye(2))
    with pytest.raises(RmspropError, match="BadGrid"):
        K.AdamAtlasOptions(beta1_intervals=0)
    with pytest.raises(RmspropError, match="BadStem"):
        K.data_file("adam_other", "off")


def test_branch_converged_means_stop_rule_not_solver_failure(spec, seed_pair):
    """A branch that ends because PALC fails is not 'converged'; its nodes are still converged solutions."""
    seed = AC.lift_rmsprop_pair(seed_pair, spec, 49)
    blocked = AC.AdamContinuationOptions(diagnostics=False, newton=AC.AdamNewtonOptions(beta1_bounds=(-0.02, 0.006)))
    branch = AC.continue_adam_circle(seed, spec, blocked)
    assert branch.stop == AC.STOP_SOLVER and branch.converged is False
    assert all(r["newton_residual_max"] < 2e-11 for r in branch.nodes)
    assert branch.beta1[-1] < 0.006
    normal = AC.continue_adam_circle(seed, spec, AC.AdamContinuationOptions(diagnostics=False, max_nodes=3))
    assert normal.stop == AC.STOP_BETA1 and normal.converged is True


def test_newton_counts_steps_not_residual_evaluations(spec, seed_pair):
    seed = AC.lift_rmsprop_pair(seed_pair, spec, 49)
    result = AC.newton_fixed_beta1(seed.k, seed.delta, 0.0, seed.h, spec, seed.k)
    assert result.converged and result.iterations == len(result.history.values("residual")) - 1
    failed = AC.newton_fixed_beta1(seed.k, seed.delta, 0.0, seed.h, spec, seed.k, AC.AdamNewtonOptions(max_newton=1))
    assert not failed.converged and failed.iterations <= 1 and len(failed.history.values("residual")) == 1


def test_geometry_helpers_are_phase_invariant(spec, seed_pair):
    from rmsprop_dynamics.circles.fourier import spectral_shift
    seed = AC.lift_rmsprop_pair(seed_pair, spec, 49)
    rotated = spectral_shift(np.asarray(seed.k), 0.7)
    assert abs(AC.rms_amplitude_x(rotated) - AC.rms_amplitude_x(seed.k)) < 1e-12
    a, b = AC.geometry_summary(rotated), AC.geometry_summary(seed.k)
    assert np.allclose(a["mean"], b["mean"], atol=1e-13) and np.allclose(a["rms"], b["rms"], atol=1e-13)
    residual = AC.invariance_residual(seed.k, seed.delta, 0.0, seed.h, spec, seed.k)
    assert AC.invariance_defect(seed.k, seed.delta, 0.0, seed.h, spec) == float(np.max(np.abs(residual[:-1])))
    quality = AC.node_quality(seed.k, seed.delta, 0.0, seed.h, spec)
    assert set(quality) == {"residual", "offgrid_P_defect"}


def test_gallery_figure_options_are_validated():
    from rmsprop_dynamics.plotting.adam import GalleryFigureOptions
    with pytest.raises(RmspropError, match="BadContract"):
        GalleryFigureOptions(fp_contract="on")
    with pytest.raises(RmspropError, match="BadPanels"):
        GalleryFigureOptions(beta1s=())
