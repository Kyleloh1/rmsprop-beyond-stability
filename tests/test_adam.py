"""Tests of the autonomous-Adam map, kernels (bitwise twins, no FMA) and circle solver."""

import numpy as np
import pytest

from rmsprop_dynamics import constants
from rmsprop_dynamics.circles import adam_circle as AC
from rmsprop_dynamics.circles.fourier import centered_to_grid
from rmsprop_dynamics.errors import RmspropError
from rmsprop_dynamics.io.checkpoints import CirclePair
from rmsprop_dynamics.kernels import adam as K
from rmsprop_dynamics.kernels import reference_adam as R
from rmsprop_dynamics.kernels._jit import fma_instructions
from rmsprop_dynamics.model.adam import (AdamMapSpec, adam_jacobian, adam_return_with_derivatives, adam_step,
                                     adam_spec, origin_threshold_beta1, origin_threshold_h)
from rmsprop_dynamics.model.maps import rmsprop_step
from rmsprop_dynamics.model.spec import model_spec, load_exact_model
from rmsprop_dynamics.paths import setup_project_paths

START = np.array(K.ADAM_START)
Q2 = constants.ONE_MINUS_BETA_RUNTIME
EPS = constants.EPSILON
BETA2 = constants.BETA


@pytest.fixture(scope="module")
def model():
    """The paper's exact model (A, beta, eps), read from the saved inputs."""
    return load_exact_model(setup_project_paths().saved / "model" / "exact_model.json")


@pytest.fixture(scope="module")
def spec(model):
    """The Adam map parameters for A, with the run-time value of 1 - beta2."""
    return adam_spec(model)


def _states(n=5, seed=4):
    """Return n random Adam states, shape (n, 9), with every W coordinate at least 0.05."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 9)) * 0.4
    z[:, 6:] = np.abs(z[:, 6:]) + 0.05
    return z


# ---------------------------------------------------------------------------
# map
# ---------------------------------------------------------------------------
def test_step_matches_kernel_bitwise(model, spec):
    """One step of the compiled kernel ``adam_step9`` equals ``model.adam.adam_step`` bit for bit."""
    for z0 in _states():
        for h, beta1 in ((1.92e-6, 0.0), (1.05e-6, 0.27), (3e-6, 0.9)):
            z, t = z0.copy(), np.zeros(9)
            K.adam_step9(z, t, beta1, h, model.a, BETA2, Q2, EPS, 1e-300, False)
            assert np.array_equal(z, adam_step(z0, h, beta1, spec))


def test_beta1_zero_is_rmsprop(model, spec):
    """At beta1 = 0 the (X, W) part of an Adam step equals an RMSProp step, and M' = A X, bit for bit."""
    rms = model_spec(model, "runtime")
    for z in _states():
        out = adam_step(z, 1.06e-6, 0.0, spec)
        reference = rmsprop_step(np.concatenate([z[:3], z[6:]]), 1.06e-6, rms)
        assert np.array_equal(np.concatenate([out[:3], out[6:]]), reference)
        assert np.array_equal(out[3:6], np.array([model.a[i, 0] * z[0] + model.a[i, 1] * z[1] + model.a[i, 2] * z[2]
                                                  for i in range(3)]))


def test_jacobian_and_beta1_column_match_finite_differences(spec):
    """``adam_jacobian`` agrees with central differences of ``adam_step`` in the state and in beta1."""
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
    """The tangent vector advanced by the kernel equals DG(z) t formed with ``adam_jacobian``."""
    h, beta1 = 1.92e-6, 0.3
    rng = np.random.default_rng(1)
    for z0 in _states(3):
        t0 = rng.normal(size=9)
        z, t = z0.copy(), t0.copy()
        K.adam_step9(z, t, beta1, h, model.a, BETA2, Q2, EPS, 1e-300, True)
        jac, _ = adam_jacobian(z0, h, beta1, spec)
        assert np.allclose(t, jac @ t0, rtol=1e-12, atol=1e-12)


def test_return_derivatives_match_chain_rule(spec):
    """``adam_return_with_derivatives`` returns G(G(z)) exactly and dP/dbeta1 as central differences give it."""
    z = _states(4)
    image, jac, dbeta1 = adam_return_with_derivatives(z, 1.1e-6, 0.1, spec)
    step = 1e-7
    fd = (adam_step(adam_step(z, 1.1e-6, 0.1 + step, spec), 1.1e-6, 0.1 + step, spec)
          - adam_step(adam_step(z, 1.1e-6, 0.1 - step, spec), 1.1e-6, 0.1 - step, spec)) / (2 * step)
    assert np.allclose(dbeta1, fd, atol=1e-6, rtol=1e-6)
    assert np.array_equal(image, adam_step(adam_step(z, 1.1e-6, 0.1, spec), 1.1e-6, 0.1, spec))


def test_origin_threshold(model):
    """The two threshold formulas are inverse to each other and give the printed values of Figures SM17 and 17."""
    lam = float(np.linalg.eigvalsh(model.a).max())
    beta1_star = origin_threshold_beta1(1.05e-6, lam)
    assert f"{beta1_star:.5f}" == "0.72203"
    assert abs(origin_threshold_h(beta1_star, lam) - 1.05e-6) < 1e-20
    # the dashed curve 2e-7 (1+b)/((1-b) 1.18) of Figure 17 is reproduced bit for bit
    b = np.linspace(0, 0.9, 181)
    assert np.array_equal(origin_threshold_h(b, 1.18, 1e-7), 2e-7 * (1 + b) / ((1 - b) * 1.18))


def test_spec_validation(model):
    """An asymmetric A and beta1 = 1 are rejected."""
    with pytest.raises(RmspropError, match="BadMatrix"):
        AdamMapSpec(a=np.array([[1.0, 2.0, 0], [0, 1, 0], [0, 0, 1]]))
    with pytest.raises(RmspropError, match="BadBeta1"):
        adam_step(START, 1e-6, 1.0, adam_spec(model))


# ---------------------------------------------------------------------------
# kernels: twins, guards, grids, layouts, FMA
# ---------------------------------------------------------------------------
def test_gallery_orbit_and_ftle_match_twins(model):
    """The gallery orbit and the FTLE kernel equal their pure-Python versions bit for bit on short runs."""
    out = np.zeros((40, 2))
    K.gallery_orbit(START, 0.02, 1.92e-6, model.a, BETA2, Q2, EPS, 1e-300, 150, 120, 40, out)
    assert np.array_equal(out, np.array(R.gallery_orbit(list(START), 0.02, 1.92e-6, model.a.tolist(), BETA2, Q2, EPS,
                                                        1e-300, 150, 120, 40)))
    value = K.ftle_gallery_guard(START, 0.3, 1.05e-6, model.a, BETA2, Q2, EPS, 1e-300, 100, 250)
    assert value == R.ftle_gallery_guard(list(START), 0.3, 1.05e-6, model.a.tolist(), BETA2, Q2, EPS, 1e-300, 100, 250)


def test_atlas_and_gallery_norm_guards_differ():
    """A zero or infinite tangent norm is treated as each computation states.

    The atlas replaces a zero norm by the floor and flags a reset at an infinite norm; the gallery
    resets the tangent to e_1 in both cases. Kernels and pure-Python versions agree.
    """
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
    """The compiled median equals the pure-Python median for odd and even lengths."""
    from rmsprop_dynamics.kernels.orientation import median_of
    rng = np.random.default_rng(2)
    for n in (5, 6, 126):
        v = rng.normal(size=n)
        assert median_of(v) == R.median(list(v))


def test_grids_follow_the_stated_operation_order():
    """The h and beta1 grids of the atlas and the scan equal their formulas bit for bit; the gallery has 46 entries."""
    options = K.AdamAtlasOptions()
    hs = options.h_grid()
    expected = [(.10 + (3.20 - .10) * i / 192) * 1e-6 for i in range(193)] + [1.92e-6, 3.00e-6]
    assert np.array_equal(hs, np.array(expected))
    betas = options.beta1_grid()
    assert np.array_equal(betas, np.array([.9 * k / 180 for k in range(181)]))
    assert betas[2] == 0.01 and betas[4] == 0.02
    assert np.array_equal(K.AdamFtleScanOptions().beta1_grid(), np.array([k * .01 for k in range(81)]))
    assert len(K.AdamGalleryOptions().entries()) == 46


def test_options_validation():
    """Window lengths and grid sizes that do not fit together are rejected."""
    with pytest.raises(RmspropError, match="BadWindow"):
        K.AdamAtlasOptions(measure=100, tail=128)
    with pytest.raises(RmspropError, match="BadWindow"):
        K.AdamGalleryOptions(measure=10, kept=50)
    with pytest.raises(RmspropError, match="BadGrid"):
        K.AdamFtleScanOptions(count=200)


def test_small_gallery_and_scan(model):
    """A short gallery and a short FTLE scan have the stated shapes and byte lengths.

    Gallery panels are looked up by (h, beta1), and a pair without a panel is rejected.
    """
    options = K.AdamGalleryOptions(burn=100, measure=300, kept=50, measure_overrides=((1.05e-6, 60),))
    gallery = K.adam_gallery(model.a, options)
    assert gallery.xy.shape == (46, 50, 2)
    assert len(gallery.paper_bytes()) == 46 * (40 + 50 * 16)
    assert np.array_equal(gallery.panel(1.05e-6, 0.272), gallery.xy[list(gallery.beta1).index(0.272)])
    with pytest.raises(RmspropError, match="NoSuchPanel"):
        gallery.panel(1.05e-6, 0.5555)
    scan = K.adam_ftle_scan(model.a, K.AdamFtleScanOptions(burn=100, measure=100))
    assert scan.ftle.shape == (81,) and len(scan.paper_bytes()) == 81 * 16


def test_no_fma_in_compiled_kernels(model):
    """No reference kernel contains an FMA instruction; each is called once first so that it is compiled."""
    a = model.a
    z, t = START.copy(), np.zeros(9)
    K.adam_step9(z, t, 0.1, 1e-6, a, BETA2, Q2, EPS, 1e-300, True)
    K._reset_tangent(np.zeros(9))
    K._guard_atlas(1.0, np.ones(9), 1e-300)
    K._guard_gallery(1.0, np.ones(9))
    K._sum_squares(np.ones(9))
    tail = np.ones((8, 9))
    K._tail_recurrence(tail, 1.0)
    K._classify(0.1, 1.0, 1.0, 1e-3, 1e-6)
    K._state_status(np.ones(9), tail)
    K._finish_cell(0.0, 20, np.ones(9), tail, 1.0, 0, 1e-3, 1e-6, np.zeros(5))
    xy = np.zeros((5, 2))
    K.gallery_orbit(START, 0.1, 1e-6, a, BETA2, Q2, EPS, 1e-300, 10, 20, 5, xy)
    K._gallery_all(np.array([1e-6]), np.array([0.1]), np.array([20]), START, a, BETA2, Q2, EPS, 1e-300, 10, 5,
                   np.zeros((1, 5, 2)))
    K.ftle_gallery_guard(START, 0.1, 1e-6, a, BETA2, Q2, EPS, 1e-300, 10, 20)
    K._ftle_scan_all(np.array([0.1]), 1e-6, START, a, BETA2, Q2, EPS, 1e-300, 10, 20, np.zeros(1))
    for kernel in (K.adam_step9, K._reset_tangent, K._guard_atlas, K._guard_gallery, K._sum_squares,
                   K._tail_recurrence, K._classify, K._state_status, K._finish_cell, K.gallery_orbit,
                   K._gallery_all, K.ftle_gallery_guard, K._ftle_scan_all):
        assert fma_instructions(kernel) == [], kernel.__name__


# ---------------------------------------------------------------------------
# circles
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def seed_pair():
    """The saved starting guess h0p7809 (from pseudo-arclength continuation), sampled on 64 nodes."""
    data = np.load(setup_project_paths().saved / "primary_circles" / "palc_records.npz")
    k1, k2 = centered_to_grid(data["h0p7809_Gamma"], 64)
    return CirclePair(k1, k2, float(data["h0p7809_omega"]), float(data["h0p7809_h"]), "h0p7809 (saved starting guess)")


def test_lift_satisfies_the_beta1_zero_identity(spec, seed_pair):
    """A lifted RMSProp circle pair satisfies G_0(K1(t)) = K2(t + omega) up to the residual of the starting guess."""
    seed = AC.lift_rmsprop_pair(seed_pair, spec, 49)
    assert seed.k.shape == (49, 9) and seed.delta == 2 * seed_pair.omega
    image = adam_step(seed.k, seed_pair.h, 0.0, spec)
    shifted = AC.interpolate(seed.k2, AC.grid(49) + seed_pair.omega)
    # the saved starting guess is not an exact solution: the identity holds to its residual under A (~1e-9)
    assert np.max(np.abs(image - shifted)) < 1e-8


def test_newton_system_jacobian_matches_finite_differences(spec, seed_pair):
    """The Jacobian and the beta1 column of ``invariance_system`` agree with differences of the residual."""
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
    """A four-node continuation in beta1 converges, reaches a recorded value, and can be corrected at beta1 = 0.01."""
    seed = AC.lift_rmsprop_pair(seed_pair, spec, 49)
    options = AC.AdamContinuationOptions(max_nodes=4, diagnostics=False)
    branch = AC.continue_adam_circle(seed, spec, options)
    assert branch.count == 4 and np.all(np.diff(branch.beta1) > 0)
    assert branch.beta1[1] == 0.005
    for record in branch.nodes:
        assert record["newton_residual_max"] < 2e-11 and record["offgrid_P_defect"] < 1e-8
    # regression value of the third node
    assert abs(branch.beta1[2] - 0.015235955146863262) < 1e-8
    result, record = AC.correct_at_beta1(branch, 0.01, spec, options)
    assert result.converged and record["offgrid_P_defect"] < 1e-8
    with pytest.raises(RmspropError, match="OutOfRange"):
        AC.correct_at_beta1(branch, 0.5, spec, options)


def test_continuation_options_validation():
    """An even number of nodes and reversed beta1 bounds are rejected."""
    with pytest.raises(RmspropError, match="BadGrid"):
        AC.AdamContinuationOptions(nodes=48)
    with pytest.raises(RmspropError, match="BadBounds"):
        AC.AdamNewtonOptions(beta1_bounds=(0.5, 0.1))


# ---------------------------------------------------------------------------
# fp_contract='fma': fused twins and FMA positive control
# ---------------------------------------------------------------------------
ARM64 = __import__("platform").machine() in ("arm64", "aarch64")


def test_fused_step_matches_its_twin(model):
    """The step with fused multiply-adds equals its pure-Python version bit for bit, with and without tangent."""
    rng = np.random.default_rng(8)
    for z0 in _states(4):
        t0 = rng.normal(size=9)
        for tangent in (False, True):
            z, t = z0.copy(), t0.copy()
            K.adam_step9_fused(z, t, 0.27, 1.05e-6, model.a, BETA2, Q2, EPS, 1e-300, tangent)
            zt, tt = R.adam_step9(list(z0), list(t0), 0.27, 1.05e-6, model.a.tolist(), BETA2, Q2, EPS, 1e-300, tangent,
                                  fused=True)
            assert np.array_equal(z, np.array(zt))
            if tangent:
                assert np.array_equal(t, np.array(tt))


@pytest.mark.parametrize("h,beta1", [(1.05e-6, 0.272), (1.92e-6, 0.01)])
def test_fused_kernels_match_their_twins(model, h, beta1):
    """The gallery orbit and FTLE kernels with fused multiply-adds equal their pure-Python versions bit for bit."""
    xy = np.zeros((30, 2))
    K.gallery_orbit_fused(START, beta1, h, model.a, BETA2, Q2, EPS, 1e-300, 120, 90, 30, xy)
    assert np.array_equal(xy, np.array(R.gallery_orbit(list(START), beta1, h, model.a.tolist(), BETA2, Q2, EPS, 1e-300,
                                                       120, 90, 30, fused=True)))
    value = K.ftle_gallery_guard_fused(START, beta1, h, model.a, BETA2, Q2, EPS, 1e-300, 80, 160)
    assert value == R.ftle_gallery_guard(list(START), beta1, h, model.a.tolist(), BETA2, Q2, EPS, 1e-300, 80, 160,
                                         fused=True)


def test_contract_modes_differ_and_are_validated(model):
    """The fused and unfused galleries differ, say so in ``arithmetic`` and use separate file names.

    Any other arithmetic mode is rejected.
    """
    plain = K.adam_gallery(model.a, K.AdamGalleryOptions(burn=200, measure=100, kept=20,
                                                         measure_overrides=((1.05e-6, 20),)))
    fused = K.adam_gallery(model.a, K.AdamGalleryOptions(burn=200, measure=100, kept=20,
                                                         measure_overrides=((1.05e-6, 20),), fp_contract="fma"))
    assert not np.array_equal(plain.xy, fused.xy)
    assert "fused multiply-adds" in fused.arithmetic and "no FMA" in plain.arithmetic
    for options in (K.AdamAtlasOptions, K.AdamGalleryOptions, K.AdamFtleScanOptions):
        with pytest.raises(RmspropError, match="BadContract"):
            options(fp_contract="on")
    assert K.data_file("adam_gallery", "off") == "adam_gallery.npz"
    assert K.data_file("adam_gallery", "fma") == "adam_gallery_fma.npz"


@pytest.mark.skipif(not ARM64, reason="positive control needs a hardware fmadd (arm64)")
def test_fused_kernels_do_contain_fma(model):
    """Every fused kernel contains FMA instructions, which shows that ``fma_instructions`` can find them."""
    a = model.a
    z, t = START.copy(), np.ones(9)
    K.adam_step9_fused(z, t, 0.1, 1e-6, a, BETA2, Q2, EPS, 1e-300, True)
    K._sum_squares_fused(np.ones(9))
    K._max_state_norm_fused(np.ones((8, 9)))
    K.gallery_orbit_fused(START, 0.1, 1e-6, a, BETA2, Q2, EPS, 1e-300, 10, 20, 5, np.zeros((5, 2)))
    K._gallery_all_fused(np.array([1e-6]), np.array([0.1]), np.array([20]), START, a, BETA2, Q2, EPS, 1e-300, 10, 5,
                         np.zeros((1, 5, 2)))
    K.ftle_gallery_guard_fused(START, 0.1, 1e-6, a, BETA2, Q2, EPS, 1e-300, 10, 20)
    K._ftle_scan_all_fused(np.array([0.1]), 1e-6, START, a, BETA2, Q2, EPS, 1e-300, 10, 20, np.zeros(1))
    for kernel in (K.adam_step9_fused, K._sum_squares_fused, K._max_state_norm_fused, K.gallery_orbit_fused,
                   K._gallery_all_fused, K.ftle_gallery_guard_fused, K._ftle_scan_all_fused):
        assert fma_instructions(kernel) != [], kernel.__name__


# ---------------------------------------------------------------------------
# status, classification rule, validation, branch semantics
# ---------------------------------------------------------------------------
def test_survey_cell_status_flags_a_diverged_orbit(model):
    """A non-finite state keeps a finite exponent (tangent resets add log 1 = 0); the status records it."""
    from rmsprop_dynamics.kernels.survey_adam import survey_adam_cell_fused
    bad = START.copy()
    bad[0] = np.nan
    out = np.zeros(5)
    survey_adam_cell_fused(bad, 0.1, 1e-6, model.a, BETA2, Q2, EPS, 1e-300, 1e-300, 10, 40, 8, 2e-4, 1e-6, out)
    assert np.isfinite(out[0]) and int(out[3]) == 4
    assert int(out[4]) == 1 + 2  # status bits: 1 a non-finite state or tail, 2 a tangent reset
    good = np.zeros(5)
    survey_adam_cell_fused(START, 0.1, 1e-6, model.a, BETA2, Q2, EPS, 1e-300, 1e-300, 10, 40, 8, 2e-4, 1e-6, good)
    assert int(good[4]) == 0


def test_entry_points_validate_the_hessian_and_grids(model):
    """A Hessian that is not 3x3, an empty grid and an unknown file stem are rejected."""
    for call in (lambda a: K.adam_gallery(a, K.AdamGalleryOptions(burn=1, measure=2, kept=1,
                                                                  measure_overrides=((1.05e-6, 1),))),
                 lambda a: K.adam_ftle_scan(a, K.AdamFtleScanOptions(burn=1, measure=1))):
        with pytest.raises(RmspropError, match="WrongShape"):
            call(np.eye(2))
    with pytest.raises(RmspropError, match="BadGrid"):
        K.AdamAtlasOptions(beta1_intervals=0)
    with pytest.raises(RmspropError, match="BadStem"):
        K.data_file("adam_other", "off")


def test_branch_converged_means_stop_rule_not_solver_failure(spec, seed_pair):
    """A branch that ends because the continuation step fails is not 'converged', although its nodes are solutions.

    A branch that ends at its node limit is 'converged'.
    """
    seed = AC.lift_rmsprop_pair(seed_pair, spec, 49)
    blocked = AC.AdamContinuationOptions(diagnostics=False, newton=AC.AdamNewtonOptions(beta1_bounds=(-0.02, 0.006)))
    branch = AC.continue_adam_circle(seed, spec, blocked)
    assert branch.stop == AC.STOP_SOLVER and branch.converged is False
    assert all(r["newton_residual_max"] < 2e-11 for r in branch.nodes)
    assert branch.beta1[-1] < 0.006
    normal = AC.continue_adam_circle(seed, spec, AC.AdamContinuationOptions(diagnostics=False, max_nodes=3))
    assert normal.stop == AC.STOP_BETA1 and normal.converged is True


def test_newton_counts_steps_not_residual_evaluations(spec, seed_pair):
    """``iterations`` counts Newton steps, one fewer than the recorded residuals.

    With a limit of one iteration the solve is reported as not converged.
    """
    seed = AC.lift_rmsprop_pair(seed_pair, spec, 49)
    result = AC.newton_fixed_beta1(seed.k, seed.delta, 0.0, seed.h, spec, seed.k)
    assert result.converged and result.iterations == len(result.history.values("residual")) - 1
    failed = AC.newton_fixed_beta1(seed.k, seed.delta, 0.0, seed.h, spec, seed.k, AC.AdamNewtonOptions(max_newton=1))
    assert not failed.converged and failed.iterations <= 1 and len(failed.history.values("residual")) == 1


def test_geometry_helpers_are_phase_invariant(spec, seed_pair):
    """The amplitude and the summary of a circle do not change when its phase is shifted.

    The invariance defect equals the largest entry of the residual without the phase equation.
    """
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
    """An unknown arithmetic mode and an empty list of panels are rejected."""
    from rmsprop_dynamics.plotting.adam import GalleryFigureOptions
    with pytest.raises(RmspropError, match="BadContract"):
        GalleryFigureOptions(fp_contract="on")
    with pytest.raises(RmspropError, match="BadPanels"):
        GalleryFigureOptions(beta1s=())
