"""Tests of the invariant-circle library (circles.correct, quality, cocycle, project, continuation, fourier).

The tests use the small saved seeds (C0 at h = 1.0514e-6 on 384 nodes and the
PALC record h0p5579 on 64 nodes) so they run in seconds; the 2048-node
corrections are exercised by the shared script ``compute_circles_h1p0514``.
"""

import numpy as np
import pytest
from scipy.optimize import root

from rmsprop_dynamics.circles import fourier
from rmsprop_dynamics.circles.cocycle import (NormalRateOptions, SplineCircle, birkhoff_weights, cocycle_rates,
                                          direct_normal_cocycle, householder_normal, normal_cocycle_matrices,
                                          normal_rate_trials, normal_rates)
from rmsprop_dynamics.circles.continuation import (continue_in_amplitude, continue_in_h, correct_circle_pair_amplitude,
                                               seed_from_floquet)
from rmsprop_dynamics.circles.correct import (CircleCorrectionOptions, circle_pair_jacobian, circle_pair_residual,
                                          correct_circle_pair)
from rmsprop_dynamics.circles.project import project_points
from rmsprop_dynamics.circles.quality import (FFTVerificationOptions, InvarianceGateOptions, QualityOptions,
                                          circle_quality, direct_point_defects, exchange_defect_at_phases,
                                          invariance_gate, solve_and_verify, verify_pair_fft)
from rmsprop_dynamics.constants import H_COMMON
from rmsprop_dynamics.errors import RmspropError
from rmsprop_dynamics.io.checkpoints import load_circle_pair
from rmsprop_dynamics.model.maps import matvec, rmsprop_return_jacobian
from rmsprop_dynamics.model.spec import model_spec, load_exact_model
from rmsprop_dynamics.paths import setup_project_paths

H_C = 5.52222459685552e-7  # primary crossing (regression value), used only to scale test expectations


@pytest.fixture(scope="module")
def paths():
    """The folders of the repository."""
    return setup_project_paths()


@pytest.fixture(scope="module")
def spec(paths):
    """The RMSProp map parameters for A, with the run-time value of 1 - beta."""
    return model_spec(load_exact_model(paths.saved / "model" / "exact_model.json"), "runtime")


@pytest.fixture(scope="module")
def c0(paths):
    """Saved C0 starting guess (384 nodes); it solves the circle-pair equations to 2e-15."""
    return load_circle_pair(paths.saved / "circles_h1p0514" / "C0_1.05140000.npz", h=H_COMMON)


@pytest.fixture(scope="module")
def h0p5579(paths):
    """The saved starting guess h0p5579 as (K1, K2, omega, h), sampled on 64 nodes."""
    with np.load(paths.saved / "primary_circles" / "palc_records.npz") as data:
        gamma, h, omega = data["h0p5579_Gamma"].copy(), float(data["h0p5579_h"]), float(data["h0p5579_omega"])
    k1, k2 = fourier.centered_to_grid(gamma, 64)
    return k1, k2, omega, h


@pytest.fixture(scope="module")
def birth(spec):
    """Two circle pairs (32 nodes) just above the Neimark-Sacker point, with prescribed amplitudes 1e-3 and 2e-3.

    Returns the critical multiplier, the direction in which the amplitude is measured, and the two results.
    """
    h = 5.5222246e-7
    c = spec.epsilon / h
    x = root(lambda v: matvec(spec.a, v) - 2 * c * v / (1 - 2 * np.abs(v)), [.2756, -.3633, -.2570], tol=1e-12).x
    z = np.r_[x, np.abs(matvec(spec.a, x))]
    values, vectors = np.linalg.eig(rmsprop_return_jacobian(z, h, spec))
    k = int(np.argmax(np.abs(values) * (values.imag > 0)))
    mu, v = values[k], vectors[:, k] / np.linalg.norm(vectors[:, k])
    direction = np.real(v) / np.linalg.norm(np.real(v))
    results = []
    for s in (1e-3, 2e-3):
        k1, k2, omega = seed_from_floquet(z, h, spec, mu, v, s / (2 * np.linalg.norm(np.real(v))), 32)
        results.append(correct_circle_pair_amplitude(k1, k2, omega, h, spec, direction, s))
    return dict(mu=mu, direction=direction, results=results)


def _smooth_perturbation(m, seed, size):
    """Return a random trigonometric polynomial of degree 3 on m nodes, shape (m, 6), with largest entry ``size``."""
    rng = np.random.default_rng(seed)
    theta = 2 * np.pi * np.arange(m) / m
    out = np.zeros((m, 6))
    for k in range(1, 4):
        out += np.outer(np.cos(k * theta), rng.normal(size=6)) + np.outer(np.sin(k * theta), rng.normal(size=6))
    return size * out / np.max(np.abs(out))


# ----------------------------------------------------------------- correction

def test_solved_circle_needs_no_newton_step(c0, spec):
    """A circle pair that already solves the equations is returned unchanged after zero Newton steps."""
    result = correct_circle_pair(c0.k1, c0.k2, c0.omega, H_COMMON, spec)
    assert result.converged and result.iterations == 0
    assert result.residual < 1e-14
    assert np.array_equal(result.k1, c0.k1) and result.omega == c0.omega


def test_newton_converges_back_to_a_solved_circle(c0, spec):
    """From a perturbed pair Newton's method returns to the solved one, with decreasing residuals."""
    m = c0.nodes
    k1 = c0.k1 + _smooth_perturbation(m, 1, 1e-6)
    k2 = c0.k2 + _smooth_perturbation(m, 2, 1e-6)
    result = correct_circle_pair(k1, k2, c0.omega + 1e-7, H_COMMON, spec, CircleCorrectionOptions(tolerance=1e-14))
    assert result.converged and 1 <= result.iterations <= 6
    residuals = result.history.values("residual")
    assert residuals[-1] < 1e-14 and all(b < a for a, b in zip(residuals, residuals[1:]))
    assert abs(result.omega - c0.omega) < 1e-12
    aligned = fourier.align_pair_phase((c0.k1, c0.k2), (result.k1, result.k2))
    assert aligned.max_node_distance < 1e-11 and not aligned.swapped


def test_iteration_cap_judges_the_phase_row(c0, spec):
    """When the iteration limit is reached, the reported residual includes the phase equation."""
    anchor, direction = c0.k1[0] + 1e-3 * np.eye(6)[0], np.eye(6)[0]
    result = correct_circle_pair(c0.k1, c0.k2, c0.omega, H_COMMON, spec,
                                 CircleCorrectionOptions(max_iterations=1, tolerance=1e-15, raise_on_failure=False),
                                 anchor=anchor, direction=direction)
    phase = abs(np.dot(result.k1[0] - anchor, direction))
    r1, r2 = circle_pair_residual(result.k1, result.k2, result.omega, H_COMMON, spec)
    assert result.residual == max(np.max(np.abs(r1)), np.max(np.abs(r2)), phase)
    assert result.converged == (result.residual < 1e-15)


def test_inplace_lu_and_numpy_solver_agree(c0, spec):
    """The two linear solvers take the same number of Newton steps and give the same pair."""
    k1 = c0.k1 + _smooth_perturbation(c0.nodes, 3, 1e-7)
    a = correct_circle_pair(k1, c0.k2, c0.omega, H_COMMON, spec, CircleCorrectionOptions(linear_solver="lu_inplace"))
    b = correct_circle_pair(k1, c0.k2, c0.omega, H_COMMON, spec, CircleCorrectionOptions(linear_solver="numpy"))
    assert a.iterations == b.iterations
    assert np.max(np.abs(a.k1 - b.k1)) < 1e-13 and abs(a.omega - b.omega) < 1e-14


def test_jacobian_matches_finite_differences(h0p5579, spec):
    """The Newton matrix agrees with central differences of the residual.

    M is odd: for even M the omega column is inexact in the Nyquist mode (as in the saved computations).
    """
    k1, k2, omega, h = h0p5579
    m = 9
    k1, k2 = fourier.resample(k1, m), fourier.resample(k2, m)
    eta = fourier.spectral_derivative(k1)[0]
    eta /= np.linalg.norm(eta)
    jac = circle_pair_jacobian(k1, k2, omega, h, spec, eta)

    def full(u):
        """Return the stacked residual of the pair and the phase equation for the unknowns u = (K1, K2, omega)."""
        a, b, w = u[:6 * m].reshape(m, 6), u[6 * m:12 * m].reshape(m, 6), u[12 * m]
        r1, r2 = circle_pair_residual(a, b, w, h, spec)
        return np.concatenate((r1.ravel(), r2.ravel(), [np.dot(a[0], eta)]))

    u = np.concatenate((k1.ravel(), k2.ravel(), [omega]))
    step = 1e-7
    numeric = np.column_stack([(full(u + step * e) - full(u - step * e)) / (2 * step) for e in np.eye(len(u))])
    assert np.max(np.abs(numeric - jac)) < 1e-7


def test_failure_is_reported_or_raised(c0, spec):
    """A correction that fails says so in its result, or raises ``RmspropError`` if asked to."""
    bad = c0.k1 + _smooth_perturbation(c0.nodes, 4, 0.3)
    result = correct_circle_pair(bad, c0.k2, c0.omega, H_COMMON, spec,
                                 CircleCorrectionOptions(max_iterations=2, raise_on_failure=False))
    assert not result.converged and result.failure
    with pytest.raises(RmspropError, match="CorrectorFailed"):
        correct_circle_pair(bad, c0.k2, c0.omega, H_COMMON, spec, CircleCorrectionOptions(max_iterations=2))


def test_options_are_validated():
    """Each options class of the circle library rejects an invalid value."""
    with pytest.raises(RmspropError):
        CircleCorrectionOptions(tolerance=0)
    with pytest.raises(RmspropError):
        CircleCorrectionOptions(linear_solver="gmres")
    with pytest.raises(RmspropError):
        NormalRateOptions(horizons=())
    with pytest.raises(RmspropError):
        QualityOptions(test_nodes=2)
    with pytest.raises(RmspropError):
        FFTVerificationOptions(direct_points=0)


# ----------------------------------------------------------------- gates

def test_quality_and_gate_accept_a_solved_circle(c0, spec):
    """A solved pair passes the acceptance test, and its defects between grid points are below 1e-13."""
    quality = circle_quality(c0.k1, c0.k2, c0.omega, H_COMMON, spec)
    independent = verify_pair_fft(c0.k1, c0.k2, c0.omega, H_COMMON, spec, FFTVerificationOptions(min_test_nodes=4096))
    assert quality.test_nodes == 2048 and len(quality.offgrid_each) == 3 and independent.grid == 4096
    assert quality.offgrid < 1e-13 and independent.offgrid < 1e-13 and independent.return_offgrid < 1e-13
    gate = invariance_gate(True, quality, independent)
    assert gate.passed and gate.offgrid_pass and gate.tail_pass and gate.tangent_pass and gate.memory_pass
    assert gate.as_dict()["thresholds"]["max_offgrid"] == 1e-10


def test_solve_and_verify_reproduces_the_sequence(c0, spec):
    """``solve_and_verify`` gives the same results as calling the correction, the quality check and the gate in turn."""
    verified = solve_and_verify(c0.k1, c0.k2, c0.omega, H_COMMON, spec,
                                verification=FFTVerificationOptions(min_test_nodes=4096))
    quality = circle_quality(c0.k1, c0.k2, c0.omega, H_COMMON, spec)
    assert verified.gate.passed and verified.correction.iterations == 0
    assert verified.quality.offgrid == quality.offgrid
    assert set(verified.record()) >= {"corrector", "on_grid_quality", "independent_offgrid", "gate"}


def test_gate_rejects_an_aliased_grid(paths, spec):
    """The gate rejects a pair that solves the equations on its grid but not between the grid points.

    The saved C1 starting guess on 1024 nodes is aliased: small on-grid residual, 1.8e-9 off-grid defect.
    """
    c1 = load_circle_pair(paths.saved / "circles_h1p0514" / "C1_1.05140000.npz", h=H_COMMON)
    r1, r2 = circle_pair_residual(c1.k1, c1.k2, c1.omega, H_COMMON, spec)
    assert max(np.max(np.abs(r1)), np.max(np.abs(r2))) < 1e-14
    quality = circle_quality(c1.k1, c1.k2, c1.omega, H_COMMON, spec)
    independent = verify_pair_fft(c1.k1, c1.k2, c1.omega, H_COMMON, spec, FFTVerificationOptions(test_nodes=4096))
    gate = invariance_gate(True, quality, independent)
    assert not gate.passed and not gate.offgrid_pass and 1e-10 < gate.max_offgrid < 1e-8
    assert invariance_gate(True, quality, independent, InvarianceGateOptions(max_offgrid=1e-8)).passed


def test_gate_rejects_unconverged_or_perturbed_circles(c0, spec):
    """The gate rejects a perturbed pair, and also a good pair whose correction did not converge."""
    bad = c0.k1 + _smooth_perturbation(c0.nodes, 5, 1e-6)
    quality = circle_quality(bad, c0.k2, c0.omega, H_COMMON, spec)
    independent = verify_pair_fft(bad, c0.k2, c0.omega, H_COMMON, spec)
    assert quality.offgrid > 1e-8
    assert not invariance_gate(True, quality, independent).passed
    good_q = circle_quality(c0.k1, c0.k2, c0.omega, H_COMMON, spec)
    good_i = verify_pair_fft(c0.k1, c0.k2, c0.omega, H_COMMON, spec)
    assert not invariance_gate(False, good_q, good_i).passed


def test_exchange_defect_at_phases_matches_quality(c0, spec):
    """``exchange_defect_at_phases`` gives the off-grid defect of ``circle_quality`` at the same phases."""
    theta = 2 * np.pi * (np.arange(2048) + np.sqrt(2) / 10) / 2048
    value = exchange_defect_at_phases(c0.k1, c0.k2, c0.omega, H_COMMON, spec, theta)
    quality = circle_quality(c0.k1, c0.k2, c0.omega, H_COMMON, spec)
    assert value == quality.offgrid_each[0]


def test_direct_point_defects_match_the_fft_check(c0, spec):
    """``direct_point_defects`` repeats the values of ``verify_pair_fft`` and rejects NaN input."""
    independent = verify_pair_fft(c0.k1, c0.k2, c0.omega, H_COMMON, spec)
    theta = np.random.default_rng(935).uniform(0, 2 * np.pi, 41)
    exchange, returned = direct_point_defects(c0.k1, c0.k2, c0.omega, H_COMMON, spec, theta)
    assert (exchange, returned) == (independent.direct_point_exchange, independent.direct_point_return)
    with pytest.raises(RmspropError, match="NonFinite"):
        direct_point_defects(c0.k1 * np.nan, c0.k2, c0.omega, H_COMMON, spec, theta)


# ----------------------------------------------------------------- cocycle and rates

def test_householder_normal_frame():
    """The frames are orthogonal, their first column is the unit tangent and the others are normal to it."""
    tangents = np.random.default_rng(6).normal(size=(20, 6))
    q = householder_normal(tangents)
    unit = tangents / np.linalg.norm(tangents, axis=1, keepdims=True)
    assert np.allclose(np.einsum("nij,nkj->nik", q, q), np.eye(6)[None], atol=1e-14)
    assert np.allclose(q[:, :, 0], unit, atol=1e-14)
    assert np.allclose(np.einsum("ni,nij->nj", unit, q[:, :, 1:]), 0, atol=1e-14)


def test_birkhoff_weights():
    """The weights are nonnegative and symmetric, sum to one and are largest in the middle."""
    w = birkhoff_weights(1000)
    assert abs(w.sum() - 1) < 1e-14 and np.all(w >= 0) and np.allclose(w, w[::-1]) and w[500] == w.max()


def test_rates_of_a_synthetic_cocycle():
    """``cocycle_rates`` recovers the exponents of a cocycle that is known exactly.

    N_k = R(t_{k+1})^T D R(t_k) with R(t) orthogonal and D block diagonal, with a rotation of
    modulus exp(a) and real rates b > c > d. The frames R cancel in the product, so the exponents
    per step are (a, a, b, c, d). The sign counts follow the threshold.
    """
    a, b, c, d = -1e-3, -0.05, -0.2, -1.0
    phi = 0.3
    D = np.zeros((5, 5))
    D[:2, :2] = np.exp(a) * np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
    D[2, 2], D[3, 3], D[4, 4] = np.exp(b), np.exp(c), np.exp(d)
    generator = np.random.default_rng(7).normal(size=(5, 5))
    generator = generator - generator.T

    def rotation(t):
        """Return the orthogonal matrix exp(sin(t) S) of the skew-symmetric matrix S above."""
        values, vectors = np.linalg.eig(generator)
        return np.real(vectors @ np.diag(np.exp(values * np.sin(t))) @ np.linalg.inv(vectors))

    omega = 0.1 * (np.sqrt(5) - 1)
    n = 512 + 8192
    theta = np.arange(n + 1) * 2 * omega
    frames = [rotation(t) for t in theta]
    matrices = np.array([frames[k + 1].T @ D @ frames[k] for k in range(n)])
    rows = cocycle_rates(matrices, pull=512, horizons=(4096, 8192), frame_seed=2, sign_threshold=1e-4)
    for row in rows:
        rates = np.array(row["weighted"])
        assert abs(row["rank2_mean"] - a) < 1e-12
        assert np.allclose(rates[2:], [b, c, d], atol=1e-12)
        assert row["count_negative"] == 5 and row["count_positive"] == 0 and row["sign_threshold"] == 1e-4
    strict = cocycle_rates(matrices, pull=512, horizons=(8192,), sign_threshold=0.1)[0]
    assert strict["count_negative"] == 2 and strict["sign_threshold"] == 0.1


def test_spline_cocycle_matches_direct_cocycle(c0, spec):
    """The normal cocycle from spline tables agrees with the one from Fourier sums to 1e-9."""
    theta = np.random.default_rng(2).uniform(-3, 9, 64)
    direct = direct_normal_cocycle(c0.k1, c0.k2, c0.omega, H_COMMON, spec, theta)
    spline = normal_cocycle_matrices(c0.k1, c0.k2, c0.omega, H_COMMON, spec, theta, grid=16384)
    assert np.max(np.abs(direct - spline)) < 1e-9


def test_spline_reuse_is_bound_to_k1_and_grid(c0, spec):
    """A spline table made for another circle or another grid size is rejected."""
    splines = SplineCircle(c0.k1, 4096)
    theta = np.array([0.1, 0.2])
    normal_cocycle_matrices(c0.k1, c0.k2, c0.omega, H_COMMON, spec, theta, 4096, splines)
    with pytest.raises(RmspropError, match="SplineMismatch"):
        normal_cocycle_matrices(c0.k2, c0.k1, c0.omega, H_COMMON, spec, theta, 4096, splines)
    with pytest.raises(RmspropError, match="SplineMismatch"):
        normal_rates(c0.k1, c0.k2, c0.omega, H_COMMON, spec, NormalRateOptions(grid=8192, horizons=(64,), pull=0),
                     splines)


def test_normal_cocycle_is_the_projected_return_jacobian(c0, spec):
    """The normal cocycle at one phase equals Q_1^T DP Q_0 with the normal frames at both ends."""
    theta = np.array([0.4])
    z = fourier.evaluate_grid(c0.k1, theta)
    jac = rmsprop_return_jacobian(z, H_COMMON, spec)[0]
    tangent = fourier.evaluate_grid(fourier.spectral_derivative(c0.k1), theta)
    tangent_next = fourier.evaluate_grid(fourier.spectral_derivative(c0.k1), theta + 2 * c0.omega)
    q0, q1 = householder_normal(tangent)[0][:, 1:], householder_normal(tangent_next)[0][:, 1:]
    expected = q1.T @ jac @ q0
    assert np.max(np.abs(direct_normal_cocycle(c0.k1, c0.k2, c0.omega, H_COMMON, spec, theta)[0] - expected)) < 1e-12


def test_c0_normal_rates_are_negative(c0, spec):
    """All five normal rates of C0 are negative, and the mean of the leading two is close to its long-run value."""
    rates = normal_rates(c0.k1, c0.k2, c0.omega, H_COMMON, spec,
                         NormalRateOptions(horizons=(16384,), pull=1024, grid=16384, sign_threshold=1e-7))
    row = rates.rows[0]
    assert row["sign_threshold"] == 1e-7 and row["count_negative"] == 5 and row["count_positive"] == 0
    # the mean per P at 131072 returns, which the estimate at 16384 returns matches to 1e-9
    assert abs(row["rank2_mean"] - (-1.2244234688e-6)) < 1e-9


def test_normal_rate_trials_collects_every_phase(c0, spec):
    """``normal_rate_trials`` has one row per phase and horizon, equal to those of separate ``normal_rates`` calls."""
    options = NormalRateOptions(horizons=(4096, 8192), pull=512, grid=4096, sign_threshold=1e-7)
    trials = normal_rate_trials(c0.k1, c0.k2, c0.omega, H_COMMON, spec, (0.0, 0.713), options)
    assert len(trials.trials) == 4 and trials.sign_threshold == 1e-7
    assert [(t["phase"], t["horizon"]) for t in trials.trials] == [(0.0, 4096), (0.0, 8192), (0.713, 4096),
                                                                   (0.713, 8192)]
    single = normal_rates(c0.k1, c0.k2, c0.omega, H_COMMON, spec,
                          NormalRateOptions(phase=0.713, horizons=(4096, 8192), pull=512, grid=4096,
                                            sign_threshold=1e-7))
    assert trials.trial(8192, 0.713)["weighted"] == single.row(8192)["weighted"]
    assert trials.leading_spread == max(trials.leading) - min(trials.leading)


# ----------------------------------------------------------------- projection and alignment

def test_projection_of_points_on_the_circle(c0):
    """Points on the pair are projected onto themselves, with the right circle and phase."""
    theta = np.random.default_rng(8).uniform(0, 2 * np.pi, 50)
    points = np.vstack([fourier.evaluate_grid(c0.k1, theta), fourier.evaluate_grid(c0.k2, theta)])
    result = project_points(c0.k1, c0.k2, points)
    assert np.max(result.distance) < 1e-12
    assert np.array_equal(result.component, np.r_[np.zeros(50, int), np.ones(50, int)])
    assert not result.component.flags.writeable and not result.phase.flags.writeable
    assert np.all((result.phase >= 0) & (result.phase < 2 * np.pi))
    phase_error = np.angle(np.exp(1j * (result.phase[:50] - theta)))
    assert np.max(np.abs(phase_error)) < 1e-9


def test_alignment_recovers_a_shift_and_a_swap(c0):
    """``align_pair_phase`` undoes a phase shift and an exchange of the two circles."""
    shifted = (fourier.spectral_shift(c0.k2, 0.7), fourier.spectral_shift(c0.k1, 0.7))
    aligned = fourier.align_pair_phase((c0.k1, c0.k2), shifted)
    assert aligned.swapped and aligned.max_node_distance < 1e-13
    assert abs(np.angle(np.exp(1j * (aligned.shift + 0.7)))) < 1e-13
    assert not aligned.k1.flags.writeable


# ----------------------------------------------------------------- continuation near the birth

def test_amplitude_anchored_newton_near_the_birth(birth, h0p5579):
    """Near the birth the amplitude grows like sqrt(h - h_c) and omega is close to that of the saved circle."""
    first, second = birth["results"]
    assert first.converged and second.converged and first.iterations <= 4 and second.iterations <= 4
    # Amplitude grows like sqrt(h - h_c): doubling the amplitude quadruples h - h_c.
    ratio = (second.h - H_C) / (first.h - H_C)
    assert 3.9 < ratio < 4.1
    assert abs(first.omega - h0p5579[2]) < 1e-3


def test_continue_in_amplitude_stops_past_the_target(birth, spec):
    """The continuation in the amplitude stops at the first circle past ``stop_h``.

    If the amplitudes end before that, it reports that ``stop_h`` was not reached.
    """
    first, second = birth["results"]
    stop_h = H_C + 2e-11
    chain = continue_in_amplitude(first, second, [3e-3, 4e-3, 6e-3, 8e-3, 1.2e-2, 1.6e-2], spec, birth["direction"],
                                  stop_h=stop_h)
    hs = [c.h for c in chain.chain]
    assert chain.converged and chain.reached_stop_h and hs[-1] >= stop_h > hs[-2]
    assert all(b > a for a, b in zip(hs, hs[1:]))
    short = continue_in_amplitude(first, second, [3e-3], spec, birth["direction"], stop_h=H_C + 1e-9)
    assert short.reached_stop_h is False and len(short.chain) == 3


def test_continue_in_h_follows_the_branch(birth, spec):
    """The continuation in h converges at each target value and stays on the growing branch."""
    first, second = birth["results"]
    chain = continue_in_amplitude(first, second, [3e-3, 4e-3, 6e-3, 8e-3], spec, birth["direction"]).chain
    a, b = chain[-2], chain[-1]
    targets = [b.h + (k + 1) * (b.h - a.h) for k in range(3)]
    result = continue_in_h((a.k1, a.k2, a.omega, a.h), (b.k1, b.k2, b.omega, b.h), targets, spec,
                           CircleCorrectionOptions(tolerance=1e-13, raise_on_failure=False))
    assert result.converged and result.final.h == targets[-1] and len(result.steps) == 3
    assert all(step.residual < 1e-13 for step in result.steps)
    # The amplitude keeps growing along the branch.
    amplitude = np.dot(result.final.k1[0] - result.final.k1[16], birth["direction"])
    assert abs(amplitude) > 8e-3
