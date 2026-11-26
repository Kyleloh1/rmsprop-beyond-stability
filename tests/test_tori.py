"""Tests of the torus library (tori.fourier2, quality, section, normal, correct).

Regression values of the A_old guesses evaluated under A_sym come from the
legacy receipts named in workflows/circles_and_tori/tori_h1p0514/reference_values.json.
"""

import json

import numpy as np
import pytest

from rmsprop_dynamics.constants import H_COMMON
from rmsprop_dynamics.errors import RmspropError
from rmsprop_dynamics.io.manifest import sha256_array
from rmsprop_dynamics.model.maps import rmsprop_return, rmsprop_return_jacobian
from rmsprop_dynamics.model.spec import a_sym_spec, load_exact_model
from rmsprop_dynamics.paths import setup_project_paths, workflow_folder
from rmsprop_dynamics.tori import fourier2
from rmsprop_dynamics.tori.correct import (TorusCorrectionOptions, TorusNewtonOperator, correct_torus, torus_gauge,
                                       torus_residual)
from rmsprop_dynamics.tori.invariance import invariance_defect, torus_return, torus_return_jacobians
from rmsprop_dynamics.tori.normal import TorusNormalOptions, torus_normal_cocycle, torus_normal_rates
from rmsprop_dynamics.tori.quality import TorusQualityOptions, torus_quality
from rmsprop_dynamics.tori.section import (CircleSectionOptions, TorusSectionOptions, circle_section,
                                       torus_section)

PATHS = setup_project_paths()
REFERENCE = json.loads((workflow_folder(PATHS, "tori_h1p0514") / "reference_values.json").read_text())
LEGACY = REFERENCE["legacy_A_sym_checks_of_A_old_fields"]


@pytest.fixture(scope="module")
def spec():
    return a_sym_spec(load_exact_model(PATHS.frozen / "model" / "exact_model.json"), "runtime")


@pytest.fixture(scope="module")
def guesses():
    out = {}
    for name in ("attracting", "saddle"):
        with np.load(PATHS.frozen / "tori_h1p0514" / f"{name}_common.npz") as z:
            out[name] = (z["K"].copy(), z["Omega"].copy(), float(z["h"]))
    return out


def _trig_field(n1, n2):
    """A band-limited test field with known shift and derivative."""
    t1 = 2 * np.pi * np.arange(n1)[:, None] / n1
    t2 = 2 * np.pi * np.arange(n2)[None, :] / n2

    def f(a, b):
        return np.stack(np.broadcast_arrays(np.cos(a + 2 * b), np.sin(3 * a) * np.cos(b), 1 + 0.1 * np.sin(b),
                                            0.5 + 0.1 * np.cos(2 * a - b), 0.4 + 0 * a, 0.3 + 0.05 * np.sin(a + b)),
                        axis=-1)

    def d1(a, b):
        return np.stack(np.broadcast_arrays(-np.sin(a + 2 * b), 3 * np.cos(3 * a) * np.cos(b), 0 * a + 0 * b,
                                            -0.2 * np.sin(2 * a - b), 0 * a + 0 * b, 0.05 * np.cos(a + b)), axis=-1)

    return f, d1, t1, t2


# ----------------------------------------------------------------- fourier2
def test_fourier2_shift_derivative_evaluate_resize():
    f, d1, t1, t2 = _trig_field(16, 12)
    K = f(t1, t2)
    shift = np.array([0.3, -0.7])
    assert np.max(np.abs(fourier2.spectral_shift(K, shift) - f(t1 + shift[0], t2 + shift[1]))) < 1e-13
    assert np.max(np.abs(fourier2.spectral_derivative(K, 0) - d1(t1, t2))) < 1e-12
    theta1, theta2 = np.array([0.1, 2.0, 5.5]), np.array([1.3, 0.2, 4.4])
    assert np.max(np.abs(fourier2.evaluate(K, theta1, theta2) - f(theta1, theta2))) < 1e-13
    assert np.max(np.abs(fourier2.evaluate(K, theta1, theta2, derivative=0) - d1(theta1, theta2))) < 1e-12
    fine = fourier2.resize(K, 33, 25)
    f2, _, s1, s2 = _trig_field(33, 25)
    assert np.max(np.abs(fine - f2(s1, s2))) < 1e-13
    tail1, tail2 = fourier2.tail_amplitudes(K)
    assert tail1 < 1e-14 and tail2 < 1e-14
    m1, m2 = fourier2.modes(4, 5)
    assert m1[:, 0].tolist() == [0, 1, -2, -1] and m2[0].tolist() == [0, 1, 2, -2, -1]
    with pytest.raises(RmspropError, match="BadAxis"):
        fourier2.spectral_derivative(K, 2)


def test_shift_circulant_equals_spectral_shift():
    rng = np.random.default_rng(1)
    v = rng.normal(size=(9, 1, 1))
    S = fourier2.shift_circulant(9, 0.37)
    via_matrix = S @ v[:, 0, 0]
    via_fft = fourier2.spectral_shift(np.repeat(v, 1, axis=1), np.array([0.37, 0.0]))[:, 0, 0]
    assert np.max(np.abs(via_matrix - via_fft)) < 1e-14


# ----------------------------------------------------------------- quality
def test_quality_of_a_old_guesses_reproduces_legacy(spec, guesses):
    for name in ("saddle", "attracting"):
        K, omega, _ = guesses[name]
        q = torus_quality(K, omega, H_COMMON, spec)
        assert q.schema == "rmsprop-torus-quality-v1"
        assert q.test_grids == ((2 * K.shape[0] + 1, 2 * K.shape[1] + 1), (3 * K.shape[0], 3 * K.shape[1]))
        assert q.offgrid == pytest.approx(LEGACY[name]["offgrid"], rel=1e-6)
        assert q.nodal_residual <= LEGACY[name]["nodal_residual"] + 1e-14
        assert q.min_tangent_singular == pytest.approx(LEGACY[name]["min_tangent_singular"], rel=1e-9)


def test_quality_options_are_validated():
    with pytest.raises(RmspropError, match="BadOffsets"):
        TorusQualityOptions(offsets=((0.1,),))


def test_quality_wrong_shape_rejected(spec):
    with pytest.raises(RmspropError, match="WrongShape"):
        torus_quality(np.zeros((4, 4, 5)), np.zeros(2), H_COMMON, spec)


# ----------------------------------------------------------------- section
def test_sections_of_a_old_guesses_reproduce_legacy_file(guesses):
    """Cut and sections of the A_old fields equal the legacy A_sym_h10514_torus_sections.npz bitwise."""
    A = guesses["attracting"][0]
    cut = float(np.mean(fourier2.resize(A, 384, 128)[:, :, 0]))
    assert cut.hex() == LEGACY["section_cut_hex"]
    for name in ("attracting", "saddle"):
        section = torus_section(guesses[name][0], cut)
        assert section.points.shape == (257, 6) and set(section.roots_found) == {1}
        assert section.max_plane_error < 1e-14
        assert sha256_array(np.asarray(section.points)) == LEGACY["sections_content_sha256"][name]


def test_circle_section_on_an_ellipse():
    theta = 2 * np.pi * np.arange(64) / 64
    K = np.zeros((64, 6))
    K[:, 0] = np.cos(theta)
    K[:, 1] = 0.5 * np.sin(theta)
    both = circle_section(K, 0.2)
    assert both.unfiltered_count == 2 and len(both.points) == 2
    assert np.allclose(np.sort(both.points[:, 1]), [-0.5 * np.sqrt(1 - 0.04), 0.5 * np.sqrt(1 - 0.04)], atol=1e-12)
    upper = circle_section(K, 0.2, CircleSectionOptions(filter_lower=0.0))
    assert len(upper.points) == 1 and upper.points[0, 1] > 0


def test_torus_section_requires_single_root():
    f, _, t1, t2 = _trig_field(16, 12)
    K = f(t1, t2)
    single = torus_section(K, 0.0, TorusSectionOptions(phi_count=5, filter_lower=-10.0))
    assert set(single.roots_found) == {1}
    assert np.allclose(np.sin(single.theta1 + 2 * single.phi), -1.0, atol=1e-10)   # increasing crossing
    K2 = K.copy()
    K2[:, :, 0] = np.cos(2 * t1 + t2)                                                # two increasing crossings
    with pytest.raises(RmspropError, match="SectionRootCount"):
        torus_section(K2, 0.0, TorusSectionOptions(phi_count=5, filter_lower=-10.0))
    relaxed = torus_section(K2, 0.0, TorusSectionOptions(phi_count=5, filter_lower=-10.0, require_single=False))
    assert set(relaxed.roots_found) == {2}
    with pytest.raises(RmspropError, match="BadSection"):
        TorusSectionOptions(direction="up")


# ----------------------------------------------------------------- normal rates
def test_invariance_helpers_use_the_model_maps(spec, guesses):
    K, omega, _ = guesses["saddle"]
    K = fourier2.resize(K, 9, 5)
    expected = rmsprop_return(K.reshape(-1, 6), H_COMMON, spec).reshape(K.shape)
    assert np.array_equal(torus_return(K, H_COMMON, spec), expected)
    assert np.array_equal(torus_return_jacobians(K, H_COMMON, spec),
                          rmsprop_return_jacobian(K.reshape(-1, 6), H_COMMON, spec))
    assert np.max(np.abs(invariance_defect(K, omega, H_COMMON, spec))) > 0


def test_normal_cocycle_shape_and_threshold(spec, guesses):
    K, omega, _ = guesses["saddle"]
    small = TorusNormalOptions(n1=256, n2=32, horizons=(512, 1024), pull=64)
    matrices, audit = torus_normal_cocycle(K, omega, H_COMMON, spec, small)
    assert matrices.shape == (64 + 1024, 4, 4) and audit.shape == (3,)
    strict = torus_normal_rates(K, omega, H_COMMON, spec, small)
    loose = torus_normal_rates(K, omega, H_COMMON, spec, TorusNormalOptions(n1=256, n2=32, horizons=(512, 1024),
                                                                             pull=64, sign_threshold=1.0))
    assert np.array_equal(strict.rates, loose.rates)
    assert strict.sign_threshold == 0.0 and loose.sign_threshold == 1.0
    assert loose.count_positive + loose.count_negative < strict.count_positive + strict.count_negative
    assert set(strict.rows[0]) == {"horizon", "pull", "frame_seed", "weighted", "ordinary", "count_positive",
                                   "count_negative"}


def test_normal_rates_reproduce_legacy_saddle(spec, guesses):
    """Base trial of the A_old saddle field under A_sym reproduces the legacy A_sym check."""
    K, omega, _ = guesses["saddle"]
    result = torus_normal_rates(K, omega, H_COMMON, spec)
    assert result.schema == "rmsprop-torus-normal-rates-v1" and result.grid == (2048, 256)
    assert result.rates[0] == pytest.approx(LEGACY["saddle"]["leading_rate_262144"], rel=1e-8)
    assert (result.count_positive, result.count_negative) == (1, 3) and result.sign_threshold == 0.0
    assert max(result.pointwise_errors) < 1e-7
    assert [row["horizon"] for row in result.rows] == [131072, 262144]


def test_normal_options_are_validated():
    with pytest.raises(RmspropError, match="BadHorizon"):
        TorusNormalOptions(horizons=(1,))
    with pytest.raises(RmspropError, match="BadThreshold"):
        TorusNormalOptions(sign_threshold=-1.0)


def test_projection_axes_helper():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from rmsprop_dynamics.plotting.projections import SIX_PROJECTIONS, label_projection_axes
    fig, axes = plt.subplots(2, 3)
    configured = label_projection_axes(axes, SIX_PROJECTIONS)
    assert len(configured) == 6
    assert [ax.get_xlabel() for ax in configured] == ["$X_1$", "$X_1$", "$X_2$", "$W_1$", "$W_1$", "$W_2$"]
    assert [ax.get_ylabel() for ax in configured] == ["$X_2$", "$X_3$", "$X_3$", "$W_2$", "$W_3$", "$W_3$"]
    assert [t.get_text() for t in configured[5].texts] == ["(f)"]
    with pytest.raises(RmspropError, match="TooFewAxes"):
        label_projection_axes(axes[0], SIX_PROJECTIONS)
    plt.close(fig)


# ----------------------------------------------------------------- Newton-Krylov
def test_jacobian_action_matches_central_differences(spec, guesses):
    K, omega, _ = guesses["saddle"]
    K = fourier2.resize(K, 33, 17)
    gauge = torus_gauge(K)
    op = TorusNewtonOperator(K, omega, H_COMMON, spec, gauge)
    rng = np.random.default_rng(3)
    v = rng.normal(size=K.size + 2)
    v[-2:] *= 1e-3
    eps = 1e-6
    dk, dw = v[:-2].reshape(K.shape), v[-2:]
    plus = torus_residual(K + eps * dk, omega + eps * dw, H_COMMON, spec, K, gauge)
    minus = torus_residual(K - eps * dk, omega - eps * dw, H_COMMON, spec, K, gauge)
    fd = (plus - minus) / (2 * eps)
    assert np.max(np.abs(op.matvec(v) - fd)) < 1e-6 * np.max(np.abs(fd))


def test_real_preconditioner_matches_complex(spec, guesses):
    """Legacy fast_krylov real-FFT test: same action as the complex preconditioner."""
    K, omega, _ = guesses["saddle"]
    K = fourier2.resize(K, 17, 9)
    gauge = torus_gauge(K)
    complex_op = TorusNewtonOperator(K, omega, H_COMMON, spec, gauge, modes="complex")
    real_op = TorusNewtonOperator(K, omega, H_COMMON, spec, gauge, modes="real")
    v = np.random.default_rng(55).normal(size=K.size + 2)
    qa, qb = complex_op.precondition(v), real_op.precondition(v)
    assert np.max(np.abs(qa - qb)) / np.max(np.abs(qa)) < 1e-9
    assert np.max(np.abs(complex_op.matvec(v) - real_op.matvec(v))) < 1e-13
    assert (len(complex_op.factors), len(real_op.factors)) == (9, 5)
    with pytest.raises(RmspropError, match="ComplexInput"):
        real_op.apply_block_inverse(K.astype(complex))


def test_newton_krylov_recovers_a_perturbed_torus(spec, guesses):
    K, omega, _ = guesses["saddle"]
    K = fourier2.resize(K, 65, 17)
    first = correct_torus(K, omega, H_COMMON, spec, TorusCorrectionOptions(tolerance=1e-12))
    assert first.converged and first.residual < 1e-12
    rng = np.random.default_rng(7)
    perturbed = np.asarray(first.k) + 1e-7 * rng.normal(size=K.shape)
    second = correct_torus(perturbed, np.asarray(first.omega) + 1e-9, H_COMMON, spec,
                           TorusCorrectionOptions(tolerance=1e-12))
    assert second.converged and second.residual < 1e-12
    assert second.initial_residual > 1e-9 and len(second.iterations) >= 2
    assert np.max(np.abs(invariance_defect(second.k, second.omega, H_COMMON, spec))) < 1e-12
    assert second.schema == "rmsprop-torus-correction-v1" and second.history.values("residual")


def test_forced_step_and_legacy_stop(spec, guesses):
    """Legacy rule accepts a guess below tolerance unchanged; min_steps forces one A_sym step."""
    K, omega, _ = guesses["saddle"]
    K = fourier2.resize(K, 65, 17)
    solved = correct_torus(K, omega, H_COMMON, spec, TorusCorrectionOptions(tolerance=1e-12))
    legacy = correct_torus(solved.k, solved.omega, H_COMMON, spec, TorusCorrectionOptions(tolerance=1e-12))
    assert legacy.converged and legacy.max_change_k == 0.0 and len(legacy.iterations) == 1
    forced = correct_torus(solved.k, solved.omega, H_COMMON, spec,
                           TorusCorrectionOptions(tolerance=1e-12, min_steps=1, gmres_atol=0.0))
    assert forced.converged and forced.residual <= 1e-12
    assert forced.iterations[0].get("forced") is True and len(forced.iterations) == 2


def test_correction_options_are_validated():
    with pytest.raises(RmspropError, match="BadMinSteps"):
        TorusCorrectionOptions(min_steps=20)
    with pytest.raises(RmspropError, match="BadModes"):
        TorusCorrectionOptions(modes="fast")
