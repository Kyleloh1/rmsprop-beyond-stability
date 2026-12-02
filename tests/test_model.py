"""Tests of the exact model specification and the shared map implementation."""

from fractions import Fraction

import numpy as np
import pytest

from rmsprop_dynamics import constants
from rmsprop_dynamics.errors import RmspropError
from rmsprop_dynamics.model.maps import (matvec, rmsprop_jacobian, rmsprop_parameter_derivative_h,
                                     rmsprop_return, rmsprop_return_jacobian, rmsprop_step)
from rmsprop_dynamics.model.spec import RMSPropMapSpec, model_spec, load_exact_model
from rmsprop_dynamics.paths import setup_project_paths


@pytest.fixture(scope="module")
def model():
    """The paper's exact model (A, beta, eps), read from the saved inputs."""
    paths = setup_project_paths()
    return load_exact_model(paths.saved / "model" / "exact_model.json")


def test_spec_loads_and_is_symmetric(model):
    """The model file gives a symmetric 3x3 A with eigenvalues 0.5, 0.8, 1.18, and beta and eps."""
    assert model.a.shape == (3, 3)
    assert np.array_equal(model.a, model.a.T)
    assert model.beta == 0.98 and model.epsilon == 1e-7
    eigenvalues = np.linalg.eigvalsh(model.a)
    assert np.allclose(eigenvalues, [0.5, 0.8, 1.18], atol=1e-14)


def test_spec_hash_is_enforced(tmp_path, model):
    """A model file whose bytes were changed is rejected."""
    bad = tmp_path / "exact_model.json"
    bad.write_text(open(model.source_path).read().replace("schema", "schema "))
    with pytest.raises(RmspropError, match="SpecHashMismatch"):
        load_exact_model(bad)


def test_matvec_matches_explicit_row_order(model):
    """``matvec`` equals the left-to-right sums written out by hand, bit for bit."""
    x = np.array([0.3, 0.4, -0.3])
    a = model.a
    expected = np.array([a[i, 0] * x[0] + a[i, 1] * x[1] + a[i, 2] * x[2] for i in range(3)])
    assert np.array_equal(matvec(a, x), expected)


def _exact_step(z, h, model, q):
    """G evaluated with exact rationals, square roots to 60 digits (decimal)."""
    from decimal import Decimal, getcontext
    getcontext().prec = 60
    A = model.a_fraction
    X = [Fraction(v) for v in z[:3]]
    W = [Fraction(v) for v in z[3:]]
    beta, q, eps, hh = Fraction(model.beta), Fraction(q), Fraction(model.epsilon), Fraction(h)
    g = [sum(A[i][j] * X[j] for j in range(3)) for i in range(3)]
    out_x, out_w = [], []
    for i in range(3):
        radicand = beta * W[i] * W[i] + q * g[i] * g[i]
        w_new = Decimal(radicand.numerator) / Decimal(radicand.denominator)
        w_new = w_new.sqrt()
        w_frac = Fraction(w_new)
        out_w.append(w_frac)
        out_x.append(X[i] - g[i] / (w_frac + eps / hh))
    return [float(v) for v in out_x + out_w], [v for v in out_x + out_w]


def test_map_matches_exact_rational_evaluation(model):
    """binary64 G agrees with exact-rational G (60-digit square roots) to a few ulp.

    The error bound is relative to the O(1) state scale, because X'_i can
    involve cancellation. The exact computation uses the exact A entries
    (not the rounded matrix), so this also bounds the effect of rounding A once.
    """
    spec = model_spec(model)
    rng = np.random.default_rng(29)
    for _ in range(25):
        z = np.concatenate((rng.uniform(-1, 1, 3), rng.uniform(0.05, 1, 3)))
        h = float(rng.uniform(0.5e-6, 3e-6))
        got = rmsprop_step(z, h, spec)
        expected, _ = _exact_step(z, h, model, spec.q)
        scale = max(1.0, float(np.max(np.abs(got))))
        assert np.max(np.abs(got - np.array(expected))) <= 8 * np.finfo(float).eps * scale


def test_batch_equals_single(model):
    """A step of five states at once equals five separate steps bit for bit."""
    spec = model_spec(model)
    rng = np.random.default_rng(0)
    batch = np.abs(rng.normal(size=(5, 6))) * 0.3
    stacked = np.stack([rmsprop_step(z, 1.06e-6, spec) for z in batch])
    assert np.array_equal(rmsprop_step(batch, 1.06e-6, spec), stacked)


def test_jacobian_matches_finite_differences(model):
    """``rmsprop_jacobian`` agrees with central differences of the map."""
    spec = model_spec(model)
    z = rmsprop_return(np.array(constants.START_Z0), 1.06e-6, spec)
    h = 1.06e-6
    jac = rmsprop_jacobian(z, h, spec)
    step = 1e-7
    fd = np.empty((6, 6))
    for k in range(6):
        e = np.zeros(6)
        e[k] = step
        fd[:, k] = (rmsprop_step(z + e, h, spec) - rmsprop_step(z - e, h, spec)) / (2 * step)
    assert np.allclose(jac, fd, rtol=1e-6, atol=1e-8)
    assert rmsprop_return_jacobian(z, h, spec).shape == (6, 6)


def test_parameter_derivative_matches_finite_difference(model):
    """The derivative of G in h agrees with a central difference."""
    spec = model_spec(model)
    z = np.array(constants.START_Z0)
    h = 1.06e-6
    dh = 1e-13
    fd = (rmsprop_step(z, h + dh, spec) - rmsprop_step(z, h - dh, spec)) / (2 * dh)
    assert np.allclose(rmsprop_parameter_derivative_h(z, h, spec), fd, rtol=1e-6, atol=1e-6)


def test_one_minus_beta_variants_differ_by_five_ulp(model):
    """The run-time value 1.0 - 0.98 is five units in the last place above the literal 0.02."""
    runtime = model_spec(model, "runtime")
    literal = model_spec(model, "literal")
    assert runtime.q == 1.0 - 0.98 and literal.q == 0.02
    assert runtime.q != literal.q
    steps, value = 0, literal.q
    while value < runtime.q:
        value, steps = np.nextafter(value, 1.0), steps + 1
    assert steps == 5


def test_inside_placement_zero_h_gives_infinite_denominator(model):
    """With the regularizer inside the root, a step at h = 0 leaves X unchanged."""
    spec = model_spec(model, placement="inside")
    z = np.array(constants.START_Z0)
    out = rmsprop_step(z, 0.0, spec)
    assert np.array_equal(out[:3], z[:3])


def test_spec_validation():
    """An unknown placement and a matrix that is not square are rejected."""
    with pytest.raises(RmspropError, match="BadPlacement"):
        RMSPropMapSpec(a=np.eye(3), placement="middle")
    with pytest.raises(RmspropError, match="WrongShape"):
        RMSPropMapSpec(a=np.ones((2, 3)))
