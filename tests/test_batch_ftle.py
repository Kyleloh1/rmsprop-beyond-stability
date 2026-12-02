"""Tests of ensemble.batch_ftle."""

import numpy as np
import pytest

from rmsprop_dynamics import constants
from rmsprop_dynamics.ensemble.batch_ftle import CLASS_LABELS, BatchFTLEOptions, batch_ftle
from rmsprop_dynamics.errors import RmspropError
from rmsprop_dynamics.model.maps import rmsprop_iterate, rmsprop_step
from rmsprop_dynamics.model.spec import RMSPropMapSpec, model_spec, load_exact_model
from rmsprop_dynamics.paths import setup_project_paths


@pytest.fixture(scope="module")
def model():
    """The paper's exact model (A, beta, eps), read from the saved inputs."""
    return load_exact_model(setup_project_paths().saved / "model" / "exact_model.json")


def test_batch_steps_equal_model_maps_rmsprop_step(model):
    """One batch step is model.maps.rmsprop_step: bitwise outside (same sum order), to rounding inside.

    With burn 0 the tail holds G^1..G^4 of the start.
    """
    start = np.array(constants.START_Z0)
    h = np.array([1.06e-6, 3e-3])
    inside = np.array([False, True])
    result = batch_ftle(h, inside, np.tile(start, (2, 1)), model.a,
                        BatchFTLEOptions(burn=0, measure=4, tail_length=4, blocks=4))
    outside_spec = model_spec(model, "runtime")
    for k in range(4):
        assert np.array_equal(result.tail[0, k], rmsprop_iterate(start, 1.06e-6, outside_spec, k + 1))
    inside_spec = RMSPropMapSpec(a=model.a, one_minus_beta=constants.ONE_MINUS_BETA_RUNTIME, placement="inside")
    for k in range(4):
        assert np.allclose(result.tail[1, k], rmsprop_iterate(start, 3e-3, inside_spec, k + 1), rtol=1e-13,
                           atol=1e-15)


def test_first_log_growth_is_the_jacobian_vector_product(model):
    """block_le[:, 0] with block size 1 is log |DG(z0) t0| for t0 = (1,..,1)/sqrt(6)."""
    start = np.array(constants.START_Z0)
    spec = model_spec(model, "runtime")
    result = batch_ftle(np.array([1.06e-6]), np.array([False]), start[None], model.a,
                        BatchFTLEOptions(burn=0, measure=3, tail_length=3, blocks=3))
    t0 = np.ones(6) / np.sqrt(6.0)
    delta = 1e-7
    jvp = (rmsprop_step(start + delta * t0, 1.06e-6, spec) - rmsprop_step(start - delta * t0, 1.06e-6, spec)) / (
        2 * delta)
    assert abs(result.block_le[0, 0] - np.log(np.linalg.norm(jvp))) < 1e-6


def test_classification_of_regular_regimes(model):
    """Below h* the orbit goes to the origin; at h = 0.4e-6 it is period two; labels are legal."""
    h = np.array([0.1e-6, 0.4e-6, 2.6e-6])
    start = np.tile(np.array(constants.START_Z0), (3, 1))
    options = BatchFTLEOptions(burn=20_000, measure=4000, tail_length=256, blocks=4)
    result = batch_ftle(h, np.zeros(3, bool), start, model.a, options)
    assert result.classification[0] == "origin"
    assert result.classification[1] == "period-2"
    assert result.largest_le[0] < 0 and result.largest_le[1] < 0
    assert set(result.classification) <= set(CLASS_LABELS)
    assert not result.diverged.any()


def test_summation_orders_agree_on_contracting_lanes(model):
    """Both summation orders give the same exponents (to 1e-10) and classes for orbits that converge."""
    h = np.array([0.1e-6, 0.4e-6])
    start = np.tile(np.array(constants.START_Z0), (2, 1))
    base = dict(burn=5000, measure=2000, tail_length=64, blocks=4)
    plain = batch_ftle(h, np.zeros(2, bool), start, model.a, BatchFTLEOptions(**base))
    blas = batch_ftle(h, np.zeros(2, bool), start, model.a, BatchFTLEOptions(matvec_order="blas_fma_chain", **base))
    assert np.allclose(plain.largest_le, blas.largest_le, rtol=0, atol=1e-10)
    assert list(plain.classification) == list(blas.classification)


def test_result_is_read_only(model):
    """The arrays of a result cannot be overwritten."""
    result = batch_ftle(np.array([1e-6]), np.array([False]), np.array([constants.START_Z0]), model.a,
                        BatchFTLEOptions(burn=10, measure=8, tail_length=4, blocks=2))
    with pytest.raises(ValueError):
        result.largest_le[0] = 0.0
    with pytest.raises(ValueError):
        result.classification[0] = "x"


def test_options_validation():
    """Block, tail and summation options that are inconsistent or unknown are rejected."""
    with pytest.raises(RmspropError, match="BadBlocks"):
        BatchFTLEOptions(measure=10, blocks=3)
    with pytest.raises(RmspropError, match="BadTail"):
        BatchFTLEOptions(measure=100, tail_length=200)
    with pytest.raises(RmspropError, match="BadMatvecOrder"):
        BatchFTLEOptions(matvec_order="blas")
