"""Bitwise tests of the trajectory / QR kernel against its pure-Python twin."""

import numpy as np
import pytest

from rmsprop_dynamics import constants
from rmsprop_dynamics.errors import RmspropError
from rmsprop_dynamics.kernels import reference
from rmsprop_dynamics.kernels import trajectories as T
from rmsprop_dynamics.kernels._jit import fma_instructions
from rmsprop_dynamics.model.maps import rmsprop_jacobian, rmsprop_step
from rmsprop_dynamics.model.spec import model_spec, load_exact_model
from rmsprop_dynamics.paths import setup_project_paths


@pytest.fixture(scope="module")
def model():
    """The paper's exact model (A, beta, eps), read from the saved inputs."""
    return load_exact_model(setup_project_paths().saved / "model" / "exact_model.json")


SMALL = T.TrajectoryWindowOptions(checkpoints=(300, 700), window=64, stride=4, qr_warm=20, qr_measure=100,
                                  qr_blocks=5)


def test_trajectory_kernel_matches_python_twin(model):
    """Samples, end states and block exponents of two short jobs equal the pure-Python version bit for bit."""
    starts = np.array([constants.START_Z0, [0.1, -0.2, 0.3, 0.25, 0.2, 0.15]])
    hs = np.array([1.06e-6, 1.95e-6])
    result = T.trajectory_windows(starts, hs, model.a, SMALL)
    a = model.a.tolist()
    for job in range(2):
        samples, ends, exps = reference.trajectory_job(
            starts[job].tolist(), hs[job], a, SMALL.beta, SMALL.one_minus_beta, SMALL.epsilon,
            list(SMALL.checkpoints), SMALL.window, SMALL.stride, SMALL.qr_warm, SMALL.qr_measure, SMALL.qr_blocks)
        assert np.array_equal(result.samples[job], np.array(samples))
        assert np.array_equal(result.ends[job], np.array(ends))
        assert np.array_equal(result.ftle_blocks[job], np.array(exps))


def test_step_kernel_matches_numpy_map(model):
    """``step3`` gives the state and the Jacobian of ``model.maps`` bit for bit."""
    spec = model_spec(model, "runtime")
    z = np.array(constants.START_Z0)
    jac = np.zeros((6, 6))
    zc = z.copy()
    T.step3(zc, 1.06e-6, model.a, spec.beta, spec.q, spec.epsilon, jac, True)
    assert np.array_equal(zc, rmsprop_step(z, 1.06e-6, spec))
    assert np.array_equal(jac, rmsprop_jacobian(z, 1.06e-6, spec))


def test_qr_chain_matches_numpy_qr():
    """The log growth of the QR chain agrees with log|diag R| of ``numpy.linalg.qr`` to 1e-10."""
    rng = np.random.default_rng(3)
    matrices = rng.normal(size=(20, 5, 5))
    frame, logs = T.qr_cocycle_chain(matrices, np.eye(5))
    q = np.eye(5)
    expected = []
    for m in matrices:
        q, r = np.linalg.qr(m @ q)
        expected.append(np.log(np.abs(np.diag(r))))
    assert np.allclose(logs, np.array(expected), atol=1e-10)


def test_qr_chain_matches_python_twin_bitwise():
    """The QR chain equals its pure-Python version bit for bit."""
    rng = np.random.default_rng(11)
    matrices = rng.normal(size=(15, 5, 5))
    frame0 = np.linalg.qr(rng.normal(size=(5, 5)))[0]
    frame, logs = T.qr_cocycle_chain(matrices, frame0)
    twin_frame, twin_logs = reference.qr_chain(matrices.tolist(), frame0.tolist())
    assert np.array_equal(frame, np.array(twin_frame))
    assert np.array_equal(logs, np.array(twin_logs))


def test_no_fma_in_compiled_kernels(model):
    """Every kernel, called directly so that it has a compiled signature, is FMA-free."""
    T.trajectory_windows(np.array([constants.START_Z0]), 1.06e-6, model.a, SMALL)
    T.qr_cocycle_chain(np.eye(3)[None], np.eye(3))
    z, jac = np.array(constants.START_Z0), np.zeros((6, 6))
    T.step3(z, 1.06e-6, model.a, 0.98, 1.0 - 0.98, 1e-7, jac, True)
    T.mgs_qr(np.eye(6), np.zeros(6))
    T._left_multiply(np.eye(6), np.eye(6), np.zeros((6, 6)))
    samples, ends, exps = np.zeros((2, 16, 6)), np.zeros((2, 6)), np.zeros((2, 5, 6))
    T._one_job(np.array(constants.START_Z0), 1.06e-6, model.a, 0.98, 1.0 - 0.98, 1e-7,
               np.array([300, 700]), 64, 4, 20, 100, 5, samples, ends, exps)
    for kernel in (T.step3, T.mgs_qr, T._left_multiply, T._one_job, T._all_jobs, T.qr_chain):
        assert fma_instructions(kernel) == [], kernel.__name__


def test_options_validation():
    """Overlapping checkpoints and windows that do not fit stride or block number are rejected."""
    with pytest.raises(RmspropError, match="CheckpointOverlap"):
        T.TrajectoryWindowOptions(checkpoints=(20000, 25000))
    with pytest.raises(RmspropError, match="BadStride"):
        T.TrajectoryWindowOptions(window=100, stride=3)
    with pytest.raises(RmspropError, match="BadWindow"):
        T.TrajectoryWindowOptions(stride=0)
    with pytest.raises(RmspropError, match="BadWindow"):
        T.TrajectoryWindowOptions(qr_blocks=0)
