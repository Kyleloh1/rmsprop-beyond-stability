"""Bitwise tests of the sweep and parity kernels against their pure-Python twins."""

import importlib.util
import platform

import numpy as np
import pytest

from rmsprop_dynamics import constants
from rmsprop_dynamics.errors import RmspropError
from rmsprop_dynamics.kernels import reference_sweeps as R
from rmsprop_dynamics.kernels import sweeps as S
from rmsprop_dynamics.kernels._jit import fma_instructions
from rmsprop_dynamics.model.maps import rmsprop_step
from rmsprop_dynamics.model.spec import a_sym_spec, load_exact_model
from rmsprop_dynamics.numerics import fp_flags_silenced
from rmsprop_dynamics.paths import printed_values_file, script_file, setup_project_paths

ARM64 = platform.machine() in ("arm64", "aarch64")


@pytest.fixture(scope="module")
def model():
    return load_exact_model(setup_project_paths().frozen / "model" / "exact_model.json")


def _table():
    """Five rows spanning origin, period-two, circle and chaotic regimes."""
    h = np.array([0.15e-6, 0.4e-6, 1.06e-6, 1.95e-6, 2.6e-6])
    return S.master_sweep_input_table(h, seed=7)


SMALL_MASTER = S.MasterSweepOptions(burn=400, record=25)


def test_master_sweep_matches_twin(model):
    table = _table()
    result = S.master_sweep(table, model.a, SMALL_MASTER)
    o = SMALL_MASTER
    out, final = R.master_sweep(table.tolist(), model.a.tolist(), o.burn, o.record, o.start_x, o.start_w, o.beta,
                                o.one_minus_beta, o.epsilon, o.w_floor)
    assert np.array_equal(result.x1, np.array(out))
    assert np.array_equal(result.final_state, np.array(final))
    assert result.x1.shape == (5, 25) and result.schema == "rmsprop-master-sweep-v1"


def test_master_sweep_is_sequential_prefix(model):
    table = _table()
    full = S.master_sweep(table, model.a, SMALL_MASTER)
    prefix = S.master_sweep(table[:3], model.a, SMALL_MASTER)
    assert np.array_equal(prefix.x1, full.x1[:3])


def test_master_sweep_legacy_bytes_layout(model):
    result = S.master_sweep(_table(), model.a, SMALL_MASTER)
    flat = np.frombuffer(result.legacy_bytes(), dtype="<f8")
    assert np.array_equal(flat, result.x1.ravel())


def test_master_sweep_uses_literal_one_minus_beta():
    assert S.MasterSweepOptions().one_minus_beta == 0.02 == constants.ONE_MINUS_BETA_LITERAL
    assert S.InsideSweepOptions().one_minus_beta == 1.0 - 0.98 == constants.ONE_MINUS_BETA_RUNTIME


def test_master_input_table_shape_and_range():
    h = np.linspace(1e-7, 3e-6, 50)
    table = S.master_sweep_input_table(h)
    assert table.shape == (50, 4) and np.array_equal(table[:, 0], h)
    assert np.all(np.abs(table[:, 1:]) <= 0.5e-8)
    assert np.array_equal(table, S.master_sweep_input_table(h))


@pytest.mark.parametrize("contract", ["off", "legacy_clang"])
def test_inside_sweep_matches_twin(model, contract):
    options = S.InsideSweepOptions(count=5, burn=300, record=12, fp_contract=contract)
    result = S.inside_sweep(model.a, options)
    hs, out, final = R.inside_sweep(model.a.tolist(), 5, 5, options.h_max, options.jitter_amplitude, options.burn,
                                    options.record, options.beta, options.one_minus_beta, options.epsilon,
                                    options.start_x, options.start_w, contract)
    assert np.array_equal(result.h, np.array(hs))
    assert np.array_equal(result.x1, np.array(out))
    assert np.array_equal(result.final_state, np.array(final))
    assert result.h[0] == 0.0


def test_inside_sweep_grid_matches_cpp_expression():
    result_h = S.inside_sweep(np.eye(3) * 0.5, S.InsideSweepOptions(stop=7, burn=0, record=1)).h
    assert np.array_equal(result_h, np.array([.006 * i / 9998 for i in range(7)]))


def test_inside_sweep_prefix_and_contract_differ(model):
    base = S.InsideSweepOptions(count=9999, stop=6, burn=2000, record=10)
    plain = S.inside_sweep(model.a, base)
    fused = S.inside_sweep(model.a, S.InsideSweepOptions(count=9999, stop=6, burn=2000, record=10,
                                                         fp_contract="legacy_clang"))
    assert np.array_equal(plain.x1[0], fused.x1[0])  # h = 0: X only receives the jitter
    assert not np.array_equal(plain.x1, fused.x1)
    pairs = np.frombuffer(plain.legacy_bytes(), dtype="<f8").reshape(6, 10, 2)
    assert np.array_equal(pairs[:, :, 0], np.repeat(plain.h[:, None], 10, axis=1))
    assert np.array_equal(pairs[:, :, 1], plain.x1)


def test_fma_is_correctly_rounded():
    rng = np.random.default_rng(11)
    triples = rng.normal(size=(400, 3)) * np.array([1.0, 1e-3, 1e-3])
    fused_differs = 0
    for a, b, c in triples:
        value = S.fma(a, b, c)
        assert value == R.fma_exact(a, b, c)
        fused_differs += value != a * b + c
    assert fused_differs > 0  # the test set exercises cases where fusion matters


@pytest.mark.parametrize("order", S.MATVEC_ORDERS)
def test_matvec_and_odd_parity_match_twin(model, order):
    rng = np.random.default_rng(5)
    states = np.column_stack([rng.normal(size=(40, 3)), rng.uniform(0.05, 0.7, size=(40, 3))])
    g = S.matvec_rows(model.a, states[:, :3], order)
    expected = np.array([R.matvec_row(model.a.tolist(), row.tolist(), order) for row in states[:, :3]])
    assert np.array_equal(g, expected)
    odd = S.odd_parity_states(states, 1.7e-6, model.a, matvec_order=order)
    twin = R.odd_parity(states.tolist(), 1.7e-6, model.a.tolist(), constants.BETA,
                        constants.ONE_MINUS_BETA_LITERAL, constants.EPSILON, order)
    assert np.array_equal(odd, np.array(twin))


def test_odd_parity_left_to_right_equals_map(model):
    rng = np.random.default_rng(6)
    states = np.column_stack([rng.normal(size=(30, 3)), rng.uniform(0.05, 0.7, size=(30, 3))])
    spec = a_sym_spec(model, "literal")
    assert np.array_equal(S.odd_parity_states(states, 2.4e-6, model.a), rmsprop_step(states, 2.4e-6, spec))
    batch = S.odd_parity_states(np.stack([states, states]), np.array([2.4e-6, 1e-5]), model.a)
    assert np.array_equal(batch[0], rmsprop_step(states, 2.4e-6, spec))
    assert np.array_equal(batch[1], rmsprop_step(states, 1e-5, spec))


def test_interleave_parities():
    even = np.arange(6.0).reshape(3, 2)
    odd = -even
    pair = S.interleave_parities(even, odd)
    assert np.array_equal(pair[0::2], even) and np.array_equal(pair[1::2], odd)


@pytest.mark.skipif(not (ARM64 and np.__version__.startswith("2.1")),
                    reason="the einsum rounding was identified for NumPy 2.1 on arm64 (NEON)")
def test_einsum_neon_order_matches_numpy_einsum(model):
    x = np.random.default_rng(8).normal(size=(2, 3000, 3))
    reference = np.einsum("ij,nkj->nki", model.a, x, optimize=False)
    ours = np.stack([S.matvec_rows(model.a, x[n], "einsum_neon") for n in range(2)])
    assert np.array_equal(ours, reference)


@pytest.mark.skipif(not ARM64, reason="the BLAS rounding was identified for Apple Accelerate on arm64")
def test_blas_order_matches_numpy_matmul(model):
    config = np.show_config(mode="dicts")
    if config.get("Build Dependencies", {}).get("blas", {}).get("name") != "accelerate":
        pytest.skip("NumPy is not linked to Accelerate")
    x = np.random.default_rng(9).normal(size=(5000, 3))
    with fp_flags_silenced():
        reference = x @ model.a.T
    assert np.array_equal(S.matvec_rows(model.a, x, "blas_fma_chain"), reference)


def test_sweep_kernels_are_fma_free(model):
    """Each FMA-free kernel, called directly so that it has a compiled signature, has no FMA instruction."""
    table = _table()
    x, w, out = np.full(3, 1e-8), np.full(3, 1e-8), np.empty((5, 3))
    S._master_sweep(model.a, table, x, w, 10, 3, 0.98, 0.02, 1e-7, 1e-8, out)
    x, w, out_h, out_x = np.full(3, 1e-8), np.full(3, 1e-8), np.empty(3), np.empty((3, 2))
    S._inside_sweep(model.a, 0, 3, 9999, 0.006, x, w, 1e-8, 5, 2, 0.98, 1.0 - 0.98, 1e-7, out_h, out_x)
    states = np.column_stack([np.ones((4, 3)) * 0.3, np.ones((4, 3)) * 0.2])
    S._odd_parity_plain(states, 1e-6, model.a, 0.98, 0.02, 1e-7, np.empty((4, 6)))
    S._matvec_plain(model.a, states[:, :3].copy(), np.empty((4, 3)))
    for kernel in (S._master_sweep, S._inside_sweep, S._odd_parity_plain, S._matvec_plain):
        assert fma_instructions(kernel) == [], kernel.__name__


@pytest.mark.skipif(not ARM64, reason="positive control needs a hardware fmadd (arm64)")
def test_fused_kernels_do_contain_fma(model):
    """Positive control for the FMA detector: the legacy-emulation kernels are fused by design."""
    x, w, out_h, out_x = np.full(3, 1e-8), np.full(3, 1e-8), np.empty(3), np.empty((3, 2))
    S._inside_sweep_clang_contract(model.a, 0, 3, 9999, 0.006, x, w, 1e-8, 5, 2, 0.98, 1.0 - 0.98, 1e-7,
                                   out_h, out_x)
    states = np.column_stack([np.ones((4, 3)) * 0.3, np.ones((4, 3)) * 0.2])
    S._odd_parity_fused(states, 1e-6, model.a, 0.98, 0.02, 1e-7, 2, np.empty((4, 6)))
    for kernel in (S._inside_sweep_clang_contract, S._odd_parity_fused):
        assert fma_instructions(kernel) != [], kernel.__name__


def test_options_validation(model):
    with pytest.raises(RmspropError, match="BadSteps"):
        S.MasterSweepOptions(record=0)
    with pytest.raises(RmspropError, match="BadContract"):
        S.InsideSweepOptions(fp_contract="on")
    with pytest.raises(RmspropError, match="BadStop"):
        S.InsideSweepOptions(stop=10_000)
    with pytest.raises(RmspropError, match="BadRate"):
        S.master_sweep(np.array([[0.0, 0, 0, 0]]), model.a, SMALL_MASTER)
    with pytest.raises(RmspropError, match="BadMatvecOrder"):
        S.matvec_rows(model.a, np.zeros((2, 3)), "pairwise")


def test_nonfinite_sweep_is_reported(model):
    table = np.array([[1e-6, np.nan, 0.0, 0.0]])
    with pytest.raises(RmspropError, match="NonFiniteSweep"):
        S.master_sweep(table, model.a, SMALL_MASTER)


def test_binned_quantiles_match_an_independent_computation():
    rng = np.random.default_rng(12)
    h = np.sort(rng.uniform(0.0, 1.0, 400))
    x1 = rng.normal(size=(400, 30))
    edges = np.linspace(0.0, 1.0, 11)
    envelope = S.binned_quantiles(h, x1, edges, (0.01, 0.5, 0.99))
    for b in range(10):
        upper = h <= edges[b + 1] if b == 9 else h < edges[b + 1]
        pool = x1[(h >= edges[b]) & upper].ravel()
        assert np.array_equal(envelope[b], np.quantile(pool, (0.01, 0.5, 0.99)))


def test_compare_envelopes_never_passes_vacuously():
    reference = np.array([[0.0, 1.0], [0.5, 1.5], [np.nan, np.nan]])
    same = S.compare_envelopes(reference.copy(), reference, 0.05)
    assert same["complete"] and same["compared_bins"] == same["reference_bins"] == 2
    assert same["max_abs"] == 0.0 and same["fraction_within"] == 1.0
    one_sided = reference.copy()
    one_sided[1] = np.nan
    missing = S.compare_envelopes(one_sided, reference, 0.05)
    assert not missing["complete"] and missing["one_sided_bins"] == 1
    assert missing["max_abs"] == np.inf and missing["fraction_within"] == 0.5
    extra = reference.copy()
    extra[2] = (0.0, 0.0)
    assert not S.compare_envelopes(extra, reference, 0.05)["complete"]
    empty = S.compare_envelopes(np.full((3, 2), np.nan), reference, 0.05)
    assert not empty["complete"] and empty["compared_bins"] == 0
    assert empty["max_abs"] == np.inf and empty["fraction_within"] == 0.0
    shifted = S.compare_envelopes(reference + 0.1, reference, 0.05)
    assert shifted["complete"] and shifted["fraction_within"] == 0.0 and abs(shifted["max_abs"] - 0.1) < 1e-15


def test_centered_radius():
    y = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 2.0], [0.0, -2.0]])
    assert S.centered_radius(y, 0.5) == 1.5
    with pytest.raises(RmspropError, match="BadQuantile"):
        S.centered_radius(y, 1.0)


def _fig08_module():
    path = script_file(setup_project_paths(), "fig07_chaotic_attractor_h1p06")
    spec = importlib.util.spec_from_file_location("fig08_workflow_for_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("stride", [1, 3])
def test_fig08_sample_returns_follow_the_kernel(model, stride):
    """The P returns attached to the Figure 8 samples match the kernel's sampling, also for stride != 1."""
    from rmsprop_dynamics.kernels import trajectories as T
    fig08 = _fig08_module()
    end, window = 12_600, 600
    options = T.TrajectoryWindowOptions(checkpoints=(end,), window=window, stride=1)
    every = T.trajectory_windows(np.array([constants.START_Z0]), 1.06e-6, model.a, options)
    strided = T.trajectory_windows(np.array([constants.START_Z0]), 1.06e-6, model.a,
                                   T.TrajectoryWindowOptions(checkpoints=(end,), window=window, stride=stride))
    returns_every = fig08.sample_returns(end, window, 1)
    returns = fig08.sample_returns(end, window, stride)
    assert returns_every[0] == end - window + 1 and returns_every[-1] == end
    assert returns[0] == end - window + stride and returns[-1] == end and len(returns) == window // stride
    assert np.array_equal(returns, returns_every[stride - 1::stride])
    assert np.array_equal(strided.samples[0, 0], every.samples[0, 0][stride - 1::stride])
