"""The block-recording survey kernels match their sources.

* survey_blocks.py equals the output of maintainers/generate_survey_blocks.py,
  so it cannot drift from the three survey kernels it copies.
* On a few cells, the recorded kernels and the parallel batches give the same outputs as the original
  kernels bit for bit, and the last recorded sum divided by the measured
  window equals the FTLE.
"""

import importlib.util
from pathlib import Path

import numpy as np

from rmsprop_dynamics.constants import PAPER_ADAM_START, PAPER_START_Z0
from rmsprop_dynamics.kernels import survey_blocks
from rmsprop_dynamics.kernels.atlases import HBetaAtlasOptions, h_beta_atlas
from rmsprop_dynamics.kernels.orientation import EulerSweepOptions, euler_sweep
from rmsprop_dynamics.kernels.survey_adam import AdamAtlasOptions, survey_adam_cell_clang
from rmsprop_dynamics.model.matrices import euler_grid_matrices

ROOT = Path(__file__).resolve().parents[1]
A = np.array([[0.7621, -0.0964, 0.0886], [-0.0964, 1.1191, 0.1679], [0.0886, 0.1679, 0.5988]])
ENDS = np.array([1000, 2000, 3000], dtype=np.int64)


def _generator():
    spec = importlib.util.spec_from_file_location("generate_survey_blocks",
                                                  ROOT / "maintainers/generate_survey_blocks.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_generated_module_is_current():
    assert (ROOT / "src/rmsprop_dynamics/kernels/survey_blocks.py").read_text() == _generator().generate()


def test_rmsprop_cells_match_original_kernel():
    hs, betas = np.array([0.5e-6, 1.06e-6, 2.5e-6]), np.array([0.98, 0.9, 0.5])
    opt = HBetaAtlasOptions(z0=PAPER_START_Z0, burn=500, measure=int(ENDS[-1]), tau=2e-4)
    ref = h_beta_atlas(A, hs, betas, opt, threads=1)
    out, sums = np.zeros((3, 5)), np.full((3, ENDS.size), np.nan)
    survey_blocks.rmsprop_batch(A, hs, betas, opt.epsilon, np.array(opt.z0), np.array(opt.tangent0),
                                opt.memory_floor, opt.burn, opt.measure, opt.tail, opt.recurrence_first_index,
                                opt.tau, opt.delta, out, ENDS, sums)
    assert np.array_equal(out[:, 0], ref.ftle) and np.array_equal(out[:, 1], ref.e1)
    ok = out[:, 4] == 0
    assert np.array_equal(sums[ok, -1] / ENDS[-1], out[ok, 0])


def test_orientation_cells_match_original_kernel():
    angles = np.array([[0, 0, 0], [60, -60, -144], [-120, 30, 12]])
    opt = EulerSweepOptions(z0=PAPER_START_Z0, burn=500, measure=int(ENDS[-1]))
    matrices = euler_grid_matrices(angles)
    ref = euler_sweep(matrices, opt, 1)
    out, sums = np.zeros((3, 10)), np.full((3, ENDS.size), np.nan)
    survey_blocks.euler_batch(np.ascontiguousarray(matrices), np.array(opt.z0), np.array(opt.tangent0), opt.beta,
                              opt.one_minus_beta, opt.epsilon / opt.h, opt.memory_floor, opt.burn, opt.measure,
                              opt.tail, opt.recurrence_scale == "max", opt.kernel_tau, opt.kernel_delta,
                              opt.kernel_spread, out, ENDS, sums)
    assert np.array_equal(out[:, 0], ref.lle) and np.array_equal(out[:, 1], ref.e1)


def test_adam_cell_matches_original_kernel():
    opt = AdamAtlasOptions(start=PAPER_ADAM_START, burn=500, measure=int(ENDS[-1]), fp_contract="legacy_clang")
    z0 = np.array(opt.start)
    for h, beta1 in ((1.05e-6, 0.0), (1.92e-6, 0.3)):
        ref, out, sums = np.zeros(5), np.zeros(5), np.full(ENDS.size, np.nan)
        args = (z0, beta1, h, A, opt.beta2, opt.one_minus_beta2, opt.epsilon, opt.w_floor, opt.norm_floor,
                opt.burn, opt.measure, opt.tail, 2e-4, 1e-6)
        survey_adam_cell_clang(*args, ref)
        survey_blocks.survey_adam_cell_clang(*args, out, ENDS, sums)
        assert np.array_equal(ref, out)


def test_adam_batch_matches_cells():
    opt = AdamAtlasOptions(start=PAPER_ADAM_START, burn=500, measure=int(ENDS[-1]), fp_contract="legacy_clang")
    z0 = np.array(opt.start)
    hs, beta1s = np.array([1.05e-6, 1.92e-6, 3.0e-6]), np.array([0.0, 0.3, 0.6])
    out, sums = np.zeros((3, 5)), np.full((3, ENDS.size), np.nan)
    survey_blocks.adam_batch(z0, beta1s, hs, A, opt.beta2, opt.one_minus_beta2, opt.epsilon, opt.w_floor,
                             opt.norm_floor, opt.burn, opt.measure, opt.tail, 2e-4, 1e-6, out, ENDS, sums)
    for k in range(3):
        ref = np.zeros(5)
        survey_adam_cell_clang(z0, beta1s[k], hs[k], A, opt.beta2, opt.one_minus_beta2, opt.epsilon, opt.w_floor,
                               opt.norm_floor, opt.burn, opt.measure, opt.tail, 2e-4, 1e-6, ref)
        assert np.array_equal(ref, out[k])
