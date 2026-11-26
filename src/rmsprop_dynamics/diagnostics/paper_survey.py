"""Recompute the manuscript's parameter surveys with the uniform Lyapunov window.

Conventions
-----------
The archived arrays supply the grid coordinates. Each trajectory starts
at zero memory. We discard 100,000 iterates and measure the next 10^7
iterates of G (RMSProp and the orientation survey) or G_beta1 (Adam), and
record the running log sum at every 10^6 measured iterates. Rates are per
one-step map in normalized coordinates.

Arithmetic
----------
Binary64, with the source kernels' contraction order retained per survey.
The block-recording kernels of ``kernels/survey_blocks.py`` only read the
accumulator, so the FTLEs and classes equal those of the original kernels.

Not claimed
-----------
Finite-window labels and block FTLEs are numerical diagnostics.
"""

import json

import numpy as np

from .survey import classify_survey
from ..constants import PAPER_ADAM_START, PAPER_START_Z0
from ..io.manifest import sha256_array
from ..kernels import survey_blocks
from ..kernels.atlases import HBetaAtlasOptions, replay_recurrence
from ..kernels.orientation import EulerSweepOptions
from ..kernels.survey_adam import AdamAtlasOptions
from ..model.matrices import euler_grid_matrices
from ..verification import check_bitwise, check_equal, check_true

PAPER_DISCARD = 100_000
PAPER_MEASURE = 10_000_000
PAPER_BLOCK = 1_000_000
QUICK_DISCARD, QUICK_MEASURE, QUICK_BLOCK = 3_000, 2_000, 1_000
LONG_WINDOW_SOURCE = "Survey arrays of the 10^7-iteration manuscript runs (2026-11-24)"
NEAR_ZERO = 2e-5
EXPECTED = {
    "R": dict(counts=[805, 28157, 1821, 771, 2], prior_changes=1, quiet=33, early_min=4e-4,
              torus_above=11, torus_below=3),
    "A": dict(counts=[6868, 1999, 8422, 18006, 0], prior_changes=60, quiet=702, early_min=4e-4,
              torus_above=8, torus_below=1),
    "E": dict(counts=[0, 103244, 6121, 2235, 0], prior_changes=5, quiet=73, early_min=4e-4,
              torus_above=0, torus_below=0),
}


def survey_protocol(quick):
    """Discarded and measured iterates and the recorded block ends.

    Inputs
    ------
    quick : True for the short installation check.

    Outputs
    -------
    (burn, measure, ends), with ``ends`` the int64 measured counts at which
    the running log sum is recorded.
    """
    burn, measure, block = ((QUICK_DISCARD, QUICK_MEASURE, QUICK_BLOCK) if quick
                            else (PAPER_DISCARD, PAPER_MEASURE, PAPER_BLOCK))
    return burn, measure, np.arange(block, measure + 1, block, dtype=np.int64)


def run_survey(family, a, coords, burn, ends, threads):
    """Run one survey family over the given grid points with recorded block sums.

    Inputs
    ------
    family : R (RMSProp), A (Adam) or E (Euler orientations).
    a : fixed symmetric Hessian for R or A (ignored for E).
    coords : grid coordinates, {"h", "beta"}, {"h", "beta1"} or {"angles"}.
    burn : discarded iterates; ends : recorded measured counts, the last is the window.
    threads : worker threads.

    Outputs
    -------
    dict of ftle, e1, e2, ftle_status, state_status and cumulative_log_sums.
    """
    measure = int(ends[-1])
    count = len(next(iter(coords.values())))
    sums = np.full((count, ends.size), np.nan)
    if family == "R":
        h, beta = coords["h"], coords["beta"]
        opt = HBetaAtlasOptions(z0=PAPER_START_Z0, burn=burn, measure=measure, tau=2e-4)
        out = np.zeros((count, 5))
        survey_blocks.rmsprop_batch(np.ascontiguousarray(a, dtype=np.float64), np.ascontiguousarray(h),
                                    np.ascontiguousarray(beta), opt.epsilon, np.array(opt.z0),
                                    np.array(opt.tangent0), opt.memory_floor, burn, measure, opt.tail,
                                    opt.recurrence_first_index, opt.tau, opt.delta, out, ends, sums)
        ftle_status = out[:, 4].astype(np.int64)
        state_status = ftle_status.copy()
        stopped = ftle_status != 0
        if stopped.any():
            out[stopped, 1], out[stopped, 2], state_status[stopped], _ = replay_recurrence(
                a, h[stopped], beta[stopped], opt)
            out[stopped, 0] = np.nan
    elif family == "E":
        opt = EulerSweepOptions(z0=PAPER_START_Z0, burn=burn, measure=measure)
        out = np.zeros((count, 10))
        survey_blocks.euler_batch(np.ascontiguousarray(euler_grid_matrices(coords["angles"])), np.array(opt.z0),
                                  np.array(opt.tangent0), opt.beta, opt.one_minus_beta, opt.epsilon / opt.h,
                                  opt.memory_floor, burn, measure, opt.tail, opt.recurrence_scale == "max",
                                  opt.kernel_tau, opt.kernel_delta, opt.kernel_spread, out, ends, sums)
        ftle_status = out[:, 9].astype(np.int64)
        state_status = ftle_status.copy()
    elif family == "A":
        h, beta1 = coords["h"], coords["beta1"]
        opt = AdamAtlasOptions(start=PAPER_ADAM_START, burn=burn, measure=measure, fp_contract="legacy_clang")
        out = np.zeros((count, 5))
        z0 = np.array(opt.start)
        a = np.ascontiguousarray(a, dtype=np.float64)

        survey_blocks.adam_batch(z0, np.ascontiguousarray(beta1), np.ascontiguousarray(h), a, opt.beta2,
                                 opt.one_minus_beta2, opt.epsilon, opt.w_floor, opt.norm_floor, burn, measure,
                                 opt.tail, 2e-4, 1e-6, out, ends, sums)
        ftle_status = out[:, 4].astype(np.int64)
        state_status = ftle_status & 1
    else:
        raise ValueError(f"Unknown manuscript survey family: {family}")
    return dict(ftle=out[:, 0].copy(), e1=out[:, 1].copy(), e2=out[:, 2].copy(), ftle_status=ftle_status,
                state_status=state_status, cumulative_log_sums=sums)


def block_diagnostics(sums, ends, kind, ftle):
    """Block FTLEs and the block-based counts reported in Section SM3.4.

    Inputs
    ------
    sums : (n, B) cumulative log sums; ends : (B,) measured counts.
    kind : class codes; ftle : full-window leading FTLE.

    Outputs
    -------
    dict with block_ftle and the boolean arrays quiet_tail (chaotic, each of
    the last five block FTLEs within 2e-5 of zero), torus_above and
    torus_below (torus, every block FTLE above 2e-5, or below -2e-5), and the
    FTLE over the first half of the window.
    """
    previous = np.column_stack((np.zeros(len(sums)), sums[:, :-1]))
    blocks = (sums - previous) / np.diff(ends, prepend=0)
    late = blocks[:, -5:]
    late_ok = np.all(np.isfinite(late), axis=1)
    all_ok = np.all(np.isfinite(blocks), axis=1)
    half = ends.size // 2
    return dict(block_ftle=blocks,
                quiet_tail=(kind == 3) & late_ok & np.all(np.abs(late) <= NEAR_ZERO, axis=1),
                torus_above=(kind == 2) & all_ok & np.all(blocks > NEAR_ZERO, axis=1),
                torus_below=(kind == 2) & all_ok & np.all(blocks < -NEAR_ZERO, axis=1),
                first_half_ftle=sums[:, half - 1] / ends[half - 1])


def paper_survey(ctx, family, a):
    """Compute and save one of the three surveys in Sections 8 and 9.

    Inputs
    ------
    ctx : workflow context for output, input provenance and checks.
    family : R (RMSProp), A (Adam) or E (Euler orientations).
    a : fixed symmetric Hessian for R or A.

    Outputs
    -------
    Class codes and the regenerated coordinate and diagnostic arrays.
    """
    quick = ctx.options.quick
    burn, measure, ends = survey_protocol(quick)
    with np.load(ctx.frozen(f"surveys/{family}_standard_grid.npz")) as grid:
        keys = {"E": ("angles",), "R": ("h", "beta"), "A": ("h", "beta1")}[family]
        coords = {key: grid[key] for key in keys}
    result = run_survey(family, a, coords, burn, ends, ctx.options.workers)
    ftle, e1, e2 = result["ftle"], result["e1"], result["e2"]
    state_status, ftle_status = result["state_status"], result["ftle_status"]
    kinds = classify_survey(ftle, e1, e2, state_status == 0, ftle_status == 0)
    counts = np.bincount(kinds, minlength=5).tolist()
    blocks = block_diagnostics(result["cumulative_log_sums"], ends, kinds, ftle)
    z0 = PAPER_ADAM_START if family == "A" else PAPER_START_Z0
    data = dict(**coords, standard_ftle=ftle, standard_e1=e1, standard_e2=e2, z0=z0,
                state_status=state_status, ftle_status=ftle_status, selected_kind=kinds,
                cumulative_log_sums=result["cumulative_log_sums"], measured_ends=ends, **blocks)
    ctx.save_npz("paper_survey.npz", **data)
    ctx.check(check_equal("Nonfinite trajectory count", int(np.count_nonzero(state_status)), 0, "Survey"))
    eligible = (ftle_status == 0) & np.isfinite(ftle)
    ctx.check(check_true("Last recorded sum divided by the window equals the FTLE",
                         bool(np.array_equal(result["cumulative_log_sums"][eligible, -1] / measure,
                                             ftle[eligible])), "Survey kernels"))
    if not quick:
        _check_against_long_window_runs(ctx, family, dict(ftle=ftle, e1=e1, e2=e2, kind=kinds,
                                                 cumulative_log_sums=result["cumulative_log_sums"]))
        _check_counts(ctx, family, kinds, ftle_status, blocks, counts)
    ctx.note(counts=counts, data_mode="recomputed", initial_state=list(z0), burn=burn, measure=measure,
             block=int(ends[0]), quiet_tail=int(blocks["quiet_tail"].sum()),
             torus_above=int(blocks["torus_above"].sum()), torus_below=int(blocks["torus_below"].sum()))
    return kinds, data


def _check_against_long_window_runs(ctx, family, arrays):
    """Compare the recomputed arrays with the saved 10^7-iteration arrays bit for bit."""
    reference = json.loads(ctx.frozen("checksums/survey_array_hashes.json").read_text())["hashes"][family]
    for key, array in arrays.items():
        array = np.ascontiguousarray(array, dtype=reference["dtypes"][key])
        ctx.check(check_bitwise(f"{family} survey {key}", sha256_array(array), reference[key], LONG_WINDOW_SOURCE))


def _check_counts(ctx, family, kinds, ftle_status, blocks, counts):
    """Check the class counts and the block-based counts quoted in Section SM3.4."""
    expected = EXPECTED[family]
    ctx.check(check_equal("Manuscript class counts", counts, expected["counts"], "Sections 8 and 9"))
    with np.load(ctx.frozen("surveys/survey_prior_discard_kinds.npz")) as prior:
        old = prior[f"{family}_prior_50000_discard_kind"].astype(np.int64)
    changed = old != kinds
    ctx.check(check_equal("Changes when the discard grows from 50,000 to 100,000 (all chaotic to torus)",
                          [int(changed.sum()), int(np.count_nonzero(changed & (old == 3) & (kinds == 2)))],
                          [expected["prior_changes"]] * 2, "Section SM3.4"))
    quiet = blocks["quiet_tail"]
    ctx.check(check_equal("Chaotic samples with the last five block FTLEs within 2e-5 of zero",
                          int(quiet.sum()), expected["quiet"], "Section SM3.4"))
    ctx.check(check_true("Each such sample has an FTLE above 4e-4 over the first five blocks",
                         bool(np.all(blocks["first_half_ftle"][quiet] > expected["early_min"])), "Section SM3.4"))
    ctx.check(check_equal("Torus samples with every block FTLE above 2e-5 / below -2e-5",
                          [int(blocks["torus_above"].sum()), int(blocks["torus_below"].sum())],
                          [expected["torus_above"], expected["torus_below"]], "Section SM3.4"))


def mark_atlas_samples(ax, portraits, offsets):
    """Label each sample with a black dot and a letter in a white circle.

    Inputs
    ------
    ax : an atlas axes with horizontal coordinates in units of 1e-6
    portraits : sequences (letter, learning rate, memory or momentum parameter)
    offsets : point offsets of the letters from their samples

    Outputs
    -------
    None. The labels and marks are added to ax.
    """
    for (letter, h, parameter), offset in zip(portraits, offsets, strict=True):
        point = (h * 1e6, parameter)
        ax.scatter(*point, c="black", edgecolors="white", s=11, linewidths=0.4, zorder=5)
        ax.annotate(letter, point, xytext=offset, textcoords="offset points", ha="center", va="center",
                    fontsize=7.4, zorder=6, bbox=dict(boxstyle="circle,pad=0.13", fc="white", ec="0.15", lw=0.45))
