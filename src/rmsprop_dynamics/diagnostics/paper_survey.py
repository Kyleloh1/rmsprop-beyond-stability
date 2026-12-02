"""Recompute the paper's three parameter surveys with the uniform Lyapunov window.

The saved grids supply the coordinates. Each trajectory starts at zero memory, discards 100,000
iterates and measures the next 10^7 iterates of G (RMSProp and the orientation survey) or G_beta1
(Adam), recording the running log sum every 10^6 measured iterates; rates are per step of the
one-step map. Each survey keeps the arithmetic of its survey kernel, and the block-recording
kernels of kernels/survey_blocks.py only read the accumulator, so the FTLEs and classes equal those
of the survey kernels.
"""

import json

import numpy as np

from .survey import classify_survey
from ..constants import PAPER_ADAM_START, PAPER_START_Z0
from ..io.manifest import sha256_array
from ..kernels import survey_blocks
from ..kernels.adam import AdamAtlasOptions
from ..kernels.atlases import HBetaAtlasOptions, rerun_recurrence
from ..kernels.orientation import EulerSweepOptions
from ..model.matrices import euler_grid_matrices
from ..verification import check_bitwise, check_equal, check_true

PAPER_DISCARD = 100_000
PAPER_MEASURE = 10_000_000
PAPER_BLOCK = 1_000_000
QUICK_DISCARD, QUICK_MEASURE, QUICK_BLOCK = 3_000, 2_000, 1_000
LONG_WINDOW_SOURCE = "Survey arrays behind the paper (inputs/saved/checksums/survey_array_hashes.json)"
NEAR_ZERO = 2e-5
EXPECTED = {
    "R": dict(counts=[805, 28157, 1821, 771, 2], short_discard_changes=1, quiet=33, early_min=4e-4,
              torus_above=11, torus_below=3),
    "A": dict(counts=[6868, 1999, 8422, 18006, 0], short_discard_changes=60, quiet=702, early_min=4e-4,
              torus_above=8, torus_below=1),
    "E": dict(counts=[0, 103244, 6121, 2235, 0], short_discard_changes=5, quiet=73, early_min=4e-4,
              torus_above=0, torus_below=0),
}


def survey_protocol(quick):
    """Return (burn, measure, ends): iterates discarded, iterates measured and where the log sum is recorded.

    ``ends`` is an increasing int64 array of counts of measured iterates, the last equal to ``measure``.
    Iterates are steps of G or G_beta1; ``quick`` selects the short protocol.
    """
    burn, measure, block = ((QUICK_DISCARD, QUICK_MEASURE, QUICK_BLOCK) if quick
                            else (PAPER_DISCARD, PAPER_MEASURE, PAPER_BLOCK))
    return burn, measure, np.arange(block, measure + 1, block, dtype=np.int64)


def run_survey(family, a, coords, burn, ends, threads):
    """Run survey family 'R' (RMSProp), 'A' (Adam) or 'E' (Euler orientations) with recorded block sums.

    ``coords`` holds n points as {"h", "beta"}, {"h", "beta1"} or {"angles"}; ``a`` is the fixed Hessian
    (ignored for E). ``burn`` steps are discarded, and ``ends``, as in survey_protocol, ends with the number
    of measured steps. Returns a dict of ftle (per step), e1 and e2 (recurrence errors), ftle_status and
    state_status (0 where the exponent and the states are usable), all (n,), and cumulative_log_sums
    (n, len(ends)). RMSProp points whose tangent computation stopped get ftle = NaN and recurrence
    errors from a rerun of the orbit without the tangent. ``threads`` is not used.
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
            out[stopped, 1], out[stopped, 2], state_status[stopped], _ = rerun_recurrence(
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
        opt = AdamAtlasOptions(start=PAPER_ADAM_START, burn=burn, measure=measure, fp_contract="fma")
        out = np.zeros((count, 5))
        z0 = np.array(opt.start)
        a = np.ascontiguousarray(a, dtype=np.float64)

        survey_blocks.adam_batch(z0, np.ascontiguousarray(beta1), np.ascontiguousarray(h), a, opt.beta2,
                                 opt.one_minus_beta2, opt.epsilon, opt.w_floor, opt.norm_floor, burn, measure,
                                 opt.tail, 2e-4, 1e-6, out, ends, sums)
        ftle_status = out[:, 4].astype(np.int64)
        state_status = ftle_status & 1
    else:
        raise ValueError(f"Unknown survey family: {family}")
    return dict(ftle=out[:, 0].copy(), e1=out[:, 1].copy(), e2=out[:, 2].copy(), ftle_status=ftle_status,
                state_status=state_status, cumulative_log_sums=sums)


def block_diagnostics(sums, ends, kind, ftle):
    """Return the FTLE of each block of the measured window and the block-based flags of Section SM3.4, as a dict.

    ``sums`` (n, B) holds the log sums at the counts ``ends`` (B,) and ``kind`` (n,) the class codes; ``ftle``
    is not used. block_ftle (n, B) is per step. quiet_tail marks chaotic samples whose last five block FTLEs
    are within 2e-5 of zero; torus_above and torus_below mark torus samples whose every block FTLE is above
    2e-5 or below -2e-5. first_half_ftle is the FTLE over the first half of the window.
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
    """Compute one survey family with run_survey, classify its points, save and check them.

    ``ctx`` is the ``ScriptContext``, ``family`` one of 'R', 'A', 'E' and ``a`` the fixed Hessian. The grid
    is read from inputs/saved/surveys and paper_survey.npz is written. Returns the class codes (n,) and the
    dict of saved arrays.
    """
    quick = ctx.options.quick
    burn, measure, ends = survey_protocol(quick)
    with np.load(ctx.saved(f"surveys/{family}_grid.npz")) as grid:
        keys = {"E": ("angles",), "R": ("h", "beta"), "A": ("h", "beta1")}[family]
        coords = {key: grid[key] for key in keys}
    result = run_survey(family, a, coords, burn, ends, ctx.options.workers)
    ftle, e1, e2 = result["ftle"], result["e1"], result["e2"]
    state_status, ftle_status = result["state_status"], result["ftle_status"]
    kinds = classify_survey(ftle, e1, e2, state_status == 0, ftle_status == 0)
    counts = np.bincount(kinds, minlength=5).tolist()
    blocks = block_diagnostics(result["cumulative_log_sums"], ends, kinds, ftle)
    z0 = PAPER_ADAM_START if family == "A" else PAPER_START_Z0
    data = dict(**coords, ftle=ftle, e1=e1, e2=e2, z0=z0,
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
    """Record bitwise checks of the recomputed arrays of a family against the saved 10^7-iterate arrays."""
    reference = json.loads(ctx.saved("checksums/survey_array_hashes.json").read_text())["hashes"][family]
    for key, array in arrays.items():
        array = np.ascontiguousarray(array, dtype=reference["dtypes"][key])
        ctx.check(check_bitwise(f"{family} survey {key}", sha256_array(array), reference[key], LONG_WINDOW_SOURCE))


def _check_counts(ctx, family, kinds, ftle_status, blocks, counts):
    """Record checks of the class counts and of the block-based counts quoted in Section SM3.4."""
    expected = EXPECTED[family]
    ctx.check(check_equal("Class counts", counts, expected["counts"], "Sections 8 and 9"))
    with np.load(ctx.saved("surveys/survey_short_discard_kinds.npz")) as short:
        short_kinds = short[f"{family}_discard_50000_kind"].astype(np.int64)
    changed = short_kinds != kinds
    ctx.check(check_equal("Changes when the discard grows from 50,000 to 100,000 (all chaotic to torus)",
                          [int(changed.sum()), int(np.count_nonzero(changed & (short_kinds == 3) & (kinds == 2)))],
                          [expected["short_discard_changes"]] * 2, "Section SM3.4"))
    quiet = blocks["quiet_tail"]
    ctx.check(check_equal("Chaotic samples with the last five block FTLEs within 2e-5 of zero",
                          int(quiet.sum()), expected["quiet"], "Section SM3.4"))
    ctx.check(check_true("Each such sample has an FTLE above 4e-4 over the first five blocks",
                         bool(np.all(blocks["first_half_ftle"][quiet] > expected["early_min"])), "Section SM3.4"))
    ctx.check(check_equal("Torus samples with every block FTLE above 2e-5 / below -2e-5",
                          [int(blocks["torus_above"].sum()), int(blocks["torus_below"].sum())],
                          [expected["torus_above"], expected["torus_below"]], "Section SM3.4"))


def mark_atlas_samples(ax, portraits, offsets):
    """Draw a dot and a letter at each sample (letter, h, parameter) of ``portraits`` on the axes of an atlas.

    The horizontal axis is h in units of 1e-6, and ``offsets`` gives each letter's shift from its dot in points.
    """
    for (letter, h, parameter), offset in zip(portraits, offsets, strict=True):
        point = (h * 1e6, parameter)
        ax.scatter(*point, c="black", edgecolors="white", s=11, linewidths=0.4, zorder=5)
        ax.annotate(letter, point, xytext=offset, textcoords="offset points", ha="center", va="center",
                    fontsize=7.4, zorder=6, bbox=dict(boxstyle="circle,pad=0.13", fc="white", ec="0.15", lw=0.45))
