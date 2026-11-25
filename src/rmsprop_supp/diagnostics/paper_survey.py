"""Recompute the manuscript's common-window parameter surveys.

Conventions
-----------
The archived arrays supply the grid coordinates. Each trajectory starts
at zero memory. Rates are per one-step map in normalized coordinates.

Arithmetic
----------
Binary64, with the source kernels' contraction order retained per survey.

Not claimed
-----------
Finite-window labels are numerical diagnostics.
"""

import json

import numpy as np

from .paper_zero_memory import PAPER_ZERO_INPUTS, check_paper_arrays
from .survey import classify_survey
from ..constants import PAPER_ADAM_START, PAPER_START_Z0
from ..kernels.atlases import HBetaAtlasOptions, h_beta_atlas, replay_recurrence
from ..kernels.orientation import EulerSweepOptions, euler_sweep
from ..kernels.survey_adam import AdamAtlasOptions, survey_adam_atlas, survey_adam_cell_clang
from ..model.matrices import euler_grid_matrices
from ..verification import check_equal, check_true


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
    burn, measure = (3000, 2000) if ctx.options.quick else (50_000, 50_000)
    threads = ctx.options.workers
    with np.load(ctx.frozen(f"paper_2026_11/{family}_standard_grid.npz")) as grid:
        if family == "E":
            coords = {"angles": grid["angles"]}
            result = euler_sweep(euler_grid_matrices(coords["angles"]),
                                 EulerSweepOptions(z0=PAPER_START_Z0, burn=burn, measure=measure), threads)
            ftle, e1, e2 = result.lle, result.e1, result.e2
            state_status = ftle_status = result.status
            expected = [0, 103244, 6020, 2336, 0]
        elif family == "R":
            coords = {key: grid[key] for key in ("h", "beta")}
            options = HBetaAtlasOptions(z0=PAPER_START_Z0, burn=burn, measure=measure, tau=2e-4)
            result = h_beta_atlas(a, coords["h"], coords["beta"], options, threads)
            ftle, e1, e2, state_status = (np.array(v, copy=True)
                                         for v in (result.ftle, result.e1, result.e2, result.status))
            ftle_status = result.status
            stopped = ftle_status != 0
            if stopped.any():
                e1[stopped], e2[stopped], state_status[stopped], _ = replay_recurrence(
                    a, result.h[stopped], result.beta[stopped], options)
                ftle[stopped] = np.nan
            expected = [805, 28155, 1783, 811, 2]
        elif family == "A":
            coords = {key: grid[key] for key in ("h", "beta1")}
            options = AdamAtlasOptions(start=PAPER_ADAM_START, burn=burn, measure=measure,
                                       fp_contract="legacy_clang")
            result = survey_adam_atlas(a, options, threads=threads)
            input_order = np.lexsort((coords["h"], coords["beta1"]))
            output_order = np.lexsort((result.h, result.beta1))
            p = output_order[np.argsort(input_order)]
            ctx.check(check_true("Adam grid agrees with manuscript grid",
                                 np.array_equal(coords["h"], result.h[p])
                                 and np.array_equal(coords["beta1"], result.beta1[p]), "Table SM2"))
            ftle, e1, e2, ftle_status = (v[p] for v in (result.ftle, result.e1, result.e2, result.status))
            state_status = ftle_status & 1
            expected = [6868, 1997, 7986, 18444, 0]
        else:
            raise ValueError(f"Unknown manuscript survey family: {family}")
    kinds = classify_survey(ftle, e1, e2, state_status == 0, ftle_status == 0)
    counts = np.bincount(kinds, minlength=5).tolist()
    z0 = PAPER_ADAM_START if family == "A" else PAPER_START_Z0
    data = dict(**coords, standard_ftle=ftle, standard_e1=e1, standard_e2=e2, z0=z0,
                state_status=state_status, ftle_status=ftle_status, selected_kind=kinds)
    ctx.save_npz("paper_survey.npz", **data)
    ctx.check(check_equal("Nonfinite trajectory count", int(np.count_nonzero(state_status)), 0, "Survey"))
    if not ctx.options.quick:
        ctx.check(check_equal("Manuscript class counts", counts, expected, "Sections 8 and 9"))
        check_paper_arrays(ctx, "paper_survey.npz")
        _confirm_longer_windows(ctx, family, a, coords, kinds)
    ctx.note(counts=counts, data_mode="recomputed", initial_state=list(z0), burn=burn, measure=measure)
    return kinds, data


def _confirm_longer_windows(ctx, family, a, coords, baseline):
    """Repeat the two longer windows on the fixed stratified cohort."""
    manifest = ctx.frozen(PAPER_ZERO_INPUTS + "confirmation_indices.json")
    idx = np.asarray(json.loads(manifest.read_text())[family])
    threads = ctx.options.workers
    labels = []
    for burn in (100_000, 300_000):
        if family == "E":
            options = EulerSweepOptions(z0=PAPER_START_Z0, burn=burn, measure=100_000)
            sweep = euler_sweep(euler_grid_matrices(coords["angles"][idx]), options, threads)
            values = sweep.lle, sweep.e1, sweep.e2
            state_status = ftle_status = sweep.status
        elif family == "R":
            h, beta = coords["h"][idx], coords["beta"][idx]
            options = HBetaAtlasOptions(z0=PAPER_START_Z0, burn=burn, measure=100_000, tau=2e-4)
            sweep = h_beta_atlas(a, h, beta, options, threads)
            e1, e2, state_status = (np.array(v, copy=True) for v in (sweep.e1, sweep.e2, sweep.status))
            ftle_status = sweep.status
            stopped = ftle_status != 0
            if stopped.any():
                e1[stopped], e2[stopped], state_status[stopped], _ = replay_recurrence(
                    a, h[stopped], beta[stopped], options)
            values = sweep.ftle, e1, e2
        else:
            options = AdamAtlasOptions(start=PAPER_ADAM_START, burn=burn, measure=100_000,
                                       fp_contract="legacy_clang")
            rows = np.empty((idx.size, 5))
            z0 = np.array(options.start)
            for index, out in zip(idx, rows, strict=True):
                survey_adam_cell_clang(z0, coords["beta1"][index], coords["h"][index], a, options.beta2,
                                       options.one_minus_beta2, options.epsilon, options.w_floor,
                                       options.norm_floor, burn, options.measure, options.tail, 2e-4, 1e-6, out)
            values = rows[:, 0], rows[:, 1], rows[:, 2]
            ftle_status = rows[:, 4].astype(int)
            state_status = ftle_status & 1
        labels.append(classify_survey(*values, state_ok=state_status == 0, ftle_ok=ftle_status == 0))
    stable = (labels[0] == labels[1]) & (labels[0] < 4)
    agreements = int(np.count_nonzero(stable & (baseline[idx] == labels[0])))
    observed = [agreements, int(stable.sum()), int(idx.size)]
    expected = {"R": [218, 219, 220], "A": [220, 220, 220], "E": [103, 103, 105]}
    ctx.check(check_equal("Longer-window comparison (agree, consistent, cohort)", observed, expected[family],
                          "Section SM3.4 and independent zero-memory rerun"))
    ctx.save_npz("survey_confirmation.npz", indices=idx, baseline=baseline[idx], longer=labels)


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
