"""Shared: the autonomous-Adam (h, beta1) classification atlas (Section 9).

Paper
-----
Data of Figure 17 (``fig:adam-h-beta1-diagram``, asset Adam/h_beta1_atlas.pdf).
Section 9 of the current manuscript classifies the 195 x 181 grid of Table
SM2 with eq:survey-classification after 100,000 discarded and 10^7 measured
iterates of G_beta1 and prints the counts 6,868 / 1,999 / 8,422 / 18,006
(origin, period two, torus, chaotic). With output version ``paper`` this
workflow recomputes that survey with ``diagnostics.paper_survey``, recording
the running log sums every 10^6 measured iterates.

The default (v1) computation below reproduces the 2026-09-30 manuscript, in
which this atlas was Figure 18 and also gave the three exponents printed in
Section 8 for its Figure 16 (0.00155, 0.00331, 0.00637 at h = 1.92e-6,
beta1 = 0, 0.01, 0.02, "on the separate 8,000-step atlas windows"). That
text printed the class counts 6,867 / 1,975 / 7,074 / 19,348 / 31.

Computation
-----------
``kernels.adam.adam_atlas`` with the caption values: 193 uniform learning
rates (0.10 + 3.10 i/192) 1e-6 plus h = 1.92e-6, 3.00e-6; 181 momenta
beta1 = 0.9 k/180; start X = (0.3, 0.4, -0.3), M = 0, W = (0.2, 0.2, 0.2);
12,000 discarded G steps; leading FTLE over 8,000 steps; recurrence errors
e_1, e_2 from the final 128 states; classes of the 2026-09-30 rule
eq:two-parameter-classification with thresholds 1e-3 and 1e-6 (the current
manuscript uses eq:survey-classification instead).

Arithmetic and verification
---------------------------
The kernel is FMA-free. The legacy A_sym_adam_atlas.bin was produced by a
build with FMA contraction (default Apple clang); rebuilding the unmodified
legacy source with ``-ffp-contract=off`` gives the same bytes as this kernel,
and with the default contraction the legacy bytes. Both hash comparisons are
therefore recorded as non-decisive bitwise checks. The decisive checks are:

* class counts within per-class bands of the printed counts (statistical;
  band = max(1% of the printed count, 3 cells), from reference_values.json:
  the FMA change alone moves 609 cells between the circle and chaotic
  classes, with a net count change of 7, i.e. 0.1%);
* no cell diverged: every final state and stored tail entry is finite
  (exact; the kernel's per-cell status, since a diverged orbit would keep a
  finite exponent through the tangent reset);
* per-cell class agreement with the legacy map >= 97% (statistical;
  98.27% for the FMA-free rebuild);
* every cell with h <= 0.95 h*(beta1) is 'origin' and no cell with
  h >= 1.1 h*(beta1) is (exact; h* = 2 eps (1+beta1)/((1-beta1) lambda_max)
  is the linear stability boundary of the origin derived in Section SM9.6,
  below which Bock and Weiss prove local exponential convergence for
  0 < beta1 < 1).

Legacy arithmetic tier (``legacy_clang``)
-----------------------------------------
The atlas is computed a second time with ``fp_contract='legacy_clang'``
(the fused multiply-adds of the legacy clang build; kernels/adam.py). That
computation exists only to reproduce the published array; the FMA-free
computation above is the reference arithmetic and feeds Figure 17 by default.
Decisive checks of the legacy tier (full runs): its bytes equal the legacy
A_sym_adam_atlas.bin (bitwise); its class counts equal the printed
6,867 / 1,975 / 7,074 / 19,348 / 31 (exact); its exponents at h = 1.92e-6,
beta1 = 0, 0.01, 0.02 round to the printed 0.00155, 0.00331, 0.00637.

Inputs
------
inputs/frozen/model/exact_model.json (A_sym).

Outputs
-------
data/adam_atlas.npz     h_grid, beta1_grid, h, beta1, ftle, e1, e2, kind, status (legacy row order)
data/atlas_counts.json  class counts and comparison summary
data/adam_atlas_legacy_clang.npz   the same arrays under fp_contract='legacy_clang'

Legacy source
-------------
RMSProp-Dynamics/investigations/symmetric_routes_to_chaos_2026-09-27/code/
asym_adam_atlas.cpp (data) and plot_asym_adam_atlas_gallery.py ``atlas`` (counts).

Evidence: REPRODUCIBLE_FLOATING_POINT (finite-time exponents and recurrence
classes of floating-point orbits; no proof of chaos, tori or attraction).
"""

import base64
import hashlib
import zlib
from dataclasses import dataclass, replace

import numpy as np

from rmsprop_dynamics.diagnostics.paper_survey import paper_survey
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.kernels.adam import STATUS_TANGENT_RESET, AdamAtlasOptions, KIND_LABELS, adam_atlas, data_file
from rmsprop_dynamics.model.adam import adam_sym_spec, origin_threshold_h
from rmsprop_dynamics.model.spec import load_exact_model
from rmsprop_dynamics.verification import (check_band, check_bitwise, check_bound, check_equal, check_rounds_to,
                                       check_true, info)
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "adam_atlas"
TITLE = "Autonomous-Adam (h, beta1) atlas (Figure 17 data)"
REQUIRES = ()
PAPER_FIGURES = {}
# Options of the submitted manuscript's version (``reproduce.py run``).
# design_width_pt is the printed width the figure was laid out for; see plotting.paper.
PAPER_OPTIONS = {}


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the atlas workflow.

    Fields
    ------
    atlas               AdamAtlasOptions (defaults = caption / legacy values; its
                        one_minus_beta2 field is the binary64 1-beta2, run-time 1.0-0.98)
    quick_h_intervals   h intervals in quick mode (24)
    quick_beta1_intervals  beta1 intervals in quick mode (18)
    min_agreement       statistical lower bound of per-cell class agreement
                        with the legacy map (0.97; the FMA-free rebuild gives 0.9827)
    origin_margin_below every cell with h <= margin h*(beta1) must be origin (0.95)
    origin_margin_above no cell with h >= margin h*(beta1) may be origin (1.1)
    legacy_clang        also compute the atlas with fp_contract='legacy_clang' and check it
                        bit for bit against the legacy file (True; about 5 s)
    """

    atlas: AdamAtlasOptions = AdamAtlasOptions()
    quick_h_intervals: int = 24
    quick_beta1_intervals: int = 18
    min_agreement: float = 0.97
    origin_margin_below: float = 0.95
    origin_margin_above: float = 1.1
    legacy_clang: bool = True

    def __post_init__(self):
        super().__post_init__()
        require(isinstance(self.atlas, AdamAtlasOptions), "rmsprop_dynamics:adam_atlas:BadOptions", "atlas options")
        require(self.quick_h_intervals >= 1 and self.quick_beta1_intervals >= 1, "rmsprop_dynamics:adam_atlas:BadGrid",
                "quick grid sizes must be >= 1")
        require(0 < self.min_agreement <= 1 and 0 < self.origin_margin_below < 1 < self.origin_margin_above,
                "rmsprop_dynamics:adam_atlas:BadBand", "agreement in (0,1], margins below < 1 < above")


def _quick(options):
    if options.quick and options.atlas == AdamAtlasOptions():
        options = replace(options, atlas=replace(options.atlas, h_intervals=options.quick_h_intervals,
                                                 beta1_intervals=options.quick_beta1_intervals))
    return options


def legacy_kind_map(reference):
    """Decode the legacy class map stored in reference_values.json.

    Inputs
    ------
    reference : dict with legacy_kind_zlib_base64 and legacy_kind_int8_sha256

    Outputs
    -------
    (n_cell,) int32 classes in legacy row order; rmsprop_dynamics:adam_atlas:LegacyMapHash
    when the decoded bytes do not match their SHA-256.
    """
    raw = zlib.decompress(base64.b64decode(reference["legacy_kind_zlib_base64"]))
    require(hashlib.sha256(raw).hexdigest() == reference["legacy_kind_int8_sha256"],
            "rmsprop_dynamics:adam_atlas:LegacyMapHash", "legacy class map does not match its SHA-256")
    return np.frombuffer(raw, dtype=np.int8).astype(np.int32)


def count_band(printed, bands):
    """Statistical band of one class count.

    Inputs
    ------
    printed : printed count of the class
    bands   : dict relative, minimum_cells (reference_values.json 'count_bands')

    Outputs
    -------
    float max(relative * printed, minimum_cells).
    """
    return max(bands["relative"] * printed, bands["minimum_cells"])


def run(options=None):
    """Compute the atlas, save it and verify it (see module docstring)."""
    options = _quick(options or Options())
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options)
    model = load_exact_model(ctx.exact_model_path())
    spec = adam_sym_spec(model)
    if options.version == "paper":
        paper_survey(ctx, "A", model.a)
        return ctx.finish(model_binding(spec, model))
    atlas_options = options.atlas
    reference = ctx.reference()
    caption, expected = reference["caption"]["source"], reference["caption"]
    result = adam_atlas(model.a, atlas_options, threads=options.workers)
    _save(ctx, "adam_atlas", "off", result)
    counts = result.counts()
    lambda_max = float(np.linalg.eigvalsh(model.a).max())
    threshold = origin_threshold_h(result.beta1, lambda_max, model.epsilon)
    below = result.h <= options.origin_margin_below * threshold
    above = result.h >= options.origin_margin_above * threshold
    resets = int(np.count_nonzero(result.status & STATUS_TANGENT_RESET))
    ctx.check(
        check_equal("start state", list(atlas_options.start), expected["start"], caption),
        check_equal("burn / measure / tail (G steps)", [atlas_options.burn, atlas_options.measure, atlas_options.tail],
                    [expected["burn"], expected["measure"], expected["tail"]], caption),
        check_equal("thresholds (ftle, recurrence)", [atlas_options.ftle_threshold, atlas_options.recurrence_threshold],
                    [expected["ftle_threshold"], expected["recurrence_threshold"]],
                    "2026-09-30 main.tex eq:two-parameter-classification"),
        check_equal("extra learning rates", list(atlas_options.h_extra), expected["h_extra"], caption),
        check_true("origin below 0.95 h*(beta1)", bool(np.all(result.kind[below] == 0)),
                   "linear stability boundary of the origin (Figure 17 dashed curve); deterministic contraction", mode="exact",
                   note=f"{int(below.sum())} cells"),
        check_true("no origin above 1.1 h*(beta1)", bool(np.all(result.kind[above] != 0)),
                   "linear stability boundary of the origin (Figure 17 dashed curve)", mode="exact", note=f"{int(above.sum())} cells"),
        check_equal("diverged cells (non-finite final state or tail)", result.diverged(), 0,
                    "kernel status (a diverged orbit keeps a finite exponent through the tangent reset)",
                    mode="exact"),
        info("cells with a tangent reset", resets, note="status bit 2; zero means no non-finite tangent norm"))
    if not options.quick:
        _full_checks(ctx, options, reference, result, counts, expected, caption)
    record = dict(counts={KIND_LABELS[k]: counts[k] for k in range(5)}, grid=[int(result.h_grid.shape[0]),
                  int(result.beta1_grid.shape[0])], lambda_max=lambda_max, diverged=result.diverged(),
                  tangent_resets=resets)
    cells = reference["fig16_cells"]
    record["fig16_ftle"] = {f"{b:g}": float(result.ftle[result.cell(cells["h"], b)]) for b in cells["beta1"]
                            if np.any((result.h == cells["h"]) & (result.beta1 == b))}
    if options.legacy_clang:
        legacy_result = adam_atlas(model.a, replace(atlas_options, fp_contract="legacy_clang"), threads=options.workers)
        _save(ctx, "adam_atlas", "legacy_clang", legacy_result)
        legacy_counts = legacy_result.counts()
        record["legacy_clang_counts"] = {KIND_LABELS[k]: legacy_counts[k] for k in range(5)}
        if not options.quick:
            _legacy_checks(ctx, reference, legacy_result, legacy_counts)
    ctx.save_json("atlas_counts.json", record)
    ctx.note(counts=record["counts"], fig16_ftle=record["fig16_ftle"])
    return ctx.finish(model_binding(spec, model))


def _full_checks(ctx, options, reference, result, counts, expected, caption):
    """Checks that need the full grid: grid size, counts, per-cell agreement, hashes."""
    printed = reference["printed_counts"]
    bands = reference["count_bands"]
    fma_free = reference["fma_free_counts"]
    ctx.check(check_equal("grid (n_h, n_beta1)", [result.h_grid.shape[0], result.beta1_grid.shape[0]],
                          expected["grid"], caption))
    for k in range(5):
        ctx.check(check_band(f"count {KIND_LABELS[k]}", counts[k], printed[str(k)], reference["printed_counts_source"],
                             abs_band=count_band(printed[str(k)], bands),
                             note=f"difference {counts[k] - printed[str(k)]:+d}; band from reference count_bands"))
    ctx.check(check_bitwise("counts equal the FMA-free rebuild counts", str([counts[k] for k in range(5)]),
                            str([fma_free[str(k)] for k in range(5)]), reference["fma_free_source"], decisive=False,
                            note="platform-dependent (libm log); decided by the statistical count checks"))
    legacy = legacy_kind_map(reference)
    agreement = float(np.mean(legacy == result.kind))
    ctx.check(check_bound("per-cell class agreement with legacy map", agreement, reference["legacy_source"],
                          lower=options.min_agreement, mode="statistical",
                          note=f"{int(np.sum(legacy != result.kind))} cells differ"),
              check_bitwise("atlas bytes vs legacy A_sym_adam_atlas.bin",
                            hashlib.sha256(result.legacy_bytes()).hexdigest(), reference["legacy_sha256"],
                            reference["legacy_source"], decisive=False,
                            note="legacy build used FMA contraction; the legacy_clang tier and the statistical "
                                 "checks decide"),
              check_bitwise("atlas bytes vs FMA-free rebuild of the legacy source",
                            hashlib.sha256(result.legacy_bytes()).hexdigest(), reference["fma_free_sha256"],
                            reference["fma_free_source"], decisive=False,
                            note="platform-dependent (libm log); decided by the statistical checks"))


def _save(ctx, stem, fp_contract, result):
    """Save an atlas result under the data-contract name of its arithmetic (kernels.adam.data_file)."""
    ctx.save_npz(data_file(stem, fp_contract), h_grid=result.h_grid, beta1_grid=result.beta1_grid, h=result.h,
                 beta1=result.beta1, ftle=result.ftle, e1=result.e1, e2=result.e2, kind=result.kind,
                 status=result.status)


def _legacy_checks(ctx, reference, result, counts):
    """Decisive checks of the fp_contract='legacy_clang' atlas against the published array and numbers."""
    printed = reference["printed_counts"]
    ctx.check(check_bitwise("legacy_clang atlas bytes vs legacy A_sym_adam_atlas.bin",
                            hashlib.sha256(result.legacy_bytes()).hexdigest(), reference["legacy_sha256"],
                            reference["legacy_source"], decisive=True,
                            note="fused multiply-adds of the legacy clang build; libm log of the build platform"),
              check_equal("legacy_clang class counts equal the printed counts", [counts[k] for k in range(5)],
                          [printed[str(k)] for k in range(5)], reference["printed_counts_source"], mode="exact"))
    cells = reference["fig16_cells"]
    for beta1, text in zip(cells["beta1"], reference["printed_fig16_ftle"]):
        value = float(result.ftle[result.cell(cells["h"], beta1)])
        ctx.check(check_rounds_to(f"legacy_clang exponent h={cells['h']:g} beta1={beta1:g} vs printed", value, text,
                                  reference["printed_fig16_ftle_source"]),
                  check_equal(f"legacy_clang exponent h={cells['h']:g} beta1={beta1:g} vs legacy cell", value,
                              reference["legacy_fig16_cells"][f"{beta1:g}"]["ftle"], reference["legacy_source"],
                              mode="exact", note="same bits as the legacy atlas row"))
