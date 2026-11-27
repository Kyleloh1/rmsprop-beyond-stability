"""Shared: long autonomous-Adam orbits for the galleries and the h = 1.05e-6 FTLE scan.

Paper
-----
Orbit data of supplementary Figures SM11-SM16 and FTLE data of Figure SM17.
Table SM10 gives 100,000 discarded iterates of G_beta1 and 240,000 further
states (50,000 at h = 1.05e-6), and Section SM8.2 the plotted final 50,000
states and the FTLE scan over beta1 = 0, 0.01, ..., 0.80 with 100,000
discarded and 10^7 measured iterates.

Computation
-----------
``kernels.adam.adam_gallery`` computes 46 orbits of G_beta1 with A = A_sym,
beta2 = 0.98, eps = 1e-7: h = 1.92e-6 with 16 momenta, 3e-6 with 15 and
1.05e-6 with 15. Each starts at X = (0.3, 0.4, -0.3), M = W = 0, and the
final 50,000 (X1, X2) are stored. ``kernels.adam.adam_ftle_scan`` computes
the leading FTLE per G step at h = 1.05e-6 for 81 momenta from the same
start, with 100,000 discarded and 10^7 measured iterates
(``PAPER_FTLE_SCAN``) and the gallery norm guard of ``kernels.adam``.

Both are computed twice: in the FMA-free arithmetic and with
``fp_contract='legacy_clang'``, the fused multiply-adds of the legacy Apple
clang build (kernels/adam.py). ``Options.legacy_clang = False`` skips the
second computation.

Verification
------------
config: the gallery groups and the scan grid against the caption values in
reference/printed_values/compute_adam_gallery.json (``caption``, ``scan_caption``), the start against
Section 6.1; in a full run also the orbit windows (``caption``) and the scan
window (``paper_scan_caption``, Section SM4).
exact: every scan exponent with beta1 above the analytic origin threshold
beta1* (0.72203 at h = 1.05e-6) is negative.
bitwise (full runs): the gallery arrays in both arithmetics against the
zero-memory manuscript run of 2026-11-18
(``diagnostics.zero_memory_checks.check_paper_arrays``), and both scans
against the saved 10^7-iteration arrays
(``diagnostics.long_window_checks.check_long_window_arrays``).
The receipt also records the number of scan momenta with exponent above 1e-3.

Inputs
------
inputs/frozen/model/exact_model.json (A_sym).

Outputs
-------
data/adam_gallery.npz    h, beta1, burn, measure, kept, xy (46, 50000, 2) (kernels.adam.load_gallery)
data/adam_ftle_scan.npz  beta1 (81,), ftle (81,) per G step, h, burn, measure
data/adam_gallery_legacy_clang.npz, data/adam_ftle_scan_legacy_clang.npz   the same under fp_contract='legacy_clang'

Evidence: REPRODUCIBLE_FLOATING_POINT.
"""

from dataclasses import dataclass, replace

import numpy as np

from rmsprop_dynamics.constants import PAPER_ADAM_START
from rmsprop_dynamics.diagnostics.long_window_checks import PAPER_MEASURE, check_long_window_arrays, paper_discard
from rmsprop_dynamics.diagnostics.zero_memory_checks import check_paper_arrays
from rmsprop_dynamics.kernels.adam import AdamFtleScanOptions, AdamGalleryOptions, adam_ftle_scan, adam_gallery, data_file
from rmsprop_dynamics.model.adam import adam_sym_spec, origin_threshold_beta1
from rmsprop_dynamics.model.spec import load_exact_model
from rmsprop_dynamics.verification import check_equal, check_true
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "compute_adam_gallery"
TITLE = "Autonomous-Adam orbit galleries and the h = 1.05e-6 FTLE scan"
# Files this script reads (saved inputs, and outputs of other scripts) and writes.
INPUTS = (
    "inputs/frozen/checksums/array_hashes_nonsurvey.json",
    "inputs/frozen/checksums/array_hashes_zero_memory.json",
    "inputs/frozen/model/exact_model.json",
)
OUTPUTS = (
    "outputs/compute_adam_gallery/data/adam_ftle_scan.npz",
    "outputs/compute_adam_gallery/data/adam_ftle_scan_legacy_clang.npz",
    "outputs/compute_adam_gallery/data/adam_gallery.npz",
    "outputs/compute_adam_gallery/data/adam_gallery_legacy_clang.npz",
)
PAPER_FIGURES = {}
# Manuscript orbits (Table SM10): zero memory and momentum, the gallery windows.
PAPER_GALLERY = AdamGalleryOptions(start=PAPER_ADAM_START)
# Manuscript FTLE scan (Section SM4): zero memory, 100,000 discarded and 10^7 measured G_beta1 iterates.
PAPER_FTLE_SCAN = AdamFtleScanOptions(start=PAPER_ADAM_START, burn=paper_discard(AdamFtleScanOptions().burn),
                                      measure=PAPER_MEASURE)


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the gallery workflow.

    Fields
    ------
    gallery          AdamGalleryOptions (PAPER_GALLERY: Table SM10 windows from zero memory)
    ftle_scan        AdamFtleScanOptions (PAPER_FTLE_SCAN)
    quick_gallery    (burn, measure, kept) in quick mode ((2000, 6000, 4000); h = 1.05e-6 uses measure = kept)
    quick_ftle       (burn, measure) of the quick FTLE scan ((3000, 2000))
    chaotic_threshold   exponent above which a scan momentum is counted in the receipt (1e-3)
    legacy_clang     also compute the orbits and the scan with fp_contract='legacy_clang' (True)
    """

    gallery: AdamGalleryOptions = PAPER_GALLERY
    ftle_scan: AdamFtleScanOptions = PAPER_FTLE_SCAN
    quick_gallery: tuple = (2000, 6000, 4000)
    quick_ftle: tuple = (3000, 2000)
    chaotic_threshold: float = 1e-3
    legacy_clang: bool = True


def _quick(options):
    if options.quick and options.gallery == PAPER_GALLERY:
        burn, measure, kept = options.quick_gallery
        options = replace(options, gallery=replace(options.gallery, burn=burn, measure=measure, kept=kept,
                                                   measure_overrides=((1.05e-6, kept),)))
    if options.quick and options.ftle_scan == PAPER_FTLE_SCAN:
        burn, measure = options.quick_ftle
        options = replace(options, ftle_scan=replace(options.ftle_scan, burn=burn, measure=measure))
    return options


def run(options=None):
    """Compute the orbits and the FTLE scan, save and verify them (module docstring)."""
    options = _quick(options or Options())
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = adam_sym_spec(model)
    reference = ctx.reference()
    gallery = adam_gallery(model.a, options.gallery, threads=options.workers)
    scan = adam_ftle_scan(model.a, options.ftle_scan, threads=options.workers)
    _save(ctx, "off", gallery, scan)
    legacy_scan = None
    if options.legacy_clang:
        legacy_gallery = adam_gallery(model.a, replace(options.gallery, fp_contract="legacy_clang"),
                                      threads=options.workers)
        legacy_scan = adam_ftle_scan(model.a, replace(options.ftle_scan, fp_contract="legacy_clang"),
                                     threads=options.workers)
        _save(ctx, "legacy_clang", legacy_gallery, legacy_scan)

    expected, scan_expected = reference["caption"], reference["scan_caption"]
    g = options.gallery
    ctx.check(check_equal("gallery groups (h, beta1 lists)", [[h, list(b)] for h, b in g.groups], expected["groups"],
                          expected["source"]),
              check_equal("start state", list(g.start), list(PAPER_ADAM_START), "Section 6.1"),
              check_equal("FTLE scan beta1 grid (count, first, last)",
                          [scan.beta1.shape[0], float(scan.beta1[0]), float(scan.beta1[-1])],
                          [scan_expected["count"], scan_expected["first"], scan_expected["last"]],
                          scan_expected["source"]))
    if not options.quick:
        scan_window = reference["paper_scan_caption"]
        ctx.check(check_equal("burn / measure / kept / overrides (G steps)",
                              [g.burn, g.measure, g.kept, [list(x) for x in g.measure_overrides]],
                              [expected["burn"], expected["measure"], expected["kept"], expected["measure_overrides"]],
                              expected["source"]),
                  check_equal("FTLE scan burn / measure", [scan.burn, scan.measure],
                              [scan_window["burn"], scan_window["measure"]], scan_window["source"]))

    # FTLE scan: deterministic part above the analytic origin threshold
    lambda_max = float(np.linalg.eigvalsh(model.a).max())
    beta1_star = origin_threshold_beta1(scan.h, lambda_max, model.epsilon)
    upper = scan.beta1 > beta1_star
    ctx.check(check_true("FTLE < 0 for every scan beta1 > beta1*", bool(np.all(scan.ftle[upper] < 0)),
                         "origin stability above beta1* (Bock-Weiss threshold)", mode="exact",
                         note=f"beta1* = {beta1_star:.8f}; {int(upper.sum())} momenta"))
    galleries, scans = ("adam_gallery.npz",), ("adam_ftle_scan.npz",)
    if options.legacy_clang:
        galleries += ("adam_gallery_legacy_clang.npz",)
        scans += ("adam_ftle_scan_legacy_clang.npz",)
    check_paper_arrays(ctx, *galleries)
    check_long_window_arrays(ctx, *scans)
    counts = {"off": int(np.sum(scan.ftle > options.chaotic_threshold))}
    if legacy_scan is not None:
        counts["legacy_clang"] = int(np.sum(legacy_scan.ftle > options.chaotic_threshold))
    ctx.note(beta1_star=beta1_star, scan_samples_above_chaotic_threshold=counts)
    return ctx.finish(model_binding(spec, model))


def _save(ctx, fp_contract, gallery, scan):
    """Save orbits and scan under the data-contract names of their arithmetic (kernels.adam.data_file)."""
    ctx.save_npz(data_file("adam_gallery", fp_contract), **gallery.to_arrays())
    ctx.save_npz(data_file("adam_ftle_scan", fp_contract), beta1=scan.beta1, ftle=scan.ftle, h=np.float64(scan.h),
                 burn=np.int64(scan.burn), measure=np.int64(scan.measure))
