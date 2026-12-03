"""Orbit data of Figures SM11-SM16 and FTLE data of Figure SM17 for autonomous Adam.

Computes 46 orbits of G_beta1 with the matrix A, beta2 = 0.98, eps = 1e-7 (16 momenta at h = 1.92e-6, 15 at
3e-6 and 15 at 1.05e-6) from X = (0.3, 0.4, -0.3), M = W = 0. Each discards 100,000 iterates and keeps the
final 50,000 (X1, X2) of 240,000 further states (50,000 at h = 1.05e-6). The scan gives the leading FTLE per
G step at h = 1.05e-6 for beta1 = 0, 0.01, ..., 0.80 after 100,000 discarded and 10^7 measured iterates.
Both are computed FMA-free and again with fp_contract='fma', the arithmetic with fused multiply-adds in
which the arrays behind Figures SM11-SM17 were computed. The beta1 = 0.025 orbit at h = 1.92e-6 is
computed and checksummed but not drawn.
"""

from dataclasses import dataclass, replace

import numpy as np

from rmsprop_dynamics.constants import PAPER_ADAM_START
from rmsprop_dynamics.diagnostics.long_window_checks import PAPER_MEASURE, check_long_window_arrays, paper_discard
from rmsprop_dynamics.diagnostics.paper_array_checks import check_paper_arrays
from rmsprop_dynamics.kernels.adam import AdamFtleScanOptions, AdamGalleryOptions, adam_ftle_scan, adam_gallery, data_file
from rmsprop_dynamics.model.adam import adam_spec, origin_threshold_beta1
from rmsprop_dynamics.model.spec import load_exact_model
from rmsprop_dynamics.verification import check_equal, check_true
from rmsprop_dynamics.context import BaseOptions, ScriptContext, model_binding

SCRIPT_ID = "compute_adam_gallery"
TITLE = "Autonomous-Adam orbit galleries and the h = 1.05e-6 FTLE scan"
INPUTS = (
    "inputs/saved/checksums/array_hashes_nonsurvey.json",
    "inputs/saved/checksums/array_hashes_paper_runs.json",
    "inputs/saved/model/exact_model.json",
)
OUTPUTS = (
    "outputs/compute_adam_gallery/data/adam_ftle_scan.npz",
    "outputs/compute_adam_gallery/data/adam_ftle_scan_fma.npz",
    "outputs/compute_adam_gallery/data/adam_gallery.npz",
    "outputs/compute_adam_gallery/data/adam_gallery_fma.npz",
)
PAPER_FIGURES = {}
# Orbit windows of Table SM10, started with zero memory and momentum.
PAPER_GALLERY = AdamGalleryOptions(start=PAPER_ADAM_START)
# FTLE scan of Figure SM17 (Section SM8.2): 100,000 discarded and 10^7 measured G_beta1 iterates from zero memory.
PAPER_FTLE_SCAN = AdamFtleScanOptions(start=PAPER_ADAM_START, burn=paper_discard(AdamFtleScanOptions().burn),
                                      measure=PAPER_MEASURE)


@dataclass(frozen=True)
class Options(BaseOptions):
    """Settings of the 46 orbits and of the FTLE scan in beta1, and their shortened lengths in a quick run."""


    gallery: AdamGalleryOptions = PAPER_GALLERY
    ftle_scan: AdamFtleScanOptions = PAPER_FTLE_SCAN
    quick_gallery: tuple = (2000, 6000, 4000)  # (burn, measure, kept) in quick mode; at h = 1.05e-6 measure = kept
    quick_ftle: tuple = (3000, 2000)  # (burn, measure) of the quick FTLE scan
    chaotic_threshold: float = 1e-3  # scan exponents above this are counted in the receipt
    fma: bool = True  # also compute the orbits and the scan with fp_contract='fma'


def _quick(options):
    """Return the options with the quick orbit and scan lengths in a quick run.

    Lengths that differ from the paper's defaults are left unchanged.
    """
    if options.quick and options.gallery == PAPER_GALLERY:
        burn, measure, kept = options.quick_gallery
        options = replace(options, gallery=replace(options.gallery, burn=burn, measure=measure, kept=kept,
                                                   measure_overrides=((1.05e-6, kept),)))
    if options.quick and options.ftle_scan == PAPER_FTLE_SCAN:
        burn, measure = options.quick_ftle
        options = replace(options, ftle_scan=replace(options.ftle_scan, burn=burn, measure=measure))
    return options


def run(options=None):
    """Compute the orbits of Figures SM11-SM16 and the scan of Figure SM17, save them and check them.

    Both are computed without fused multiply-adds and, if ``options.fma``, again with them. The
    checks compare the settings with the captions, require a negative exponent at every
    beta1 above the stability threshold beta1* of the origin, and in a full run compare the arrays
    with the saved hashes.
    """
    options = _quick(options or Options())
    ctx = ScriptContext(__file__, SCRIPT_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = adam_spec(model)
    reference = ctx.reference()
    gallery = adam_gallery(model.a, options.gallery, threads=options.workers)
    scan = adam_ftle_scan(model.a, options.ftle_scan, threads=options.workers)
    _save(ctx, "off", gallery, scan)
    fma_scan = None
    if options.fma:
        fma_gallery = adam_gallery(model.a, replace(options.gallery, fp_contract="fma"),
                                   threads=options.workers)
        fma_scan = adam_ftle_scan(model.a, replace(options.ftle_scan, fp_contract="fma"),
                                  threads=options.workers)
        _save(ctx, "fma", fma_gallery, fma_scan)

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

    # Above the origin threshold beta1* every scan exponent must be negative.
    lambda_max = float(np.linalg.eigvalsh(model.a).max())
    beta1_star = origin_threshold_beta1(scan.h, lambda_max, model.epsilon)
    upper = scan.beta1 > beta1_star
    ctx.check(check_true("FTLE < 0 for every scan beta1 > beta1*", bool(np.all(scan.ftle[upper] < 0)),
                         "origin stability above beta1* (Bock-Weiss threshold)", mode="exact",
                         note=f"beta1* = {beta1_star:.8f}; {int(upper.sum())} momenta"))
    galleries, scans = ("adam_gallery.npz",), ("adam_ftle_scan.npz",)
    if options.fma:
        galleries += ("adam_gallery_fma.npz",)
        scans += ("adam_ftle_scan_fma.npz",)
    check_paper_arrays(ctx, *galleries)
    check_long_window_arrays(ctx, *scans)
    counts = {"off": int(np.sum(scan.ftle > options.chaotic_threshold))}
    if fma_scan is not None:
        counts["fma"] = int(np.sum(fma_scan.ftle > options.chaotic_threshold))
    ctx.note(beta1_star=beta1_star, scan_samples_above_chaotic_threshold=counts)
    return ctx.finish(model_binding(spec, model))


def _save(ctx, fp_contract, gallery, scan):
    """Write the orbits ``gallery`` and the exponents ``scan`` to the files named for their arithmetic.

    ``fp_contract`` is 'off' or 'fma'; ``kernels.adam.data_file`` gives the file names.
    """
    ctx.save_npz(data_file("adam_gallery", fp_contract), **gallery.to_arrays())
    ctx.save_npz(data_file("adam_ftle_scan", fp_contract), beta1=scan.beta1, ftle=scan.ftle, h=np.float64(scan.h),
                 burn=np.int64(scan.burn), measure=np.int64(scan.measure))
