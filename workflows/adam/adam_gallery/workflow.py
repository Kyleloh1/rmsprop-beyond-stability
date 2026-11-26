"""Shared: long autonomous-Adam orbits for the galleries and the h = 1.05e-6 FTLE scan.

Paper
-----
Orbit data of supplementary Figures SM11-SM16 and of the v1 panels A-E of
Figure 17 (``fig:adam-h-beta1-diagram``), and FTLE data of Figure SM17. Table
SM10 gives 100,000 discarded iterates of G_beta1 and 240,000 further states
(50,000 at h = 1.05e-6), and Section SM8.2 the plotted final 50,000 states
and the FTLE scan over beta1 = 0, 0.01, ..., 0.80 with 100,000 discarded and
10^7 measured iterates. In the 2026-09-30 manuscript the orbits fed Figure 16
(``fig:adam-small-chaos``), the portraits A-E of Figure 18 and Figures S7-S10,
S12, S13 and S15, and the scan fed Figure S14. Those captions, which the
default options follow, state the start X = (0.3, 0.4, -0.3), M = 0,
W = (0.2, 0.2, 0.2), the same orbit windows, every fourth state of the final
50,000 plotted, and a scan with 30,000 discarded and 20,000 measured
one-step iterates. Figure 16 and Figure S15 are now the extras workflows
``adam_small_momentum_attractors`` and ``adam_h1p92_small_beta1``.

Computation
-----------
``kernels.adam.adam_gallery`` (46 orbits: h = 1.92e-6 with 16 momenta, 3e-6
with 15, 1.05e-6 with 15; the final 50,000 (X1, X2) are stored) and
``kernels.adam.adam_ftle_scan`` (81 momenta at h = 1.05e-6, gallery norm guard).

Arithmetic and verification
---------------------------
FMA-free kernels; the legacy A_sym_adam_gallery.bin and A_sym_adam_h105_ftle.bin
came from an FMA-contracted build, so hash comparisons with them are
non-decisive (warn). Hashes of the FMA-free rebuild of the unmodified legacy
source are recorded as non-decisive checks as well (they match on the build
platform). Decisive checks:

* per orbit, the means and standard deviations of X1 and X2 over the 50,000
  stored states lie within 2% of the legacy orbit's scale (statistical; the
  FMA-free rebuild deviates by at most 0.34%), and the number of occupied
  cells of a 200 x 200 grid over the legacy cloud's box is within a factor
  1.33 of the legacy number (statistical; detects an orbit that settles on a
  different coexisting attractor; skipped for clouds at the origin). At
  h = 1.05e-6, beta1 = 0 and 0.272 (``rounding_sensitive``) the FMA-free
  orbit does settle on a different coexisting attractor than the legacy one
  (rounding-sensitive multistability; ratios 1.75 and 1.79), so those two
  occupancy checks are recorded as warn;
* FTLE scan: for every beta1 above the analytic origin threshold beta1*
  (0.72203 at h = 1.05e-6) the exponent agrees with the legacy value to 1e-10
  and is negative (exact: contraction to the origin); the number of chaotic
  momenta (exponent > 1e-3) below beta1* is within 4 of the legacy count 19
  (statistical; 17 for the FMA-free rebuild, whose beta1 = 0.04 and 0.27
  orbits settle differently).

Legacy arithmetic tier (``legacy_clang``)
-----------------------------------------
The orbits and the scan are computed a second time with
``fp_contract='legacy_clang'`` (the fused multiply-adds of the legacy clang
build; kernels/adam.py). This tier exists only to reproduce the published
arrays; the FMA-free arrays are the reference arithmetic and feed the figures
by default. Decisive bitwise checks (full runs): the legacy_clang orbit file
bytes equal A_sym_adam_gallery.bin, the legacy_clang scan bytes equal
A_sym_adam_h105_ftle.bin, and the two rounding-sensitive orbits equal the
legacy orbits (content SHA-256).

Inputs
------
inputs/frozen/model/exact_model.json (A_sym).

Outputs
-------
data/adam_gallery.npz    h, beta1, burn, measure, kept, xy (46, 50000, 2) (kernels.adam.load_gallery)
data/adam_ftle_scan.npz  beta1 (81,), ftle (81,) per G step, h, burn, measure
data/panel_statistics.json  cloud statistics and deviations per orbit
data/adam_gallery_legacy_clang.npz, data/adam_ftle_scan_legacy_clang.npz   the same under fp_contract='legacy_clang'

Manuscript protocol (version ``paper``)
---------------------------------------
The SIADS revision of 2026-11-24 (Section SM8.2, Figure SM17) starts every
orbit from X = (0.3, 0.4, -0.3), M = W = 0 and measures the FTLE scan over
10^7 G_beta1 iterates after 100,000 discarded ones (``PAPER_FTLE_SCAN``), in
both arithmetic tiers. The orbit galleries keep their windows. The full
manuscript run checks the gallery arrays against the zero-memory manuscript
run and both scans bit for bit against the saved 10^7-iteration arrays
(``diagnostics.long_window_checks``; lyapunov_uniform_10m_2026-11-24
phase1.adam_scan_task(burn=100000)).

Legacy source
-------------
RMSProp-Dynamics/investigations/symmetric_routes_to_chaos_2026-09-27/code/asym_adam_gallery.cpp.

Evidence: REPRODUCIBLE_FLOATING_POINT.
"""

import hashlib
from dataclasses import dataclass, replace

import numpy as np

from rmsprop_dynamics.diagnostics.long_window_checks import PAPER_MEASURE, check_long_window_arrays, paper_discard
from rmsprop_dynamics.diagnostics.zero_memory_checks import check_paper_arrays
from rmsprop_dynamics.constants import PAPER_ADAM_START
from rmsprop_dynamics.diagnostics.clouds import ROUNDING_SENSITIVE_PANELS, gallery_panel_checks
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.kernels.adam import (AdamFtleScanOptions, AdamGalleryOptions, adam_ftle_scan, adam_gallery,
                                       data_file, gallery_key)
from rmsprop_dynamics.model.adam import adam_sym_spec, origin_threshold_beta1
from rmsprop_dynamics.model.spec import load_exact_model
from rmsprop_dynamics.verification import check_band, check_bitwise, check_close, check_equal, check_true
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "adam_gallery"
TITLE = "Autonomous-Adam orbit galleries and the h = 1.05e-6 FTLE scan"
REQUIRES = ()
PAPER_FIGURES = {}
# Options of the submitted manuscript's version (``reproduce.py run``).
# design_width_pt is the printed width the figure was laid out for; see plotting.paper.
# Manuscript FTLE scan (Section SM4): zero memory, 100,000 discarded and 10^7 measured G_beta1 iterates.
PAPER_FTLE_SCAN = AdamFtleScanOptions(start=PAPER_ADAM_START, burn=paper_discard(AdamFtleScanOptions().burn),
                                      measure=PAPER_MEASURE)
PAPER_OPTIONS = dict(ftle_scan=PAPER_FTLE_SCAN)


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the gallery workflow.

    Fields
    ------
    gallery          AdamGalleryOptions (caption / legacy defaults)
    ftle_scan        AdamFtleScanOptions (2026-09-30 Fig. S14 caption defaults)
    quick_gallery    (burn, measure, kept) in quick mode ((2000, 6000, 4000); h = 1.05e-6 uses measure = kept)
    quick_ftle       (burn, measure) of the quick FTLE scan ((3000, 2000))
    cloud_band       statistical band of the cloud statistics, in units of the legacy scale (0.02)
    occupancy_band   statistical band [1/band, band] of the occupied-cell ratio (1.33)
    chaotic_count_band  band of the number of chaotic scan momenta below beta1* (4)
    deterministic_atol  tolerance of the exponents above beta1* (1e-10)
    chaotic_threshold   exponent above which a scan momentum counts as chaotic (1e-3)
    legacy_clang     also compute the orbits and the scan with fp_contract='legacy_clang' (True; about 1 s)
    rounding_sensitive  (h, beta1) orbits whose FMA-free occupancy check is non-decisive
                     (diagnostics.clouds.ROUNDING_SENSITIVE_PANELS;
                     (1.05e-6, 0) and (1.05e-6, 0.272): the FMA-free arithmetic selects a
                     different coexisting attractor there)
    """

    gallery: AdamGalleryOptions = AdamGalleryOptions()
    ftle_scan: AdamFtleScanOptions = AdamFtleScanOptions()
    quick_gallery: tuple = (2000, 6000, 4000)
    quick_ftle: tuple = (3000, 2000)
    cloud_band: float = 0.02
    occupancy_band: float = 1.33
    chaotic_count_band: int = 4
    deterministic_atol: float = 1e-10
    chaotic_threshold: float = 1e-3
    legacy_clang: bool = True
    rounding_sensitive: tuple = ROUNDING_SENSITIVE_PANELS


def _quick(options):
    if options.quick and options.gallery == AdamGalleryOptions():
        burn, measure, kept = options.quick_gallery
        options = replace(options, gallery=replace(options.gallery, burn=burn, measure=measure, kept=kept,
                                                   measure_overrides=((1.05e-6, kept),)))
    if options.quick and options.ftle_scan in (AdamFtleScanOptions(), PAPER_FTLE_SCAN):
        burn, measure = options.quick_ftle
        options = replace(options, ftle_scan=replace(options.ftle_scan, burn=burn, measure=measure))
    return options


def run(options=None):
    """Compute the orbits and the FTLE scan, save and verify them (module docstring)."""
    options = _quick(options or Options())
    if options.version == "paper":
        options = replace(options, gallery=replace(options.gallery, start=PAPER_ADAM_START),
                          ftle_scan=replace(options.ftle_scan, start=PAPER_ADAM_START))
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options)
    model = load_exact_model(ctx.exact_model_path())
    spec = adam_sym_spec(model)
    reference = ctx.reference()
    gallery = adam_gallery(model.a, options.gallery, threads=options.workers)
    scan = adam_ftle_scan(model.a, options.ftle_scan, threads=options.workers)
    _save(ctx, "off", gallery, scan)
    legacy_gallery = legacy_scan = None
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
              check_equal("start state", list(g.start),
                          list(PAPER_ADAM_START) if options.version == "paper" else expected["start"],
                          "Section 6.1" if options.version == "paper" else expected["source"]),
              check_equal("FTLE scan beta1 grid (count, first, last)",
                          [scan.beta1.shape[0], float(scan.beta1[0]), float(scan.beta1[-1])],
                          [scan_expected["count"], scan_expected["first"], scan_expected["last"]],
                          scan_expected["source"]))
    if not options.quick:
        scan_window = reference["paper_scan_caption"] if options.version == "paper" else scan_expected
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
    if options.version == "paper":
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
    panel_records = []
    if not options.quick:
        legacy_ftle = np.array(reference["ftle_scan"]["ftle"])
        grid_ok = np.array_equal(scan.beta1, np.array(reference["ftle_scan"]["beta1"]))
        ctx.check(check_true("scan grid equals the legacy grid", grid_ok, reference["ftle_scan"]["legacy_source"],
                             mode="exact", note="required before comparing exponents by momentum"))
        require(grid_ok, "rmsprop_dynamics:adam_gallery:ScanGrid", "the scan grid differs from the legacy grid")
        ctx.check(check_close("FTLE above beta1* vs legacy", scan.ftle[upper], legacy_ftle[upper],
                              reference["ftle_scan"]["legacy_source"], atol=options.deterministic_atol,
                              mode="tolerance", note="contraction to the origin; FMA-insensitive"))
        below = ~upper
        chaotic = int(np.sum(scan.ftle[below] > options.chaotic_threshold))
        legacy_chaotic = int(np.sum(legacy_ftle[below] > options.chaotic_threshold))
        ctx.check(check_band("number of chaotic scan momenta below beta1*", chaotic, legacy_chaotic,
                             reference["ftle_scan"]["legacy_source"], abs_band=options.chaotic_count_band,
                             note="20,000-step exponents of chaotic orbits are rounding sensitive"))
        scan_bytes = hashlib.sha256(scan.legacy_bytes()).hexdigest()
        ctx.check(check_bitwise("FTLE scan bytes vs legacy A_sym_adam_h105_ftle.bin", scan_bytes,
                                reference["ftle_scan"]["legacy_sha256"], reference["ftle_scan"]["legacy_source"],
                                decisive=False, note="legacy build used FMA contraction"),
                  check_bitwise("FTLE scan bytes vs FMA-free rebuild", scan_bytes,
                                reference["ftle_scan"]["fma_free_sha256"], reference["fma_free_source"],
                                decisive=False, note="platform-dependent (libm log)"))
        # orbit clouds
        panel_checks, panel_records = gallery_panel_checks(
            gallery, reference["panels"], reference["gallery_legacy_source"], "off", options.cloud_band,
            options.occupancy_band, options.rounding_sensitive)
        ctx.check(*panel_checks)
        worst = max(r["deviation"] for r in panel_records)
        gallery_bytes = hashlib.sha256(gallery.legacy_bytes()).hexdigest()
        ctx.check(check_bitwise("gallery bytes vs legacy A_sym_adam_gallery.bin", gallery_bytes,
                                reference["gallery_legacy_sha256"], reference["gallery_legacy_source"],
                                decisive=False, note="legacy build used FMA contraction"),
                  check_bitwise("gallery bytes vs FMA-free rebuild", gallery_bytes,
                                reference["gallery_fma_free_sha256"], reference["fma_free_source"], decisive=False,
                                note="IEEE-deterministic without FMA (sqrt and division only)"))
        ctx.note(worst_cloud_deviation=worst, chaotic_scan_momenta=chaotic, legacy_chaotic_scan_momenta=legacy_chaotic)
        if options.legacy_clang:
            _legacy_checks(ctx, options, reference, legacy_gallery, legacy_scan)
    ctx.save_json("panel_statistics.json", dict(panels=panel_records, beta1_star=beta1_star))
    ctx.note(beta1_star=beta1_star)
    return ctx.finish(model_binding(spec, model))


def _save(ctx, fp_contract, gallery, scan):
    """Save orbits and scan under the data-contract names of their arithmetic (kernels.adam.data_file)."""
    ctx.save_npz(data_file("adam_gallery", fp_contract), **gallery.to_arrays())
    ctx.save_npz(data_file("adam_ftle_scan", fp_contract), beta1=scan.beta1, ftle=scan.ftle, h=np.float64(scan.h),
                 burn=np.int64(scan.burn), measure=np.int64(scan.measure))


def _legacy_checks(ctx, options, reference, gallery, scan):
    """Decisive bit-for-bit checks of the fp_contract='legacy_clang' tier against the published arrays."""
    ctx.check(check_bitwise("legacy_clang gallery bytes vs legacy A_sym_adam_gallery.bin",
                            hashlib.sha256(gallery.legacy_bytes()).hexdigest(), reference["gallery_legacy_sha256"],
                            reference["gallery_legacy_source"], decisive=True,
                            note="fused multiply-adds of the legacy clang build (sqrt, division, fma only)"),
              check_bitwise("legacy_clang FTLE scan bytes vs legacy A_sym_adam_h105_ftle.bin",
                            hashlib.sha256(scan.legacy_bytes()).hexdigest(), reference["ftle_scan"]["legacy_sha256"],
                            reference["ftle_scan"]["legacy_source"], decisive=True,
                            note="fused multiply-adds of the legacy clang build; libm log of the build platform"))
    sensitive = {gallery_key(h, b) for h, b in options.rounding_sensitive}
    panels = [p for p in reference["panels"] if gallery_key(p["h"], p["beta1"]) in sensitive]
    checks, _ = gallery_panel_checks(gallery, panels, reference["gallery_legacy_source"], "legacy_clang",
                                     label="rounding-sensitive ")
    ctx.check(*checks)
