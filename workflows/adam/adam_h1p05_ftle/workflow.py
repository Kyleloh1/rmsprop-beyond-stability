"""Supplementary Figure SM17: leading FTLE versus beta1 at h = 1.05e-6.

Paper
-----
Supplement Figure SM17 (Figure S14 of the 2026-09-30 manuscript), label
``fig:supp-adam_fixed_h1p05_beta1_ftle``, asset
``Adam/adam_fixed_h1p05_beta1_ftle.pdf``. The current caption places the
linear stability boundary at beta1 ~ 0.72203 and flags beta1 = 0.76 as
rounding-sensitive. Section SM8.2 gives beta1 = 0, .01, ..., .80, 100,000
discarded and 10^7 measured iterates of G_beta1 per sample. The 2026-09-30
caption, which the default options follow, gave 30,000 discarded and 20,000
measured one-step iterates per sample.

Computation
-----------
Exponents: ``adam_gallery`` output data/adam_ftle_scan.npz
(``kernels.adam.adam_ftle_scan``, leading FTLE per G step with the
asym_adam_gallery.cpp norm guard). The dashed line is computed, not typed in:
solving the linear stability boundary of the origin,
h = 2 eps (1+beta1)/((1-beta1) lambda_max) (Section SM9.6), for beta1 at h = 1.05e-6 gives

    beta1* = (h lambda_max - 2 eps)/(h lambda_max + 2 eps) = 0.7220291869...

with lambda_max the largest eigenvalue of A_sym (1.18 to about 1e-16).
(The legacy plot hard-coded 0.72203.)

Verification
------------
config: the scan grid, burn and window against the caption.
rounds_to: beta1* against the printed 0.72203 (analytic).
exact: every exponent with beta1 > beta1* is negative (contraction to the origin).
tolerance: those exponents agree with the legacy values to 1e-10.
statistical: the number of scan momenta below beta1* with exponent > 1e-3 is
within 4 of the legacy count (19; the FMA-free computation gives 17 because
the beta1 = 0.04 and 0.27 orbits settle differently).

Arithmetic (``fp_contract``)
----------------------------
'off' (default) plots the FMA-free reference exponents. 'legacy_clang' plots
the scan recomputed with the fused multiply-adds of the legacy clang build,
which reproduces the published curve exactly (decisive bitwise check against
the legacy A_sym_adam_h105_ftle.bin hash).

Manuscript protocol (version ``paper``)
---------------------------------------
The SIADS revision of 2026-11-24 measures each sample over 10^7 G_beta1
iterates after 100,000 discarded ones, from zero memory and momentum
(upstream ``adam_gallery`` PAPER_FTLE_SCAN, checked there bit for bit against
the saved 10^7-iteration arrays). This workflow checks that window against the
manuscript (reference_values.json ``paper_caption``).

Inputs
------
outputs/adam_gallery/<version>/data/adam_ftle_scan.npz (or adam_ftle_scan_legacy_clang.npz);
inputs/frozen/model/exact_model.json.

Outputs
-------
figures/adam_fixed_h1p05_beta1_ftle.pdf

Legacy source
-------------
plot_asym_adam_atlas_gallery.py ``ftle`` and asym_adam_gallery.cpp (second part).

Evidence: REPRODUCIBLE_FLOATING_POINT (finite-time exponents).
"""

import hashlib
from dataclasses import dataclass

import numpy as np

from rmsprop_dynamics.errors import require
from rmsprop_dynamics.kernels.adam import FP_CONTRACT_MODES, data_file
from rmsprop_dynamics.model.adam import adam_sym_spec, origin_threshold_beta1
from rmsprop_dynamics.model.spec import load_exact_model
from rmsprop_dynamics.plotting.adam import ftle_scan_figure
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import Check, check_band, check_bitwise, check_close, check_equal, check_rounds_to, check_true
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "adam_h1p05_ftle"
TITLE = "Figure SM17: leading FTLE versus beta1 at h = 1.05e-6 with the analytic beta1*"
REQUIRES = ("adam_gallery",)
PAPER_FIGURES = {"adam_fixed_h1p05_beta1_ftle.pdf": "Adam/adam_fixed_h1p05_beta1_ftle.pdf"}
# Options of the submitted manuscript's version (``reproduce.py run``).
# design_width_pt is the printed width the figure was laid out for; see plotting.paper.
PAPER_OPTIONS = dict(style="paper", design_width_pt=468.0, fp_contract="legacy_clang", math_text=True)


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the Figure SM17 workflow.

    Fields
    ------
    width, height        figure size in inches (6.8, 2.65)
    xlim                 beta1 axis range ((0, 0.8))
    chaotic_threshold    exponent above which a momentum counts as chaotic (1e-3)
    chaotic_count_band   statistical band of that count (4)
    deterministic_atol   tolerance of the exponents above beta1* (1e-10)
    fp_contract          arithmetic of the plotted exponents: 'off' (default, FMA-free reference)
                         or 'legacy_clang' (the legacy clang build's fused multiply-adds;
                         regenerates the published curve exactly, checked bit for bit)
    math_text            tick labels in math text, as the submitted figure (False)
    """

    width: float = 6.8
    height: float = 2.65
    xlim: tuple = (0.0, 0.8)
    chaotic_threshold: float = 1e-3
    chaotic_count_band: int = 4
    deterministic_atol: float = 1e-10
    fp_contract: str = "off"
    math_text: bool = False

    def __post_init__(self):
        super().__post_init__()
        require(self.width > 0 and self.height > 0 and len(self.xlim) == 2 and self.xlim[0] < self.xlim[1],
                "rmsprop_dynamics:figS14:BadLayout", "layout")
        require(self.chaotic_threshold > 0 and self.chaotic_count_band >= 0 and self.deterministic_atol > 0,
                "rmsprop_dynamics:figS14:BadBand", "bands")
        require(self.fp_contract in FP_CONTRACT_MODES, "rmsprop_dynamics:figS14:BadContract",
                f"fp_contract={self.fp_contract!r}")


def run(options=None):
    """Draw Figure SM17 and verify it (module docstring).

    Inputs
    ------
    options : Options (default Options())

    Outputs
    -------
    workflow.WorkflowResult.
    """
    options = options or Options()
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options)
    model = load_exact_model(ctx.exact_model_path())
    spec = adam_sym_spec(model)
    reference = ctx.reference()
    gallery = ctx.upstream("adam_gallery") / "data"
    with np.load(gallery / data_file("adam_ftle_scan", options.fp_contract)) as data:
        beta1, ftle = data["beta1"].copy(), data["ftle"].copy()
        h, burn, measure = float(data["h"]), int(data["burn"]), int(data["measure"])
    lambda_max = float(np.linalg.eigvalsh(model.a).max())
    beta1_star = origin_threshold_beta1(h, lambda_max, model.epsilon)

    apply_style("serif_dejavu_8", options.style)
    fig = ftle_scan_figure(beta1, ftle, beta1_star, options.width, options.height, options.xlim,
                           math_text=options.math_text)
    ctx.save_figure(fig, "adam_fixed_h1p05_beta1_ftle.pdf")

    expected = reference["caption"]
    caption = expected["source"]
    upper = beta1 > beta1_star
    ctx.check(check_equal("h", h, expected["h"], caption),
              check_equal("beta1 grid (count, first, last)", [beta1.shape[0], float(beta1[0]), float(beta1[-1])],
                          [expected["count"], expected["first"], expected["last"]], caption),
              check_rounds_to("analytic origin-stability beta1*", beta1_star, reference["printed_beta1_star"], caption),
              check_true("FTLE < 0 for every beta1 > beta1*", bool(np.all(ftle[upper] < 0)),
                         "origin stability above beta1*", mode="exact", note=f"{int(upper.sum())} momenta"))
    if not options.quick and options.version == "paper":
        with np.load(gallery / data_file("adam_ftle_scan", "off")) as diagnostic:
            unfused = diagnostic["ftle"][upper]
        momenta = beta1[upper]
        trace = 1. + momenta[:, None] - (1. - momenta[:, None]) * h * np.linalg.eigvalsh(model.a) / model.epsilon
        roundoff = np.abs(ftle[upper] - unfused) > 1e-9
        window = reference["paper_caption"]
        ctx.check(check_equal("burn / measure (G steps)", [burn, measure], [window["burn"], window["measure"]],
                              window["source"]),
                  check_true("Spatial-momentum eigenvalues are conjugate pairs at sampled stable momenta",
                             np.all(trace**2 < 4. * momenta[:, None]), "Adam origin linearization"),
                  check_close("Unfused FTLE vs spatial-momentum decay rate", unfused, .5 * np.log(momenta),
                              "Adam origin linearization", atol=4e-5))
        if roundoff.any():
            ctx.check(Check("Stable-side FTLE changes with floating-point contraction",
                            dict(beta1=momenta[roundoff].tolist(), plotted=ftle[upper][roundoff].tolist(),
                                 unfused=unfused[roundoff].tolist()),
                            "same finite-window estimate", "Figure SM17", "tolerance", {"atol": 1e-9},
                            "warn", "The spatial and momentum coordinates are subnormal after the burn-in."))
    elif not options.quick:
        grid_ok = np.array_equal(beta1, np.array(reference["legacy_beta1"]))
        ctx.check(check_true("scan grid equals the legacy grid", grid_ok, reference["legacy_source"], mode="exact",
                             note="required before comparing exponents by momentum"))
        require(grid_ok, "rmsprop_dynamics:figS14:GridMismatch", "the scan grid differs from the legacy grid")
        legacy = np.array(reference["legacy_ftle"])
        chaotic = int(np.sum(ftle[~upper] > options.chaotic_threshold))
        legacy_chaotic = int(np.sum(legacy[~upper] > options.chaotic_threshold))
        ctx.check(check_equal("burn / measure (G steps)", [burn, measure], [expected["burn"], expected["measure"]],
                              caption),
                  check_close("FTLE above beta1* vs legacy", ftle[upper], legacy[upper], reference["legacy_source"],
                              atol=options.deterministic_atol, note="contraction to the origin; FMA-insensitive"),
                  check_band("number of chaotic momenta below beta1*", chaotic, legacy_chaotic,
                             reference["legacy_source"], abs_band=options.chaotic_count_band,
                             note="20,000-step exponents of chaotic orbits are rounding sensitive"))
        ctx.note(chaotic_momenta=chaotic, legacy_chaotic_momenta=legacy_chaotic)
        if options.fp_contract == "legacy_clang" and options.version != "paper":
            digest = hashlib.sha256(np.ascontiguousarray(np.column_stack([beta1, ftle]), dtype="<f8").tobytes())
            ctx.check(check_bitwise("legacy_clang scan bytes vs legacy A_sym_adam_h105_ftle.bin", digest.hexdigest(),
                                    reference["legacy_sha256"], reference["legacy_source"], decisive=True))
    ctx.note(beta1_star=beta1_star, lambda_max=lambda_max, fp_contract=options.fp_contract)
    return ctx.finish(model_binding(spec, model))
