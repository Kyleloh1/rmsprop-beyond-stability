"""Supplementary Figure SM17: leading FTLE versus beta1 at h = 1.05e-6.

Paper
-----
Supplement Figure SM17, label ``fig:supp-adam_fixed_h1p05_beta1_ftle``, asset
``Adam/adam_fixed_h1p05_beta1_ftle.pdf``. The caption places the linear
stability boundary at beta1 ~ 0.72203 and flags beta1 = 0.76 as
rounding-sensitive. Section SM8.2 gives beta1 = 0, .01, ..., .80, 100,000
discarded and 10^7 measured iterates of G_beta1 per sample.

Computation
-----------
Exponents: ``compute_adam_gallery`` output data/adam_ftle_scan_legacy_clang.npz
(``kernels.adam.adam_ftle_scan`` with ``PAPER_FTLE_SCAN``: zero memory and
momentum, 100,000 discarded and 10^7 measured iterates, leading FTLE per G
step with the asym_adam_gallery.cpp norm guard, fused multiply-adds of the
legacy clang build). The figure uses math-text tick labels and STIX text.
The dashed line is computed, not typed in: solving the linear stability
boundary of the origin, h = 2 eps (1+beta1)/((1-beta1) lambda_max)
(Section SM9.6), for beta1 at h = 1.05e-6 gives

    beta1* = (h lambda_max - 2 eps)/(h lambda_max + 2 eps) = 0.7220291869...

with lambda_max the largest eigenvalue of A_sym (1.18 to about 1e-16).

Verification
------------
config: h and the scan grid against reference/printed_values/figSM17_adam_h1p05_ftle.json ``caption`` (the
Figure S14 caption of the 2026-09-30 manuscript); in a full run the burn and
window against ``paper_caption``.
rounds_to: beta1* against the printed 0.72203 (analytic).
exact: every exponent with beta1 > beta1* is negative (contraction to the
origin); in a full run, at those momenta the spatial-momentum eigenvalues of
the origin linearization are conjugate pairs.
tolerance (full runs): the FMA-free exponents (data/adam_ftle_scan.npz)
above beta1* agree with 0.5 log(beta1) within 4e-5. Momenta where the
plotted and FMA-free estimates differ by more than 1e-9 are recorded as a
warn; there the spatial and momentum coordinates are subnormal after the
burn-in.

Arithmetic (``fp_contract``)
----------------------------
'legacy_clang' (default) plots the scan computed with the fused
multiply-adds of the legacy clang build; 'off' plots the FMA-free scan.

Inputs
------
outputs/compute_adam_gallery/data/adam_ftle_scan_legacy_clang.npz and adam_ftle_scan.npz;
inputs/frozen/model/exact_model.json.

Outputs
-------
figures/adam_fixed_h1p05_beta1_ftle.pdf

Evidence: REPRODUCIBLE_FLOATING_POINT (finite-time exponents).
"""

from dataclasses import dataclass

import numpy as np

from rmsprop_dynamics.errors import require
from rmsprop_dynamics.kernels.adam import FP_CONTRACT_MODES, data_file
from rmsprop_dynamics.model.adam import adam_sym_spec, origin_threshold_beta1
from rmsprop_dynamics.model.spec import load_exact_model
from rmsprop_dynamics.plotting.adam import ftle_scan_figure
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import Check, check_close, check_equal, check_rounds_to, check_true
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "figSM17_adam_h1p05_ftle"
TITLE = "Figure SM17: leading FTLE versus beta1 at h = 1.05e-6 with the analytic beta1*"
# Files this script reads (saved inputs, and outputs of other scripts) and writes.
INPUTS = (
    "inputs/frozen/model/exact_model.json",
    "outputs/compute_adam_gallery/data/adam_ftle_scan.npz",
    "outputs/compute_adam_gallery/data/adam_ftle_scan_legacy_clang.npz",
)
OUTPUTS = (
    "outputs/figSM17_adam_h1p05_ftle/figures/adam_fixed_h1p05_beta1_ftle.pdf",
)
PAPER_FIGURES = {"adam_fixed_h1p05_beta1_ftle.pdf": "Adam/adam_fixed_h1p05_beta1_ftle.pdf"}


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the Figure SM17 workflow.

    Fields
    ------
    style, design_width_pt  'paper' at 468.0 pt, the figure as printed ('as_published' draws the
                         2026-09-30 figure)
    width, height        figure size in inches (6.8, 2.65)
    xlim                 beta1 axis range ((0, 0.8))
    fp_contract          arithmetic of the plotted exponents: 'legacy_clang' (default, the legacy
                         clang build's fused multiply-adds) or 'off' (FMA-free)
    math_text            tick labels in math text, as the submitted figure (True)
    """
    style: str = "paper"
    design_width_pt: float = 468.0

    width: float = 6.8
    height: float = 2.65
    xlim: tuple = (0.0, 0.8)
    fp_contract: str = "legacy_clang"
    math_text: bool = True

    def __post_init__(self):
        super().__post_init__()
        require(self.width > 0 and self.height > 0 and len(self.xlim) == 2 and self.xlim[0] < self.xlim[1],
                "rmsprop_dynamics:figS14:BadLayout", "layout")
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
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = adam_sym_spec(model)
    reference = ctx.reference()
    with np.load(ctx.input("outputs/compute_adam_gallery/data/" + data_file("adam_ftle_scan", options.fp_contract))) as data:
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
    if not options.quick:
        with np.load(ctx.input("outputs/compute_adam_gallery/data/" + data_file("adam_ftle_scan", "off"))) as diagnostic:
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
    ctx.note(beta1_star=beta1_star, lambda_max=lambda_max, fp_contract=options.fp_contract)
    return ctx.finish(model_binding(spec, model))
