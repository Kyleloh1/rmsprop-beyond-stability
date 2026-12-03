"""Figure SM17: leading FTLE of autonomous Adam versus beta1 at h = 1.05e-6.

Plots the scan of compute_adam_gallery (beta1 = 0, 0.01, ..., 0.80, 100,000 discarded and 10^7 measured
G_beta1 iterates, leading FTLE per G step), by default the one computed with fused multiply-adds
(fp_contract='fma'), the arithmetic of the paper's figure; 'off' plots the FMA-free scan. The dashed line is the
origin's linear stability threshold beta1* = (h lambda_max - 2 eps)/(h lambda_max + 2 eps) = 0.7220291869...
(model.adam.origin_threshold_beta1), with lambda_max the largest eigenvalue of A.
"""

from dataclasses import dataclass

import numpy as np

from rmsprop_dynamics.errors import require
from rmsprop_dynamics.kernels.adam import FP_CONTRACT_MODES, data_file
from rmsprop_dynamics.model.adam import adam_spec, origin_threshold_beta1
from rmsprop_dynamics.model.spec import load_exact_model
from rmsprop_dynamics.plotting.adam import ftle_scan_figure
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import Check, check_close, check_equal, check_rounds_to, check_true
from rmsprop_dynamics.context import BaseOptions, ScriptContext, model_binding

SCRIPT_ID = "figSM17_adam_h1p05_ftle"
TITLE = "Figure SM17: leading FTLE versus beta1 at h = 1.05e-6 with the analytic beta1*"
INPUTS = (
    "inputs/saved/model/exact_model.json",
    "outputs/compute_adam_gallery/data/adam_ftle_scan.npz",
    "outputs/compute_adam_gallery/data/adam_ftle_scan_fma.npz",
)
OUTPUTS = (
    "outputs/figSM17_adam_h1p05_ftle/figures/adam_fixed_h1p05_beta1_ftle.pdf",
)
PAPER_FIGURES = {"adam_fixed_h1p05_beta1_ftle.pdf": "Adam/adam_fixed_h1p05_beta1_ftle.pdf"}


@dataclass(frozen=True)
class Options(BaseOptions):
    """Settings of Figure SM17: the arithmetic of the plotted exponents and the layout."""
    style: str = "paper"  # 'paper' draws the figure as printed (other font setups: plotting.style)
    design_width_pt: float = 468.0  # design width in pt (the text is 9 pt at this width)

    width: float = 6.8  # inches
    height: float = 2.65  # inches
    xlim: tuple = (0.0, 0.8)  # beta1 axis range
    # Arithmetic of the plotted exponents: 'fma' (with fused multiply-adds, as in the paper's figure) or 'off'.
    fp_contract: str = "fma"
    math_text: bool = True  # math-text tick labels, as in the paper's figure

    def __post_init__(self):
        """Check the layout and that the arithmetic is 'off' or 'fma'."""
        super().__post_init__()
        require(self.width > 0 and self.height > 0 and len(self.xlim) == 2 and self.xlim[0] < self.xlim[1],
                "rmsprop_dynamics:figSM17:BadLayout", "layout")
        require(self.fp_contract in FP_CONTRACT_MODES, "rmsprop_dynamics:figSM17:BadContract",
                f"fp_contract={self.fp_contract!r}")


def run(options=None):
    """Draw the leading FTLE per step of G_beta1 against beta1 (Figure SM17) and check the exponents above beta1*.

    Every exponent above the threshold beta1* of the origin must be negative. In a full run the
    FMA-free exponents there are also compared with the decay rate (1/2) log beta1 of the
    linearization at the origin, and momenta where the two arithmetics differ are reported as a
    warning.
    """
    options = options or Options()
    ctx = ScriptContext(__file__, SCRIPT_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = adam_spec(model)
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
              check_rounds_to("analytic origin-stability beta1*", beta1_star, reference["printed_beta1_star"],
                              reference["printed_source"]),
              check_true("FTLE < 0 for every beta1 > beta1*", bool(np.all(ftle[upper] < 0)),
                         "origin stability above beta1*", mode="exact", note=f"{int(upper.sum())} momenta"))
    if not options.quick:
        with np.load(ctx.input("outputs/compute_adam_gallery/data/" + data_file("adam_ftle_scan", "off"))) as diagnostic:
            unfused = diagnostic["ftle"][upper]
        momenta = beta1[upper]
        # Above beta1* each spatial-momentum block of the origin linearization has complex eigenvalues
        # (trace^2 < 4 beta1) of modulus sqrt(beta1), so the FMA-free FTLE should be 0.5 log(beta1).
        trace = 1. + momenta[:, None] - (1. - momenta[:, None]) * h * np.linalg.eigvalsh(model.a) / model.epsilon
        # Momenta where fused and FMA-free exponents differ; the coordinates there are subnormal.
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
