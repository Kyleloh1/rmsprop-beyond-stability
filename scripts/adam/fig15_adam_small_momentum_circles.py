"""Figure 15: an RMSProp circle pair and its autonomous-Adam continuations at beta1 = 0.01, 0.02.

Draws, for each circle K (49 nodes) of compute_adam_circles at h = 7.80889203e-7, the X1-X3 projection
of K at 1,000 phases together with its image G_beta1(K). The circles are node 0 of the h0p7809 branch and
its corrections at beta1 = 0.01 and 0.02. The invariance residual and off-grid P defect of each circle
are recomputed.
"""

from dataclasses import dataclass

import numpy as np

from rmsprop_dynamics.circles.adam_circle import AdamContinuationOptions, circle_pair_curves, node_quality
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.model.adam import adam_spec
from rmsprop_dynamics.model.spec import load_exact_model
from rmsprop_dynamics.plotting.adam import small_circles_figure
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import check_bound, check_equal, check_rounds_to
from rmsprop_dynamics.context import BaseOptions, ScriptContext, model_binding

SCRIPT_ID = "fig15_adam_small_momentum_circles"
TITLE = "Figure 15: RMSProp circle pair lifted to Adam at beta1 = 0, 0.01, 0.02"
INPUTS = (
    "inputs/saved/model/exact_model.json",
    "outputs/compute_adam_circles/data/adam_small_momentum.npz",
)
OUTPUTS = (
    "outputs/fig15_adam_small_momentum_circles/figures/small_momentum_circles.pdf",
)
PAPER_FIGURES = {"small_momentum_circles.pdf": "Adam/small_momentum_circles.pdf"}


@dataclass(frozen=True)
class Options(BaseOptions):
    """Settings of Figure 15: the three circles drawn, the layout, and the bounds on their defects."""
    style: str = "paper"  # 'paper' draws the figure as printed (other font setups: plotting.style)
    design_width_pt: float = 468.0  # design width in pt (the text is 9 pt at this width)

    # (npz key of K, npz key of delta, beta1) of each panel, left to right.
    panels: tuple = (("K0", "delta0", 0.0), ("K001", "delta001", 0.01), ("K002", "delta002", 0.02))
    samples: int = 1000  # phases per drawn curve
    width: float = 6.8  # inches
    height: float = 2.0  # inches
    dpi: int = 300
    residual_bound: float = 2e-11  # on-grid invariance defect bound (the Newton tolerance)
    defect_bound: float = 1e-8  # off-grid P defect bound

    def __post_init__(self):
        """Check the panel triples, the number of plotted phases, the layout and the bounds."""
        super().__post_init__()
        require(len(self.panels) >= 1 and all(len(p) == 3 and 0 <= p[2] < 1 for p in self.panels),
                "rmsprop_dynamics:fig15:BadPanels", "panels must be (K key, delta key, beta1) triples")
        require(self.samples >= 16 and self.width > 0 and self.height > 0 and self.dpi > 0,
                "rmsprop_dynamics:fig15:BadLayout", "samples >= 16 and a positive layout")
        require(min(self.residual_bound, self.defect_bound) > 0,
                "rmsprop_dynamics:fig15:BadBound", "bounds must be positive")


def run(options=None):
    """Draw Figure 15 from the saved circles and check that each one is invariant.

    Each circle K is drawn with its image G_beta1(K). The learning rate and momenta are compared
    with the caption, and the residual on the grid and the defect of P between grid points are
    recomputed and bounded.
    """
    options = options or Options()
    ctx = ScriptContext(__file__, SCRIPT_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = adam_spec(model)
    reference = ctx.reference()
    with np.load(ctx.input("outputs/compute_adam_circles/data/adam_small_momentum.npz")) as data:
        h = float(data["h"])
        circles = [(data[k].copy(), float(data[d]), beta1) for k, d, beta1 in options.panels]

    curves = [circle_pair_curves(k, beta1, h, spec, options.samples) + (beta1,) for k, _, beta1 in circles]
    apply_style("serif_dejavu_8p5", options.style)
    ctx.save_figure(small_circles_figure(curves, options.width, options.height), "small_momentum_circles.pdf",
                    dpi=options.dpi)

    caption = reference["caption"]["source"]
    ctx.check(check_rounds_to("h", h, reference["printed_h"], reference["printed_source"]),
              check_equal("beta1 panels", [p[2] for p in options.panels], reference["caption"]["beta1s"], caption))
    records = []
    quality_options = AdamContinuationOptions()
    for k, delta, beta1 in circles:
        quality = node_quality(k, delta, beta1, h, spec, quality_options)
        records.append(dict(beta1=beta1, delta=delta, **quality))
        ctx.check(check_bound(f"beta1={beta1:g} on-grid invariance defect", quality["residual"],
                              "Newton tolerance of the continuation", upper=options.residual_bound),
                  check_bound(f"beta1={beta1:g} off-grid P defect", quality["offgrid_P_defect"],
                              "off-grid accuracy of the 49-node circles", upper=options.defect_bound))
    ctx.note(circles=records, h=h)
    return ctx.finish(model_binding(spec, model))
