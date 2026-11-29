"""Figure 15: an RMSProp circle pair and its autonomous-Adam continuations at beta1 = 0.01, 0.02.

Draws, for each A_sym circle K (49 nodes) of compute_adam_circles at h = 7.80889203e-7, the X1-X3
projection of K at 1,000 phases together with its image G_beta1(K). The circles are node 0 of the A-0055
branch and its corrections at beta1 = 0.01 and 0.02. The invariance residual and off-grid P defect of each
circle are recomputed; the saved reference circles were computed under A_old and are matched to 1e-8.
"""

from dataclasses import dataclass

import numpy as np

from rmsprop_dynamics.circles.adam_circle import (AdamContinuationOptions, circle_pair_curves, geometry_summary,
                                              node_quality)
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.model.adam import adam_sym_spec
from rmsprop_dynamics.model.spec import load_exact_model
from rmsprop_dynamics.plotting.adam import small_circles_figure
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import check_bound, check_close, check_equal, check_rounds_to
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "fig15_adam_small_momentum_circles"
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
    """Options of the Figure 15 workflow."""
    style: str = "paper"  # 'paper' draws the figure as printed; 'as_published' uses its own font setup
    design_width_pt: float = 468.0  # printed width in points

    # (npz key of K, npz key of delta, beta1) of each panel, left to right.
    panels: tuple = (("K0", "delta0", 0.0), ("K001", "delta001", 0.01), ("K002", "delta002", 0.02))
    samples: int = 1000  # phases per drawn curve
    width: float = 6.8  # inches
    height: float = 2.0  # inches
    dpi: int = 300
    residual_bound: float = 2e-11  # on-grid invariance defect bound (the Newton tolerance)
    defect_bound: float = 1e-8  # off-grid P defect bound
    legacy_atol: float = 1e-8  # tolerance of the geometry summaries and delta vs the saved circles
    defect_rtol: float = 0.01  # relative tolerance of the off-grid defects vs the saved values

    def __post_init__(self):
        super().__post_init__()
        require(len(self.panels) >= 1 and all(len(p) == 3 and 0 <= p[2] < 1 for p in self.panels),
                "rmsprop_dynamics:fig15:BadPanels", "panels must be (K key, delta key, beta1) triples")
        require(self.samples >= 16 and self.width > 0 and self.height > 0 and self.dpi > 0,
                "rmsprop_dynamics:fig15:BadLayout", "samples >= 16 and a positive layout")
        require(min(self.residual_bound, self.defect_bound, self.legacy_atol, self.defect_rtol) > 0,
                "rmsprop_dynamics:fig15:BadBound", "bounds must be positive")


def run(options=None):
    """Draw Figure 15 and check its circles."""
    options = options or Options()
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = adam_sym_spec(model)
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
    for (k, delta, beta1), (key, _, _) in zip(circles, options.panels):
        quality = node_quality(k, delta, beta1, h, spec, quality_options)
        records.append(dict(beta1=beta1, delta=delta, **quality))
        ctx.check(check_bound(f"beta1={beta1:g} on-grid invariance defect", quality["residual"],
                              "tolerance of the original continuation code", upper=options.residual_bound),
                  check_bound(f"beta1={beta1:g} off-grid P defect", quality["offgrid_P_defect"],
                              "assertion of the original plotting script", upper=options.defect_bound))
        if options.quick:
            continue
        legacy = reference["legacy"][key]
        summary = geometry_summary(k)
        ctx.check(check_close(f"beta1={beta1:g} geometry vs legacy", summary["mean"] + summary["rms"],
                              legacy["mean"] + legacy["rms"], reference["legacy_source"], atol=options.legacy_atol),
                  check_close(f"beta1={beta1:g} delta vs legacy", delta, legacy["delta"], reference["legacy_source"],
                              atol=options.legacy_atol))
        if key in reference["legacy_offgrid_defects"]:
            ctx.check(check_close(f"beta1={beta1:g} off-grid P defect vs legacy receipt", quality["offgrid_P_defect"],
                                  reference["legacy_offgrid_defects"][key], reference["legacy_offgrid_source"],
                                  rtol=options.defect_rtol, note="a property of the 49-node discretization"))
    ctx.note(circles=records, h=h)
    return ctx.finish(model_binding(spec, model))
