"""Figure 15: an RMSProp circle pair and its autonomous-Adam continuations at beta1 = 0.01, 0.02 (Section 9.1).

Paper
-----
main.tex, label ``fig:adam-small-circle``, asset ``Adam/small_momentum_circles.pdf``.
Caption: "An RMSProp invariant-circle pair at h = 7.80889203e-7 and its
autonomous-Adam continuations at beta1 = 0.01, 0.02, with beta2 = 0.98,
eps = 1e-7, and A = A_sym." Text: "At small momentum, the RMSProp invariant
circle persists in autonomous Adam."

Owner model decision
--------------------
The legacy beta1 = 0 panel was the A_old node 0 of the legacy continuation.
Here all three panels are A_sym solutions from ``compute_adam_circles``: node 0 of
the A-0055 branch (the lifted A_sym RMSProp pair corrected at beta1 = 0) and
the corrections at beta1 = 0.01, 0.02.

Computation
-----------
For each circle K (49 nodes) the X1-X3 projections of K at 1,000 phases
(blue) and of its image G_{beta1}(K), the partner component (orange)
(``circles.adam_circle.circle_pair_curves``).

Verification
------------
config: h rounds to the caption value; beta1 panels (0, 0.01, 0.02).
bound: for each circle, the invariance residual < 2e-11 and the off-grid P
defect < 1e-8 (recomputed here).
tolerance: phase-invariant geometry (``circles.adam_circle.geometry_summary``)
and delta agree with the legacy circles to 1e-8 (legacy K0 is the A_old node;
A_sym and A_old differ by about 1e-16 relative); the off-grid defects of the
beta1 = 0.01, 0.02 circles agree with the legacy receipt values to 1%.

Inputs
------
outputs/compute_adam_circles/data/adam_small_momentum.npz.

Outputs
-------
figures/small_momentum_circles.pdf

Legacy source
-------------
plot_asym_adam_circles.py ``plot_small``.

Evidence: REPRODUCIBLE_FLOATING_POINT (numerical collocation solutions; persistence is not proved).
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
# Files this script reads (saved inputs, and outputs of other scripts) and writes.
INPUTS = (
    "inputs/frozen/model/exact_model.json",
    "outputs/compute_adam_circles/data/adam_small_momentum.npz",
)
OUTPUTS = (
    "outputs/fig15_adam_small_momentum_circles/figures/small_momentum_circles.pdf",
)
PAPER_FIGURES = {"small_momentum_circles.pdf": "Adam/small_momentum_circles.pdf"}


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the Figure 15 workflow.

    Fields
    ------
    style, design_width_pt  'paper' at 468.0 pt, the figure as printed ('as_published' draws the
                    2026-09-30 figure)
    panels          ((npz key of K, npz key of delta, beta1), ...) in panel order
                    ((K0, delta0, 0), (K001, delta001, 0.01), (K002, delta002, 0.02))
    samples         phases per drawn curve (1000)
    width, height   figure size in inches (6.8, 2.0)
    dpi             savefig resolution (300)
    residual_bound  on-grid invariance defect bound (2e-11, the Newton tolerance)
    defect_bound    off-grid P defect bound (1e-8, the legacy plot assertion)
    legacy_atol     tolerance of the geometry summaries and delta vs legacy (1e-8)
    defect_rtol     relative tolerance of the off-grid defects vs the legacy receipt (0.01)
    """
    style: str = "paper"
    design_width_pt: float = 468.0

    panels: tuple = (("K0", "delta0", 0.0), ("K001", "delta001", 0.01), ("K002", "delta002", 0.02))
    samples: int = 1000
    width: float = 6.8
    height: float = 2.0
    dpi: int = 300
    residual_bound: float = 2e-11
    defect_bound: float = 1e-8
    legacy_atol: float = 1e-8
    defect_rtol: float = 0.01

    def __post_init__(self):
        super().__post_init__()
        require(len(self.panels) >= 1 and all(len(p) == 3 and 0 <= p[2] < 1 for p in self.panels),
                "rmsprop_dynamics:fig15:BadPanels", "panels must be (K key, delta key, beta1) triples")
        require(self.samples >= 16 and self.width > 0 and self.height > 0 and self.dpi > 0,
                "rmsprop_dynamics:fig15:BadLayout", "samples >= 16 and a positive layout")
        require(min(self.residual_bound, self.defect_bound, self.legacy_atol, self.defect_rtol) > 0,
                "rmsprop_dynamics:fig15:BadBound", "bounds must be positive")


def run(options=None):
    """Draw Figure 15 and verify its circles (module docstring).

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
                              "continue_adam_circles.py TOL", upper=options.residual_bound),
                  check_bound(f"beta1={beta1:g} off-grid P defect", quality["offgrid_P_defect"],
                              "plot_asym_adam_circles.py assertion", upper=options.defect_bound))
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
