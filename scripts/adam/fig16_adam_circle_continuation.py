"""Figure 16: an RMSProp circle pair continued in beta1 into autonomous Adam (Section 9.1).

Paper
-----
main.tex, Section 9.1, label ``fig:adam-continued-circles-visible``, asset
``Adam/circle_continuation_x1x3_m1m3.pdf``. Caption: h = 7.80889203e-7; X1-X3
(left) and M1-M3 (right) projections; colours encode beta1; black diamonds mark
the last computed period-two circle, near beta1 = 0.21550.

Computation
-----------
The pseudo-arclength path at the higher learning rate (branch 1) is read from
``inputs/frozen/adam/adam_continuation.npz``, the saved run of 2026-10-07
(``circles.paper_adam.paper_adam_branch``). The coloured circles have the
source indices 0, 4, 8, 11 and 13. Index 0 is the first point of the path; the
others are the circles solved where the path crosses the beta1 of those nodes
of the secant branch. Each circle is drawn as K at 1,000 phases together with
its image G_beta1(K). Black diamonds mark phase 0 of the last circle on the
path, and the legend gives its beta1 to five decimals.

Verification
------------
bound: for each drawn circle and for the last circle on the path, the return
defect under P = G_beta1^2 on a shifted grid is below 1e-10.
rounds_to: the learning rate against the caption's 7.80889203e-7 and the last
circle's beta1 against the caption's 0.21550.

Inputs
------
inputs/frozen/adam/adam_continuation.npz.

Outputs
-------
figures/circle_continuation_x1x3_m1m3.pdf

Legacy source
-------------
plot_asym_adam_circles.py ``plot_continuation`` (chosen = [0, 4, 8, 11, 13]).

Evidence: REPRODUCIBLE_FLOATING_POINT. The end of the path near the period-two
orbit is a numerical stop rule; the limiting bifurcation is not resolved.
"""

from dataclasses import dataclass

from rmsprop_dynamics.circles.paper_adam import paper_adam_branch
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.model.adam import adam_sym_spec
from rmsprop_dynamics.model.spec import load_exact_model
from rmsprop_dynamics.plotting.adam import continuation_figure
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import check_rounds_to
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "fig16_adam_circle_continuation"
TITLE = "Figure 16: Adam circle continuation in beta1 at h = 7.8089e-7"
# Files this script reads (saved inputs, and outputs of other scripts) and writes.
INPUTS = (
    "inputs/frozen/adam/adam_continuation.npz",
    "inputs/frozen/model/exact_model.json",
)
OUTPUTS = (
    "outputs/fig16_adam_circle_continuation/figures/circle_continuation_x1x3_m1m3.pdf",
)
PAPER_FIGURES = {"circle_continuation_x1x3_m1m3.pdf": "Adam/circle_continuation_x1x3_m1m3.pdf"}


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the Figure 16 workflow.

    Fields
    ------
    style, design_width_pt  'paper' at 458.64 pt, the figure as printed ('as_published' draws the
             2026-09-30 figure)
    nodes    source indices of the coloured circles ((0, 4, 8, 11, 13))
    samples  phases per drawn curve (1000)
    width    figure width in inches (6.8; the height is 3.1)
    dpi      savefig resolution (300)
    """
    style: str = "paper"
    design_width_pt: float = 458.64

    nodes: tuple = (0, 4, 8, 11, 13)
    samples: int = 1000
    width: float = 6.8
    dpi: int = 300

    def __post_init__(self):
        super().__post_init__()
        require(len(self.nodes) >= 1 and all(int(j) >= 0 for j in self.nodes) and list(self.nodes) == sorted(self.nodes),
                "rmsprop_dynamics:fig16:BadNodes", f"nodes={self.nodes} must be increasing non-negative indices")
        require(self.samples >= 16 and self.width > 0 and self.dpi > 0,
                "rmsprop_dynamics:fig16:BadLayout", "samples >= 16 and a positive layout")


def run(options=None):
    """Draw Figure 16 and verify the plotted circles (module docstring).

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
    h, curves, last = paper_adam_branch(ctx, 1, options.nodes, spec)
    apply_style("serif_dejavu_8p5", options.style)
    fig = continuation_figure(curves, last, options.width, 3.1)
    for ax in fig.axes:
        ax.set_title("")
    for legend in list(fig.legends):
        legend.remove()
    handles, labels = fig.axes[0].get_legend_handles_labels()
    labels[-1] = fr"$\beta_1={last[2]:.5f}$"
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(left=.10, right=.98, top=.94, bottom=.31, wspace=.30)
    ctx.save_figure(fig, "circle_continuation_x1x3_m1m3.pdf", dpi=options.dpi)
    caption = reference["source"]
    ctx.check(check_rounds_to("h", h, reference["printed_h"], caption),
              check_rounds_to("beta1 of the last circle", last[2], reference["printed_last_beta1"], caption))
    return ctx.finish(model_binding(spec, model))
