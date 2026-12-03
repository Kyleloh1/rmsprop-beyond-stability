"""Figure SM10: X and M projections of the two saved autonomous-Adam circle continuations.

Reads the pseudo-arclength paths at h = 6.3026e-7 (branch 0, left) and 7.8089e-7 (branch 1, right) from
inputs/saved/adam/adam_continuation.npz. In the X1-X3 and M1-M3 projections it draws the first circle of each
path and the circles at the beta1 of nodes 2, 4, 6 of the h0p6303 branch of compute_adam_circles (branch 0)
and of nodes 4, 8, 11, 13 of its h0p7809 branch (branch 1, as in Figure 16), each at 1,000 phases with
its image G_beta1(K). Colour is a function of beta1 with the Figure 16 circles as knots, and black diamonds
mark phase 0 of the last circle on each path, near beta1 = 0.08591 and 0.21550.
"""

from dataclasses import dataclass

from rmsprop_dynamics.circles.paper_adam import paper_adam_branch
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.model.adam import adam_spec
from rmsprop_dynamics.model.spec import load_exact_model
from rmsprop_dynamics.plotting.paper_adam_circles import SM10_RC, continued_circles_figure_paper
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import check_rounds_to
from rmsprop_dynamics.context import BaseOptions, ScriptContext, model_binding

SCRIPT_ID = "figSM10_adam_continued_circles"
TITLE = "Figure SM10: X and M projections of two Adam circle continuations"
INPUTS = (
    "inputs/saved/adam/adam_continuation.npz",
    "inputs/saved/model/exact_model.json",
)
OUTPUTS = (
    "outputs/figSM10_adam_continued_circles/figures/adam_continued_circles_xm.pdf",
)
PAPER_FIGURES = {"adam_continued_circles_xm.pdf": "Adam/adam_continued_circles_xm.pdf"}


@dataclass(frozen=True)
class Options(BaseOptions):
    """Settings of Figure SM10: the number of plotted phases and the layout."""
    style: str = "paper"  # 'paper' draws the figure as printed (other font setups: plotting.style)
    design_width_pt: float = 420.73  # design width in pt (the text is 9 pt at this width)

    samples: int = 1000  # phases per drawn curve
    dpi: int = 300

    def __post_init__(self):
        """Check the number of plotted phases and the resolution."""
        super().__post_init__()
        require(self.samples >= 16 and self.dpi > 0, "rmsprop_dynamics:figSM10:BadLayout",
                "samples >= 16 and a positive dpi")


def run(options=None):
    """Draw Figure SM10 from the two saved Adam continuation paths and check the plotted circles.

    The left column uses path 0 and the right column path 1. For each column h and the beta1 of the
    last circle are compared with the caption, and ``paper_adam_branch`` bounds the defect of
    P = G_beta1^2 of each circle.
    """
    options = options or Options()
    ctx = ScriptContext(__file__, SCRIPT_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = adam_spec(model)
    reference = ctx.reference()
    low_h, low, low_last = paper_adam_branch(ctx, 0, (0, 2, 4, 6), spec)
    mid_h, mid, mid_last = paper_adam_branch(ctx, 1, (0, 4, 8, 11, 13), spec)
    apply_style("stix", options.style, **SM10_RC)
    knots = [curve[2] for curve in mid]
    fig, _ = continued_circles_figure_paper([(low_h, low, low_last), (mid_h, mid, mid_last)], knots)
    ctx.save_figure(fig, "adam_continued_circles_xm.pdf", dpi=options.dpi)
    caption = reference["source"]
    for label, h, last in (("left", low_h, low_last), ("right", mid_h, mid_last)):
        printed = reference[label]
        ctx.check(check_rounds_to(f"{label} column h", h, printed["printed_h"], caption),
                  check_rounds_to(f"{label} column beta1 of the last circle", last[2], printed["printed_last_beta1"],
                                  caption))
    return ctx.finish(model_binding(spec, model))
