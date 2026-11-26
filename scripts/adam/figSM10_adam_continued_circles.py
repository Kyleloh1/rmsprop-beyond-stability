"""Supplementary Figure SM10: X and M projections of two Adam circle continuations.

Paper
-----
Supplement Figure SM10, label ``fig:adam-extra-continuation``, asset
``Adam/adam_continued_circles_xm.pdf``. Caption: h = 6.3026e-7 (left) and
7.8089e-7 (right), beta2 = 0.98, eps = 1e-7; colour denotes beta1; black
diamonds mark the last period-two circle on each branch, near beta1 = 0.08591
and 0.21550.

Computation
-----------
Columns are the pseudo-arclength paths at the lower (branch 0) and higher
(branch 1) learning rate, read from ``inputs/frozen/adam/adam_continuation.npz``,
the saved run of 2026-10-07 (``circles.paper_adam.paper_adam_branch``); rows are
the X1-X3 and M1-M3 projections. The drawn circles have the source indices 0,
2, 4, 6 on branch 0 and 0, 4, 8, 11, 13 on branch 1, as in Figure 16. Each is
drawn as K at 1,000 phases together with G_beta1(K), and black diamonds mark
phase 0 of the last circle on each path. The colour of a circle is a function
of beta1 with the Figure 16 circles as knots
(``plotting.paper_adam_circles.beta1_colour``).

Verification
------------
bound: for each drawn circle and for the last circle on each path, the return
defect under P = G_beta1^2 on a shifted grid is below 1e-10.
rounds_to: both learning rates and the beta1 of both last circles against the
caption.

Inputs
------
inputs/frozen/adam/adam_continuation.npz.

Outputs
-------
figures/adam_continued_circles_xm.pdf

Legacy source
-------------
plot_asym_adam_circles.py ``plot_supplement``.

Evidence: REPRODUCIBLE_FLOATING_POINT.
"""

from dataclasses import dataclass

from rmsprop_dynamics.circles.paper_adam import paper_adam_branch
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.model.adam import adam_sym_spec
from rmsprop_dynamics.model.spec import load_exact_model
from rmsprop_dynamics.plotting.paper_adam_circles import SM10_RC, continued_circles_figure_paper
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import check_rounds_to
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "figSM10_adam_continued_circles"
TITLE = "Figure SM10: X and M projections of two Adam circle continuations"
# Files this script reads (saved inputs, and outputs of other scripts) and writes.
INPUTS = (
    "inputs/frozen/adam/adam_continuation.npz",
    "inputs/frozen/model/exact_model.json",
)
OUTPUTS = (
    "outputs/figSM10_adam_continued_circles/figures/adam_continued_circles_xm.pdf",
)
PAPER_FIGURES = {"adam_continued_circles_xm.pdf": "Adam/adam_continued_circles_xm.pdf"}


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the Figure SM10 workflow.

    Fields
    ------
    style, design_width_pt  'paper' at 420.73 pt, the figure as printed ('as_published' draws the
             2026-09-30 figure)
    samples  phases per drawn curve (1000)
    dpi      savefig resolution (300)
    """
    style: str = "paper"
    design_width_pt: float = 420.73

    samples: int = 1000
    dpi: int = 300

    def __post_init__(self):
        super().__post_init__()
        require(self.samples >= 16 and self.dpi > 0, "rmsprop_dynamics:figSM10:BadLayout",
                "samples >= 16 and a positive dpi")


def run(options=None):
    """Draw Figure SM10 and verify the plotted circles (module docstring).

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
