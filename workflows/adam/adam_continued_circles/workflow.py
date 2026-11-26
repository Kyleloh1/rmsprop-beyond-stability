"""Supplementary Figure SM10: X and M projections of two Adam circle continuations.

Paper
-----
Supplement Figure SM10, label ``fig:adam-extra-continuation``, asset
``Adam/adam_continued_circles_xm.pdf`` (Figure S11 of the 2026-09-30
manuscript). The 2026-09-30 caption read: "Additional X and M projections of
two autonomous-Adam circle continuations. The learning rates are
h = 6.3026e-7, 7.8089e-7, with beta2 = 0.98 and eps = 1e-7. Color denotes
beta1." The current caption adds that black diamonds mark the last
period-two circle on each branch, near beta1 = 0.08591 and 0.21550.

Owner model decision
--------------------
The legacy branches were A_old continuations of A_old seeds. Here both are
the A_sym branches of ``adam_circles`` (A-0011 and A-0055, lifted with A_sym).

Computation
-----------
Column j shows branch j (A-0011, then A-0055); rows show X1-X3 and M1-M3.
Four nodes per branch, np.unique(np.linspace(0, n-2, 4, dtype=int)) (the
last, collapsed node is omitted as in the legacy plot); each curve is K at
1,000 phases plus its image G_{beta1}(K).

Verification
------------
exact: node counts 8 and 15 (legacy).
rounds_to: the learning rates against the caption values.
tolerance: plotted node beta1 against the legacy nodes (1e-8).
bound: residual < 2e-11 and off-grid P defect < 1e-8 for every plotted node.

Inputs
------
outputs/adam_circles/<version>/data/adam_branch_A_0011.npz, adam_branch_A_0055.npz.

Outputs
-------
figures/adam_continued_circles_xm.pdf

Legacy source
-------------
plot_asym_adam_circles.py ``plot_supplement``.

Evidence: REPRODUCIBLE_FLOATING_POINT.
"""

from dataclasses import dataclass

import numpy as np

from rmsprop_dynamics.circles.adam_circle import AdamContinuationOptions, circle_pair_curves, node_quality
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.model.adam import adam_sym_spec
from rmsprop_dynamics.model.spec import load_exact_model
from rmsprop_dynamics.plotting.adam import continued_circles_figure
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import check_bound, check_close, check_equal, check_rounds_to
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "adam_continued_circles"
TITLE = "Figure SM10: X and M projections of two Adam circle continuations"
REQUIRES = ("adam_circles",)
PAPER_FIGURES = {"adam_continued_circles_xm.pdf": "Adam/adam_continued_circles_xm.pdf"}
# Options of the submitted manuscript's version (``reproduce.py run``).
# design_width_pt is the printed width the figure was laid out for; see plotting.paper.
PAPER_OPTIONS = dict(style="paper", design_width_pt=420.73)


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the Figure SM10 workflow.

    Fields
    ------
    branches        adam_circles branch stems, one per column (("A_0011", "A_0055"))
    per_branch      nodes drawn per branch (4, spread by np.linspace over 0..n-2)
    samples         phases per drawn curve (1000)
    width, height   figure size in inches (6.8, 4.25)
    dpi             savefig resolution (300)
    residual_bound  on-grid invariance defect bound (2e-11, the Newton tolerance)
    defect_bound    off-grid P defect bound (1e-8, the legacy plot assertion)
    legacy_atol     tolerance of the plotted node beta1 vs legacy (1e-8)
    """

    branches: tuple = ("A_0011", "A_0055")
    per_branch: int = 4
    samples: int = 1000
    width: float = 6.8
    height: float = 4.25
    dpi: int = 300
    residual_bound: float = 2e-11
    defect_bound: float = 1e-8
    legacy_atol: float = 1e-8

    def __post_init__(self):
        super().__post_init__()
        require(len(self.branches) >= 1 and self.per_branch >= 1 and self.samples >= 16,
                "rmsprop_dynamics:figS11:BadSelection", "branches, per_branch >= 1, samples >= 16")
        require(self.width > 0 and self.height > 0 and self.dpi > 0, "rmsprop_dynamics:figS11:BadLayout", "layout")
        require(min(self.residual_bound, self.defect_bound, self.legacy_atol) > 0, "rmsprop_dynamics:figS11:BadBound",
                "bounds must be positive")


def run(options=None):
    """Draw Figure SM10 and verify the plotted nodes (module docstring).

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
    if options.version == "paper":
        from rmsprop_dynamics.circles.paper_adam import paper_adam_branch
        from rmsprop_dynamics.plotting.paper_adam_circles import SM10_RC, continued_circles_figure_paper

        low_h, low, low_last = paper_adam_branch(ctx, 0, (0, 2, 4, 6), spec)
        mid_h, mid, mid_last = paper_adam_branch(ctx, 1, (0, 4, 8, 11, 13), spec)
        apply_style("stix", options.style, **SM10_RC)
        knots = [curve[2] for curve in mid]
        fig, _ = continued_circles_figure_paper([(low_h, low, low_last), (mid_h, mid, mid_last)], knots)
        ctx.save_figure(fig, "adam_continued_circles_xm.pdf", dpi=options.dpi)
        return ctx.finish(model_binding(spec, model))

    reference = ctx.reference()
    upstream = ctx.upstream("adam_circles") / "data"
    columns = []
    caption = reference["printed_source"]
    quality_options = AdamContinuationOptions()
    for stem in options.branches:
        with np.load(upstream / f"adam_branch_{stem}.npz") as data:
            h, ks, deltas, beta1s = float(data["h"]), data["K"].copy(), data["delta"].copy(), data["beta1"].copy()
        chosen = np.unique(np.linspace(0, len(beta1s) - 2, options.per_branch, dtype=int))
        columns.append((h, [circle_pair_curves(ks[j], beta1s[j], h, spec, options.samples) + (float(beta1s[j]),)
                            for j in chosen]))
        legacy = reference[stem]
        ctx.check(check_rounds_to(f"{stem} h", h, legacy["printed_h"], caption))
        for j in chosen:
            quality = node_quality(ks[j], deltas[j], beta1s[j], h, spec, quality_options)
            ctx.check(check_bound(f"{stem} node {j} on-grid invariance defect", quality["residual"],
                                  "continue_adam_circles.py TOL", upper=options.residual_bound),
                      check_bound(f"{stem} node {j} off-grid P defect", quality["offgrid_P_defect"],
                                  "plot_asym_adam_circles.py assertion", upper=options.defect_bound))
        if not options.quick:
            ctx.check(check_equal(f"{stem} node count", len(beta1s), legacy["node_count"], reference["legacy_source"],
                                  mode="exact"))
            if len(beta1s) == legacy["node_count"]:
                ctx.check(check_close(f"{stem} plotted node beta1 vs legacy", [float(beta1s[j]) for j in chosen],
                                      [legacy["beta1"][j] for j in chosen], reference["legacy_source"],
                                      atol=options.legacy_atol))
        ctx.note(**{f"{stem}_plotted_beta1": [float(beta1s[j]) for j in chosen]})
    apply_style("serif_dejavu_8p5", options.style)
    fig = continued_circles_figure(columns, options.width, options.height)
    ctx.save_figure(fig, "adam_continued_circles_xm.pdf", dpi=options.dpi)
    return ctx.finish(model_binding(spec, model))
