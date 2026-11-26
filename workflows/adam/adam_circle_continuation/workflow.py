"""Figure 16: an RMSProp circle pair continued in beta1 into autonomous Adam (Section 9.1).

Paper
-----
main.tex, Section 9.1, label ``fig:adam-continued-circles-visible``, asset
``Adam/circle_continuation_x1x3_m1m3.pdf``. The current caption and text
place the last computed period-two circle near beta1 = 0.21550. With output
version ``paper`` the workflow draws the pseudo-arclength branch of
``circles.paper_adam``. The default (v1) options reproduce Figure 17 of the
2026-09-30 manuscript, whose caption read: h = 7.8089e-7,
beta2 = 0.98, eps = 1e-7, A = A_sym; X1-X3 (left) and M1-M3 (right)
projections; colours encode beta1; black diamonds mark the last computed node
near beta1 = 0.21509. Text: "The decreasing circle radius suggests that the
family approaches the period-two orbit as momentum increases. The last
computed node is near beta1 = 0.21509."

Owner model decision
--------------------
The legacy nodes were solved under A_old from an A_old seed lifted with the
A_old matrix. Here they are the A_sym nodes of ``adam_circles`` (branch
A-0055, lifted with A_sym).

Computation
-----------
Node selection: the coloured nodes are the legacy indices 0, 4, 8, 11, 13 of
the 15-node branch (every index must be below the last node; a different
branch length stops the workflow rather than silently dropping nodes); each is
drawn as K at 1,000 phases and its image G_{beta1}(K). The last node, whose X
amplitude max_i ptp(X_i) is below the collapse threshold 1e-6 (checked), is
marked by diamonds at phase 0 on both components.

Verification
------------
exact: 15 nodes (legacy count, so the legacy node indices select the same
beta1); the spatial rms amplitude decreases strictly along the branch (the
"decreasing circle radius" of the text).
bound: the last node's X amplitude is below the collapse threshold 1e-6.
rounds_to: the last node's beta1 against 0.21509; h against 7.8089e-7.
tolerance: the plotted nodes' beta1 against the legacy nodes (1e-8).
bound: every plotted node has residual < 2e-11 and off-grid P defect < 1e-8.

Inputs
------
outputs/adam_circles/<version>/data/adam_branch_A_0055.npz.

Outputs
-------
figures/circle_continuation_x1x3_m1m3.pdf

Legacy source
-------------
plot_asym_adam_circles.py ``plot_continuation`` (chosen = [0, 4, 8, 11, 13]).

Evidence: REPRODUCIBLE_FLOATING_POINT. The stop at amplitude collapse is a
numerical stop rule; the limiting bifurcation is not resolved.
"""

from dataclasses import dataclass

import numpy as np

from rmsprop_dynamics.circles.adam_circle import (AdamContinuationOptions, circle_pair_curves, node_quality,
                                              rms_amplitude_x)
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.model.adam import adam_sym_spec
from rmsprop_dynamics.model.spec import load_exact_model
from rmsprop_dynamics.plotting.adam import continuation_figure
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import check_bound, check_close, check_equal, check_rounds_to, check_true
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "adam_circle_continuation"
TITLE = "Figure 16: Adam circle continuation in beta1 at h = 7.8089e-7"
REQUIRES = ("adam_circles",)
PAPER_FIGURES = {"circle_continuation_x1x3_m1m3.pdf": "Adam/circle_continuation_x1x3_m1m3.pdf"}
# Options of the submitted manuscript's version (``reproduce.py run``).
# design_width_pt is the printed width the figure was laid out for; see plotting.paper.
PAPER_OPTIONS = dict(style="paper", design_width_pt=458.64)


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the Figure 16 workflow.

    Fields
    ------
    branch          adam_circles branch file stem ("A_0055")
    nodes           coloured node indices ((0, 4, 8, 11, 13), the legacy plot_continuation choice;
                    all must lie below the last node)
    samples         phases per drawn curve (1000)
    width, height   figure size in inches (6.8, 2.8)
    dpi             savefig resolution (300)
    residual_bound  on-grid invariance defect bound (2e-11, the Newton tolerance)
    defect_bound    off-grid P defect bound (1e-8, the legacy plot assertion)
    legacy_atol     tolerance of the plotted node beta1 vs legacy (1e-8)
    collapse_amplitude  X amplitude below which the last node counts as collapsed (1e-6,
                    AdamContinuationOptions.collapse_amplitude)
    """

    branch: str = "A_0055"
    nodes: tuple = (0, 4, 8, 11, 13)
    samples: int = 1000
    width: float = 6.8
    height: float = 2.8
    dpi: int = 300
    residual_bound: float = 2e-11
    defect_bound: float = 1e-8
    legacy_atol: float = 1e-8
    collapse_amplitude: float = 1e-6

    def __post_init__(self):
        super().__post_init__()
        require(len(self.nodes) >= 1 and all(int(j) >= 0 for j in self.nodes) and list(self.nodes) == sorted(self.nodes),
                "rmsprop_dynamics:fig17:BadNodes", f"nodes={self.nodes} must be increasing non-negative indices")
        require(self.samples >= 16 and self.width > 0 and self.height > 0 and self.dpi > 0,
                "rmsprop_dynamics:fig17:BadLayout", "samples >= 16 and a positive layout")
        require(min(self.residual_bound, self.defect_bound, self.legacy_atol, self.collapse_amplitude) > 0,
                "rmsprop_dynamics:fig17:BadBound", "bounds must be positive")


def run(options=None):
    """Draw Figure 16 and verify the plotted nodes (module docstring).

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

        _, curves, last = paper_adam_branch(ctx, 1, options.nodes, spec)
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
        return ctx.finish(model_binding(spec, model))

    reference = ctx.reference()
    with np.load(ctx.upstream("adam_circles") / "data" / f"adam_branch_{options.branch}.npz") as data:
        h, ks, deltas, beta1s = float(data["h"]), data["K"].copy(), data["delta"].copy(), data["beta1"].copy()
    count = beta1s.shape[0]
    require(max(options.nodes) < count - 1, "rmsprop_dynamics:fig17:NodeOutOfRange",
            f"node indices {options.nodes} must lie below the last node {count - 1}")
    curves = [circle_pair_curves(ks[j], beta1s[j], h, spec, options.samples) + (float(beta1s[j]),)
              for j in options.nodes]
    last = circle_pair_curves(ks[-1], beta1s[-1], h, spec, options.samples) + (float(beta1s[-1]),)
    apply_style("serif_dejavu_8p5", options.style)
    ctx.save_figure(continuation_figure(curves, last, options.width, options.height),
                    "circle_continuation_x1x3_m1m3.pdf", dpi=options.dpi)

    caption = reference["printed_source"]
    amplitudes = [rms_amplitude_x(k) for k in ks]
    last_amplitude = float(np.max(np.ptp(ks[-1][:, :3], axis=0)))
    ctx.check(check_rounds_to("h", h, reference["printed_h"], caption),
              check_equal("coloured node indices", list(options.nodes), reference["legacy_nodes"],
                          reference["legacy_nodes_source"]),
              check_true("spatial rms amplitude decreases along the branch", bool(np.all(np.diff(amplitudes) < 0)),
                         "2026-09-30 main.tex Section 8 text ('decreasing circle radius')", mode="exact"),
              check_bound("last node X amplitude (max_i ptp X_i) below the collapse threshold", last_amplitude,
                          "continue_adam_circles.py stop rule (amplitude_X < 1e-6)", upper=options.collapse_amplitude))
    quality_options = AdamContinuationOptions()
    for j in list(options.nodes) + [count - 1]:
        quality = node_quality(ks[j], deltas[j], beta1s[j], h, spec, quality_options)
        ctx.check(check_bound(f"node {j} on-grid invariance defect", quality["residual"], "continue_adam_circles.py TOL",
                              upper=options.residual_bound),
                  check_bound(f"node {j} off-grid P defect", quality["offgrid_P_defect"],
                              "plot_asym_adam_circles.py assertion", upper=options.defect_bound))
    if not options.quick:
        ctx.check(check_equal("node count", count, reference["legacy_node_count"], reference["legacy_source"],
                              mode="exact"),
                  check_rounds_to("last computed node beta1", float(beta1s[-1]), reference["printed_last_beta1"],
                                  caption))
        if count == reference["legacy_node_count"]:
            ctx.check(check_close("plotted node beta1 vs legacy", [float(beta1s[j]) for j in options.nodes],
                                  [reference["legacy_beta1"][j] for j in options.nodes], reference["legacy_source"],
                                  atol=options.legacy_atol))
    ctx.note(plotted_beta1=[float(beta1s[j]) for j in options.nodes], last_beta1=float(beta1s[-1]), node_count=count,
             last_amplitude_X=last_amplitude, rms_amplitude_x=amplitudes)
    return ctx.finish(model_binding(spec, model))
