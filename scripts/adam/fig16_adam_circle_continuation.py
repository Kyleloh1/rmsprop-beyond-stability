"""Figure 16: an RMSProp circle pair continued in beta1 into autonomous Adam at h = 7.80889203e-7.

Reads the saved pseudo-arclength path of branch 1 (inputs/saved/adam/adam_continuation.npz) and draws the
circles with indices 0, 4, 8, 11 and 13 in the X1-X3 and M1-M3 projections, each at 1,000 phases with its
image G_beta1(K). Index 0 is the first point of the path; circle i > 0 is the one on the path at the beta1 of
node i of the h0p7809 branch of compute_adam_circles. Black diamonds mark phase 0 of the last circle on the
path, near beta1 = 0.21550.
"""

from dataclasses import dataclass

from rmsprop_dynamics.circles.paper_adam import paper_adam_branch
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.model.adam import adam_spec
from rmsprop_dynamics.model.spec import load_exact_model
from rmsprop_dynamics.plotting.adam import continuation_figure
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import check_rounds_to
from rmsprop_dynamics.context import BaseOptions, ScriptContext, model_binding

SCRIPT_ID = "fig16_adam_circle_continuation"
TITLE = "Figure 16: Adam circle continuation in beta1 at h = 7.8089e-7"
INPUTS = (
    "inputs/saved/adam/adam_continuation.npz",
    "inputs/saved/model/exact_model.json",
)
OUTPUTS = (
    "outputs/fig16_adam_circle_continuation/figures/circle_continuation_x1x3_m1m3.pdf",
)
PAPER_FIGURES = {"circle_continuation_x1x3_m1m3.pdf": "Adam/circle_continuation_x1x3_m1m3.pdf"}


@dataclass(frozen=True)
class Options(BaseOptions):
    """Settings of Figure 16: which circles of the saved continuation path are drawn, and the layout."""
    style: str = "paper"  # 'paper' draws the figure as printed (other font setups: plotting.style)
    design_width_pt: float = 458.64  # design width in pt (the text is 9 pt at this width)

    nodes: tuple = (0, 4, 8, 11, 13)  # coloured circles: 0 is the first point of the path, i > 0 node i of h0p7809
    samples: int = 1000  # phases per drawn curve
    width: float = 6.8  # inches; the height is 3.1
    dpi: int = 300

    def __post_init__(self):
        """Check that the node indices are increasing and the plot settings are valid."""
        super().__post_init__()
        require(len(self.nodes) >= 1 and all(int(j) >= 0 for j in self.nodes) and list(self.nodes) == sorted(self.nodes),
                "rmsprop_dynamics:fig16:BadNodes", f"nodes={self.nodes} must be increasing non-negative indices")
        require(self.samples >= 16 and self.width > 0 and self.dpi > 0,
                "rmsprop_dynamics:fig16:BadLayout", "samples >= 16 and a positive layout")


def run(options=None):
    """Draw Figure 16 from the saved continuation path at h = 7.8089e-7 and check the plotted circles.

    ``paper_adam_branch`` bounds the defect of P = G_beta1^2 of each plotted circle on a shifted
    grid; h and the beta1 of the last circle are compared with the caption.
    """
    options = options or Options()
    ctx = ScriptContext(__file__, SCRIPT_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = adam_spec(model)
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
