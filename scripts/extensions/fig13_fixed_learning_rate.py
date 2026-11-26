"""Figure 13: fixed-learning-rate RMSProp trajectory in original coordinates (Section 8.4).

Paper
-----
main.tex, label ``fig:learning-rate-loss``, asset
``Adaptive-Learning-Rates/fixed_learning_rate_trajectory.pdf``.

Computation
-----------
Original-coordinate RMSProp with A = A_sym, h = 0.1, beta = 0.98,
eps = 1e-7, x0 = (400, -300, 200), v0 = 0, for 50,000 updates:

    v' = 0.98 v + 0.02 g*g,   x' = x - h g/(sqrt(v') + 1e-7),   g = A x.

Panels: (a) first 6,000 states in x, (b) final 20,000 states, (c) loss
L(x_k) = x_k^T A x_k / 2 through k = 7,700. The text is STIX and prints at
9 pt at the design width 444.6 pt (``style='paper'``, plotting.paper).

Inputs
------
inputs/frozen/model/exact_model.json (A_sym).

Outputs
-------
data/fixed_rate_trajectory.npz   x (steps+1, 3), loss (steps+1,)
figures/fixed_learning_rate_trajectory.pdf

Verification
------------
The trajectory x reproduces the legacy array bit for bit (decisive). The loss
is computed with explicit sums by default; its legacy hash is then a
non-decisive comparison (the legacy loss went through NumPy/BLAS). With
``loss_rounding='numpy_matmul'`` the legacy expression is used and the loss
hash check is decisive.

Legacy source
-------------
RMSProp-Dynamics/investigations/symmetric_routes_to_chaos_2026-09-27/code/
plot_asym_adaptive.py, function fixed().
"""

from dataclasses import dataclass, replace

import numpy as np

from rmsprop_dynamics.ensemble.adaptive import LOSS_ROUNDINGS, FixedRateOptions, fixed_rate_trajectory
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.io.manifest import sha256_array
from rmsprop_dynamics.model.spec import a_sym_spec, load_exact_model
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import check_bitwise, check_equal
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "fig13_fixed_learning_rate"
TITLE = "Figure 13: fixed-learning-rate trajectory and loss (h = 0.1)"
# Files this script reads (saved inputs, and outputs of other scripts) and writes.
INPUTS = (
    "inputs/frozen/model/exact_model.json",
)
OUTPUTS = (
    "outputs/fig13_fixed_learning_rate/data/fixed_rate_trajectory.npz",
    "outputs/fig13_fixed_learning_rate/figures/fixed_learning_rate_trajectory.pdf",
)
PAPER_FIGURES = {"fixed_learning_rate_trajectory.pdf": "Adaptive-Learning-Rates/fixed_learning_rate_trajectory.pdf"}


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the Figure 13 workflow.

    Fields (defaults = values stated in the caption / legacy script)
    ------
    h                  learning rate (0.1)
    steps              number of updates (50,000)
    quick_steps        updates in quick mode (10,000)
    quick_last_states  states in panel (b) in quick mode (5,000)
    x0, v0             initial parameters and second moment
    one_minus_beta     'literal' (0.02, as the legacy script) or 'runtime' (1.0-0.98)
    loss_rounding      'explicit' (default, portable) or 'numpy_matmul' (legacy
                       expression; decisive bitwise loss check)
    first_states       states drawn in panel (a) (6,000)
    last_states        states drawn in panel (b) (20,000)
    loss_through       last iterate of panel (c) (7,700)
    view               (elevation, azimuth) of the 3-D panels
    figsize            figure size in inches
    dpi                PDF rasterization resolution for the scatter
    """
    style: str = "paper"
    design_width_pt: float = 444.6

    h: float = 0.1
    steps: int = 50_000
    quick_steps: int = 10_000
    quick_last_states: int = 5000
    x0: tuple = (400.0, -300.0, 200.0)
    v0: tuple = (0.0, 0.0, 0.0)
    one_minus_beta: str = "literal"
    loss_rounding: str = "explicit"
    first_states: int = 6000
    last_states: int = 20_000
    loss_through: int = 7700
    view: tuple = (22.0, -55.0)
    figsize: tuple = (6.9, 2.75)
    dpi: int = 320

    def __post_init__(self):
        super().__post_init__()
        require(self.steps >= self.last_states and self.quick_steps >= self.quick_last_states,
                "rmsprop_dynamics:fig13:BadSteps", "steps must be at least the number of plotted final states")
        require(self.one_minus_beta in ("literal", "runtime"), "rmsprop_dynamics:fig13:BadOneMinusBeta",
                f"one_minus_beta={self.one_minus_beta!r}")
        require(self.loss_rounding in LOSS_ROUNDINGS, "rmsprop_dynamics:fig13:BadRounding",
                f"loss_rounding={self.loss_rounding!r}")
        require(self.loss_through < min(self.steps, self.quick_steps), "rmsprop_dynamics:fig13:BadLossWindow",
                "loss_through must be below the number of steps")


def run(options=None):
    """Compute the trajectory, draw Figure 13 and verify it (see module docstring).

    Inputs
    ------
    options : Options or None (defaults)

    Outputs
    -------
    WorkflowResult (outputs listed in the module docstring).
    """
    options = options or Options()
    if options.quick:
        options = replace(options, steps=options.quick_steps, last_states=options.quick_last_states)
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = a_sym_spec(model, options.one_minus_beta)

    result = fixed_rate_trajectory(model.a, options.x0, options.v0,
                                   FixedRateOptions(h=options.h, steps=options.steps, one_minus_beta=spec.q,
                                                    loss_rounding=options.loss_rounding))
    ctx.save_npz("fixed_rate_trajectory.npz", x=result.x, loss=result.loss)
    _plot(ctx, options, result)

    reference = ctx.reference()
    caption = reference["caption"]
    ctx.check(check_equal("h", options.h, caption["h"], caption["source"]),
              check_equal("x0", list(options.x0), caption["x0"], caption["source"]))
    if not options.quick:
        ctx.check(check_equal("panel windows (first, last, loss through)",
                              [options.first_states, options.last_states, options.loss_through],
                              [caption["first_states"], caption["last_states"], caption["loss_through"]],
                              caption["source"]))
        legacy = reference["legacy"]
        ctx.check(check_bitwise("trajectory x (content sha256)", sha256_array(result.x),
                                legacy["x_sha256"], legacy["source"]),
                  check_bitwise("loss (content sha256)", sha256_array(result.loss), legacy["loss_sha256"],
                                legacy["source"], decisive=options.loss_rounding == "numpy_matmul",
                                note=("legacy loss used NumPy/BLAS rounding; with loss_rounding='explicit' "
                                      "this comparison is non-decisive (the trajectory check decides)")))
    ctx.note(final_loss=float(result.loss[-1]), steps=options.steps)
    return ctx.finish(model_binding(spec, model))


def _plot(ctx, options, result):
    import matplotlib.pyplot as plt
    apply_style("serif_dejavu_8p5", options.style)
    xs, loss = result.x, result.loss
    fig = plt.figure(figsize=options.figsize)
    axes = [fig.add_subplot(1, 3, j + 1, projection="3d" if j < 2 else None) for j in range(3)]
    first = xs[:options.first_states]
    axes[0].plot(first[:, 0], first[:, 1], first[:, 2], lw=.6, c="#D55E00")
    axes[0].scatter(*xs[0], s=15, c="#145a87", marker="s")
    last = xs[-options.last_states:]
    axes[1].scatter(last[:, 0], last[:, 1], last[:, 2], s=.35, alpha=.25, c="#145a87", lw=0, rasterized=True)
    titles = ["(a) Initial descent", f"(b) Final {options.last_states:,} states"]
    for j, ax in enumerate(axes[:2]):
        ax.set_title(titles[j], pad=2)
        ax.set(xlabel="$x_1$", ylabel="$x_2$", zlabel="$x_3$")
        ax.view_init(elev=options.view[0], azim=options.view[1])
        ax.set_proj_type("ortho")
        ax.grid(False)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.fill = False
        ax.tick_params(labelsize=7, pad=0)
    axes[1].set_zlabel("")
    axes[1].text2D(.91, .60, "$x_3$", transform=axes[1].transAxes, rotation=90, ha="center", va="center",
                   fontsize=8)
    n = options.loss_through + 1
    axes[2].semilogy(np.arange(n), loss[:n], c="#145a87", lw=.65)
    axes[2].set(xlabel="step $k$", ylabel="$L(x_k)$", title="(c) Initial loss")
    axes[2].spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(left=.02, right=.99, top=.88, bottom=.16, wspace=.54)
    ctx.save_figure(fig, "fixed_learning_rate_trajectory.pdf", dpi=options.dpi, bbox_inches="tight")
