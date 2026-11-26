"""Figure 14: loss-triggered learning-rate reductions (Section 8.4).

Paper
-----
main.tex, label ``fig:adaptive-learning-rate-schedule``, asset
``Adaptive-Learning-Rates/loss_triggered_schedule.pdf``. The text states the
reductions occur at k = 5474, 6764, 8048, 9326 and that 3,000 further updates
are performed at h = 1e-5.

Computation
-----------
``rmsprop_dynamics.ensemble.adaptive.loss_triggered_schedule`` with the Section 8.4
rule:
- compare the mean of the latest 300 losses with the mean of the preceding 300;
- when |difference| <= 0.10 max(means) for 300 consecutive updates, divide h
  by 10, then wait 600 updates before testing again;
- start at h = 0.1 and stop reducing at h = 1e-5.

Quick mode runs the same computation (it takes well under a second); only
the output folder differs.

Inputs
------
inputs/frozen/model/exact_model.json (A_sym).

Outputs
-------
data/loss_triggered_schedule.npz   x, loss, h, cuts, mean (300-step trailing mean)
figures/loss_triggered_schedule.pdf

Verification
------------
Decisive checks:
- the reduction steps and the final step equal the legacy values;
- the final h equals the floor exactly;
- the trajectory x is bitwise equal to the legacy array.

The loss hash is decisive only with ``loss_rounding='numpy_matmul'`` (see
Figure 13).

Submitted version (``style='paper'``)
-------------------------------------
The submitted asset is the 2026-09-30 restyle of this figure:
``a_current_draft_paper/reports/figure_repairs_2026-09-30/replot.py`` (figure 14)
followed by ``figure_typography_2026-09-30/replot.py`` (private project). With
``style='paper'`` the same changes are made here: a 6.8 x 4.2 in figure with
the axes at ``paper_axes_rects``, x tick labels under panel (a), the
300-step mean in red (#c62828), the heading "(b) Loss", a 9 pt legend,
tick label pad 3 pt, and STIX text that prints at 9 pt at 468 pt.

Legacy source
-------------
plot_asym_adaptive.py, function scheduled(). The legacy receipt hard-coded
final_step = 12326; here it is computed.
"""

from dataclasses import dataclass, replace

import numpy as np

from rmsprop_dynamics.ensemble.adaptive import ScheduleOptions, loss_triggered_schedule, trailing_mean
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.io.manifest import sha256_array
from rmsprop_dynamics.model.spec import a_sym_spec, load_exact_model
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import check_bitwise, check_equal
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "fig14_loss_triggered_schedule"
TITLE = "Figure 14: loss-triggered learning-rate schedule"
# Files this script reads (saved inputs, and outputs of other scripts) and writes.
INPUTS = (
    "inputs/frozen/model/exact_model.json",
)
OUTPUTS = (
    "outputs/fig14_loss_triggered_schedule/data/loss_triggered_schedule.npz",
    "outputs/fig14_loss_triggered_schedule/figures/loss_triggered_schedule.pdf",
)
PAPER_FIGURES = {"loss_triggered_schedule.pdf": "Adaptive-Learning-Rates/loss_triggered_schedule.pdf"}


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the Figure 14 workflow.

    Fields
    ------
    x0, v0          initial state (caption values)
    one_minus_beta  'literal' (0.02, legacy script) or 'runtime' (1.0-0.98)
    schedule        ScheduleOptions (window 300, tolerance 0.10, 300 consecutive,
                    600 updates after a cut, h0 = 0.1, floor 1e-5, 3,000 tail
                    updates, loss_rounding 'explicit')
    loss_floor      lower clip of the plotted loss (1e-14)
    ylim            y-limits of panel (b)
    figsize, dpi    figure size (inches) and resolution
    paper_figsize   figure size with style='paper' ((6.8, 4.2))
    paper_axes_rects  [left, bottom, width, height] of panels (a), (b) with style='paper'
                    (((0.13, 0.71, 0.85, 0.22), (0.13, 0.13, 0.85, 0.44)))
    paper_mean_color  colour of the trailing mean with style='paper' ('#c62828')
    paper_title_b   heading of panel (b) with style='paper' ('(b) Loss')
    paper_legend_size, paper_tick_pad
                    legend font size when the legend is made and tick label pad (9, 3)
    """
    style: str = "paper"
    design_width_pt: float = 468.0

    x0: tuple = (400.0, -300.0, 200.0)
    v0: tuple = (0.0, 0.0, 0.0)
    one_minus_beta: str = "literal"
    schedule: ScheduleOptions = ScheduleOptions()
    loss_floor: float = 1e-14
    ylim: tuple = (1e-13, 1e6)
    figsize: tuple = (6.9, 3.4)
    dpi: int = 320
    paper_figsize: tuple = (6.8, 4.2)
    paper_axes_rects: tuple = ((.13, .71, .85, .22), (.13, .13, .85, .44))
    paper_mean_color: str = "#c62828"
    paper_title_b: str = "(b) Loss"
    paper_legend_size: float = 9
    paper_tick_pad: float = 3

    def __post_init__(self):
        super().__post_init__()
        require(self.one_minus_beta in ("literal", "runtime"), "rmsprop_dynamics:fig14:BadOneMinusBeta",
                f"one_minus_beta={self.one_minus_beta!r}")
        require(isinstance(self.schedule, ScheduleOptions), "rmsprop_dynamics:fig14:BadSchedule",
                "schedule must be ScheduleOptions")


def run(options=None):
    """Run the schedule, draw Figure 14 and verify the cut steps.

    Inputs
    ------
    options : Options or None (defaults)

    Outputs
    -------
    WorkflowResult (outputs listed in the module docstring).
    """
    options = options or Options()
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = a_sym_spec(model, options.one_minus_beta)
    schedule = replace(options.schedule, one_minus_beta=spec.q)
    result = loss_triggered_schedule(model.a, options.x0, options.v0, schedule)
    mean = trailing_mean(result.loss, schedule.window)
    ctx.save_npz("loss_triggered_schedule.npz", x=result.x, loss=result.loss, h=result.h,
                 cuts=np.asarray(result.cuts), mean=mean)
    _plot(ctx, options, result, mean, schedule.window)

    reference = ctx.reference()
    legacy = reference["legacy"]
    final_step = len(result.loss) - 1
    ctx.check(check_equal("reduction steps k", list(result.cuts), reference["text"]["reduction_steps"],
                          reference["text"]["source"], mode="exact"),
              check_equal("final step", final_step, legacy["final_step"], legacy["receipt_source"], mode="exact"),
              check_equal("final h equals the floor", float(result.h[-1]), schedule.h_floor,
                          reference["text"]["source"], mode="exact"),
              check_bitwise("schedule x (content sha256)", sha256_array(result.x), legacy["x_sha256"],
                            legacy["source"]),
              check_bitwise("schedule loss (content sha256)", sha256_array(result.loss), legacy["loss_sha256"],
                            legacy["source"], decisive=schedule.loss_rounding == "numpy_matmul",
                            note=("legacy loss used NumPy/BLAS rounding; with loss_rounding='explicit' this "
                                  "comparison is non-decisive (the cut steps and trajectory checks decide)")))
    ctx.note(reduction_steps=list(result.cuts), final_step=final_step)
    return ctx.finish(model_binding(spec, model))


def _plot(ctx, options, result, mean, window):
    import matplotlib.pyplot as plt
    apply_style("serif_dejavu_8p5", options.style)
    losses, rates, cuts = result.loss, result.h, result.cuts
    fig, axes = plt.subplots(2, 1, figsize=options.figsize, sharex=True,
                             gridspec_kw={"height_ratios": [.8, 2], "hspace": .10})
    k = np.arange(len(losses))
    axes[0].step(k, rates, where="post", c="#D55E00", lw=1)
    axes[0].set(yscale="log", ylabel="learning rate $h$")
    axes[0].set_title("(a) Loss-triggered schedule", loc="left")
    axes[1].semilogy(k, np.maximum(losses, options.loss_floor), c="#145a87", lw=.5, alpha=.72, label="loss",
                     rasterized=True)
    axes[1].semilogy(np.arange(window - 1, len(losses)), np.maximum(mean, options.loss_floor), c="#D55E00", lw=1,
                     label=f"{window}-step mean")
    axes[1].set(xlabel="one-step iterate $k$", ylabel="$L(x_k)$", ylim=options.ylim)
    axes[1].legend(frameon=False, fontsize=8, loc="upper right")
    for ax in axes:
        for cut in cuts:
            ax.axvline(cut, c="#777777", ls="--", lw=.6)
        ax.grid(alpha=.13)
    fig.subplots_adjust(left=.10, right=.985, top=.94, bottom=.16)
    if options.style == "paper":
        _paper_layout(fig, axes, options)
    ctx.save_figure(fig, "loss_triggered_schedule.pdf", dpi=options.dpi)


def _paper_layout(fig, axes, options):
    """Layout of the submitted figure (module docstring, 'Submitted version')."""
    for ax in axes:
        ax.tick_params(pad=options.paper_tick_pad)
    fig.set_size_inches(*options.paper_figsize)
    for ax, rect in zip(axes, options.paper_axes_rects):
        ax.set_position(list(rect))
    axes[0].tick_params(labelbottom=True)
    axes[1].lines[1].set_color(options.paper_mean_color)
    axes[1].set_title(options.paper_title_b, loc="left")
    axes[1].legend(frameon=False, fontsize=options.paper_legend_size, loc="upper right")
