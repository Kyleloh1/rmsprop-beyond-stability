"""Figure 14: loss-triggered learning-rate reductions (Section 8.4).

Runs ensemble.adaptive.loss_triggered_schedule from h = 0.1. When the means of the latest 300 losses and of
the preceding 300 differ by at most 0.10 times the larger for 300 consecutive updates, h is divided by 10 and
the test waits 600 updates before resuming; reductions stop at h = 1e-5, after which 3,000 more updates run.
The reduction steps and the final step must equal those of Section 8.4 (k = 5474, 6764, 8048, 9326, then
3,000 more updates, so the last step is 12,326). With style='paper' the figure has the paper's layout.
"""

from dataclasses import dataclass, replace

import numpy as np

from rmsprop_dynamics.ensemble.adaptive import ScheduleOptions, loss_triggered_schedule, trailing_mean
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.model.spec import model_spec, load_exact_model
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import check_equal
from rmsprop_dynamics.context import BaseOptions, ScriptContext, model_binding

SCRIPT_ID = "fig14_loss_triggered_schedule"
TITLE = "Figure 14: loss-triggered learning-rate schedule"
INPUTS = (
    "inputs/saved/model/exact_model.json",
)
OUTPUTS = (
    "outputs/fig14_loss_triggered_schedule/data/loss_triggered_schedule.npz",
    "outputs/fig14_loss_triggered_schedule/figures/loss_triggered_schedule.pdf",
)
PAPER_FIGURES = {"loss_triggered_schedule.pdf": "Adaptive-Learning-Rates/loss_triggered_schedule.pdf"}


@dataclass(frozen=True)
class Options(BaseOptions):
    """Settings of the learning-rate schedule and of the layout.

    The defaults are the paper's: the schedule is described in Section 8.4 and x0 is the initial state of the
    Figure 13 caption.
    """
    style: str = "paper"
    design_width_pt: float = 468.0

    x0: tuple = (400.0, -300.0, 200.0)  # initial state of the Figure 13 caption
    v0: tuple = (0.0, 0.0, 0.0)
    one_minus_beta: str = "literal"  # 'literal' (0.02) or 'runtime' (1.0 - 0.98)
    # window 300, tolerance 0.10, 300 consecutive, wait 600, h0 = 0.1, floor 1e-5, 3,000 tail updates
    schedule: ScheduleOptions = ScheduleOptions()
    loss_floor: float = 1e-14  # lower clip of the plotted loss
    ylim: tuple = (1e-13, 1e6)  # y-limits of panel (b)
    figsize: tuple = (6.9, 3.4)
    dpi: int = 320
    paper_figsize: tuple = (6.8, 4.2)  # figure size with style='paper'
    # [left, bottom, width, height] of panels (a), (b) with style='paper'
    paper_axes_rects: tuple = ((.13, .71, .85, .22), (.13, .13, .85, .44))
    paper_mean_color: str = "#c62828"  # colour of the trailing mean with style='paper'
    paper_title_b: str = "(b) Loss"  # heading of panel (b) with style='paper'
    paper_legend_size: float = 9  # legend font size when the legend is made, with style='paper'
    paper_tick_pad: float = 3  # tick label pad with style='paper'

    def __post_init__(self):
        """Check the choice of 1 - beta and the type of ``schedule``."""
        super().__post_init__()
        require(self.one_minus_beta in ("literal", "runtime"), "rmsprop_dynamics:fig14:BadOneMinusBeta",
                f"one_minus_beta={self.one_minus_beta!r}")
        require(isinstance(self.schedule, ScheduleOptions), "rmsprop_dynamics:fig14:BadSchedule",
                "schedule must be ScheduleOptions")


def run(options=None):
    """Run RMSProp with the loss-triggered schedule, draw Figure 14 and check when the rate was reduced.

    The steps of the reductions, the last step and the last learning rate must equal those of
    Section 8.4. Saves the states, losses, learning rates, reduction steps and trailing means of the loss.
    """
    options = options or Options()
    ctx = ScriptContext(__file__, SCRIPT_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = model_spec(model, options.one_minus_beta)
    schedule = replace(options.schedule, one_minus_beta=spec.q)
    result = loss_triggered_schedule(model.a, options.x0, options.v0, schedule)
    mean = trailing_mean(result.loss, schedule.window)
    ctx.save_npz("loss_triggered_schedule.npz", x=result.x, loss=result.loss, h=result.h,
                 cuts=np.asarray(result.cuts), mean=mean)
    _plot(ctx, options, result, mean, schedule.window)

    reference = ctx.reference()
    text = reference["text"]
    final_step = len(result.loss) - 1
    ctx.check(check_equal("reduction steps k", list(result.cuts), text["reduction_steps"], text["source"],
                          mode="exact"),
              check_equal("final step", final_step, text["final_step"], text["source"], mode="exact"),
              check_equal("final h equals the floor", float(result.h[-1]), schedule.h_floor, text["source"],
                          mode="exact"))
    ctx.note(reduction_steps=list(result.cuts), final_step=final_step)
    return ctx.finish(model_binding(spec, model))


def _plot(ctx, options, result, mean, window):
    """Draw Figure 14: the learning rate (a) and the loss with its trailing mean (b) against the step.

    Dashed lines mark the reductions; ``mean`` holds the trailing means over ``window`` losses.
    """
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
    """Change the size, axes positions, colours and legend of a drawn figure to those of the paper."""
    for ax in axes:
        ax.tick_params(pad=options.paper_tick_pad)
    fig.set_size_inches(*options.paper_figsize)
    for ax, rect in zip(axes, options.paper_axes_rects):
        ax.set_position(list(rect))
    axes[0].tick_params(labelbottom=True)
    axes[1].lines[1].set_color(options.paper_mean_color)
    axes[1].set_title(options.paper_title_b, loc="left")
    axes[1].legend(frameon=False, fontsize=options.paper_legend_size, loc="upper right")
