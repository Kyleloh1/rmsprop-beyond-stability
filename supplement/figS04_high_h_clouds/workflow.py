"""Figure S4: normalized post-transient orbit clouds at large h.

Paper
-----
supplemetary.tex, label ``fig:high-h-clouds``, asset
``high-h/high_h_normalized_clouds.pdf``. Caption: X1-X2 projections at
h in {2.4e-6, 6.654e-6, 1e-5, 1e-4, 1e-2, 1}; each panel samples every
fourth state from the final 20,000 one-step G states of a 50,000-step
measurement window following a 100,000-step transient.

Computation
-----------
For each h, one orbit of the epsilon-outside map with A = A_sym,
beta = 0.98, 1-beta = 1.0-0.98 (run time, the legacy kernel's choice),
eps = 1e-7 from the canonical start is sampled after every P return for P
returns 50,001..75,000 (``kernels.trajectories``). The legacy script
completed the odd parity, interleaved both classes into 50,000 consecutive
G states and plotted every fourth of the last 20,000. Because 4 (and
20,000) are even, every plotted state is a P-sampled (even-parity) state:
the plotted points are even[-10,000::2], and the odd parity never enters
the figure, so it is not computed here. For an odd stride the odd parity is
completed with the FMA-free step (``kernels.sweeps.odd_parity_states``,
literal 0.02 as the legacy script) and interleaved.

A supplementary check quantifies the caption's "approximately saturated
spatial scale": the centered 95% radius of the plotted X states
(``kernels.sweeps.centered_radius``) is compared across h in {1e-4, 1e-2, 1}.

Inputs
------
inputs/frozen/model/exact_model.json (A_sym).

Outputs
-------
data/high_h_clouds.npz   h, even (6, 25000, 6), plotted (6, 5000, 3), plotted_radius (6,)
figures/high_h_normalized_clouds.pdf

Legacy source
-------------
RMSProp-Dynamics/investigations/symmetric_routes_to_chaos_2026-09-27/code/
plot_asym_supplement_nonadam.py, function high_h. The legacy script saved no
arrays for this figure; the published PDF was written by Matplotlib 3.11.0
(/opt/anaconda3), this workflow by the pinned 3.9.2.
"""

from dataclasses import dataclass

import numpy as np

from rmsprop_supp.constants import BETA, EPSILON, ONE_MINUS_BETA_LITERAL, START_Z0
from rmsprop_supp.errors import require
from rmsprop_supp.io.manifest import sha256_array
from rmsprop_supp.kernels.sweeps import centered_radius, interleave_parities, odd_parity_states
from rmsprop_supp.kernels.trajectories import TrajectoryWindowOptions, trajectory_windows
from rmsprop_supp.model.spec import a_sym_spec, load_exact_model
from rmsprop_supp.plotting.style import apply_style
from rmsprop_supp.verification import check_bound, check_equal, check_true, info
from rmsprop_supp.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "figS04_high_h_clouds"
TITLE = "Figure S4: normalized orbit clouds at large h"
REQUIRES = ()
PAPER_FIGURES = {"high_h_normalized_clouds.pdf": "high-h/high_h_normalized_clouds.pdf"}


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the Figure S4 workflow (defaults = plot_asym_supplement_nonadam.high_h).

    Fields
    ------
    h              learning rates, reading order (2.4e-6, 6.654e-6, 1e-5, 1e-4, 1e-2, 1)
    start          initial state (canonical start)
    one_minus_beta 1-beta of the trajectory kernel: 'runtime' (1.0-0.98, legacy kernel.cpp) or 'literal'
    last_return    P return of the last sample (75,000: 150,000 G steps in all)
    window         P returns sampled, every return (25,000 = 50,000 G steps)
    plotted_last   final consecutive G states used for plotting (20,000)
    plot_every     plot every n-th of them (4)
    odd_beta, odd_one_minus_beta, odd_epsilon
                   constants of the odd-parity step, used only for an odd plot_every or
                   plotted_last (legacy literals .98, .02, 1e-7; FMA-free sum)
    quick_last_return, quick_window, quick_plotted_last   quick mode (16,000, 4,000, 4,000)
    saturation_h   learning rates compared by the saturation check (1e-4, 1e-2, 1)
    saturation_quantile  radius quantile of the saturation check (0.95)
    saturation_band largest accepted relative range of the plotted radius (0.05)
    figsize, dpi   (6.8, 4.0), 350
    colour, marker_size, alpha   ('#145a87', 0.14, 0.55)
    title_fontsize 8
    tick_params    (labelsize, length, pad) = (6.5, 2, 1)
    subplots_adjust (left, right, top, bottom, hspace, wspace) = (.08, .985, .94, .10, .43, .28)
    """

    h: tuple = (2.4e-6, 6.654e-6, 1e-5, 1e-4, 1e-2, 1.0)
    start: tuple = START_Z0
    one_minus_beta: str = "runtime"
    last_return: int = 75_000
    window: int = 25_000
    plotted_last: int = 20_000
    plot_every: int = 4
    odd_beta: float = BETA
    odd_one_minus_beta: float = ONE_MINUS_BETA_LITERAL
    odd_epsilon: float = EPSILON
    quick_last_return: int = 16_000
    quick_window: int = 4000
    quick_plotted_last: int = 4000
    saturation_h: tuple = (1e-4, 1e-2, 1.0)
    saturation_quantile: float = 0.95
    saturation_band: float = 0.05
    figsize: tuple = (6.8, 4.0)
    dpi: int = 350
    colour: str = "#145a87"
    marker_size: float = 0.14
    alpha: float = 0.55
    title_fontsize: float = 8.0
    tick_params: tuple = (6.5, 2.0, 1.0)
    subplots_adjust: tuple = (0.08, 0.985, 0.94, 0.10, 0.43, 0.28)

    def __post_init__(self):
        super().__post_init__()
        require(len(self.h) == 6, "rmsprop_supp:figS04:BadPanels", "six learning rates (2 x 3 panels)")
        require(self.one_minus_beta in ("runtime", "literal"), "rmsprop_supp:figS04:BadOneMinusBeta",
                f"one_minus_beta={self.one_minus_beta!r}")
        require(self.plotted_last <= 2 * self.window and self.quick_plotted_last <= 2 * self.quick_window
                and self.plot_every >= 1, "rmsprop_supp:figS04:BadWindow",
                "plotted_last exceeds the 2*window consecutive G states, or plot_every < 1")


def plotted_states(even, h, a, options, plotted_last):
    """X states drawn in each panel: every plot_every-th of the last ``plotted_last`` G states.

    Inputs
    ------
    even         : (n, m, 6) P-return samples (consecutive returns)
    h            : (n,) learning rates
    a            : (3,3) Hessian
    options      : Options (plot_every and the odd-parity constants)
    plotted_last : number of final consecutive G states considered

    Outputs
    -------
    (n, plotted_last // plot_every, 3) float64 X states; with an even stride
    and window these are even[:, -plotted_last/2 :: plot_every/2, :3].
    """
    if options.plot_every % 2 == 0 and plotted_last % 2 == 0:
        return even[:, -(plotted_last // 2)::options.plot_every // 2, :3].copy()
    odd = odd_parity_states(even, h, a, beta=options.odd_beta, one_minus_beta=options.odd_one_minus_beta,
                            epsilon=options.odd_epsilon, matvec_order="left_to_right")
    return np.stack([interleave_parities(even[i, :, :3], odd[i, :, :3])[-plotted_last::options.plot_every]
                     for i in range(len(h))])


def run(options=None):
    """Compute the six orbits, draw Figure S4 and verify the configuration."""
    options = options or Options()
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options)
    model = load_exact_model(ctx.exact_model_path())
    spec = a_sym_spec(model, options.one_minus_beta)
    last_return, window, plotted_last = (
        (options.quick_last_return, options.quick_window, options.quick_plotted_last) if options.quick
        else (options.last_return, options.window, options.plotted_last))
    h = np.array(options.h, dtype=float)
    trajectory = TrajectoryWindowOptions(checkpoints=(last_return,), window=window, stride=1,
                                         beta=spec.beta, one_minus_beta=spec.q, epsilon=spec.epsilon)
    result = trajectory_windows(np.tile(np.array(options.start), (len(h), 1)), h, model.a, trajectory,
                                threads=options.workers)
    even = np.array(result.samples[:, 0])
    plotted = plotted_states(even, h, model.a, options, plotted_last)
    radius = np.array([centered_radius(p, options.saturation_quantile) for p in plotted])
    ctx.save_npz("high_h_clouds.npz", h=h, even=even, plotted=plotted, plotted_radius=radius)
    _plot(ctx, options, h, plotted)

    ref = ctx.reference()
    cap, kernel = ref["caption"], ref["legacy_kernel"]
    ctx.check(check_equal("learning rates h", list(options.h), cap["h"], cap["source"]),
              check_equal("plot every n-th G state", options.plot_every, cap["plot_stride_G"], cap["source"]),
              check_equal("trajectory 1-beta = legacy kernel choice", spec.q, kernel["one_minus_beta"],
                          kernel["source"]),
              check_true("only P-sampled (even-parity) states are drawn, as published",
                         options.plot_every % 2 == 0 and plotted_last % 2 == 0, cap["source"],
                         mode="config", note="even stride and window: the odd parity does not enter the figure"))
    if not options.quick:
        chosen = np.isin(h, np.array(options.saturation_h))
        spread = float(np.ptp(radius[chosen]) / np.mean(radius[chosen])) if chosen.any() else float("nan")
        ctx.check(
            check_equal("final G states sampled", plotted_last, cap["plotted_last_G"], cap["source"]),
            check_equal("measurement window (G steps)", 2 * window, cap["measure_G"], cap["source"]),
            check_equal("transient (G steps)", 2 * (last_return - window), cap["burn_G"], cap["source"]),
            check_equal("saturation check uses all requested h", int(chosen.sum()), len(options.saturation_h),
                        cap["source"], mode="exact"),
            check_bound(f"relative range of the plotted q={options.saturation_quantile} X radius over h = "
                        f"{list(options.saturation_h)}", spread,
                        cap["source"], upper=options.saturation_band, mode="statistical",
                        note="caption: clouds approach an approximately saturated spatial scale at large h"),
            info("even-parity samples (content sha256)", sha256_array(even),
                 note="no legacy arrays were saved for this figure"))
    ctx.note(plotted_radius=radius.tolist())
    return ctx.finish(model_binding(spec, model))


def _plot(ctx, options, h, plotted):
    import matplotlib.pyplot as plt
    apply_style("serif_dejavu_8", options.style)
    fig, axes = plt.subplots(2, 3, figsize=options.figsize)
    labelsize, length, pad = options.tick_params
    for i, (ax, hh) in enumerate(zip(axes.flat, h)):
        ax.scatter(plotted[i, :, 0], plotted[i, :, 1], s=options.marker_size, c=options.colour, alpha=options.alpha,
                   lw=0, rasterized=True)
        ax.set_title(fr"$h={hh:g}$", fontsize=options.title_fontsize)
        ax.set_xlabel("$X_1$")
        if i % 3 == 0:
            ax.set_ylabel("$X_2$")
        ax.tick_params(labelsize=labelsize, length=length, pad=pad)
    left, right, top, bottom, hspace, wspace = options.subplots_adjust
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom, hspace=hspace, wspace=wspace)
    ctx.save_figure(fig, "high_h_normalized_clouds.pdf", dpi=options.dpi)
