"""Figure SM7: normalized orbit clouds after the transient of RMSProp at large h.

For h = 2.4e-6, 6.654e-6, 1e-5, 1e-4, 1e-2 and 1, one orbit of the epsilon-outside map with the matrix A,
beta = 0.98 (1-beta = 1.0-0.98 at run time), eps = 1e-7 from X = (0.3, 0.4, -0.3), W = 0 is sampled after every
P return for returns 50,001..75,000. Each panel shows every fourth of the final 20,000 G states in the X1-X2
plane. Since the stride and the count are even, every plotted state is a P-sampled (even-parity) state, namely
even[-10,000::2], so the odd parity is not computed; for an odd stride it is completed with the FMA-free step
(literal 0.02) and interleaved.
"""

from dataclasses import dataclass

import numpy as np

from rmsprop_dynamics.diagnostics.paper_array_checks import check_paper_arrays
from rmsprop_dynamics.constants import PAPER_START_Z0
from rmsprop_dynamics.constants import BETA, EPSILON, ONE_MINUS_BETA_LITERAL
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.io.manifest import sha256_array
from rmsprop_dynamics.kernels.sweeps import centered_radius, interleave_parities, odd_parity_states
from rmsprop_dynamics.kernels.trajectories import TrajectoryWindowOptions, trajectory_windows
from rmsprop_dynamics.model.spec import model_spec, load_exact_model
from rmsprop_dynamics.plotting.paper_rmsprop import pdf_page_pt, pin_page
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import check_bound, check_close, check_equal, check_true, info
from rmsprop_dynamics.context import BaseOptions, ScriptContext, model_binding

SCRIPT_ID = "figSM07_high_h_clouds"
TITLE = "Figure SM7: normalized orbit clouds at large h"
INPUTS = (
    "inputs/saved/checksums/array_hashes_paper_runs.json",
    "inputs/saved/model/exact_model.json",
)
OUTPUTS = (
    "outputs/figSM07_high_h_clouds/data/high_h_clouds.npz",
    "outputs/figSM07_high_h_clouds/figures/high_h_normalized_clouds.pdf",
)
PAPER_FIGURES = {"high_h_normalized_clouds.pdf": "high-h/high_h_normalized_clouds.pdf"}
# Printed size of the figure in inches (0.95 x 6.151 by 3.27).
PAPER_FIGSIZE = (5.84345, 3.27)


@dataclass(frozen=True)
class Options(BaseOptions):
    """Settings of the trajectories, the plotted states and the layout of Figure SM7; the defaults are the paper's."""
    style: str = "paper"  # 'paper' draws the figure as printed, with 9 pt text
    design_width_pt: float = 420.7284  # design width in pt (the text is 9 pt at this width)

    h: tuple = (2.4e-6, 6.654e-6, 1e-5, 1e-4, 1e-2, 1.0)  # learning rates in reading order
    start: tuple = PAPER_START_Z0  # X = (0.3, 0.4, -0.3), W = 0
    one_minus_beta: str = "runtime"  # 1-beta computed as 1.0-0.98 at run time ('runtime') or 'literal'
    last_return: int = 75_000  # P return of the last sample (150,000 G steps in all)
    window: int = 25_000  # P returns sampled, every return (50,000 G steps)
    plotted_last: int = 20_000  # final consecutive G states used for plotting
    plot_every: int = 4  # plot every n-th of them
    # Constants of the odd-parity step (FMA-free), used only for an odd plot_every or plotted_last.
    odd_beta: float = BETA
    odd_one_minus_beta: float = ONE_MINUS_BETA_LITERAL
    odd_epsilon: float = EPSILON
    quick_last_return: int = 16_000  # last_return, window and plotted_last in quick mode
    quick_window: int = 4000
    quick_plotted_last: int = 4000
    saturation_h: tuple = (1e-4, 1e-2, 1.0)  # learning rates compared by the saturation check
    saturation_quantile: float = 0.95  # radius quantile of the saturation check
    saturation_band: float = 0.05  # largest accepted relative range of the plotted radius
    figsize: tuple = PAPER_FIGSIZE
    dpi: int = 600
    colour: str = "#145a87"
    marker_size: float = 0.5
    alpha: float = 0.6
    title_fontsize: float = 9.0
    tick_params: tuple = (9.0, 2.5, 2.0)  # labelsize, length, pad
    # left, right, top, bottom, hspace, wspace: margins of 0.40, 0.05, 0.19 and 0.36 in.
    subplots_adjust: tuple = (0.40 / PAPER_FIGSIZE[0], 1 - 0.05 / PAPER_FIGSIZE[0], 1 - 0.19 / PAPER_FIGSIZE[1],
                     0.36 / PAPER_FIGSIZE[1], 0.20, 0.07)
    # rcParams added to the 'serif_dejavu_8' preset.
    rc_overrides: tuple = (("font.size", 9.0), ("axes.linewidth", 0.6), ("xtick.major.width", 0.6),
                  ("ytick.major.width", 0.6), ("axes.titlepad", 3.0), ("axes.labelpad", 1.5))
    title_style: str = "power_of_ten"  # titles h = 2.4x10^-6, 10^-5, ..., 1; 'g' prints h with %g
    shared_axes: bool = True  # share both axes; X_1 labels only on the bottom row, X_2 only on the left
    plot_window: object = (-2.0, 2.0)  # common limits of X_1 and X_2, or None for Matplotlib's
    ticks: object = (-1.0, 0.0, 1.0)  # ticks of both axes, or None for Matplotlib's
    fixed_page: bool = True  # with style='paper', save the whole canvas uncropped, not the tight bounding box

    def __post_init__(self):
        """Check the title style, the plot window, the number of learning rates, 1-beta and the sampled window."""
        super().__post_init__()
        require(self.title_style in ("g", "power_of_ten"), "rmsprop_dynamics:figSM07:BadTitleStyle",
                f"title_style={self.title_style!r}")
        require(self.plot_window is None or (len(self.plot_window) == 2 and self.plot_window[0] < self.plot_window[1]),
                "rmsprop_dynamics:figSM07:BadPlotWindow", f"plot_window={self.plot_window!r}")
        require(len(self.h) == 6, "rmsprop_dynamics:figSM07:BadPanels", "six learning rates (2 x 3 panels)")
        require(self.one_minus_beta in ("runtime", "literal"), "rmsprop_dynamics:figSM07:BadOneMinusBeta",
                f"one_minus_beta={self.one_minus_beta!r}")
        require(self.plotted_last <= 2 * self.window and self.quick_plotted_last <= 2 * self.quick_window
                and self.plot_every >= 1, "rmsprop_dynamics:figSM07:BadWindow",
                "plotted_last exceeds the 2*window consecutive G states, or plot_every < 1")


def plotted_states(even, h, a, options, plotted_last):
    """Return the X states drawn in each panel: every plot_every-th of the last ``plotted_last`` G states.

    ``even`` is (n, m, 6), the states at consecutive P returns for the n learning rates ``h`` (n,), and ``a``
    the matrix A. Returns an (n, plotted_last // plot_every, 3) array, equal to
    even[:, -plotted_last/2 :: plot_every/2, :3] when the stride and the count are even. Otherwise
    the states of odd step number are computed with one step of G and interleaved.
    """
    if options.plot_every % 2 == 0 and plotted_last % 2 == 0:
        return even[:, -(plotted_last // 2)::options.plot_every // 2, :3].copy()
    odd = odd_parity_states(even, h, a, beta=options.odd_beta, one_minus_beta=options.odd_one_minus_beta,
                            epsilon=options.odd_epsilon, matvec_order="left_to_right")
    return np.stack([interleave_parities(even[i, :, :3], odd[i, :, :3])[-plotted_last::options.plot_every]
                     for i in range(len(h))])


def run(options=None):
    """Compute the six large-h orbits, draw Figure SM7 and check the caption values.

    Each orbit is sampled after every P return in the final window; the plotted states and their centered
    radii are saved. A full run also checks that the radii at the largest h nearly agree (the
    caption says the trajectories occupy approximately the same spatial scale). Returns the ``ScriptResult``.
    """
    options = options or Options()
    ctx = ScriptContext(__file__, SCRIPT_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = model_spec(model, options.one_minus_beta)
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
    figure = _plot(ctx, options, h, plotted)

    ref = ctx.reference()
    cap = ref["caption"]
    if options.style == "paper":
        page = ref["paper_figure"]
        lower, upper = options.plot_window or (-np.inf, np.inf)
        inside = bool(np.all((plotted[:, :, :2] > lower) & (plotted[:, :, :2] < upper)))
        ctx.check(check_close("page size (pt) of the paper figure", list(pdf_page_pt(figure)), page["page_pt"],
                              page["source"], atol=page["page_atol_pt"],
                              note="fixed_page: equal to the canvas unless an artist lies outside it"),
                  check_true("every plotted state lies inside plot_window", inside, page["source"], mode="exact",
                             note="no point is clipped by the shared limits"))
    ctx.check(check_equal("learning rates h", list(options.h), cap["h"], cap["source"]),
              check_equal("plot every n-th G state", options.plot_every, cap["plot_stride_G"], cap["source"]),
              check_true("only P-sampled (even-parity) states are drawn",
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
                        note="caption: at large h the trajectories occupy approximately the same spatial scale"),
            info("even-parity samples (content sha256)", sha256_array(even)),
        )
        check_paper_arrays(ctx, "high_h_clouds.npz")
    ctx.note(plotted_radius=radius.tolist())
    return ctx.finish(model_binding(spec, model))


def power_of_ten_label(value):
    """Return the TeX text m x 10^e of a positive ``value``, with the mantissa m printed by %g.

    2.4e-6 becomes 2.4 times 10^{-6}; a mantissa 1 is dropped ('10^{-5}'), and value = 1 gives '1'.
    """
    if value == 1:
        return "1"
    mantissa, exponent = f"{value:.3e}".split("e")
    mantissa = f"{float(mantissa):g}"
    power = rf"10^{{{int(exponent)}}}"
    return power if mantissa == "1" else rf"{mantissa}\times{power}"


def _plot(ctx, options, h, plotted):
    """Draw the 2 x 3 panels of X1-X2 clouds of Figure SM7, one per learning rate, and return the saved PDF's path.

    ``plotted`` is the (6, n, 3) array of ``plotted_states``.
    """
    import matplotlib.pyplot as plt
    apply_style("serif_dejavu_8", options.style, **dict(options.rc_overrides))
    fig, axes = plt.subplots(2, 3, figsize=options.figsize, sharex=options.shared_axes, sharey=options.shared_axes)
    labelsize, length, pad = options.tick_params
    for i, (ax, hh) in enumerate(zip(axes.flat, h)):
        row, col = divmod(i, 3)
        ax.scatter(plotted[i, :, 0], plotted[i, :, 1], s=options.marker_size, c=options.colour, alpha=options.alpha,
                   lw=0, rasterized=True)
        if options.plot_window is not None:
            ax.set_xlim(*options.plot_window)
            ax.set_ylim(*options.plot_window)
        if options.ticks is not None:
            ax.set_xticks(list(options.ticks))
            ax.set_yticks(list(options.ticks))
        label = power_of_ten_label(hh) if options.title_style == "power_of_ten" else f"{hh:g}"
        ax.set_title(f"$h={label}$", fontsize=options.title_fontsize)
        if not options.shared_axes or row == 1:
            ax.set_xlabel("$X_1$")
        if col == 0:
            ax.set_ylabel("$X_2$")
        ax.tick_params(labelsize=labelsize, length=length, pad=pad)
        if options.shared_axes:
            ax.tick_params(labelbottom=(row == 1), labelleft=(col == 0))
    left, right, top, bottom, hspace, wspace = options.subplots_adjust
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom, hspace=hspace, wspace=wspace)
    typography = pin_page(fig, dpi=options.dpi) if options.fixed_page else None
    return ctx.save_figure(fig, "high_h_normalized_clouds.pdf", paper_typography=typography, dpi=options.dpi)
