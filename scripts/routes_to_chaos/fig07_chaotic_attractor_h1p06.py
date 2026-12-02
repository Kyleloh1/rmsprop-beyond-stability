"""Figure 7: finite-window irregular dynamics at h = 1.06e-6 (Section 7.2).

One P-orbit (P = G o G) of the A map at h = 1.06e-6 from X = (0.3, 0.4, -0.3), W = 0, sampled at P
returns 250,000 to 300,000 (kernels.trajectories) and drawn in the X1-X2-X3 and W1-W2-W3 projections. The
kernel also gives a QR estimate of the leading rate: after a 2,048-return warm-up the last 10,000 P returns
are split into 5 blocks, and the rate per G step is the block mean divided by 2. The 3.66e-3 per G step of
Tables SM3 and SM7 comes from the longer computation of tabSM03_individual_lyapunov.
"""

from dataclasses import dataclass

import numpy as np

from rmsprop_dynamics.constants import PAPER_START_Z0
from rmsprop_dynamics.diagnostics.paper_array_checks import check_paper_arrays
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.kernels.trajectories import TrajectoryWindowOptions, trajectory_windows
from rmsprop_dynamics.model.spec import model_spec, load_exact_model
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import check_true
from rmsprop_dynamics.context import BaseOptions, ScriptContext, model_binding

SCRIPT_ID = "fig07_chaotic_attractor_h1p06"
TITLE = "Figure 7: irregular orbit at h = 1.06e-6 (X and W projections)"
INPUTS = (
    "inputs/saved/checksums/array_hashes_paper_runs.json",
    "inputs/saved/model/exact_model.json",
)
OUTPUTS = (
    "outputs/fig07_chaotic_attractor_h1p06/data/h106_orbit.npz",
    "outputs/fig07_chaotic_attractor_h1p06/data/h106_summary.json",
    "outputs/fig07_chaotic_attractor_h1p06/figures/chaotic_attractor_x_w_h106.pdf",
)
PAPER_FIGURES = {"chaotic_attractor_x_w_h106.pdf": "Bif-Analysis-Images/chaotic_attractor_x_w_h106.pdf"}


@dataclass(frozen=True)
class Options(BaseOptions):
    """Settings of the orbit, the exponent estimate and the layout of Figure 7; the defaults draw the paper's figure."""
    style: str = "paper"
    design_width_pt: float = 444.6

    h: float = 1.06e-6
    start: tuple = PAPER_START_Z0  # (X1, X2, X3, W1, W2, W3) with W = 0
    one_minus_beta: str = "runtime"  # 1 - beta of the trajectory kernel: 'runtime' (1.0 - 0.98) or 'literal' (0.02)
    last_return: int = 300_000  # P return of the last plotted state
    window: int = 50_001  # P returns in the plotted window, ending at last_return
    stride: int = 1  # keep every stride-th return of the window
    qr_warm: int = 2048  # QR warm-up P returns
    qr_measure: int = 10_000  # QR measured P returns
    qr_blocks: int = 5  # QR blocks
    quick_last_return: int = 30_000  # last_return and window in quick mode
    quick_window: int = 10_001
    figsize: tuple = (10.6, 4.75)
    rc_overrides: tuple = (("axes.labelsize", 11), ("axes.titlesize", 11.5))  # rcParams added to the 'sans_10p5' preset
    colour: str = "#1261A0"
    marker_size: float = 0.55
    alpha: float = 0.28
    pad_fraction: float = 0.045  # axis padding as a fraction of the data span
    span_floor: float = 1e-14  # smallest data span used for limits and box aspect
    view: tuple = (23.0, -54.0)  # elevation, azimuth of both 3-D panels
    title_pad: float = 8.0  # in points
    label_pad: float = 7.0  # axis label pad; the X1 label of panel (a) gets 5 pt more
    tick_pad: float = 1.5  # tick pad; the z tick labels get 2.5 pt more
    tick_labelsize: float = 9.0
    max_ticks: int = 4  # MaxNLocator bins of the thinned axes
    w3_label_xy: tuple = (1.16, 0.58)  # axes-fraction position of the W3 label
    w3_fontsize: float = 11.0
    pane_edge: tuple = (1.0, 1.0, 1.0, 0.0)  # RGBA edge colour of the 3-D panes (invisible)
    subplots_adjust: tuple = (0.03, 0.95, 0.93, 0.08, 0.08)  # left, right, top, bottom, wspace
    dpi: int = 320  # raster resolution of the scatter layers

    def __post_init__(self):
        """Check the start state, the choice of 1 - beta and that the plotted window fits before the last return."""
        super().__post_init__()
        require(len(self.start) == 6, "rmsprop_dynamics:fig07:BadStart", "start must have 6 entries")
        require(self.one_minus_beta in ("runtime", "literal"), "rmsprop_dynamics:fig07:BadOneMinusBeta",
                f"one_minus_beta={self.one_minus_beta!r}")
        for last, window in ((self.last_return, self.window), (self.quick_last_return, self.quick_window)):
            require(self.stride <= window <= last and window % self.stride == 0, "rmsprop_dynamics:fig07:BadWindow",
                    f"need stride <= window <= last_return and window divisible by stride "
                    f"(window={window}, last_return={last}, stride={self.stride})")


def sample_returns(last_return, window, stride):
    """Return the numbers of the P returns at which the kernel samples the orbit, as an int64 array.

    They are last_return - window + (s + 1) stride for s = 0..window//stride - 1, so the last is ``last_return``.
    """
    return last_return - window + stride * np.arange(1, window // stride + 1, dtype=np.int64)


def run(options=None):
    """Compute the orbit at h = 1.06e-6, draw Figure 7 and check that the plotted states are finite.

    Saves the sampled states of the P-orbit, the leading rate per P return in each QR block and a
    JSON summary with the rate per step of G (half the block mean). A full run compares the arrays
    with their saved hashes.
    """
    options = options or Options()
    ctx = ScriptContext(__file__, SCRIPT_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = model_spec(model, options.one_minus_beta)
    last_return, window = ((options.quick_last_return, options.quick_window) if options.quick
                           else (options.last_return, options.window))

    trajectory = TrajectoryWindowOptions(checkpoints=(last_return,), window=window, stride=options.stride,
                                         qr_warm=options.qr_warm, qr_measure=options.qr_measure,
                                         qr_blocks=options.qr_blocks, beta=spec.beta, one_minus_beta=spec.q,
                                         epsilon=spec.epsilon)
    result = trajectory_windows(np.array(options.start)[None], np.array([options.h]), model.a, trajectory,
                                threads=options.workers)
    states = np.array(result.samples[0, 0])
    rates_per_p = np.array(result.ftle_blocks[0, 0, :, 0])
    terminal = np.array(result.ends[0, 0])
    returns = sample_returns(last_return, window, options.stride)
    first_return = int(returns[0])
    leading_per_g = float(np.mean(rates_per_p) / 2)
    ctx.save_npz("h106_orbit.npz", h=np.float64(options.h), start=np.array(options.start, dtype=float),
                 P_return=returns, states=states, rates_per_P=rates_per_p, terminal_state=terminal)
    ctx.save_json("h106_summary.json", dict(
        h_hex=float(options.h).hex(), first_P_return=first_return, last_P_return=last_return,
        leading_block_rates_per_P=rates_per_p.tolist(), leading_mean_per_P=float(np.mean(rates_per_p)),
        leading_mean_per_G=leading_per_g, qr_measured_P_returns=options.qr_measure,
        time_unit="rates per P return unless labelled per G"))
    _plot(ctx, options, states)
    check_paper_arrays(ctx, "h106_orbit.npz")
    ctx.check(check_true("Plotted states finite", np.isfinite(states).all(), "Figure 7"))
    ctx.note(start=list(options.start), first_P_return=first_return, last_P_return=last_return)
    return ctx.finish(model_binding(spec, model))


def _limits(ax, points, pad_fraction, span_floor):
    """Set the limits and the box aspect of a 3-D axes to the data ``points`` (n, 3).

    Each axis gets padding of ``pad_fraction`` times its data span, and spans below ``span_floor`` are
    replaced by it.
    """
    lo, hi = points.min(axis=0), points.max(axis=0)
    span = np.maximum(hi - lo, span_floor)
    pad = pad_fraction * span
    ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
    ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
    ax.set_zlim(lo[2] - pad[2], hi[2] + pad[2])
    ax.set_box_aspect(span / span.max())


def _plot(ctx, options, states):
    """Draw Figure 7: the sampled states in the X1-X2-X3 (a) and W1-W2-W3 (b) projections."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    apply_style("sans_10p5", options.style, **dict(options.rc_overrides))
    fig = plt.figure(figsize=options.figsize, facecolor="white")
    axes = [fig.add_subplot(1, 2, j + 1, projection="3d") for j in range(2)]
    for j, (ax, dims) in enumerate(zip(axes, ((0, 1, 2), (3, 4, 5)))):
        points = states[:, dims]
        ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=options.marker_size, c=options.colour,
                   alpha=options.alpha, linewidths=0, rasterized=True, depthshade=False)
        _limits(ax, points, options.pad_fraction, options.span_floor)
        prefix = "X" if j == 0 else "W"
        ax.set_title(f"({chr(97 + j)}) ${prefix}_1$-${prefix}_2$-${prefix}_3$", pad=options.title_pad)
        x_label_pad = options.label_pad + 5.0 if j == 0 else options.label_pad
        ax.set_xlabel(f"${prefix}_1$", labelpad=x_label_pad)
        ax.set_ylabel(f"${prefix}_2$", labelpad=options.label_pad)
        if j == 0:
            ax.set_zlabel(f"${prefix}_3$", labelpad=options.label_pad)
        else:
            ax.set_zlabel("")
            ax.text2D(options.w3_label_xy[0], options.w3_label_xy[1], r"$W_3$", transform=ax.transAxes,
                      rotation=90, va="center", ha="center", fontsize=options.w3_fontsize)
        ax.view_init(elev=options.view[0], azim=options.view[1])
        ax.set_proj_type("ortho")
        ax.grid(False)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.fill = False
            axis.pane.set_edgecolor(options.pane_edge)
        ax.tick_params(pad=options.tick_pad, labelsize=options.tick_labelsize)
        ax.zaxis.set_tick_params(pad=options.tick_pad + 2.5)
    axes[0].yaxis.set_major_locator(MaxNLocator(nbins=options.max_ticks))
    axes[1].xaxis.set_major_locator(MaxNLocator(nbins=options.max_ticks))
    axes[1].yaxis.set_major_locator(MaxNLocator(nbins=options.max_ticks))
    left, right, top, bottom, wspace = options.subplots_adjust
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom, wspace=wspace)
    ctx.save_figure(fig, "chaotic_attractor_x_w_h106.pdf", dpi=options.dpi, bbox_inches="tight",
                    facecolor="white")
