"""Figure 8: the q = 3, 6, 12, 24 numerical circle-doubling sequence near h = 1.95e-6.

Paper
-----
main.tex, Section 7.3, label ``fig:second-locking-cascade``, asset
``Second-crossing/q3_doubling_cascade.pdf``. Panels at
h = 1.950, 1.953, 1.960, 1.96150 times 1e-6 in reading order (Table SM7);
insets enlarge the boxed regions. Section SM3.4 gives the start,
500,000 discarded P returns and 262,144 plotted returns.

Computation
-----------
For each h, one P-orbit (P = G o G) of the epsilon-outside map with
A = A_sym, beta = 0.98, 1-beta = 1.0-0.98 (run time, the legacy kernel's
choice; Options.one_minus_beta), eps = 1e-7 from X = (0.3, 0.4, -0.3),
W = 0 (``kernels.trajectories``). The P returns 500,001..762,144 are sampled,
and the figure draws, in the X1-X2 projection, the state one G step after
each sampled return (``kernels.sweeps.odd_parity_states`` with the constants
of the trajectory). Each panel has an inset on the box
[1.0, 1.11] x [-0.72, -0.54]. The labels q = 3, 6, 12, 24 are the visible
layer counts reported by the paper; they are not computed here.

Checks
------
The full run compares h, z0, odd and returns of data/q3_odd_orbits.npz bit
for bit with the content hashes of the zero-memory manuscript run of
2026-11-18 (``diagnostics.zero_memory_checks``). Evidence:
REPRODUCIBLE_FLOATING_POINT; these finite trajectories do not establish a
bifurcation.

Inputs
------
inputs/frozen/model/exact_model.json (A_sym).

Outputs
-------
data/q3_doubling_orbits.npz   h, q, starts, points (4, 262144, 6), terminal_states (4, 6)
data/q3_odd_orbits.npz        h, z0, odd (4, 262144, 6), returns
figures/second_doubling_cascade.pdf

Legacy source
-------------
RMSProp-Dynamics/investigations/symmetric_routes_to_chaos_2026-09-27/code/
plot_q3_doubling_A_sym.py.
"""

from dataclasses import dataclass

import numpy as np

from rmsprop_dynamics.constants import PAPER_START_Z0
from rmsprop_dynamics.diagnostics.zero_memory_checks import check_paper_arrays
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.kernels.sweeps import odd_parity_states
from rmsprop_dynamics.kernels.trajectories import TrajectoryWindowOptions, trajectory_windows
from rmsprop_dynamics.model.spec import a_sym_spec, load_exact_model
from rmsprop_dynamics.plotting.paper_rmsprop import pin_page
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "fig08_second_doubling_cascade"
TITLE = "Figure 8: q = 3, 6, 12, 24 circle-doubling sequence near h = 1.95e-6"
# Files this script reads (saved inputs, and outputs of other scripts) and writes.
INPUTS = (
    "inputs/frozen/checksums/array_hashes_zero_memory.json",
    "inputs/frozen/model/exact_model.json",
)
OUTPUTS = (
    "outputs/fig08_second_doubling_cascade/data/q3_doubling_orbits.npz",
    "outputs/fig08_second_doubling_cascade/data/q3_odd_orbits.npz",
    "outputs/fig08_second_doubling_cascade/figures/second_doubling_cascade.pdf",
)
PAPER_FIGURES = {"second_doubling_cascade.pdf": "Second-crossing/q3_doubling_cascade.pdf"}


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the Figure 8 workflow (defaults = the manuscript figure).

    The layout is that of reports/figure_fixes_2026-11-18/fig8/replot_fig8.py,
    drawn at its printed size 0.95 x 6.151 in = 420.7284 pt with 9 pt text.

    Fields
    ------
    style, design_width_pt  'paper', 420.7284 (the printed width; see plotting.paper)
    h             learning rates, reading order (1.950, 1.953, 1.960, 1.96150) x 1e-6
    q             layer-count labels shown in the titles (3, 6, 12, 24)
    start         initial state (PAPER_START_Z0, W = 0)
    one_minus_beta 1-beta of the trajectory kernel: 'runtime' (1.0-0.98, legacy kernel.cpp) or 'literal'
    last_return   P return of the last plotted state (762,144 = 500,000 + 262,144)
    window        P returns covered by the plotted window, ending at last_return (262,144)
    stride        keep every stride-th return of the window (1)
    quick_last_return, quick_window   the same two quantities in quick mode (40,000, 16,384)
    rc_overrides  rcParams added to the 'serif_9' preset (('axes.labelsize', 9), ('axes.titlesize', 9))
    colours       panel colours ('#00689D', '#B74600', '#007853', '#63458F')
    xlim, ylim    main-panel limits ((-1.05, 1.15), (-1.29, 0.09))
    inset_box     (x0, y0, width, height) of the magnified box (1.0, -0.72, 0.11, 0.18)
    inset_axes    inset position in axes fractions (0.035, 0.035, 0.36, 0.43)
    marker_sizes  (main, inset) scatter sizes (0.085, 0.12)
    alpha         1.0
    box_edge      (colour, width) of the magnified-box outline ('.2', 0.85)
    inset_spine   (colour, width) of the inset frame ('.2', 0.8)
    figsize, dpi  (5.84345, 3.55), 500
    subplots_adjust (left, right, bottom, top, wspace, hspace) = (.088, .995, .105, .945, .06, .17)
    shared_axes   share X_1 and X_2 between panels; only the bottom row has X_1 labels and
                  tick labels and only the left column X_2 ones (True)
    ticks         (X_1 ticks, X_2 ticks), or None for Matplotlib's ticks ((-1, 0, 1), (-1.2, -0.6, 0))
    tick_pad, title_pad  tick-label and title padding in pt, or None for the defaults (2.0, 3.0)
    inset_box_points_only  the inset draws only the states inside the magnified box (True)
    fixed_page    with style='paper', save the whole canvas uncropped (plotting.paper_rmsprop.pin_page)
                  at dpi, instead of the tight bounding box (True)
    """
    style: str = "paper"
    design_width_pt: float = 420.7284

    h: tuple = (1.950e-6, 1.953e-6, 1.960e-6, 1.96150e-6)
    q: tuple = (3, 6, 12, 24)
    start: tuple = PAPER_START_Z0
    one_minus_beta: str = "runtime"
    last_return: int = 762_144
    window: int = 262_144
    stride: int = 1
    quick_last_return: int = 40_000
    quick_window: int = 16_384
    rc_overrides: tuple = (("axes.labelsize", 9), ("axes.titlesize", 9))
    colours: tuple = ("#00689D", "#B74600", "#007853", "#63458F")
    xlim: tuple = (-1.05, 1.15)
    ylim: tuple = (-1.29, 0.09)
    inset_box: tuple = (1.0, -0.72, 0.11, 0.18)
    inset_axes: tuple = (0.035, 0.035, 0.36, 0.43)
    marker_sizes: tuple = (0.085, 0.12)
    alpha: float = 1.0
    box_edge: tuple = (".2", 0.85)
    inset_spine: tuple = (".2", 0.8)
    figsize: tuple = (5.84345, 3.55)
    dpi: int = 500
    subplots_adjust: tuple = (0.088, 0.995, 0.105, 0.945, 0.06, 0.17)
    shared_axes: bool = True
    ticks: object = ((-1.0, 0.0, 1.0), (-1.2, -0.6, 0.0))
    tick_pad: object = 2.0
    title_pad: object = 3.0
    inset_box_points_only: bool = True
    fixed_page: bool = True

    def __post_init__(self):
        super().__post_init__()
        require(self.ticks is None or len(self.ticks) == 2, "rmsprop_dynamics:figS03:BadTicks",
                "ticks must be None or (X_1 ticks, X_2 ticks)")
        require(len(self.h) == len(self.q) == len(self.colours) == 4, "rmsprop_dynamics:figS03:BadPanels",
                "h, q and colours must have four entries (2 x 2 panels)")
        require(self.one_minus_beta in ("runtime", "literal"), "rmsprop_dynamics:figS03:BadOneMinusBeta",
                f"one_minus_beta={self.one_minus_beta!r}")
        for last, window in ((self.last_return, self.window), (self.quick_last_return, self.quick_window)):
            require(self.stride <= window <= last and window % self.stride == 0, "rmsprop_dynamics:figS03:BadWindow",
                    f"need stride <= window <= last_return, window divisible by stride ({window}, {last})")


def run(options=None):
    """Compute the four orbits and their odd-parity states, draw Figure 8 and verify them."""
    options = options or Options()
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = a_sym_spec(model, options.one_minus_beta)
    last_return, window = ((options.quick_last_return, options.quick_window) if options.quick
                           else (options.last_return, options.window))
    h = np.array(options.h, dtype=float)
    starts = np.tile(np.array(options.start), (len(h), 1))
    trajectory = TrajectoryWindowOptions(checkpoints=(last_return,), window=window,
                                         stride=options.stride, beta=spec.beta, one_minus_beta=spec.q,
                                         epsilon=spec.epsilon)
    result = trajectory_windows(starts, h, model.a, trajectory, threads=options.workers)
    points = np.array(result.samples[:, 0])
    terminal = np.array(result.ends[:, 0])
    ctx.save_npz("q3_doubling_orbits.npz", h=h, q=np.array(options.q), starts=starts, points=points,
                 terminal_states=terminal)
    odd = odd_parity_states(points, h, model.a, spec.beta, spec.q, spec.epsilon)
    returns = last_return - window + options.stride * np.arange(1, odd.shape[1] + 1)
    ctx.save_npz("q3_odd_orbits.npz", h=h, z0=options.start, odd=odd, returns=returns)
    check_paper_arrays(ctx, "q3_odd_orbits.npz")
    _plot(ctx, options, odd)
    return ctx.finish(model_binding(spec, model))


def _plot(ctx, options, points):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    apply_style("serif_9", options.style, **dict(options.rc_overrides))
    fig, axes = plt.subplots(2, 2, figsize=options.figsize, sharex=options.shared_axes,
                             sharey=options.shared_axes)
    box = options.inset_box
    main_size, inset_size = options.marker_sizes
    for k, (ax, h, q, colour, orbit) in enumerate(zip(axes.flat, options.h, options.q, options.colours, points)):
        ax.scatter(orbit[:, 0], orbit[:, 1], s=main_size, alpha=options.alpha, color=colour, edgecolors="none",
                   rasterized=True)
        ax.set_xlim(*options.xlim)
        ax.set_ylim(*options.ylim)
        if not options.shared_axes or k >= 2:
            ax.set_xlabel(r"$X_1$")
        if not options.shared_axes or k % 2 == 0:
            ax.set_ylabel(r"$X_2$")
        title_kw = {} if options.title_pad is None else dict(pad=options.title_pad)
        ax.set_title(rf"$q={q},\quad h={h / 1e-6:g}\times10^{{-6}}$", **title_kw)
        if options.ticks is not None:
            ax.set_xticks(list(options.ticks[0]))
            ax.set_yticks(list(options.ticks[1]))
        if options.tick_pad is not None:
            ax.tick_params(pad=options.tick_pad)
        ax.add_patch(Rectangle((box[0], box[1]), box[2], box[3], fill=False, ec=options.box_edge[0],
                               lw=options.box_edge[1]))
        inset = ax.inset_axes(list(options.inset_axes))
        shown = orbit
        if options.inset_box_points_only:
            inside = ((orbit[:, 0] >= box[0]) & (orbit[:, 0] <= box[0] + box[2])
                      & (orbit[:, 1] >= box[1]) & (orbit[:, 1] <= box[1] + box[3]))
            shown = orbit[inside]
        inset.scatter(shown[:, 0], shown[:, 1], s=inset_size, alpha=options.alpha, color=colour,
                      edgecolors="none", rasterized=True)
        inset.set_xlim(box[0], box[0] + box[2])
        inset.set_ylim(box[1], box[1] + box[3])
        inset.set_xticks([])
        inset.set_yticks([])
        for spine in inset.spines.values():
            spine.set_color(options.inset_spine[0])
            spine.set_linewidth(options.inset_spine[1])
    left, right, bottom, top, wspace, hspace = options.subplots_adjust
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top, wspace=wspace, hspace=hspace)
    typography = pin_page(fig, dpi=options.dpi) if options.fixed_page else None
    ctx.save_figure(fig, "second_doubling_cascade.pdf", paper_typography=typography, dpi=options.dpi)
