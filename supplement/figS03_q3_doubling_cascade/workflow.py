"""Figure S3: the q = 3, 6, 12, 24 numerical circle-doubling sequence near h = 1.95e-6.

Paper
-----
supplemetary.tex, label ``fig:supp-second-locking-cascade``, asset
``Second-crossing/q3_doubling_cascade.pdf``. Caption: h = 1.950, 1.953,
1.960, 1.96150 times 1e-6 in reading order; canonical start; 500,000
discarded P returns and 262,144 plotted returns; insets resolve the layer
splitting.

Computation
-----------
For each h, one P-orbit (P = G o G) of the epsilon-outside map with
A = A_sym, beta = 0.98, 1-beta = 1.0-0.98 (run time, the legacy kernel's
choice; Options.one_minus_beta), eps = 1e-7 from the
canonical start X = (0.3, 0.4, -0.3), W = (0.2, 0.2, 0.2)
(``kernels.trajectories``). The states after P returns 500,001..762,144 are
drawn in the X1-X2 projection; each panel has an inset on the box
[1.0, 1.11] x [-0.72, -0.54]. The labels q = 3, 6, 12, 24 are the visible
layer counts reported by the paper; they are not computed here.

Inputs
------
inputs/frozen/model/exact_model.json (A_sym).

Outputs
-------
data/q3_doubling_orbits.npz   h, q, starts, points (4, 262144, 6), terminal_states (4, 6)
figures/q3_doubling_cascade.pdf

Legacy source
-------------
RMSProp-Dynamics/investigations/symmetric_routes_to_chaos_2026-09-27/code/
plot_q3_doubling_A_sym.py. The orbits are reproduced bit for bit.
"""

from dataclasses import dataclass

import numpy as np

from rmsprop_supp.constants import START_Z0
from rmsprop_supp.errors import require
from rmsprop_supp.io.manifest import sha256_array
from rmsprop_supp.kernels.trajectories import TrajectoryWindowOptions, trajectory_windows
from rmsprop_supp.model.spec import a_sym_spec, load_exact_model
from rmsprop_supp.plotting.style import apply_style
from rmsprop_supp.verification import check_bitwise, check_equal
from rmsprop_supp.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "figS03_q3_doubling_cascade"
TITLE = "Figure S3: q = 3, 6, 12, 24 circle-doubling sequence near h = 1.95e-6"
REQUIRES = ()
PAPER_FIGURES = {"q3_doubling_cascade.pdf": "Second-crossing/q3_doubling_cascade.pdf"}


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the Figure S3 workflow (defaults = plot_q3_doubling_A_sym.py).

    Fields
    ------
    h             learning rates, reading order (1.950, 1.953, 1.960, 1.96150) x 1e-6
    q             layer-count labels shown in the titles (3, 6, 12, 24)
    start         initial state (canonical start)
    one_minus_beta 1-beta of the trajectory kernel: 'runtime' (1.0-0.98, legacy kernel.cpp) or 'literal'
    last_return   P return of the last plotted state (762,144 = 500,000 + 262,144)
    window        P returns covered by the plotted window, ending at last_return (262,144)
    stride        keep every stride-th return of the window (1)
    quick_last_return, quick_window   the same two quantities in quick mode (40,000, 16,384)
    rc_overrides  rcParams added to the 'serif_9' preset (('axes.labelsize', 9), ('axes.titlesize', 10))
    colours       panel colours ('#0072B2', '#D55E00', '#009E73', '#7E62A3')
    xlim, ylim    main-panel limits ((-1.05, 1.12), (-1.29, 0.09))
    inset_box     (x0, y0, width, height) of the magnified box (1.0, -0.72, 0.11, 0.18)
    inset_axes    inset position in axes fractions (0.05, 0.06, 0.37, 0.31)
    marker_sizes  (main, inset) scatter sizes (0.03, 0.04)
    alpha         0.9
    box_edge      (colour, width) of the magnified-box outline ('.4', 0.6)
    inset_spine   (colour, width) of the inset frame ('.3', 0.6)
    figsize, dpi  (6.8, 4.8), 300
    subplots_adjust (left, right, bottom, top, wspace, hspace) = (.09, .99, .10, .94, .28, .34)
    """

    h: tuple = (1.950e-6, 1.953e-6, 1.960e-6, 1.96150e-6)
    q: tuple = (3, 6, 12, 24)
    start: tuple = START_Z0
    one_minus_beta: str = "runtime"
    last_return: int = 762_144
    window: int = 262_144
    stride: int = 1
    quick_last_return: int = 40_000
    quick_window: int = 16_384
    rc_overrides: tuple = (("axes.labelsize", 9), ("axes.titlesize", 10))
    colours: tuple = ("#0072B2", "#D55E00", "#009E73", "#7E62A3")
    xlim: tuple = (-1.05, 1.12)
    ylim: tuple = (-1.29, 0.09)
    inset_box: tuple = (1.0, -0.72, 0.11, 0.18)
    inset_axes: tuple = (0.05, 0.06, 0.37, 0.31)
    marker_sizes: tuple = (0.03, 0.04)
    alpha: float = 0.9
    box_edge: tuple = (".4", 0.6)
    inset_spine: tuple = (".3", 0.6)
    figsize: tuple = (6.8, 4.8)
    dpi: int = 300
    subplots_adjust: tuple = (0.09, 0.99, 0.10, 0.94, 0.28, 0.34)

    def __post_init__(self):
        super().__post_init__()
        require(len(self.h) == len(self.q) == len(self.colours) == 4, "rmsprop_supp:figS03:BadPanels",
                "h, q and colours must have four entries (2 x 2 panels)")
        require(self.one_minus_beta in ("runtime", "literal"), "rmsprop_supp:figS03:BadOneMinusBeta",
                f"one_minus_beta={self.one_minus_beta!r}")
        for last, window in ((self.last_return, self.window), (self.quick_last_return, self.quick_window)):
            require(self.stride <= window <= last and window % self.stride == 0, "rmsprop_supp:figS03:BadWindow",
                    f"need stride <= window <= last_return, window divisible by stride ({window}, {last})")


def run(options=None):
    """Compute the four orbits, draw Figure S3 and verify them."""
    options = options or Options()
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options)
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
    _plot(ctx, options, points)

    ref = ctx.reference()
    cap, legacy, kernel = ref["caption"], ref["legacy_arrays"], ref["legacy_kernel"]
    ctx.check(check_equal("learning rates h", list(options.h), cap["h"], cap["source"]),
              check_equal("trajectory 1-beta = legacy kernel choice", spec.q, kernel["one_minus_beta"],
                          kernel["source"]),
              check_equal("layer labels q", list(options.q), cap["q"], cap["source"]),
              check_equal("h bit patterns", [float(v).hex() for v in h], ref["legacy_receipt"]["h_hex"],
                          ref["legacy_receipt"]["source"]))
    if not options.quick:
        ctx.check(check_equal("discarded P returns", last_return - window, cap["burn_P"], cap["source"]),
                  check_equal("plotted P returns", window // options.stride, cap["plotted_P"], cap["source"]),
                  check_bitwise("orbits (content sha256)", sha256_array(points), legacy["points"], legacy["source"]),
                  check_bitwise("terminal states (content sha256)", sha256_array(terminal),
                                legacy["terminal_states"], legacy["source"]))
    ctx.note(last_P_return=last_return, plotted_P_returns=window // options.stride)
    return ctx.finish(model_binding(spec, model))


def _plot(ctx, options, points):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    apply_style("serif_9", options.style, **dict(options.rc_overrides))
    fig, axes = plt.subplots(2, 2, figsize=options.figsize)
    box = options.inset_box
    main_size, inset_size = options.marker_sizes
    for ax, h, q, colour, orbit in zip(axes.flat, options.h, options.q, options.colours, points):
        ax.scatter(orbit[:, 0], orbit[:, 1], s=main_size, alpha=options.alpha, color=colour, edgecolors="none",
                   rasterized=True)
        ax.set_xlim(*options.xlim)
        ax.set_ylim(*options.ylim)
        ax.set_xlabel(r"$X_1$")
        ax.set_ylabel(r"$X_2$")
        ax.set_title(rf"$q={q},\quad h={h / 1e-6:g}\times10^{{-6}}$")
        ax.add_patch(Rectangle((box[0], box[1]), box[2], box[3], fill=False, ec=options.box_edge[0],
                               lw=options.box_edge[1]))
        inset = ax.inset_axes(list(options.inset_axes))
        inset.scatter(orbit[:, 0], orbit[:, 1], s=inset_size, alpha=options.alpha, color=colour,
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
    ctx.save_figure(fig, "q3_doubling_cascade.pdf", dpi=options.dpi)
