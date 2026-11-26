"""Figure 3: sequential bifurcation diagram and full-state FTLE strip for A_sym (Section 7).

Paper
-----
main.tex, label ``fig:rmsprop-master-bifurcation-diagram``, asset
``Bif-Analysis-Images/rmsprop_bifurcation_ftle.pdf``. Section SM3.4 gives the
settings. The upper panel carries a single state through 9,000 increasing
learning rates, each with 50,000 discarded G steps and 150 plotted X_1 values;
the middle panel is the leading full-state exponent per G step; the bottom
panels enlarge h in [0.9, 1.4]e-6 and [1.8, 2.0]e-6; the dashed line marks h_*.

Computation
-----------
(a, c, d) ``kernels.sweeps.master_sweep`` over the frozen 9,000-point grid
(inputs/frozen/master_sweep/master_sweep_h.npy) with jitter
1e-8 (U - 0.5), U = default_rng(20260928).random((9000, 3)). The state starts
at X = 1e-8 (1, 1, 1), W = 0 and is carried through the rows. Per row
X += jitter, then 50,150 steps of

    g = A X,  W = sqrt(0.98 W*W + 0.02 g*g),  X = X - g/(W + 1e-7/h)

(1-beta = the literal 0.02 of the C++ source, ``sweep.one_minus_beta``),
recording X_1 for the last 150 steps. Before every row after the first,
W = fmax(W, 1e-8); the first row has no memory floor. A non-finite state
raises rmsprop_dynamics:sweeps:NonFiniteSweep (the C++ program exits with
status 6).
(b) The long-protocol curve of the upstream ``figSM01_lyapunov_protocols`` on
h = unique(linspace(0.1e-6, 3e-6, 320) U 16 event values), from
X = (0.3, 0.4, -0.3), W = 0: 1.6e7 P discarded, 10^4 P warm-up, 10^7 P
measured in ten blocks, reported per G step. No class markers are drawn.

Checks
------
Panel (b) must use the 336 rates of ``Options.ftle_grid`` and the carried
sweep must hold 150 values of X_1 per row. The full run compares h and x1 of
data/master_sweep.npz bit for bit with the zero-memory manuscript run of
2026-11-18 (``diagnostics.zero_memory_checks``), and the plotted rates of
panel (b) bit for bit with the saved 10^7-iteration runs
(``diagnostics.long_window_checks``; lyapunov_10m_2026-11-23 draw_master()).
Evidence: REPRODUCIBLE_FLOATING_POINT.

Inputs
------
inputs/frozen/model/exact_model.json (A_sym);
inputs/frozen/master_sweep/master_sweep_h.npy (the 9,000 learning rates);
outputs/figSM01_lyapunov_protocols/data/protocols.npz (panel b).

Outputs
-------
data/A_sym_master_sweep_input.bin  reconstructed input table (legacy layout)
data/master_sweep.npz              h, x1 (9000,150), final_state
figures/rmsprop_bifurcation_ftle.pdf

Legacy source
-------------
RMSProp-Dynamics/investigations/symmetric_routes_to_chaos_2026-09-27/code/
asym_master_sweep.cpp and plot_asym_master.py.
"""

from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np

from rmsprop_dynamics.constants import H_STAR_OUTSIDE, PAPER_START_Z0
from rmsprop_dynamics.diagnostics.long_window_checks import check_long_window_values
from rmsprop_dynamics.diagnostics.zero_memory_checks import check_paper_arrays
from rmsprop_dynamics.ensemble.batch_ftle import BatchFTLEOptions
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.kernels.sweeps import MasterSweepOptions, master_sweep, master_sweep_input_table
from rmsprop_dynamics.model.spec import RMSPropMapSpec, load_exact_model
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import check_equal, check_true
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "fig03_master_bifurcation"
TITLE = "Figure 3: sequential bifurcation diagram and FTLE strip"
# Files this script reads (saved inputs, and outputs of other scripts) and writes.
INPUTS = (
    "inputs/frozen/checksums/array_hashes_nonsurvey.json",
    "inputs/frozen/checksums/array_hashes_zero_memory.json",
    "inputs/frozen/master_sweep/master_sweep_h.npy",
    "inputs/frozen/model/exact_model.json",
    "outputs/figSM01_lyapunov_protocols/data/protocols.npz",
)
OUTPUTS = (
    "outputs/fig03_master_bifurcation/data/A_sym_master_sweep_input.bin",
    "outputs/fig03_master_bifurcation/data/master_sweep.npz",
    "outputs/fig03_master_bifurcation/figures/rmsprop_bifurcation_ftle.pdf",
)
PAPER_FIGURES = {"rmsprop_bifurcation_ftle.pdf": "Bif-Analysis-Images/rmsprop_bifurcation_ftle.pdf"}

FTLE_EVENTS = (2e-7 / 1.18, 5.5222245969e-7, 9.57756775e-7, 9.9246010318e-7, 1.0464e-6, 1.0491e-6, 1.05147235e-6,
               1.05169625e-6, 1.05287827e-6, 1.05356624e-6, 1.13502593e-6, 1.8169423874228e-6,
               1.8856622670608117e-6, 1.90161330e-6, 1.93e-6, 2.81624e-6)


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the Figure 3 workflow (defaults = the manuscript figure).

    Fields
    ------
    style, design_width_pt  'paper', 468.0 (the printed width; see plotting.paper)
    sweep               MasterSweepOptions (50,000 + 150 steps, X_0 = 1e-8, W floor 1e-8;
                        1-beta = sweep.one_minus_beta, the literal 0.02 of asym_master_sweep.cpp);
                        run() starts the first row from W_0 = 0 without the floor
    jitter_seed         PCG64 seed of the per-row jitter (20260928)
    jitter_amplitude    jitter = amplitude (U - 0.5) (1e-8)
    ftle_linspace       (start, stop, count) of the uniform part of the panel (b) grid (0.1e-6, 3e-6, 320)
    ftle_events         learning rates added to the panel (b) grid (16 event values, FTLE_EVENTS)
    ftle                BatchFTLEOptions whose map constants (beta 0.98, 1-beta 1.0-0.98 at run time,
                        eps 1e-7) are recorded for panel (b) in the receipt
    quick_rows          sweep rows (a prefix of the full sweep) in quick mode (400)
    figsize             (6.75, 5.0)
    rc_overrides        rcParams added to the 'serif_dejavu_8' preset (label and title size 8,
                        tick labels 7.5)
    height_ratios       (2.25, 0.9, 1.55); grid_spacing (hspace, wspace) = (0.34, 0.17)
    cloud_style         (colour, size, alpha) of the top cloud ('#145a87', 0.08, 0.27)
    zoom_style          (size, alpha) of the zoom clouds (0.1, 0.30)
    ftle_line           (colour, width) ('#155e9a', 0.9)
    guide_colour        colour of the h_* and zero lines ('#777777')
    guide_widths        (h_* line width, zero line width) = (0.7, 0.6)
    xlim                (0, 3) in units of 1e-6
    zooms               ((0.9, 1.4, '(c) ...'), (1.8, 2.0, '(d) ...'))
    h_star              h_* = 2e-7/1.18 (constants.H_STAR_OUTSIDE)
    subplots_adjust     (left, right, top, bottom) = (.085, .985, .96, .09)
    dpi                 350
    """
    style: str = "paper"
    design_width_pt: float = 468.0

    sweep: MasterSweepOptions = MasterSweepOptions()
    jitter_seed: int = 20260928
    jitter_amplitude: float = 1e-8
    ftle_linspace: tuple = (0.10e-6, 3e-6, 320)
    ftle_events: tuple = FTLE_EVENTS
    ftle: BatchFTLEOptions = BatchFTLEOptions()
    quick_rows: int = 400
    figsize: tuple = (6.75, 5.0)
    rc_overrides: tuple = (("axes.labelsize", 8), ("axes.titlesize", 8), ("xtick.labelsize", 7.5),
                           ("ytick.labelsize", 7.5))
    height_ratios: tuple = (2.25, 0.9, 1.55)
    grid_spacing: tuple = (0.34, 0.17)
    cloud_style: tuple = ("#145a87", 0.08, 0.27)
    zoom_style: tuple = (0.1, 0.30)
    ftle_line: tuple = ("#155e9a", 0.9)
    guide_colour: str = "#777777"
    guide_widths: tuple = (0.7, 0.6)
    xlim: tuple = (0.0, 3.0)
    zooms: tuple = ((0.9, 1.4, r"(c) $h\in[0.9,1.4]$"), (1.8, 2.0, r"(d) $h\in[1.8,2.0]$"))
    h_star: float = H_STAR_OUTSIDE
    subplots_adjust: tuple = (0.085, 0.985, 0.96, 0.09)
    dpi: int = 350

    def __post_init__(self):
        super().__post_init__()
        require(self.quick_rows >= 1 and len(self.zooms) == 2,
                "rmsprop_dynamics:fig03:BadOptions", "quick_rows >= 1 and two zoom panels")

    def ftle_grid(self):
        """The 336 learning rates of panel (b).

        Inputs
        ------
        None (uses ftle_linspace and ftle_events).

        Outputs
        -------
        (n,) float64 np.unique(np.r_[np.linspace(*ftle_linspace), ftle_events]).
        """
        start, stop, count = self.ftle_linspace
        return np.unique(np.r_[np.linspace(start, stop, int(count)), np.asarray(self.ftle_events, dtype=float)])


def run(options=None):
    """Run the carried sweep, draw Figure 3 with the upstream exponent curve and verify them."""
    options = options or Options()
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec_sweep = RMSPropMapSpec(a=model.a, beta=options.sweep.beta, one_minus_beta=options.sweep.one_minus_beta,
                                epsilon=options.sweep.epsilon, label="A_sym (master sweep)")
    spec_ftle = RMSPropMapSpec(a=model.a, beta=options.ftle.beta, one_minus_beta=options.ftle.one_minus_beta,
                               epsilon=options.ftle.epsilon, label="A_sym (FTLE strip)")
    ref = ctx.reference()

    # --- (a, c, d) carried sweep ---------------------------------------
    h_path = ctx.frozen("master_sweep/master_sweep_h.npy", ref["frozen_h_grid_sha256"]["sha256"])
    h_grid = np.load(h_path)
    table = master_sweep_input_table(h_grid, options.jitter_seed, options.jitter_amplitude)
    table_bytes = np.ascontiguousarray(table, dtype="<f8").tobytes()
    ctx.save_bytes("A_sym_master_sweep_input.bin", table_bytes)
    rows = min(options.quick_rows, len(table)) if options.quick else len(table)
    first = master_sweep(table[:1], model.a, replace(options.sweep, start_w=PAPER_START_Z0[3:], w_floor=0.))
    if rows > 1:
        rest = master_sweep(table[1:rows], model.a,
                            replace(options.sweep, start_x=tuple(first.final_state[:3]),
                                    start_w=tuple(first.final_state[3:])))
        sweep = replace(rest, h=np.r_[first.h, rest.h], x1=np.vstack((first.x1, rest.x1)))
    else:
        sweep = first
    ctx.save_npz("master_sweep.npz", h=sweep.h, x1=sweep.x1, final_state=sweep.final_state)

    # --- (b) upstream long-protocol curve ------------------------------
    with np.load(ctx.input("outputs/figSM01_lyapunov_protocols/data/protocols.npz")) as protocols:
        plot_h = protocols["h"]
        plot_rates = SimpleNamespace(largest_le=protocols["long"], block_min_le=protocols["block_min"])
    ctx.check(check_true("Figure 3(b) protocol grid", np.array_equal(plot_h, options.ftle_grid()),
                         "Figure 3 and Figure SM1"),
              check_equal("Carried-sweep shape", list(sweep.x1.shape), [rows, 150], "Figure 3"))
    check_paper_arrays(ctx, "master_sweep.npz")
    check_long_window_values(ctx, "Figure 3(b) plotted rates", dict(h=plot_h, long=plot_rates.largest_le,
                                                                 block_min=plot_rates.block_min_le))
    _plot(ctx, options, sweep, plot_h, plot_rates)
    ctx.note(sweep_rows=rows, first_memory=list(PAPER_START_Z0[3:]))
    return ctx.finish(model_binding([spec_sweep, spec_ftle], model))


def _plot(ctx, options, sweep, ftle_h, ftle):
    import matplotlib.pyplot as plt
    apply_style("serif_dejavu_8", options.style, **dict(options.rc_overrides))
    hp = np.repeat(sweep.h * 1e6, sweep.x1.shape[1])
    x = sweep.x1.ravel()
    fig = plt.figure(figsize=options.figsize, facecolor="white")
    grid = fig.add_gridspec(3, 2, height_ratios=list(options.height_ratios), hspace=options.grid_spacing[0],
                            wspace=options.grid_spacing[1])
    ax = fig.add_subplot(grid[0, :])
    le = fig.add_subplot(grid[1, :], sharex=ax)
    a = fig.add_subplot(grid[2, 0])
    b = fig.add_subplot(grid[2, 1], sharey=a)
    colour, size, alpha = options.cloud_style
    guide_width, zero_width = options.guide_widths
    ax.scatter(hp, x, s=size, c=colour, alpha=alpha, lw=0, rasterized=True)
    ax.set(xlim=options.xlim, ylabel=r"$X_1$")
    ax.set_title("(a) Bifurcation diagram", loc="left")
    ax.axvline(options.h_star * 1e6, color=options.guide_colour, lw=guide_width, ls="--")
    ax.tick_params(labelbottom=False)
    hh = ftle_h * 1e6
    line_colour, line_width = options.ftle_line
    le.plot(hh, ftle.largest_le, color=line_colour, lw=line_width)
    le.axhline(0, color=options.guide_colour, lw=zero_width)
    le.axvline(options.h_star * 1e6, color=options.guide_colour, lw=guide_width, ls="--")
    le.set(xlim=options.xlim, ylabel=r"FTLE per $G$")
    le.set_title("(b) Leading full-state exponent", loc="left")
    zoom_size, zoom_alpha = options.zoom_style
    for panel, (lo, hi, label) in zip((a, b), options.zooms):
        sel = (hp >= lo) & (hp <= hi)
        panel.scatter(hp[sel], x[sel], s=zoom_size, c=colour, alpha=zoom_alpha, lw=0, rasterized=True)
        panel.set_xlim(lo, hi)
        panel.set_xlabel(r"$h\;(10^{-6})$")
        panel.set_title(label, loc="left")
    a.set_ylabel(r"$X_1$")
    b.tick_params(labelleft=False)
    left, right, top, bottom = options.subplots_adjust
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom)
    ctx.save_figure(fig, "rmsprop_bifurcation_ftle.pdf", dpi=options.dpi)
