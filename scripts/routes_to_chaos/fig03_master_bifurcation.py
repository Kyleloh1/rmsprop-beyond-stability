"""Figure 3: carried bifurcation diagram and full-state FTLE strip of the map G (Section 7).

Panels (a, c, d) carry one state through the 9,000 saved learning rates (kernels.sweeps.master_sweep) from
X = 1e-8 (1, 1, 1), W = 0; each row adds a jitter 1e-8 (U - 0.5), U from default_rng(20260928), discards
50,000 G steps and plots X_1 over 150 more. The sweep uses the literal 1 - beta = 0.02, and every row after
the first starts from W = max(W, 1e-8). Panel (b) is the long-protocol exponent curve per G step of
figSM01_lyapunov_protocols on 336 learning rates; the dashed line marks h_*.
"""

from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np

from rmsprop_dynamics.constants import H_STAR_OUTSIDE, PAPER_START_Z0
from rmsprop_dynamics.diagnostics.long_window_checks import check_long_window_values
from rmsprop_dynamics.diagnostics.paper_array_checks import check_paper_arrays
from rmsprop_dynamics.ensemble.batch_ftle import BatchFTLEOptions
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.kernels.sweeps import MasterSweepOptions, master_sweep, master_sweep_input_table
from rmsprop_dynamics.model.spec import RMSPropMapSpec, load_exact_model
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import check_equal, check_true
from rmsprop_dynamics.context import BaseOptions, ScriptContext, model_binding

SCRIPT_ID = "fig03_master_bifurcation"
TITLE = "Figure 3: sequential bifurcation diagram and FTLE strip"
INPUTS = (
    "inputs/saved/checksums/array_hashes_nonsurvey.json",
    "inputs/saved/checksums/array_hashes_paper_runs.json",
    "inputs/saved/master_sweep/master_sweep_h.npy",
    "inputs/saved/model/exact_model.json",
    "outputs/figSM01_lyapunov_protocols/data/protocols.npz",
)
OUTPUTS = (
    "outputs/fig03_master_bifurcation/data/master_sweep_input.bin",
    "outputs/fig03_master_bifurcation/data/master_sweep.npz",
    "outputs/fig03_master_bifurcation/figures/rmsprop_bifurcation_ftle.pdf",
)
PAPER_FIGURES = {"rmsprop_bifurcation_ftle.pdf": "Bif-Analysis-Images/rmsprop_bifurcation_ftle.pdf"}

FTLE_EVENTS = (2e-7 / 1.18, 5.5222245969e-7, 9.57756775e-7, 9.9246010318e-7, 1.0464e-6, 1.0491e-6, 1.05147235e-6,
               1.05169625e-6, 1.05287827e-6, 1.05356624e-6, 1.13502593e-6, 1.8169423874228e-6,
               1.8856622670608117e-6, 1.90161330e-6, 1.93e-6, 2.81624e-6)


@dataclass(frozen=True)
class Options(BaseOptions):
    """Settings of the carried sweep, the grid of panel (b) and the layout; the defaults draw the paper's Figure 3."""
    style: str = "paper"
    design_width_pt: float = 468.0

    # 50,000 + 150 steps, X_0 = 1e-8, W floor 1e-8, literal 1 - beta; the first row has no floor
    sweep: MasterSweepOptions = MasterSweepOptions()
    jitter_seed: int = 20260928  # PCG64 seed of the per-row jitter
    jitter_amplitude: float = 1e-8  # jitter = amplitude (U - 0.5)
    ftle_linspace: tuple = (0.10e-6, 3e-6, 320)  # (start, stop, count) of the uniform part of the panel (b) grid
    ftle_events: tuple = FTLE_EVENTS  # learning rates added to the panel (b) grid
    ftle: BatchFTLEOptions = BatchFTLEOptions()  # map constants of panel (b), recorded in the receipt
    quick_rows: int = 400  # sweep rows (a prefix of the full sweep) in quick mode
    figsize: tuple = (6.75, 5.0)
    rc_overrides: tuple = (("axes.labelsize", 8), ("axes.titlesize", 8), ("xtick.labelsize", 7.5),
                           ("ytick.labelsize", 7.5))  # rcParams added to the 'serif_dejavu_8' preset
    height_ratios: tuple = (2.25, 0.9, 1.55)
    grid_spacing: tuple = (0.34, 0.17)  # (hspace, wspace)
    cloud_style: tuple = ("#145a87", 0.08, 0.27)  # (colour, size, alpha) of the top cloud
    zoom_style: tuple = (0.1, 0.30)  # (size, alpha) of the zoom clouds
    ftle_line: tuple = ("#155e9a", 0.9)  # (colour, width)
    guide_colour: str = "#777777"  # colour of the h_* and zero lines
    guide_widths: tuple = (0.7, 0.6)  # widths of the h_* and zero lines
    xlim: tuple = (0.0, 3.0)  # in units of 1e-6
    # (h_low, h_high, title) of panels (c), (d), in units of 1e-6
    zooms: tuple = ((0.9, 1.4, r"(c) $h\in[0.9,1.4]$"), (1.8, 2.0, r"(d) $h\in[1.8,2.0]$"))
    h_star: float = H_STAR_OUTSIDE  # h_* = 2e-7/1.18
    subplots_adjust: tuple = (0.085, 0.985, 0.96, 0.09)  # left, right, top, bottom
    dpi: int = 350

    def __post_init__(self):
        """Check that a quick run has at least one row and that there are two magnified panels."""
        super().__post_init__()
        require(self.quick_rows >= 1 and len(self.zooms) == 2,
                "rmsprop_dynamics:fig03:BadOptions", "quick_rows >= 1 and two zoom panels")

    def ftle_grid(self):
        """Return the 336 learning rates of panel (b): the uniform grid together with ``ftle_events``, sorted."""
        start, stop, count = self.ftle_linspace
        return np.unique(np.r_[np.linspace(start, stop, int(count)), np.asarray(self.ftle_events, dtype=float)])


def run(options=None):
    """Run the carried sweep of panels (a, c, d), read the exponents of panel (b), draw Figure 3 and run the checks.

    The sweep follows one state through the saved learning rates and keeps X_1 over 150 steps of G
    at each; a quick run uses the first ``quick_rows`` rates. Panel (b) takes the exponents per step of
    G from figSM01_lyapunov_protocols. In a full run the sweep and the exponents are compared with
    their saved hashes.
    """
    options = options or Options()
    ctx = ScriptContext(__file__, SCRIPT_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec_sweep = RMSPropMapSpec(a=model.a, beta=options.sweep.beta, one_minus_beta=options.sweep.one_minus_beta,
                                epsilon=options.sweep.epsilon, label="A (master sweep)")
    spec_ftle = RMSPropMapSpec(a=model.a, beta=options.ftle.beta, one_minus_beta=options.ftle.one_minus_beta,
                               epsilon=options.ftle.epsilon, label="A (FTLE strip)")
    ref = ctx.reference()

    # Panels (a, c, d): the carried sweep.
    h_path = ctx.saved("master_sweep/master_sweep_h.npy", ref["saved_h_grid_sha256"]["sha256"])
    h_grid = np.load(h_path)
    table = master_sweep_input_table(h_grid, options.jitter_seed, options.jitter_amplitude)
    table_bytes = np.ascontiguousarray(table, dtype="<f8").tobytes()
    ctx.save_bytes("master_sweep_input.bin", table_bytes)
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

    # Panel (b): the long-protocol curve of figSM01_lyapunov_protocols.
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
    """Draw Figure 3: the cloud of X_1 (a), the leading exponent (b) and the two magnified clouds (c, d).

    ``ftle`` carries the rates per step of G in its attribute ``largest_le``, at the learning rates ``ftle_h``.
    """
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
    le.set_title("(b) Leading full-state Lyapunov exponent", loc="left")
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
