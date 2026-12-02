"""Figure SM8: carried bifurcation diagram of the epsilon-inside map.

kernels.sweeps.inside_sweep carries one state, from X = 1e-8 (1, 1, 1), W = 0, through the 9,999 learning
rates h_i = 0.006 i/9998; before row i it adds 1e-8 sin((i+1)(j+1)) to X_j, then takes 50,150 steps and keeps
X_1 of the last 150. The sweep runs twice, FMA-free and with four fused multiply-adds (fp_contract='fma');
the figure draws the latter, whose arrays match the checksums of the arrays behind Figure SM8 bit for bit.
Diagnostics of the text's statements in rho_I = h/h_{*,I} are also recorded: the circle
onset, where the period-two defect of the FMA-free sweep first exceeds 1e-6, and leading FTLEs on
rho_I = 1.5, 1.6, ..., 5.1.
"""

from dataclasses import dataclass, replace

import numpy as np

from rmsprop_dynamics.constants import H_STAR_INSIDE, PAPER_START_Z0
from rmsprop_dynamics.diagnostics.paper_array_checks import check_paper_arrays
from rmsprop_dynamics.ensemble.batch_ftle import BatchFTLEOptions, batch_ftle
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.kernels.sweeps import InsideSweepOptions, inside_sweep
from rmsprop_dynamics.model.spec import RMSPropMapSpec, load_exact_model
from rmsprop_dynamics.plotting.paper_rmsprop import use_math_text
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import check_equal, check_true, info
from rmsprop_dynamics.context import BaseOptions, ScriptContext, model_binding

SCRIPT_ID = "figSM08_epsilon_inside_atlas"
TITLE = "Figure SM8: epsilon-inside sequential bifurcation diagram"
INPUTS = (
    "inputs/saved/checksums/array_hashes_paper_runs.json",
    "inputs/saved/model/exact_model.json",
)
OUTPUTS = (
    "outputs/figSM08_epsilon_inside_atlas/data/inside_sweep.bin",
    "outputs/figSM08_epsilon_inside_atlas/data/inside_ftle.npz",
    "outputs/figSM08_epsilon_inside_atlas/data/inside_summary.json",
    "outputs/figSM08_epsilon_inside_atlas/data/inside_sweep.npz",
    "outputs/figSM08_epsilon_inside_atlas/data/inside_sweep_fma.npz",
    "outputs/figSM08_epsilon_inside_atlas/figures/epsilon_inside_bifurcation_atlas.pdf",
)
PAPER_FIGURES = {"epsilon_inside_bifurcation_atlas.pdf": "Parameter-Survey/epsilon_inside_bifurcation_atlas.pdf"}


@dataclass(frozen=True)
class Options(BaseOptions):
    """Settings of the sweep with the regularizer inside the root, of its FTLE grid and of the layout of Figure SM8.

    The defaults draw the paper's figure.
    """
    style: str = "paper"
    design_width_pt: float = 468.0

    # 9,999 rates in [0, 0.006], 50,000 + 150 steps, jitter 1e-8, start 1e-8, fp_contract 'off'
    sweep: InsideSweepOptions = InsideSweepOptions()
    h_star_inside: float = H_STAR_INSIDE  # h_{*,I} = 2 sqrt(1e-7)/1.18
    onset_rho_min: float = 1.2  # the circle-onset scan starts above this rho_I
    onset_threshold: float = 1e-6  # period-two defect marking the onset
    ftle_rho: tuple = (1.5, 5.1, 37)  # (start, stop, count) of the FTLE rho_I grid
    ftle: BatchFTLEOptions = BatchFTLEOptions()  # settings of the FTLE diagnostic
    quick_stop: int = 600  # rows of the sweep prefix in quick mode
    quick_ftle_burn: int = 5000  # this and the next two: FTLE step counts in quick mode
    quick_ftle_measure: int = 2000
    quick_ftle_tail: int = 128
    panels: tuple = (("h", 0.0, 6.0, "(a) Wide view"), ("rho", 1.0, 3.5, "(b) Invariant-circle onset"),
                     ("rho", 3.3, 5.1, "(c) Chaotic dynamics"))  # (axis, lower, upper, title) of the three panels
    figsize: tuple = (8.2, 6.2)
    dpi: int = 350
    grid_spacing: tuple = (0.38, 0.24)  # (hspace, wspace)
    colour: str = "#145a87"
    marker_size: float = 0.07
    alpha: float = 0.25
    # limits of the paper's figure (Matplotlib's autoscaled limits for the FMA-contracted sweep); None: autoscale
    ylims: object = ((-1.9412900015306214, 2.0324514253756325), (-1.4114023491085834, 1.4299674554435249),
                     (-1.7883334587797877, 1.7836750821207121))
    threshold_style: tuple = ("#D55E00", "--", 0.8)  # (colour, linestyle, linewidth) of the h_{*,I} line
    subplots_adjust: tuple = (0.085, 0.985, 0.96, 0.09)  # left, right, top, bottom
    figure_sweep: str = "fma"  # 'fma' or 'fma_free'; the checks are the same either way
    math_text_ticks: bool = True  # typeset linear tick labels as math text

    def __post_init__(self):
        """Check the drawn sweep, the panels and limits, and the quick length.

        The reference sweep must not use fused arithmetic.
        """
        super().__post_init__()
        require(self.figure_sweep in ("fma_free", "fma"), "rmsprop_dynamics:figSM08:BadFigureSweep",
                f"figure_sweep={self.figure_sweep!r}")
        require(len(self.panels) == 3, "rmsprop_dynamics:figSM08:BadPanels", "three panels")
        require(self.ylims is None or len(self.ylims) == 3, "rmsprop_dynamics:figSM08:BadLimits",
                "ylims must be None or three (lower, upper) pairs")
        require(1 <= self.quick_stop <= self.sweep.count, "rmsprop_dynamics:figSM08:BadQuickStop",
                f"quick_stop={self.quick_stop}")
        require(self.sweep.fp_contract == "off", "rmsprop_dynamics:figSM08:ContractedFigure",
                "the reference sweep must be FMA-free; the fused multiply-adds run as a separate sweep")


def run(options=None):
    """Sweep the learning rate with the regularizer inside the root, draw Figure SM8 and run the checks.

    The sweep runs without and with fused multiply-adds. The first rho_I = h/h_{*,I} above 1.2 at
    which the states of the former no longer repeat after two steps is recorded, and the leading FTLEs
    per step of G are computed on the rho_I grid. A full run compares the fused sweep and
    the FTLEs with their saved hashes.
    """
    options = options or Options()
    ctx = ScriptContext(__file__, SCRIPT_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = RMSPropMapSpec(a=model.a, beta=options.sweep.beta, one_minus_beta=options.sweep.one_minus_beta,
                          epsilon=options.sweep.epsilon, placement="inside", label="A (epsilon inside)")
    ref = ctx.reference()
    sweep_options = replace(options.sweep, start_w=PAPER_START_Z0[3:])
    ftle_options = options.ftle
    if options.quick:
        sweep_options = replace(sweep_options, stop=options.quick_stop)
        ftle_options = replace(ftle_options, burn=options.quick_ftle_burn, measure=options.quick_ftle_measure,
                               tail_length=options.quick_ftle_tail)

    sweep = inside_sweep(model.a, sweep_options)
    ctx.save_npz("inside_sweep.npz", h=sweep.h, x1=sweep.x1, final_state=sweep.final_state)
    ctx.save_bytes("inside_sweep.bin", sweep.paper_bytes())
    rows = sweep.h.size
    rho = sweep.h / options.h_star_inside
    fused = inside_sweep(model.a, replace(sweep_options, fp_contract="fma"))
    ctx.save_npz("inside_sweep_fma.npz", h=fused.h, x1=fused.x1, final_state=fused.final_state)

    # Circle onset from the period-two defect of each row.
    defect = np.max(np.abs(sweep.x1[:, 2:] - sweep.x1[:, :-2]), axis=1)
    above = np.where((rho > options.onset_rho_min) & (defect > options.onset_threshold))[0]
    onset_rho = float(rho[above[0]]) if above.size else float("nan")

    # FTLE diagnostic on the rho_I grid (epsilon-inside lanes).
    ftle_rho = np.linspace(*options.ftle_rho[:2], int(options.ftle_rho[2]))
    ftle_h = ftle_rho * options.h_star_inside
    ftle = batch_ftle(ftle_h, np.ones(ftle_h.size, bool), np.tile(PAPER_START_Z0, (ftle_h.size, 1)),
                      model.a, ftle_options)
    ctx.save_npz("inside_ftle.npz", rho=ftle_rho, h=ftle_h, largest_le=ftle.largest_le,
                 block_min_le=ftle.block_min_le, classification=ftle.classification)
    first = {label: (float(ftle_rho[np.argmax(ftle.classification == label)])
                     if np.any(ftle.classification == label) else float("nan"))
             for label in ("near-neutral", "positive-block-robust")}

    _plot(ctx, options, fused if options.figure_sweep == "fma" else sweep)

    cap, threshold = ref["caption"], ref["threshold"]
    ctx.check(check_equal("h grid count", options.sweep.count, cap["count"], cap["source"]),
              check_equal("perturbation amplitude", options.sweep.jitter_amplitude, cap["jitter_amplitude"],
                          cap["source"]),
              check_equal("discarded steps", options.sweep.burn, cap["burn_G"], cap["source"]),
              check_equal("plotted steps", options.sweep.record, cap["record_G"], cap["source"]),
              check_equal("first h (axis begins at zero)", float(sweep.h[0]), cap["h_axis_start"], cap["source"]),
              check_equal("h_{*,I} = 2 sqrt(epsilon)/lambda_max(A)", options.h_star_inside, threshold["h_star_inside"],
                          threshold["source"], note="2*np.sqrt(1e-7)/1.18"),
              check_true("sweep finite", bool(np.isfinite(sweep.x1).all()), "Figure SM8",
                         note="inside_sweep has no finiteness check; checked here"),
              info("sweep drawn in the figure", options.figure_sweep,
                   note="'fma' draws the sweep with fused multiply-adds, as in the paper's figure"))
    check_paper_arrays(ctx, "inside_sweep_fma.npz", "inside_ftle.npz")
    ctx.note(sweep_start_w=list(sweep_options.start_w), ftle_start=list(PAPER_START_Z0))
    ctx.save_json("inside_summary.json", dict(
        rows=int(rows), h_star_inside=options.h_star_inside, circle_onset_rho=onset_rho,
        ftle_first_near_neutral_rho=first["near-neutral"], ftle_first_positive_robust_rho=first["positive-block-robust"],
        ftle_rho=ftle_rho.tolist(), ftle_largest_per_G=ftle.largest_le.tolist(),
        ftle_classification=[str(c) for c in ftle.classification]))
    ctx.note(circle_onset_rho=onset_rho, ftle_first_near_neutral_rho=first["near-neutral"],
             ftle_first_positive_robust_rho=first["positive-block-robust"])
    return ctx.finish(model_binding(spec, model))


def _plot(ctx, options, sweep):
    """Draw Figure SM8: the cloud of X_1 of ``sweep`` against h (a) and against rho_I = h/h_{*,I} (b, c)."""
    import matplotlib.pyplot as plt
    apply_style("serif_dejavu_8", options.style)
    h = np.repeat(sweep.h[:, None], sweep.x1.shape[1], axis=1)
    x = sweep.x1
    rho = h / options.h_star_inside
    fig = plt.figure(figsize=options.figsize)
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=options.grid_spacing[0], wspace=options.grid_spacing[1])
    axes = [fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])]
    for k, (ax, (axis_name, lo, hi, title)) in enumerate(zip(axes, options.panels)):
        axis = h * 1e3 if axis_name == "h" else rho
        mask = (axis[:, 0] >= lo) & (axis[:, 0] <= hi)
        ax.scatter(axis[mask].ravel(), x[mask].ravel(), s=options.marker_size, c=options.colour, alpha=options.alpha,
                   lw=0, rasterized=True)
        ax.set_xlim(lo, hi)
        if options.ylims is not None:
            ax.set_ylim(*options.ylims[k])
        ax.set_title(title, loc="left")
        ax.set_ylabel("$X_1$")
        ax.set_xlabel(r"$h\;(10^{-3})$" if axis_name == "h" else r"$\rho_I=h/h_{*,I}$")
    colour, style, width = options.threshold_style
    axes[0].axvline(options.h_star_inside * 1e3, c=colour, ls=style, lw=width)
    left, right, top, bottom = options.subplots_adjust
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom)
    if options.math_text_ticks:
        use_math_text(fig)
    ctx.save_figure(fig, "epsilon_inside_bifurcation_atlas.pdf", dpi=options.dpi)
