"""Figure SM8: sequential bifurcation diagram of the epsilon-inside map.

Paper
-----
supplement.tex, label ``fig:epsilon-inside-bifurcation-atlas``, asset
``Parameter-Survey/epsilon_inside_bifurcation_atlas.pdf``. Caption: 9,999
sampled parameters on a raw-h axis beginning at zero, h_{*,I} =
2 sqrt(eps)/lambda_max marked; each parameter continues from the preceding
final state with a deterministic perturbation of amplitude 1e-8, discards
50,000 one-step iterates and plots the next 150 values of X_1. The text
(line 111) says the sweep shows invariant circles near rho_I = 2 and chaotic
dynamics near rho_I = 4, with rho_I = h/h_{*,I}.

Computation
-----------
``kernels.sweeps.inside_sweep``: h_i = (0.006 i)/9998, i = 0..9998. One
state starts at X = 1e-8 in every coordinate, W = 0, and is carried through
the rows; X_j += 1e-8 sin((i+1)(j+1)) before row i; then 50,150 steps of

    g = A X,  W' = sqrt(b2 W*W + (1-b2) g*g),
    X' = X - g/sqrt(W'*W' + eps/h^2)          (X' = X at h = 0),

with A = A_sym, b2 = 0.98, 1-b2 = 1.0-0.98, eps = 1e-7, keeping X_1 of the
last 150 steps. The sweep runs twice: FMA-free, and with the four fused
multiply-adds that clang emitted for the legacy binary
(``fp_contract='legacy_clang'``). The figure draws the legacy-arithmetic
sweep (``figure_sweep='legacy_clang'``); both sweeps are saved.

Supplementary diagnostics of the text's rho_I statements (new A_sym
computations), recorded in data/inside_summary.json: the rho_I at which the
FMA-free sweep's period-two defect max_k |X_1(k+2) - X_1(k)| first exceeds
1e-6 (circle onset), and leading FTLEs (``ensemble.batch_ftle``, inside
lanes, from X = (0.3, 0.4, -0.3), W = 0, 50,000 + 20,000 steps) on
rho_I = 1.5, 1.6, ..., 5.1 with the first near-neutral and the first
positive-block-robust lane.

Checks
------
The grid count, perturbation amplitude, step counts and first h are compared
with the caption, and h_{*,I} and the two values of 1-beta with the legacy
plot script, C++ source and run_comparison.py; the sweep must be finite. The
full run compares the arrays of data/inside_sweep_legacy_clang.npz and
data/inside_ftle.npz bit for bit with the content hashes of the zero-memory
manuscript run of 2026-11-18 (``diagnostics.zero_memory_checks``).
Evidence: REPRODUCIBLE_FLOATING_POINT; positive finite-time exponents are not
a proof of chaos.

Inputs
------
inputs/frozen/model/exact_model.json (A_sym).

Outputs
-------
data/inside_sweep.npz        h (9999,), x1 (9999,150), final_state (FMA-free sweep)
data/A_sym_inside_sweep.bin  the FMA-free sweep in the legacy (h, X_1) layout
data/inside_sweep_legacy_clang.npz  the legacy-arithmetic sweep (h, x1, final_state)
data/inside_ftle.npz         rho, h, largest_le, block_min_le, classification
data/inside_summary.json
figures/epsilon_inside_bifurcation_atlas.pdf

Legacy source
-------------
RMSProp-Dynamics/investigations/symmetric_routes_to_chaos_2026-09-27/code/
asym_inside_sweep.cpp (+ asym_adam_atlas.cpp for A, b2, eps) and
plot_asym_supplement_nonadam.py, function inside (plotted there with
Matplotlib 3.11.0 under /opt/anaconda3).
"""

from dataclasses import dataclass, replace

import numpy as np

from rmsprop_dynamics.constants import H_STAR_INSIDE, PAPER_START_Z0
from rmsprop_dynamics.diagnostics.zero_memory_checks import check_paper_arrays
from rmsprop_dynamics.ensemble.batch_ftle import BatchFTLEOptions, batch_ftle
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.kernels.sweeps import InsideSweepOptions, inside_sweep
from rmsprop_dynamics.model.spec import RMSPropMapSpec, load_exact_model
from rmsprop_dynamics.plotting.paper_rmsprop import use_math_text
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import check_equal, check_true, info
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "figSM08_epsilon_inside_atlas"
TITLE = "Figure SM8: epsilon-inside sequential bifurcation diagram"
# Files this script reads (saved inputs, and outputs of other scripts) and writes.
INPUTS = (
    "inputs/frozen/checksums/array_hashes_zero_memory.json",
    "inputs/frozen/model/exact_model.json",
)
OUTPUTS = (
    "outputs/figSM08_epsilon_inside_atlas/data/A_sym_inside_sweep.bin",
    "outputs/figSM08_epsilon_inside_atlas/data/inside_ftle.npz",
    "outputs/figSM08_epsilon_inside_atlas/data/inside_summary.json",
    "outputs/figSM08_epsilon_inside_atlas/data/inside_sweep.npz",
    "outputs/figSM08_epsilon_inside_atlas/data/inside_sweep_legacy_clang.npz",
    "outputs/figSM08_epsilon_inside_atlas/figures/epsilon_inside_bifurcation_atlas.pdf",
)
PAPER_FIGURES = {"epsilon_inside_bifurcation_atlas.pdf": "Parameter-Survey/epsilon_inside_bifurcation_atlas.pdf"}


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the Figure SM8 workflow (defaults = the manuscript figure).

    The layout is the restyle of reports/supplement_tone_typography_2026-10-08/replot.py,
    which drew the legacy-arithmetic sweep at 8.2 x 6.2 in with math-text tick labels.

    Fields
    ------
    style, design_width_pt  'paper', 468.0 (the printed width; see plotting.paper)
    sweep              InsideSweepOptions (9,999 rates in [0, 0.006], 50,000 + 150 steps,
                       jitter 1e-8, start 1e-8, fp_contract 'off'; 1-beta = sweep.one_minus_beta,
                       (1-b2) = 1.0-0.98 at run time as asym_inside_sweep.cpp); run() sets W_0 = 0
    h_star_inside      h_{*,I} = 2 sqrt(1e-7)/1.18 (constants.H_STAR_INSIDE, the legacy HSTAR_I)
    onset_rho_min      the circle-onset scan starts above this rho_I (1.2)
    onset_threshold    period-two defect marking the onset (1e-6)
    ftle_rho           (start, stop, count) of the FTLE rho_I grid (1.5, 5.1, 37)
    ftle               BatchFTLEOptions of the FTLE diagnostic (run_batch defaults; 1-beta =
                       ftle.one_minus_beta, 1.0-0.98 at run time)
    quick_stop         quick mode: rows of the sweep prefix (600)
    quick_ftle_burn, quick_ftle_measure, quick_ftle_tail   quick-mode FTLE steps (5,000, 2,000, 128)
    panels             (axis, lower, upper, title) of the three panels
    figsize, dpi       (8.2, 6.2), 350
    grid_spacing       (hspace, wspace) = (0.38, 0.24)
    colour, marker_size, alpha   ('#145a87', 0.07, 0.25)
    ylims              y-limits of the three panels: the limits Matplotlib autoscaled for the
                       published figure from the legacy (FMA-contracted) sweep; None = autoscale
    threshold_style    (colour, linestyle, linewidth) of the h_{*,I} line ('#D55E00', '--', 0.8)
    subplots_adjust    (left, right, top, bottom) = (.085, .985, .96, .09)
    figure_sweep       sweep drawn in the figure: 'legacy_clang' (the legacy-arithmetic sweep;
                       default) or 'fma_free'; the checks are the same either way
    math_text_ticks    typeset linear tick labels as math text (True)
    """
    style: str = "paper"
    design_width_pt: float = 468.0

    sweep: InsideSweepOptions = InsideSweepOptions()
    h_star_inside: float = H_STAR_INSIDE
    onset_rho_min: float = 1.2
    onset_threshold: float = 1e-6
    ftle_rho: tuple = (1.5, 5.1, 37)
    ftle: BatchFTLEOptions = BatchFTLEOptions()
    quick_stop: int = 600
    quick_ftle_burn: int = 5000
    quick_ftle_measure: int = 2000
    quick_ftle_tail: int = 128
    panels: tuple = (("h", 0.0, 6.0, "(a) Wide view"), ("rho", 1.0, 3.5, "(b) Invariant-circle onset"),
                     ("rho", 3.3, 5.1, "(c) Chaotic dynamics"))
    figsize: tuple = (8.2, 6.2)
    dpi: int = 350
    grid_spacing: tuple = (0.38, 0.24)
    colour: str = "#145a87"
    marker_size: float = 0.07
    alpha: float = 0.25
    ylims: object = ((-1.9412900015306214, 2.0324514253756325), (-1.4114023491085834, 1.4299674554435249),
                     (-1.7883334587797877, 1.7836750821207121))
    threshold_style: tuple = ("#D55E00", "--", 0.8)
    subplots_adjust: tuple = (0.085, 0.985, 0.96, 0.09)
    figure_sweep: str = "legacy_clang"
    math_text_ticks: bool = True

    def __post_init__(self):
        super().__post_init__()
        require(self.figure_sweep in ("fma_free", "legacy_clang"), "rmsprop_dynamics:figS05:BadFigureSweep",
                f"figure_sweep={self.figure_sweep!r}")
        require(len(self.panels) == 3, "rmsprop_dynamics:figS05:BadPanels", "three panels")
        require(self.ylims is None or len(self.ylims) == 3, "rmsprop_dynamics:figS05:BadLimits",
                "ylims must be None or three (lower, upper) pairs")
        require(1 <= self.quick_stop <= self.sweep.count, "rmsprop_dynamics:figS05:BadQuickStop",
                f"quick_stop={self.quick_stop}")
        require(self.sweep.fp_contract == "off", "rmsprop_dynamics:figS05:ContractedFigure",
                "the reference sweep must be FMA-free; the legacy contraction runs as a separate sweep")


def run(options=None):
    """Run both sweeps and the FTLE diagnostic, draw Figure SM8 and verify them (see module docstring)."""
    options = options or Options()
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = RMSPropMapSpec(a=model.a, beta=options.sweep.beta, one_minus_beta=options.sweep.one_minus_beta,
                          epsilon=options.sweep.epsilon, placement="inside", label="A_sym (epsilon inside)")
    ref = ctx.reference()
    sweep_options = replace(options.sweep, start_w=PAPER_START_Z0[3:])
    ftle_options = options.ftle
    if options.quick:
        sweep_options = replace(sweep_options, stop=options.quick_stop)
        ftle_options = replace(ftle_options, burn=options.quick_ftle_burn, measure=options.quick_ftle_measure,
                               tail_length=options.quick_ftle_tail)

    sweep = inside_sweep(model.a, sweep_options)
    ctx.save_npz("inside_sweep.npz", h=sweep.h, x1=sweep.x1, final_state=sweep.final_state)
    ctx.save_bytes("A_sym_inside_sweep.bin", sweep.legacy_bytes())
    rows = sweep.h.size
    rho = sweep.h / options.h_star_inside
    fused = inside_sweep(model.a, replace(sweep_options, fp_contract="legacy_clang"))
    ctx.save_npz("inside_sweep_legacy_clang.npz", h=fused.h, x1=fused.x1, final_state=fused.final_state)

    # circle onset from the period-two defect of each row
    defect = np.max(np.abs(sweep.x1[:, 2:] - sweep.x1[:, :-2]), axis=1)
    above = np.where((rho > options.onset_rho_min) & (defect > options.onset_threshold))[0]
    onset_rho = float(rho[above[0]]) if above.size else float("nan")

    # FTLE diagnostic on the rho_I grid (inside lanes)
    ftle_rho = np.linspace(*options.ftle_rho[:2], int(options.ftle_rho[2]))
    ftle_h = ftle_rho * options.h_star_inside
    ftle = batch_ftle(ftle_h, np.ones(ftle_h.size, bool), np.tile(PAPER_START_Z0, (ftle_h.size, 1)),
                      model.a, ftle_options)
    ctx.save_npz("inside_ftle.npz", rho=ftle_rho, h=ftle_h, largest_le=ftle.largest_le,
                 block_min_le=ftle.block_min_le, classification=ftle.classification)
    first = {label: (float(ftle_rho[np.argmax(ftle.classification == label)])
                     if np.any(ftle.classification == label) else float("nan"))
             for label in ("near-neutral", "positive-block-robust")}

    _plot(ctx, options, fused if options.figure_sweep == "legacy_clang" else sweep)

    cap, script = ref["caption"], ref["legacy_script"]
    ctx.check(check_equal("h grid count", options.sweep.count, cap["count"], cap["source"]),
              check_equal("perturbation amplitude", options.sweep.jitter_amplitude, cap["jitter_amplitude"],
                          cap["source"]),
              check_equal("discarded steps", options.sweep.burn, cap["burn_G"], cap["source"]),
              check_equal("plotted steps", options.sweep.record, cap["record_G"], cap["source"]),
              check_equal("first h (axis begins at zero)", float(sweep.h[0]), cap["h_axis_start"], cap["source"]),
              check_equal("h_{*,I} = legacy HSTAR_I", options.h_star_inside, script["h_star_inside"],
                          script["plot_source"], note="2*np.sqrt(1e-7)/1.18"),
              check_equal("sweep 1-beta = legacy run-time (1-b2)", options.sweep.one_minus_beta,
                          script["sweep_one_minus_beta"], script["sweep_source"]),
              check_equal("FTLE 1-beta = legacy run-time value", options.ftle.one_minus_beta,
                          script["ftle_one_minus_beta"], script["ftle_source"]),
              check_true("sweep finite", bool(np.isfinite(sweep.x1).all()), ref["legacy_receipt"]["source"],
                         note="the C++ sweep has no finiteness gate; checked here"),
              info("sweep drawn in the figure", options.figure_sweep,
                   note="'legacy_clang' draws the legacy-arithmetic tier, as the submitted figure"))
    check_paper_arrays(ctx, "inside_sweep_legacy_clang.npz", "inside_ftle.npz")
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
