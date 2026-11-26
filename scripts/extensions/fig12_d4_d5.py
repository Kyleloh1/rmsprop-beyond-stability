"""Figure 12: bifurcation diagrams of the coupled d = 4 and d = 5 extensions (Section 8.3).

Paper
-----
main.tex, Section 8.3, label ``fig:higher-dimensional-bifurcations``, asset
``Parameter-Survey/d4_d5_bifurcations.pdf``. The text reports positive
leading FTLEs at h = 1.06e-6 in both dimensions. Section SM7 gives the
matrices and starts, and Table SM3 the estimates.

Computation
-----------
A_d(eta) = [[A_sym, eta B_d], [eta B_d^T, D_d]], eta = 0.1
(``model.matrices.block_extension_matrix``; A_sym rounded once is the leading
block). For h = unique([linspace(0.05e-6, 1.4e-6, 620), 1.06e-6]) (621 values)
``ensemble.block_extension_sweep`` runs G with beta = 0.98, 1-beta = the literal
0.02, eps = 1e-7 from X_{1:3} = (0.3,0.4,-0.3), X_perp = 1e-5 (d = 4) or
1e-5 (1, -1/2) (d = 5) and W = 0 (``PAPER_SWEEP``, Section SM7): 100,000
discarded and 10^7 measured G steps; the cloud is the final 150 values of X_1.
A x is summed left to right without fused multiply-adds (``matvec='explicit'``).
The full run also repeats a 24-start ensemble at h = 1.06e-6 (X_4 multiplied by
1 + 1e-9 j, j = 1..24) with the same window.

Checks
------
Configuration against Section SM7 and the legacy receipt; matrix entries and
h_* against the legacy arrays; positive leading FTLE at h = 1.06e-6 rounding to
the Table SM3 values; every ensemble start positive. The full run checks the
sweep and ensemble arrays bit for bit against the saved 10^7-iteration arrays
(``diagnostics.long_window_checks``; lyapunov_uniform_10m_2026-11-24
phase1.d45(d, burn=100000)).

Inputs
------
inputs/frozen/model/exact_model.json (A_sym block).

Outputs
-------
data/A_sym_d4_bifurcation.npz, data/A_sym_d5_bifurcation.npz
    h, X1 (cloud), leading_ftle_per_G, A (legacy key names)
data/ftle_ensemble_h106_d4.npz, data/ftle_ensemble_h106_d5.npz   ensemble starts and FTLEs
data/A_sym_d4_d5_figure.json                              legacy receipt fields
figures/d4_d5_bifurcations.pdf

Figure
------
The geometry is that of ``a_current_draft_paper/reports/figure_repairs_2026-09-30/replot.py``
(figure 12: cloud alpha 0.50 and marker size 0.12, subplots_adjust left 0.11,
right 0.98, bottom 0.14, top 0.93, tick label pad 3 pt; ``PAPER_LAYOUT``). The
text is STIX and prints at 9 pt at the design width 468 pt (``style='paper'``).

Legacy source
-------------
investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_asym_d4_d5.py
(matrices, learning-rate grid, starts and receipt fields).
"""

from dataclasses import dataclass, replace

import numpy as np

from rmsprop_dynamics.diagnostics.long_window_checks import (PAPER_MEASURE, check_long_window_arrays, paper_discard,
                                                    paper_full)
from rmsprop_dynamics.ensemble.block_extension import BlockSweepOptions, block_extension_sweep
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.model.matrices import block_extension_matrix, stability_threshold
from rmsprop_dynamics.model.spec import RMSPropMapSpec, load_exact_model
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import check_bound, check_close, check_equal, check_rounds_to, check_true, info
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "fig12_d4_d5"
TITLE = "Figure 12: coupled d = 4, 5 extensions A_d(eta), eta = 0.1"
# Files this script reads (saved inputs, and outputs of other scripts) and writes.
INPUTS = (
    "inputs/frozen/checksums/array_hashes_nonsurvey.json",
    "inputs/frozen/model/exact_model.json",
)
OUTPUTS = (
    "outputs/fig12_d4_d5/data/A_sym_d4_bifurcation.npz",
    "outputs/fig12_d4_d5/data/A_sym_d4_d5_figure.json",
    "outputs/fig12_d4_d5/data/A_sym_d5_bifurcation.npz",
    "outputs/fig12_d4_d5/data/ftle_ensemble_h106_d4.npz",
    "outputs/fig12_d4_d5/data/ftle_ensemble_h106_d5.npz",
    "outputs/fig12_d4_d5/figures/d4_d5_bifurcations.pdf",
)
PAPER_FIGURES = {"d4_d5_bifurcations.pdf": "Parameter-Survey/d4_d5_bifurcations.pdf"}


@dataclass(frozen=True)
class PlotLayout:
    """Plot geometry of Figure 12 (defaults = plot_asym_d4_d5.py).

    Fields
    ------
    figsize            (6.8, 4.1) inches (DejaVu Serif 8 pt)
    height_ratios      (3, 1) of the cloud row and the FTLE row
    hspace, wspace     (0.14, 0.18)
    cloud_marker_size  0.07;  cloud_alpha 0.28;  cloud_color '#555555'
    threshold_color    '#D55E00' (dashed h_* lines, width 0.8)
    ftle_color         '#0072B2' (width 0.75);  zero_line '#777777' (width 0.55)
    adjust             subplots_adjust (left, right, top, bottom) = (0.09, 0.985, 0.91, 0.13)
    dpi                320 (rasterized clouds)
    tick_pad           tick label pad in pt (None: matplotlib default; 3 in the submitted SM9)
    """

    figsize: tuple = (6.8, 4.1)
    height_ratios: tuple = (3, 1)
    hspace: float = 0.14
    wspace: float = 0.18
    cloud_marker_size: float = 0.07
    cloud_alpha: float = 0.28
    cloud_color: str = "#555555"
    threshold_color: str = "#D55E00"
    threshold_width: float = 0.8
    ftle_color: str = "#0072B2"
    ftle_width: float = 0.75
    zero_color: str = "#777777"
    zero_width: float = 0.55
    adjust: tuple = (0.09, 0.985, 0.91, 0.13)
    dpi: int = 320
    tick_pad: float = None


# Geometry of the submitted SM9 (figure_repairs_2026-09-30/replot.py, figure 12).
PAPER_LAYOUT = PlotLayout(cloud_marker_size=0.12, cloud_alpha=0.50, adjust=(0.11, 0.98, 0.93, 0.14), tick_pad=3.0)
# Manuscript protocol (Section SM7): W_0 = 0, 100,000 discarded and 10^7 measured G steps.
PAPER_SWEEP = BlockSweepOptions(burn=paper_discard(BlockSweepOptions().burn), measure=PAPER_MEASURE,
                                w_head=(0., 0., 0.), w_tail=0.)


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the Figure 12 workflow (defaults = the paper's settings).

    Fields
    ------
    eta                 coupling strength (0.1)
    dimensions          (4, 5)
    sweep               PAPER_SWEEP (621 learning rates, 100,000 + 10^7 steps, 150 cloud
                        values, W_0 = 0, literal 0.02, explicit sums; the legacy sweep
                        BlockSweepOptions() runs 55,000 + 20,000 steps); run() always starts
                        from W = 0
    h_ftle              learning rate of the printed FTLEs (1.06e-6)
    ensemble_size       starts of the FTLE ensemble at h_ftle (24)
    ensemble_step       relative perturbation of X_4 per start (1e-9)
    hstar_rtol          relative tolerance of h_* vs the legacy receipt (1e-14; both from LAPACK eigvalsh)
    quick_h_count, quick_burn, quick_measure
                        quick mode: 41 (+1) learning rates, 5,000 + 2,000 steps
    layout              PAPER_LAYOUT (geometry of the submitted figure; PlotLayout() is the
                        legacy geometry)
    """
    style: str = "paper"
    design_width_pt: float = 468.0

    eta: float = 0.1
    dimensions: tuple = (4, 5)
    sweep: BlockSweepOptions = PAPER_SWEEP
    h_ftle: float = 1.06e-6
    ensemble_size: int = 24
    ensemble_step: float = 1e-9
    hstar_rtol: float = 1e-14
    quick_h_count: int = 41
    quick_burn: int = 5000
    quick_measure: int = 2000
    layout: PlotLayout = PAPER_LAYOUT

    def __post_init__(self):
        super().__post_init__()
        require(set(self.dimensions) <= {4, 5} and len(self.dimensions) == 2, "rmsprop_dynamics:fig12:BadDimensions",
                "the layout has two panels, d in (4, 5)")
        require(self.ensemble_size >= 2, "rmsprop_dynamics:fig12:BadEnsemble", "need at least two ensemble starts")
        require(bool(np.any(self.sweep.learning_rates() == self.h_ftle)), "rmsprop_dynamics:fig12:MissingRate",
                f"h_ftle={self.h_ftle} is not on the learning-rate grid")


def run(options=None):
    """Compute both sweeps, draw Figure 12 and verify (see module docstring)."""
    options = options or Options()
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options, INPUTS, OUTPUTS)
    reference = ctx.reference()
    printed = reference["printed"]
    receipt = reference["legacy_receipt"]
    model = load_exact_model(ctx.exact_model_path())
    sweep_options = replace(options.sweep, w_head=(0., 0., 0.), w_tail=0.)
    if options.quick:
        sweep_options = replace(sweep_options, h_linspace=sweep_options.h_linspace[:2] + (options.quick_h_count,),
                                burn=options.quick_burn, measure=options.quick_measure)

    src = printed["source"]
    window = reference["paper_window"]
    ctx.check(check_equal("eta", options.eta, printed["eta"], src),
              check_equal("beta, epsilon", [options.sweep.beta, options.sweep.epsilon],
                          [printed["beta"], printed["epsilon"]], src),
              check_equal("burn / measure (G steps)", [options.sweep.burn, options.sweep.measure],
                          [window["burn_G"], window["measure_G"]], window["source"]),
              check_equal("h of the printed FTLEs", options.h_ftle, printed["h_ftle"], src),
              check_equal("transverse starts X_perp (d = 4, 5), W_perp",
                          [list(sweep_options.x_tail_d4), list(sweep_options.x_tail_d5), sweep_options.w_tail],
                          [printed["x_perp"]["d4"], printed["x_perp"]["d5"], 0.], "Section SM7"),
              check_equal("learning-rate count", int(options.sweep.learning_rates().size), receipt["h_count_each"],
                          receipt["source"]),
              check_equal("cloud values per h", options.sweep.cloud, receipt["plot_G_each_h"], receipt["source"]))
    results, specs, summary = {}, [], {}
    for d in options.dimensions:
        a = block_extension_matrix(model.a, d, options.eta)
        specs.append(RMSPropMapSpec(a=a, beta=sweep_options.beta, one_minus_beta=sweep_options.one_minus_beta,
                                    epsilon=sweep_options.epsilon, label=f"A_{d}(eta={options.eta}) with A_sym block"))
        legacy = reference[f"legacy_d{d}"]
        hstar = float(stability_threshold(a, sweep_options.epsilon))
        ctx.check(check_equal(f"A_{d} entries (hex)", [[float(v).hex() for v in row] for row in a], legacy["A_hex"],
                              reference["legacy_data_source"], mode="exact"),
                  check_close(f"h_* of A_{d}", hstar, receipt["hstar"][f"d{d}"], receipt["source"], rtol=options.hstar_rtol,
                              mode="exact"),
                  check_bound(f"A_{d} positive definite (smallest eigenvalue)", float(np.linalg.eigvalsh(a)[0]),
                              src, lower=0.0))
        result = block_extension_sweep(a, sweep_options)
        results[d] = (result, hstar)
        ctx.save_npz(f"A_sym_d{d}_bifurcation.npz", h=result.h, X1=result.cloud, leading_ftle_per_G=result.ftle, A=a)
        i = int(np.flatnonzero(result.h == options.h_ftle)[0])
        summary[f"d{d}"] = dict(hstar=hstar, h_1p06_ftle_per_G=float(result.ftle[i]), A=a.tolist(),
                                matvec=result.matvec)
        if options.quick:
            ctx.check(info(f"quick FTLE d={d} at h=1.06e-6 (shortened window, not compared)", float(result.ftle[i])))
            continue
        check_long_window_arrays(ctx, f"A_sym_d{d}_bifurcation.npz")
        ctx.check(check_bound(f"Positive leading estimate at h=1.06e-6 in d={d}", float(result.ftle[i]),
                              "Table SM3", lower=0.),
                  check_rounds_to(f"d={d} FTLE at h=1.06e-6 (Table SM3)", float(result.ftle[i]),
                                  window["ftle"][f"d{d}"], window["source"]))
        if paper_full(options):
            _paper_ensemble(ctx, options, d, a, sweep_options, summary)
    ctx.save_json("A_sym_d4_d5_figure.json", dict(
        evidence="REPRODUCIBLE_FLOATING_POINT", map="gradient A_d X; A_d contains A_sym block; one-step G",
        h_count_each=int(results[options.dimensions[0]][0].h.size), burn_G=sweep_options.burn,
        measure_G=sweep_options.measure, plot_G_each_h=sweep_options.cloud, dimensions=summary, time_unit="G step"))
    ctx.note(**{f"ftle_h106_d{d}": summary[f"d{d}"]["h_1p06_ftle_per_G"] for d in options.dimensions})
    _plot(ctx, options, results)
    return ctx.finish(model_binding(specs, model))


def _ensemble_starts(options, sweep_options, d):
    """Starts of the ensemble at h_ftle: X_4 multiplied by 1 + ensemble_step j, j = 1..ensemble_size."""
    n = options.ensemble_size
    x0 = np.zeros((n, d))
    x0[:, :3] = sweep_options.x_head
    tail = sweep_options.x_tail_d4 if d == 4 else sweep_options.x_tail_d5
    x0[:, 3:] = tail
    x0[:, 3] = tail[0] * (1.0 + options.ensemble_step * np.arange(1, n + 1))
    return x0


def _paper_ensemble(ctx, options, d, a, sweep_options, summary):
    """Manuscript-protocol ensemble at h_ftle, checked bit for bit against the saved 10^7-iteration arrays."""
    x0 = _ensemble_starts(options, sweep_options, d)
    ens = block_extension_sweep(a, sweep_options, h=np.full(len(x0), options.h_ftle), x0=x0)
    ctx.save_npz(f"ftle_ensemble_h106_d{d}.npz", x0=x0, ftle=ens.ftle)
    check_long_window_arrays(ctx, f"ftle_ensemble_h106_d{d}.npz")
    stats = dict(mean=float(ens.ftle.mean()), std=float(ens.ftle.std()), min=float(ens.ftle.min()),
                 max=float(ens.ftle.max()))
    summary[f"d{d}"]["ensemble_h106"] = stats
    ctx.check(check_true(f"d={d}: every ensemble start has a positive leading estimate at h=1.06e-6",
                         bool(np.all(ens.ftle > 0)), "Section SM7"),
              info(f"d={d} ensemble at h=1.06e-6: mean, sd, min, max (per G)",
                   [stats["mean"], stats["std"], stats["min"], stats["max"]]))


def _plot(ctx, options, results):
    """Draw the published layout (plot_asym_d4_d5.py)."""
    import matplotlib.pyplot as plt
    layout = options.layout
    apply_style("serif_dejavu_8", options.style)
    fig = plt.figure(figsize=layout.figsize)
    gs = fig.add_gridspec(2, len(options.dimensions), height_ratios=list(layout.height_ratios), hspace=layout.hspace,
                          wspace=layout.wspace)
    for j, d in enumerate(options.dimensions):
        result, hstar = results[d]
        ax = fig.add_subplot(gs[0, j])
        low = fig.add_subplot(gs[1, j], sharex=ax)
        n = result.cloud.shape[1]
        ax.scatter(np.repeat(result.h * 1e6, n), result.cloud.ravel(), s=layout.cloud_marker_size,
                   c=layout.cloud_color, alpha=layout.cloud_alpha, lw=0, rasterized=True)
        ax.axvline(hstar * 1e6, c=layout.threshold_color, ls="--", lw=layout.threshold_width)
        ax.set_title(f"({chr(97 + j)}) $d={d}$, $\\eta={options.eta:.2f}$")
        ax.set_ylabel("$X_1$" if j == 0 else "")
        ax.tick_params(labelbottom=False)
        low.plot(result.h * 1e6, result.ftle, c=layout.ftle_color, lw=layout.ftle_width)
        low.axhline(0, c=layout.zero_color, lw=layout.zero_width)
        low.axvline(hstar * 1e6, c=layout.threshold_color, ls="--", lw=layout.threshold_width)
        low.set(xlabel=r"$h\;(10^{-6})$", ylabel="FTLE per $G$" if j == 0 else "")
    left, right, top, bottom = layout.adjust
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom)
    if layout.tick_pad is not None:
        for ax in fig.axes:
            ax.tick_params(pad=layout.tick_pad)
    ctx.save_figure(fig, "d4_d5_bifurcations.pdf", dpi=layout.dpi)
