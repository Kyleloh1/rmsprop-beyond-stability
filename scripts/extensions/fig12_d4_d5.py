"""Figure 12: bifurcation diagrams of the coupled d = 4 and d = 5 extensions (Section 8.3).

A_d(eta) = [[A, eta B_d], [eta B_d^T, D_d]] with eta = 0.1 (model.matrices.block_extension_matrix). For
the 621 learning rates unique([linspace(0.05e-6, 1.4e-6, 620), 1.06e-6]), ensemble.block_extension_sweep runs G
(beta = 0.98, literal 1 - beta = 0.02, eps = 1e-7, A x summed left to right without FMA) from
X_{1:3} = (0.3, 0.4, -0.3), X_perp = 1e-5 (d = 4) or 1e-5 (1, -1/2) (d = 5), W = 0, discarding 100,000 and
measuring 10^7 G steps; the cloud is the last 150 values of X_1. The full run also repeats a 24-start
ensemble at h = 1.06e-6 (X_4 multiplied by 1 + 1e-9 j), whose leading FTLEs must all be positive.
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
from rmsprop_dynamics.verification import check_bound, check_equal, check_rounds_to, check_true, info
from rmsprop_dynamics.context import BaseOptions, ScriptContext, model_binding

SCRIPT_ID = "fig12_d4_d5"
TITLE = "Figure 12: coupled d = 4, 5 extensions A_d(eta), eta = 0.1"
INPUTS = (
    "inputs/saved/checksums/array_hashes_nonsurvey.json",
    "inputs/saved/model/exact_model.json",
)
OUTPUTS = (
    "outputs/fig12_d4_d5/data/d4_bifurcation.npz",
    "outputs/fig12_d4_d5/data/d4_d5_figure.json",
    "outputs/fig12_d4_d5/data/d5_bifurcation.npz",
    "outputs/fig12_d4_d5/data/ftle_ensemble_h106_d4.npz",
    "outputs/fig12_d4_d5/data/ftle_ensemble_h106_d5.npz",
    "outputs/fig12_d4_d5/figures/d4_d5_bifurcations.pdf",
)
PAPER_FIGURES = {"d4_d5_bifurcations.pdf": "Parameter-Survey/d4_d5_bifurcations.pdf"}


@dataclass(frozen=True)
class PlotLayout:
    """Sizes, colours and spacing of Figure 12.

    The defaults are a generic geometry; PAPER_LAYOUT is the one in the paper.
    """

    figsize: tuple = (6.8, 4.1)  # inches (DejaVu Serif 8 pt; STIX with style='paper')
    height_ratios: tuple = (3, 1)  # cloud row, FTLE row
    hspace: float = 0.14
    wspace: float = 0.18
    cloud_marker_size: float = 0.07
    cloud_alpha: float = 0.28
    cloud_color: str = "#555555"
    threshold_color: str = "#D55E00"  # dashed h_* lines
    threshold_width: float = 0.8
    ftle_color: str = "#0072B2"
    ftle_width: float = 0.75
    zero_color: str = "#777777"
    zero_width: float = 0.55
    adjust: tuple = (0.09, 0.985, 0.91, 0.13)  # subplots_adjust left, right, top, bottom
    dpi: int = 320  # rasterized clouds
    tick_pad: float = None  # tick label pad in pt (None: Matplotlib default)


# Geometry of the figure in the paper.
PAPER_LAYOUT = PlotLayout(cloud_marker_size=0.12, cloud_alpha=0.50, adjust=(0.11, 0.98, 0.93, 0.14), tick_pad=3.0)
# Manuscript protocol (Section SM7): W_0 = 0, 100,000 discarded and 10^7 measured G steps.
PAPER_SWEEP = BlockSweepOptions(burn=paper_discard(100_000), measure=PAPER_MEASURE,
                                w_head=(0., 0., 0.), w_tail=0.)


@dataclass(frozen=True)
class Options(BaseOptions):
    """Settings of the d = 4 and d = 5 sweeps and of the ensemble of starts; the defaults are the paper's."""
    style: str = "paper"
    design_width_pt: float = 468.0

    eta: float = 0.1  # coupling strength
    dimensions: tuple = (4, 5)
    # 621 learning rates, 100,000 + 10^7 steps, 150 cloud values; run() starts from W = 0
    sweep: BlockSweepOptions = PAPER_SWEEP
    h_ftle: float = 1.06e-6  # learning rate of the printed FTLEs
    ensemble_size: int = 24  # starts of the FTLE ensemble at h_ftle
    ensemble_step: float = 1e-9  # relative perturbation of X_4 per start
    quick_h_count: int = 41  # quick mode: 41 (+1) learning rates, 5,000 + 2,000 steps (this and the next two)
    quick_burn: int = 5000
    quick_measure: int = 2000
    layout: PlotLayout = PAPER_LAYOUT  # geometry of the figure in the paper; PlotLayout() is the generic one

    def __post_init__(self):
        """Check the two dimensions, the ensemble size and that ``h_ftle`` is on the learning-rate grid."""
        super().__post_init__()
        require(set(self.dimensions) <= {4, 5} and len(self.dimensions) == 2, "rmsprop_dynamics:fig12:BadDimensions",
                "the layout has two panels, d in (4, 5)")
        require(self.ensemble_size >= 2, "rmsprop_dynamics:fig12:BadEnsemble", "need at least two ensemble starts")
        require(bool(np.any(self.sweep.learning_rates() == self.h_ftle)), "rmsprop_dynamics:fig12:MissingRate",
                f"h_ftle={self.h_ftle} is not on the learning-rate grid")


def run(options=None):
    """Compute the d = 4 and d = 5 sweeps of A_d(eta), draw Figure 12 and run the checks.

    For each d the matrix A_d is formed and checked, the sweep gives the cloud of X_1 and the leading
    FTLE per step of G at every h, and the FTLE at h = 1.06e-6 is compared with Table SM3. A full run
    also computes the ensemble of perturbed starts.
    """
    options = options or Options()
    ctx = ScriptContext(__file__, SCRIPT_ID, options, INPUTS, OUTPUTS)
    reference = ctx.reference()
    printed = reference["printed"]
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
                          [printed["x_perp"]["d4"], printed["x_perp"]["d5"], 0.], "Section SM7"))
    matrices = reference["block_matrices"]
    results, specs, summary = {}, [], {}
    for d in options.dimensions:
        a = block_extension_matrix(model.a, d, options.eta)
        specs.append(RMSPropMapSpec(a=a, beta=sweep_options.beta, one_minus_beta=sweep_options.one_minus_beta,
                                    epsilon=sweep_options.epsilon, label=f"A_{d}(eta={options.eta}) with A block"))
        hstar = float(stability_threshold(a, sweep_options.epsilon))
        ctx.check(check_equal(f"A_{d} entries (hex)", [[float(v).hex() for v in row] for row in a],
                              matrices[f"d{d}"]["A_hex"], matrices["source"], mode="exact"),
                  check_bound(f"A_{d} positive definite (smallest eigenvalue)", float(np.linalg.eigvalsh(a)[0]),
                              src, lower=0.0))
        result = block_extension_sweep(a, sweep_options)
        results[d] = (result, hstar)
        ctx.save_npz(f"d{d}_bifurcation.npz", h=result.h, X1=result.cloud, leading_ftle_per_G=result.ftle, A=a)
        i = int(np.flatnonzero(result.h == options.h_ftle)[0])
        summary[f"d{d}"] = dict(hstar=hstar, h_1p06_ftle_per_G=float(result.ftle[i]), A=a.tolist(),
                                matvec=result.matvec)
        if options.quick:
            ctx.check(info(f"quick FTLE d={d} at h=1.06e-6 (shortened window, not compared)", float(result.ftle[i])))
            continue
        check_long_window_arrays(ctx, f"d{d}_bifurcation.npz")
        ctx.check(check_bound(f"Positive leading estimate at h=1.06e-6 in d={d}", float(result.ftle[i]),
                              "Table SM3", lower=0.),
                  check_rounds_to(f"d={d} FTLE at h=1.06e-6 (Table SM3)", float(result.ftle[i]),
                                  window["ftle"][f"d{d}"], window["source"]))
        if paper_full(options):
            _paper_ensemble(ctx, options, d, a, sweep_options, summary)
    ctx.save_json("d4_d5_figure.json", dict(
        map="gradient A_d X; A_d contains A block; one-step G",
        h_count_each=int(results[options.dimensions[0]][0].h.size), burn_G=sweep_options.burn,
        measure_G=sweep_options.measure, plot_G_each_h=sweep_options.cloud, dimensions=summary, time_unit="G step"))
    ctx.note(**{f"ftle_h106_d{d}": summary[f"d{d}"]["h_1p06_ftle_per_G"] for d in options.dimensions})
    _plot(ctx, options, results)
    return ctx.finish(model_binding(specs, model))


def _ensemble_starts(options, sweep_options, d):
    """Return the starting points X of the ensemble at ``h_ftle``, an array of shape (ensemble_size, d).

    They are the start of the sweep with X_4 multiplied by 1 + ensemble_step j, j = 1..ensemble_size.
    """
    n = options.ensemble_size
    x0 = np.zeros((n, d))
    x0[:, :3] = sweep_options.x_head
    tail = sweep_options.x_tail_d4 if d == 4 else sweep_options.x_tail_d5
    x0[:, 3:] = tail
    x0[:, 3] = tail[0] * (1.0 + options.ensemble_step * np.arange(1, n + 1))
    return x0


def _paper_ensemble(ctx, options, d, a, sweep_options, summary):
    """Compute the leading FTLEs of the ensemble of starts at ``h_ftle`` and check that all are positive.

    The sweep kernel runs the same learning rate from each start. The exponents are saved, compared
    with their saved hashes, and their mean, deviation and range are added to ``summary``.
    """
    x0 = _ensemble_starts(options, sweep_options, d)
    ens = block_extension_sweep(a, sweep_options, h=np.full(len(x0), options.h_ftle), x0=x0)
    ctx.save_npz(f"ftle_ensemble_h106_d{d}.npz", x0=x0, ftle=ens.ftle)
    check_long_window_arrays(ctx, f"ftle_ensemble_h106_d{d}.npz")
    stats = dict(mean=float(ens.ftle.mean()), std=float(ens.ftle.std()), min=float(ens.ftle.min()),
                 max=float(ens.ftle.max()))
    summary[f"d{d}"]["ensemble_h106"] = stats
    ctx.check(check_true(f"d={d}: every ensemble start has a positive leading estimate at h=1.06e-6",
                         bool(np.all(ens.ftle > 0)),
                         "robustness check, consistent with Section SM7 (positive leading FTLEs at h = 1.06e-6)"),
              info(f"d={d} ensemble at h=1.06e-6: mean, sd, min, max (per G)",
                   [stats["mean"], stats["std"], stats["min"], stats["max"]]))


def _plot(ctx, options, results):
    """Draw Figure 12: for each d the cloud of X_1 above the leading FTLE, with the dashed line at h_*.

    ``results`` maps d to (sweep result, h_*).
    """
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
