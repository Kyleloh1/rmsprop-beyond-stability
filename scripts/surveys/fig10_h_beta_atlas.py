"""Figure 10: (h, beta) parameter diagram of epsilon-outside RMSProp with A_sym (Section 8.2).

Paper
-----
main.tex, Section 8.2, label ``fig:rmsprop-h-beta-diagram``, asset
``Parameter-Survey/rmsprop_h_beta_atlas.pdf``. Section 8.2 classifies the
196 x 161 grid with eq:survey-classification (tau = 2e-4, delta = 1e-6),
after 100,000 discarded and 10^7 measured iterates of G from zero memory
(Section SM3.4, Table SM2), and prints the counts 805 origin / 28,157 period
two / 1,821 torus / 771 chaotic, with 2 samples outside these classes. The
caption gives panels A-F of 20,000 states after 50,000 discarded iterates.
reference/printed_values/fig10_h_beta_atlas.json ``paper_printed`` records these values.

Computation
-----------
The survey is recomputed by ``diagnostics.paper_survey`` (family R), which
also checks the counts. The grid coordinates, 196 values of h and 161 values
of beta, are read from inputs/frozen/surveys/R_standard_grid.npz. Each cell
runs G for A_sym, eps = 1e-7, 1-beta evaluated at run time, from
X = (0.3, 0.4, -0.3), W = 0. It discards 100,000 iterates and measures the
leading FTLE over the next 10^7 iterates, recording the running log sum
every 10^6 measured iterates. The final 128 states give the return errors.

Panels A-F show 20,000 states (X1, X2) after 50,000 discarded iterates from
the same start (``kernels.atlases.portrait_orbit``) at the (h, beta) of
``Options.portraits``. A full run checks the panel arrays bit for bit
against the zero-memory manuscript run of 2026-11-18
(``diagnostics.zero_memory_checks.check_paper_arrays``).

The figure is 6.8 x 5.5 in. The atlas fills the top row, with a
three-column legend above it, a dashed line at h_* = 2e-7/1.18 and the six
sample points marked by their letters. In a full run the fifth class is
labelled "higher-period orbits" and its cells are circled. Panels A-F fill
the two rows below and are drawn in one colour.

Inputs
------
inputs/frozen/model/exact_model.json (A_sym); inputs/frozen/surveys/R_standard_grid.npz.

Outputs
-------
data/paper_survey.npz                     grid, FTLE, return errors, status, class, running log sums,
                                          block FTLEs
data/A_sym_h_beta_portraits.npz           panels A-F
figures/rmsprop_h_beta_atlas.pdf
"""

from dataclasses import dataclass

import numpy as np

from rmsprop_dynamics.constants import H_STAR_OUTSIDE, PAPER_START_Z0
from rmsprop_dynamics.diagnostics.paper_survey import mark_atlas_samples, paper_survey
from rmsprop_dynamics.diagnostics.survey import TWO_PARAMETER_LABELS
from rmsprop_dynamics.diagnostics.zero_memory_checks import check_paper_arrays
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.kernels.atlases import portrait_orbit
from rmsprop_dynamics.model.spec import a_sym_spec, load_exact_model
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import check_equal
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "fig10_h_beta_atlas"
TITLE = "Figure 10: (h, beta) atlas of RMSProp"
# Files this script reads (saved inputs, and outputs of other scripts) and writes.
INPUTS = (
    "inputs/frozen/checksums/array_hashes_zero_memory.json",
    "inputs/frozen/checksums/survey_array_hashes.json",
    "inputs/frozen/model/exact_model.json",
    "inputs/frozen/surveys/R_standard_grid.npz",
    "inputs/frozen/surveys/survey_prior_discard_kinds.npz",
)
OUTPUTS = (
    "outputs/fig10_h_beta_atlas/data/A_sym_h_beta_portraits.npz",
    "outputs/fig10_h_beta_atlas/data/paper_survey.npz",
    "outputs/fig10_h_beta_atlas/figures/rmsprop_h_beta_atlas.pdf",
)
PAPER_FIGURES = {"rmsprop_h_beta_atlas.pdf": "Parameter-Survey/rmsprop_h_beta_atlas.pdf"}


@dataclass(frozen=True)
class PlotLayout:
    """Plot geometry of Figure 10.

    Fields
    ------
    figsize               (6.8, 5.5) inches
    font_size             8 ('font.size', 'axes.labelsize', 'axes.titlesize'; DejaVu Serif)
    height_ratios         (2.25, 1, 1) of the atlas row and the two panel rows
    hspace, wspace        grid spacing (0.72, 0.36)
    h_star_line_width     0.7 (dashed line at h_*)
    legend_columns        3
    legend_font_size      6.8
    legend_anchor         (0.5, 1.02) (lower centre of the legend, above the atlas)
    legend_column_spacing 0.7;  legend_handle_length 1.0
    sample_offsets        point offsets of the letters A-F from their samples
    panel_title_size      6.6;  panel_title_pad 2
    periodic_marker_size  13 (panels A and F)
    cloud_marker_size     0.08;  cloud_alpha 0.4 (panels B-E)
    panel_color           '#145a87' (every portrait point)
    adjust                subplots_adjust (left, right, top, bottom) = (0.12, 0.98, 0.86, 0.10)
    dpi                   320 (rasterized parts)
    colors                class colours (grey, blue, green, vermilion, pink)
    """

    figsize: tuple = (6.8, 5.5)
    font_size: float = 8
    height_ratios: tuple = (2.25, 1, 1)
    hspace: float = .72
    wspace: float = .36
    h_star_line_width: float = 0.7
    legend_columns: int = 3
    legend_font_size: float = 6.8
    legend_anchor: tuple = (0.5, 1.02)
    legend_column_spacing: float = 0.7
    legend_handle_length: float = 1.0
    sample_offsets: tuple = ((0, -6), (-6, -5), (6, -5), (6, -5), (-6, -5), (-7, 0))
    panel_title_size: float = 6.6
    panel_title_pad: float = 2
    periodic_marker_size: float = 13
    cloud_marker_size: float = 0.08
    cloud_alpha: float = 0.4
    panel_color: str = "#145a87"
    adjust: tuple = (.12, .98, .86, .10)
    dpi: int = 320
    colors: tuple = ("#999999", "#0072B2", "#009E73", "#D55E00", "#CC79A7")


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the Figure 10 workflow (defaults = the manuscript figure).

    Fields
    ------
    style, design_width_pt  'paper', 468.0 (the printed width; see plotting.paper)
    portraits            (label, h, beta) of panels A-F (the manuscript samples)
    periodic_panels      panels drawn with large markers (A, F)
    portrait_burn, portrait_keep
                         discarded and kept iterates of the panels (50,000; 20,000)
    h_star_line          dashed line position (H_STAR_OUTSIDE = 2e-7/1.18)
    labels               legend labels; a full run replaces the last by "higher-period orbits"
    layout               PlotLayout
    """
    style: str = "paper"
    design_width_pt: float = 468.0

    portraits: tuple = (("A", 0.14e-6, .98), ("B", 1.01e-6, .98), ("C", 1.06e-6, .98),
                         ("D", 2.70e-6, .93), ("E", 2.39e-6, .90), ("F", 3.00e-6, .50))
    periodic_panels: tuple = ("A", "F")
    portrait_burn: int = 50_000
    portrait_keep: int = 20_000
    h_star_line: float = H_STAR_OUTSIDE
    labels: tuple = TWO_PARAMETER_LABELS
    layout: PlotLayout = PlotLayout()

    def __post_init__(self):
        super().__post_init__()
        require(len(self.portraits) == 6, "rmsprop_dynamics:fig10:BadPortraits", "the layout has six panels A-F")
        require(self.portrait_keep >= 2, "rmsprop_dynamics:fig10:BadKeep", "panels need at least two points")
        require(len(self.layout.colors) == len(self.labels) == 5, "rmsprop_dynamics:fig10:BadLegend",
                "five classes need five colours and labels")


def run(options=None):
    """Recompute the survey and the panels, draw Figure 10 and verify (see module docstring)."""
    options = options or Options()
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = a_sym_spec(model, "runtime")
    kind, data = paper_survey(ctx, "R", model.a)
    h = np.unique(data["h"])
    beta = np.unique(data["beta"])
    ordering = np.lexsort((data["h"], data["beta"]))
    ctx.check(check_equal("Manuscript grid dimensions", [h.size, beta.size], [196, 161], "Figure 10"))
    portraits = {label: portrait_orbit(model.a, hh, bb, model.epsilon, PAPER_START_Z0,
                                       burn=options.portrait_burn, keep=options.portrait_keep)
                 for label, hh, bb in options.portraits}
    ctx.save_npz("A_sym_h_beta_portraits.npz", **portraits)
    check_paper_arrays(ctx, "A_sym_h_beta_portraits.npz")
    _plot(ctx, options, h, beta, kind[ordering], portraits)
    return ctx.finish(model_binding(spec, model))


def _plot(ctx, options, h, beta, kind, portraits):
    """Draw the atlas, its legend and the sample letters above panels A-F."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator
    layout = options.layout
    apply_style("serif_dejavu_8", options.style, **{"font.size": layout.font_size,
                                                    "axes.labelsize": layout.font_size,
                                                    "axes.titlesize": layout.font_size})
    fig = plt.figure(figsize=layout.figsize)
    gs = fig.add_gridspec(3, 3, height_ratios=list(layout.height_ratios), hspace=layout.hspace,
                          wspace=layout.wspace)
    ax = fig.add_subplot(gs[0, :])
    colors = list(layout.colors)
    ax.pcolormesh(h * 1e6, beta, kind.reshape(beta.size, h.size), cmap=ListedColormap(colors),
                  norm=BoundaryNorm(np.arange(-0.5, len(colors) + 0.5, 1), len(colors)), shading="nearest",
                  rasterized=True)
    ax.axvline(options.h_star_line * 1e6, c="black", ls="--", lw=layout.h_star_line_width)
    ax.set(xlabel=r"$h\;(10^{-6})$", ylabel=r"memory decay $\beta$", xlim=(h.min() * 1e6, h.max() * 1e6))
    labels = list(options.labels)
    if not options.quick:
        labels[-1] = "higher-period orbits"
    ax.legend([Patch(facecolor=c) for c in colors], labels, ncol=layout.legend_columns, loc="lower center",
              bbox_to_anchor=layout.legend_anchor, frameon=False, fontsize=layout.legend_font_size,
              columnspacing=layout.legend_column_spacing, handlelength=layout.legend_handle_length)
    mark_atlas_samples(ax, options.portraits, list(layout.sample_offsets))
    if not options.quick:
        y, x = np.nonzero(kind.reshape(beta.size, h.size) == 4)
        ax.scatter(h[x] * 1e6, beta[y], s=13, facecolors="none", edgecolors="#CC79A7",
                   linewidths=1, zorder=4)
    for j, (label, hh, bb) in enumerate(options.portraits):
        row, col = j // 3 + 1, j % 3
        p = fig.add_subplot(gs[row, col])
        z = portraits[label]
        if label in options.periodic_panels:
            p.scatter(z[:, 0], z[:, 1], s=layout.periodic_marker_size, c=layout.panel_color, alpha=0.95,
                      marker="o", lw=0, rasterized=True)
        else:
            p.scatter(z[:, 0], z[:, 1], s=layout.cloud_marker_size, c=layout.panel_color, alpha=layout.cloud_alpha,
                      lw=0, rasterized=True)
        p.set_title(f"{label}: $h={hh * 1e6:.2f}$, $\\beta={bb:.2f}$", fontsize=layout.panel_title_size,
                    pad=layout.panel_title_pad)
        p.xaxis.set_major_locator(MaxNLocator(3))
        p.yaxis.set_major_locator(MaxNLocator(3))
        if col == 0:
            p.set_ylabel("$X_2$")
        p.set_xlabel("$X_1$")
    left, right, top, bottom = layout.adjust
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom)
    ctx.save_figure(fig, "rmsprop_h_beta_atlas.pdf", dpi=layout.dpi)
