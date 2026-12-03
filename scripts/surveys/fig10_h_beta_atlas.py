"""Figure 10: the (h, beta) class map of epsilon-outside RMSProp with A (Section 8.2), with panels A-F.

Classifies the 196 x 161 grid of inputs/saved/surveys/R_grid.npz by the survey classification rule
(tau = 2e-4, delta = 1e-6). Each cell runs G with the matrix A, eps = 1e-7 (1-beta evaluated at run time) from
X = (0.3, 0.4, -0.3), W = 0, discards 100,000 iterates and measures the leading FTLE over the next 10^7; the
final 128 states give the return errors. Panels A-F show 20,000 states (X1, X2) after 50,000 discarded iterates
from the same start. The dashed line is h_* = 2e-7/1.18, and in a full run the cells of the fifth class are
circled and labelled "higher-period orbits".
"""

from dataclasses import dataclass

import numpy as np

from rmsprop_dynamics.constants import H_STAR_OUTSIDE, PAPER_START_Z0
from rmsprop_dynamics.diagnostics.paper_survey import mark_atlas_samples, paper_survey
from rmsprop_dynamics.diagnostics.survey import H_BETA_LEGEND_LABELS
from rmsprop_dynamics.diagnostics.paper_array_checks import check_paper_arrays
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.kernels.atlases import portrait_orbit
from rmsprop_dynamics.model.spec import model_spec, load_exact_model
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import check_equal
from rmsprop_dynamics.context import BaseOptions, ScriptContext, model_binding

SCRIPT_ID = "fig10_h_beta_atlas"
TITLE = "Figure 10: (h, beta) atlas of RMSProp"
INPUTS = (
    "inputs/saved/checksums/array_hashes_paper_runs.json",
    "inputs/saved/checksums/survey_array_hashes.json",
    "inputs/saved/model/exact_model.json",
    "inputs/saved/surveys/R_grid.npz",
    "inputs/saved/surveys/survey_short_discard_kinds.npz",
)
OUTPUTS = (
    "outputs/fig10_h_beta_atlas/data/h_beta_portraits.npz",
    "outputs/fig10_h_beta_atlas/data/paper_survey.npz",
    "outputs/fig10_h_beta_atlas/figures/rmsprop_h_beta_atlas.pdf",
)
PAPER_FIGURES = {"rmsprop_h_beta_atlas.pdf": "Parameter-Survey/rmsprop_h_beta_atlas.pdf"}


@dataclass(frozen=True)
class PlotLayout:
    """Sizes, spacing, marker styles and colours of Figure 10; the defaults give the paper's figure."""

    figsize: tuple = (6.8, 5.5)  # inches
    font_size: float = 8  # text, axis labels and titles (DejaVu Serif; STIX with style='paper')
    height_ratios: tuple = (2.25, 1, 1)  # the atlas row and the two panel rows
    hspace: float = .72
    wspace: float = .36
    h_star_line_width: float = 0.7  # dashed line at h_*
    legend_columns: int = 3
    legend_font_size: float = 6.8
    legend_anchor: tuple = (0.5, 1.02)  # lower centre of the legend, above the atlas
    legend_column_spacing: float = 0.7
    legend_handle_length: float = 1.0
    sample_offsets: tuple = ((0, -6), (-6, -5), (6, -5), (6, -5), (-6, -5), (-7, 0))  # letter offsets in points
    panel_title_size: float = 6.6
    panel_title_pad: float = 2
    periodic_marker_size: float = 13  # panels A and F
    cloud_marker_size: float = 0.08  # panels B-E
    cloud_alpha: float = 0.4  # panels B-E
    panel_color: str = "#145a87"  # every portrait point
    adjust: tuple = (.12, .98, .86, .10)  # subplots_adjust left, right, top, bottom
    dpi: int = 320  # resolution of the rasterized parts
    colors: tuple = ("#999999", "#0072B2", "#009E73", "#D55E00", "#CC79A7")  # one per class


@dataclass(frozen=True)
class Options(BaseOptions):
    """Settings of Figure 10: panel orbits A-F, stability line, labels and layout; the defaults draw it as printed."""
    style: str = "paper"  # 'paper' draws the figure as printed
    design_width_pt: float = 468.0  # design width in pt (the text is 9 pt at this width)

    # (label, h, beta) of panels A-F.
    portraits: tuple = (("A", 0.14e-6, .98), ("B", 1.01e-6, .98), ("C", 1.06e-6, .98),
                         ("D", 2.70e-6, .93), ("E", 2.39e-6, .90), ("F", 3.00e-6, .50))
    periodic_panels: tuple = ("A", "F")  # panels drawn with large markers
    portrait_burn: int = 50_000  # discarded iterates of each panel
    portrait_keep: int = 20_000  # plotted iterates of each panel
    h_star_line: float = H_STAR_OUTSIDE  # position of the dashed line, 2e-7/1.18
    labels: tuple = H_BETA_LEGEND_LABELS  # legend labels; a full run names the last "higher-period orbits", as printed
    layout: PlotLayout = PlotLayout()

    def __post_init__(self):
        """Check that there are six panels, enough plotted states, and five colours and labels."""
        super().__post_init__()
        require(len(self.portraits) == 6, "rmsprop_dynamics:fig10:BadPortraits", "the layout has six panels A-F")
        require(self.portrait_keep >= 2, "rmsprop_dynamics:fig10:BadKeep", "panels need at least two points")
        require(len(self.layout.colors) == len(self.labels) == 5, "rmsprop_dynamics:fig10:BadLegend",
                "five classes need five colours and labels")


def run(options=None):
    """Recompute the RMSProp survey in (h, beta) and the six panel orbits, draw Figure 10 and run the checks.

    ``paper_survey`` classifies every grid cell and, in a full run, compares the arrays and class counts
    with the saved hashes and the paper. The orbits of panels A-F are computed here and compared with
    their saved hashes.
    """
    options = options or Options()
    ctx = ScriptContext(__file__, SCRIPT_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = model_spec(model, "runtime")
    kind, data = paper_survey(ctx, "R", model.a)
    h = np.unique(data["h"])
    beta = np.unique(data["beta"])
    ordering = np.lexsort((data["h"], data["beta"]))
    ctx.check(check_equal("Manuscript grid dimensions", [h.size, beta.size], [196, 161], "Table SM2"))
    portraits = {label: portrait_orbit(model.a, hh, bb, model.epsilon, PAPER_START_Z0,
                                       burn=options.portrait_burn, keep=options.portrait_keep)
                 for label, hh, bb in options.portraits}
    ctx.save_npz("h_beta_portraits.npz", **portraits)
    check_paper_arrays(ctx, "h_beta_portraits.npz")
    _plot(ctx, options, h, beta, kind[ordering], portraits)
    return ctx.finish(model_binding(spec, model))


def _plot(ctx, options, h, beta, kind, portraits):
    """Draw Figure 10: the class map with the dashed line h_* and the sample letters, above the orbit panels A-F.

    ``kind`` holds the class of each cell, ordered by beta and then h; ``portraits`` maps the letter of a
    panel to its states.
    """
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
    # Circle the cells of the fifth class, which are too few to see otherwise.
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
