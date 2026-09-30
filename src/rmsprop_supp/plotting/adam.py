"""Plot helpers and the shared gallery-figure workflow step of the autonomous-Adam figures (Section 8, S7-S15).

The drawing functions reproduce the drawing code of the legacy scripts
plot_asym_adam_atlas_gallery.py (``clean``, ``gallery``, ``atlas``, ``ftle``)
and plot_asym_adam_circles.py (``plot_small``, ``plot_continuation``,
``plot_supplement``). Every size, colour and spacing is an argument whose
default is the legacy value; they return matplotlib figures and the calling
workflow saves them.

``GalleryFigureOptions`` and ``run_gallery`` hold the steps that every
orbit-cloud gallery workflow (Figures 16, S7-S10, S12, S13, S15) shares:
read the shared/adam_gallery orbits of the chosen arithmetic, draw the
figure, check the caption configuration and upstream windows, compare every
panel with its legacy orbit (``diagnostics.clouds.gallery_panel_checks``) and,
optionally, draw and check the legacy_clang companion figure.

Not claimed
-----------
Drawing only; the plotted data are floating-point orbits and Newton solutions.
"""

from dataclasses import dataclass

import numpy as np

from ..errors import require
from ..kernels.adam import FP_CONTRACT_MODES
from ..verification import check_equal
from ..workflow import BaseOptions
from .style import BLUE, DARK_BLUE, ORANGE, apply_style

KIND_COLORS = ("#999999", "#0072B2", "#009E73", "#D55E00", "#CC79A7")
CLOUD_COLORINGS = ("uniform", "parity", "single")
UNIFORM_CLOUD_COLOR = DARK_BLUE


def parity_class_points(xy, stride=4):
    """The points shown in a gallery panel: G steps 0, 1, stride, stride+1, ...

    Inputs
    ------
    xy     : (n, 2) X1, X2 of consecutive G steps
    stride : spacing within each parity class (4 = "every fourth state")

    Outputs
    -------
    (m, 2) array of the rows k with k mod stride in {0, 1}, in increasing k
    (both parity classes of the two-step alternation, every stride-th step of each).
    """
    k = np.arange(xy.shape[0])
    return xy[(k % stride == 0) | (k % stride == 1)]


def gallery_panel(ax, xy, beta1, coloring="uniform", stride=4, size=0.12, single_size=0.16, single_stride=3,
                  colors=(BLUE, ORANGE), uniform_color=UNIFORM_CLOUD_COLOR, single_color=DARK_BLUE, alpha=0.6,
                  single_alpha=0.65, title=True):
    """Draw one orbit cloud in the X1-X2 plane (legacy ``clean``).

    Inputs
    ------
    ax       : matplotlib axes
    xy       : (n, 2) X1, X2 of consecutive G steps
    beta1    : momentum shown in the title ``beta_1 = <beta1:g>``
    coloring : 'uniform' (default) draws the states at G steps 0, 1, 4, 5, 8, 9, ...
               (every fourth G step of each parity class, ``stride`` = 4) in one
               colour, ``uniform_color``;
               'parity' draws the same points with G steps 0, 4, 8, ... in colors[0]
               and 1, 5, 9, ... in colors[1] (the published figures; where the two
               classes overlap the colours mix);
               'single' draws every ``single_stride``-th G step in ``single_color``
               (legacy ``clean(parity=False)``)
    size, alpha                 : marker size and opacity of 'uniform' and 'parity'
    colors, uniform_color       : colours of 'parity' and 'uniform'
    single_size, single_stride, single_color, single_alpha : style of 'single'
    title    : draw the beta1 title

    Outputs
    -------
    None (draws on ``ax``).
    """
    require(coloring in CLOUD_COLORINGS, "rmsprop_supp:plotting:BadColoring", f"coloring={coloring!r}")
    if coloring == "uniform":
        points = parity_class_points(xy, stride)
        ax.scatter(points[:, 0], points[:, 1], s=size, c=uniform_color, alpha=alpha, lw=0, rasterized=True)
    elif coloring == "parity":
        ax.scatter(xy[::stride, 0], xy[::stride, 1], s=size, c=colors[0], alpha=alpha, lw=0, rasterized=True)
        ax.scatter(xy[1::stride, 0], xy[1::stride, 1], s=size, c=colors[1], alpha=alpha, lw=0, rasterized=True)
    else:
        ax.scatter(xy[::single_stride, 0], xy[::single_stride, 1], s=single_size, c=single_color,
                   alpha=single_alpha, lw=0, rasterized=True)
    if title:
        ax.set_title(fr"$\beta_1={beta1:g}$", fontsize=8, pad=3)
    ax.tick_params(labelsize=6, length=2, pad=1)
    ax.set_xlabel("$X_1$", fontsize=8)


def gallery_figure(gallery, h, beta1s, cols=3, coloring="uniform", width=6.8, row_height=1.85, stride=4):
    """Grid of orbit-cloud panels at one learning rate (legacy ``gallery``).

    Inputs
    ------
    gallery : kernels.adam.AdamGalleryResult
    h       : learning rate of the panels
    beta1s  : momenta in reading order
    cols    : panels per row (3)
    coloring, stride : as in ``gallery_panel``
    width, row_height : figure size in inches (6.8, 1.85 per row)

    Outputs
    -------
    matplotlib Figure (legacy spacing: left .085, right .99, top .89/.94,
    bottom .19/.09 for one/several rows, wspace .31, hspace .47).
    """
    import matplotlib.pyplot as plt
    rows = int(np.ceil(len(beta1s) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(width, row_height * rows), squeeze=False)
    for j, beta1 in enumerate(beta1s):
        ax = axes.flat[j]
        gallery_panel(ax, gallery.panel(h, beta1), beta1, coloring, stride)
        if j % cols == 0:
            ax.set_ylabel("$X_2$", fontsize=8)
    for ax in axes.flat[len(beta1s):]:
        ax.axis("off")
    fig.subplots_adjust(left=.085, right=.99, top=.89 if rows == 1 else .94, bottom=.19 if rows == 1 else .09,
                        wspace=.31, hspace=.47)
    return fig


def atlas_figure(h_sorted, beta1_grid, kind_map, threshold_h, gallery, portraits, width=6.8, height=4.1,
                 colors=KIND_COLORS, labels=("origin", "period two", "invariant circles / tori",
                                             "chaotic dynamics", "other samples"), coloring="uniform"):
    """Figure 18: class map in the (h, beta1) plane plus five orbit panels (legacy ``atlas``).

    Inputs
    ------
    h_sorted    : (n_h,) learning rates in increasing order
    beta1_grid  : (n_beta1,) momenta
    kind_map    : (n_beta1, n_h) classes 0..4
    threshold_h : (n_beta1,) dashed threshold curve h(beta1)
    gallery     : AdamGalleryResult holding the portrait orbits
    portraits   : ((label, h, beta1), ...) five panels A-E
    width, height, colors, labels : figure size, class colours and legend labels (legacy values)
    coloring    : colouring of the orbit panels ('uniform' default, 'parity' as published;
                  see ``gallery_panel``)

    Outputs
    -------
    matplotlib Figure.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch
    fig = plt.figure(figsize=(width, height))
    grid = fig.add_gridspec(2, 5, height_ratios=[3.4, 1], hspace=.40, wspace=.22)
    ax = fig.add_subplot(grid[0, :])
    ax.pcolormesh(h_sorted * 1e6, beta1_grid, kind_map, cmap=ListedColormap(list(colors)),
                  norm=BoundaryNorm(np.arange(-.5, 5.5), 5), shading="nearest", rasterized=True)
    ax.plot(threshold_h * 1e6, beta1_grid, c="black", ls="--", lw=.8)
    ax.set(xlim=(h_sorted.min() * 1e6, h_sorted.max() * 1e6), xlabel=r"$h\;(10^{-6})$", ylabel=r"$\beta_1$")
    ax.legend([Patch(facecolor=c) for c in colors], list(labels), ncol=5, loc="upper center",
              bbox_to_anchor=(.5, 1.17), frameon=False, fontsize=6.6, columnspacing=.6, handlelength=.9)
    for j, (label, h, beta1) in enumerate(portraits):
        panel = fig.add_subplot(grid[1, j])
        gallery_panel(panel, gallery.panel(h, beta1), beta1, coloring)
        panel.set_title(fr"{label}: $h={h * 1e6:.2f},\;\beta_1={beta1:.2f}$", fontsize=6.9, pad=2)
        panel.set_xticks([])
        panel.set_yticks([])
        if j == 0:
            panel.set_ylabel("$X_2$")
    fig.subplots_adjust(left=.085, right=.99, top=.87, bottom=.10)
    return fig


def ftle_scan_figure(beta1, ftle, beta1_star, width=6.8, height=2.65, xlim=(0, .8)):
    """Fig. S14: leading FTLE per Adam step versus beta1 with the threshold beta1* (legacy ``ftle``).

    Inputs
    ------
    beta1, ftle : (n,) momenta and exponents per G step
    beta1_star  : position of the dashed origin-stability line
    width, height, xlim : figure size and beta1 axis range (legacy values)

    Outputs
    -------
    matplotlib Figure.
    """
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(width, height))
    ax.plot(beta1, ftle, c=BLUE, lw=1, marker="o", markersize=2)
    ax.axhline(0, c="black", lw=.6)
    ax.axvline(beta1_star, c=ORANGE, ls="--", lw=.8)
    ax.set(xlabel=r"$\beta_1$", ylabel="leading exponent per Adam step", xlim=xlim)
    fig.subplots_adjust(left=.12, right=.99, top=.95, bottom=.2)
    return fig


def small_circles_figure(curves, width=6.8, height=2.0, colors=(BLUE, ORANGE)):
    """Figure 15: X1-X3 projections of circle pairs (legacy ``plot_small``).

    Inputs
    ------
    curves : list of (u, v, beta1) with u, v (n, 9) the two components
    width, height, colors : figure size and component colours (legacy values)

    Outputs
    -------
    matplotlib Figure.
    """
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(curves), figsize=(width, height), sharex=True, sharey=True)
    for ax, (u, v, beta1) in zip(axes, curves):
        ax.plot(u[:, 0], u[:, 2], c=colors[0], lw=1)
        ax.plot(v[:, 0], v[:, 2], c=colors[1], lw=1)
        ax.set_title(fr"$\beta_1={beta1:.2f}$")
        ax.set_xlabel("$X_1$")
    axes[0].set_ylabel("$X_3$")
    fig.subplots_adjust(left=.08, right=.99, top=.88, bottom=.24, wspace=.09)
    return fig


def continuation_figure(curves, last, width=6.8, height=2.8, cmap_range=(.05, .85)):
    """Figure 17: X1-X3 and M1-M3 projections of selected continuation nodes (legacy ``plot_continuation``).

    Inputs
    ------
    curves : list of (u, v, beta1) for the coloured nodes
    last   : (u, v, beta1) of the last node, marked by black diamonds at phase 0
    width, height, cmap_range : figure size and viridis range (legacy values)

    Outputs
    -------
    matplotlib Figure.
    """
    import matplotlib.pyplot as plt
    colors = plt.cm.viridis(np.linspace(cmap_range[0], cmap_range[1], len(curves)))
    fig, axes = plt.subplots(1, 2, figsize=(width, height))
    for (u, v, beta1), color in zip(curves, colors):
        for ax, p, q in [(axes[0], 0, 2), (axes[1], 3, 5)]:
            ax.plot(u[:, p], u[:, q], c=color, lw=1, label=fr"$\beta_1={beta1:.3f}$")
            ax.plot(v[:, p], v[:, q], c=color, lw=1)
    u, v, beta1 = last
    axes[0].scatter([u[0, 0], v[0, 0]], [u[0, 2], v[0, 2]], marker="D", s=13, c="black",
                    label=fr"$\beta_1={beta1:.3f}$")
    axes[1].scatter([u[0, 3], v[0, 3]], [u[0, 5], v[0, 5]], marker="D", s=13, c="black")
    for ax, title, xlabel, ylabel in zip(axes, ["(a) Spatial", "(b) Momentum"], ["$X_1$", "$M_1$"],
                                         ["$X_3$", "$M_3$"]):
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, fontsize=7)
    fig.subplots_adjust(left=.08, right=.99, top=.9, bottom=.25, wspace=.20)
    return fig


def continued_circles_figure(branches, width=6.8, height=4.25, cmap_range=(.05, .85)):
    """Fig. S11: X and M projections of two continued branches (legacy ``plot_supplement``).

    Inputs
    ------
    branches : list of (h, [(u, v, beta1), ...]) per column
    width, height, cmap_range : figure size and viridis range (legacy values)

    Outputs
    -------
    matplotlib Figure.
    """
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(width, height))
    for col, (h, curves) in enumerate(branches):
        colors = plt.cm.viridis(np.linspace(cmap_range[0], cmap_range[1], len(curves)))
        for (u, v, beta1), color in zip(curves, colors):
            for row, p, q in [(0, 0, 2), (1, 3, 5)]:
                ax = axes[row, col]
                ax.plot(u[:, p], u[:, q], c=color, lw=.9, label=fr"$\beta_1={beta1:.3f}$")
                ax.plot(v[:, p], v[:, q], c=color, lw=.9)
        for row in range(2):
            axes[row, col].set_xlabel("$X_1$" if row == 0 else "$M_1$")
            axes[row, col].set_ylabel("$X_3$" if row == 0 else "$M_3$")
            if row == 0:
                axes[row, col].set_title(fr"$h={h * 1e7:.4f}\times10^{{-7}}$", fontsize=8)
    fig.subplots_adjust(left=.09, right=.98, top=.91, bottom=.11, wspace=.21, hspace=.32)
    return fig


# ---------------------------------------------------------------------------
# shared step of the orbit-cloud gallery workflows
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GalleryFigureOptions(BaseOptions):
    """Options shared by the orbit-cloud gallery workflows (each workflow sets h and beta1s).

    Fields (besides BaseOptions)
    ------
    h                 learning rate of the panels (set by each workflow)
    beta1s            momenta in reading order (set by each workflow)
    cols              panels per row (3)
    stride            plotted G-step stride per parity class (4, "every fourth state")
    width, row_height figure size in inches (6.8, 1.85 per row)
    dpi               savefig resolution of the rasterized scatter (300)
    cloud_band        statistical band of the cloud statistics (0.02 of the legacy scale)
    occupancy_band    statistical band [1/band, band] of the occupied-cell ratio (1.33)
    fp_contract       arithmetic of the plotted orbits: 'off' (default; the FMA-free
                      reference, data/adam_gallery.npz) or 'legacy_clang' (the fused
                      multiply-adds of the legacy clang build, data/adam_gallery_legacy_clang.npz;
                      regenerates the published panels exactly, checked bit for bit)
    companion_figure  with fp_contract='off', also draw '<stem>_legacy_clang.pdf' from the
                      legacy_clang orbits and check it bit for bit (False)
    coloring          'uniform' (default: both parity classes in one colour, #145a87) or
                      'parity' (the published alternating blue/orange colouring); the
                      plotted points are the same in both
    """

    h: float = 1.92e-6
    beta1s: tuple = (0.0,)
    cols: int = 3
    stride: int = 4
    width: float = 6.8
    row_height: float = 1.85
    dpi: int = 300
    cloud_band: float = 0.02
    occupancy_band: float = 1.33
    fp_contract: str = "off"
    companion_figure: bool = False
    coloring: str = "uniform"

    def __post_init__(self):
        super().__post_init__()
        require(self.h > 0 and len(self.beta1s) >= 1 and all(0 <= b < 1 for b in self.beta1s),
                "rmsprop_supp:adam_gallery_figure:BadPanels", f"h={self.h}, beta1s={self.beta1s}")
        require(self.cols >= 1 and self.stride >= 1 and self.width > 0 and self.row_height > 0 and self.dpi > 0,
                "rmsprop_supp:adam_gallery_figure:BadLayout", "layout values must be positive")
        require(self.cloud_band > 0 and self.occupancy_band > 1, "rmsprop_supp:adam_gallery_figure:BadBand",
                f"cloud_band={self.cloud_band}, occupancy_band={self.occupancy_band}")
        require(self.fp_contract in FP_CONTRACT_MODES, "rmsprop_supp:adam_gallery_figure:BadContract",
                f"fp_contract={self.fp_contract!r}")
        require(self.coloring in CLOUD_COLORINGS, "rmsprop_supp:adam_gallery_figure:BadColoring",
                f"coloring={self.coloring!r}")


def render_gallery(gallery, options):
    """Draw the gallery figure of ``options`` in the published style.

    Inputs
    ------
    gallery : kernels.adam.AdamGalleryResult
    options : GalleryFigureOptions (h, beta1s, layout, style)

    Outputs
    -------
    matplotlib Figure (DejaVu Serif 8 pt preset ``serif_dejavu_8``, as the legacy script).
    """
    apply_style("serif_dejavu_8", options.style)
    return gallery_figure(gallery, options.h, options.beta1s, cols=options.cols, coloring=options.coloring,
                          width=options.width, row_height=options.row_height, stride=options.stride)


def run_gallery(ctx, options, figure_name, reference, caption):
    """Shared step of the gallery workflows: draw the figure(s) and record the gallery checks.

    Inputs
    ------
    ctx         : workflow.WorkflowContext of the calling workflow
    options     : GalleryFigureOptions (or a subclass)
    figure_name : output name of the main figure (the paper asset's name)
    reference   : the workflow's reference_values.json, with
                  'caption' {h, beta1s, stride, burn, measure, kept} (the caption values),
                  'panels' (legacy panel statistics and content hashes) and 'panels_source'
    caption     : source string of the caption (e.g. 'supplement caption fig:...')

    Outputs
    -------
    The AdamGalleryResult that was plotted. Checks recorded: config (h, beta1
    list, stride), upstream windows (full runs), the panel checks of
    ``diagnostics.clouds.gallery_panel_checks`` in the chosen arithmetic, and,
    for the companion figure, the bitwise legacy_clang checks.
    """
    from ..diagnostics.clouds import gallery_panel_checks
    from ..kernels.adam import data_file, load_gallery

    expected = reference["caption"]
    upstream = ctx.upstream("adam_gallery") / "data"
    gallery = load_gallery(upstream / data_file("adam_gallery", options.fp_contract))
    ctx.save_figure(render_gallery(gallery, options), figure_name, dpi=options.dpi)
    ctx.check(check_equal("h", options.h, expected["h"], caption),
              check_equal("beta1 panels", list(options.beta1s), list(expected["beta1s"]), caption),
              check_equal("plotted stride", options.stride, expected["stride"], caption))
    if not options.quick:
        measures = sorted({gallery.measure_of(options.h, b) for b in options.beta1s})
        ctx.check(check_equal("upstream burn / measure / kept (G steps)", [gallery.burn, measures, gallery.kept],
                              [expected["burn"], [expected["measure"]], expected["kept"]], caption))
        checks, _ = gallery_panel_checks(gallery, reference["panels"], reference["panels_source"], options.fp_contract,
                                         options.cloud_band, options.occupancy_band)
        ctx.check(*checks)
    if options.companion_figure and options.fp_contract == "off":
        legacy = load_gallery(upstream / data_file("adam_gallery", "legacy_clang"))
        stem = figure_name[:-4] if figure_name.endswith(".pdf") else figure_name
        ctx.save_figure(render_gallery(legacy, options), f"{stem}_legacy_clang.pdf", dpi=options.dpi)
        if not options.quick:
            checks, _ = gallery_panel_checks(legacy, reference["panels"], reference["panels_source"], "legacy_clang",
                                             label="companion ")
            ctx.check(*checks)
    ctx.note(fp_contract=options.fp_contract)
    return gallery
