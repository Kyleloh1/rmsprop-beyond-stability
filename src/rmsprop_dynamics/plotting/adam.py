"""Plot helpers and the shared gallery-figure workflow step of the autonomous-Adam figures (Section 9, Figs. SM10-SM17).

The drawing functions reproduce the drawing code of the legacy scripts
plot_asym_adam_atlas_gallery.py (``clean``, ``gallery``, ``atlas``, ``ftle``)
and plot_asym_adam_circles.py (``plot_small``, ``plot_continuation``,
``plot_supplement``). Every size, colour and spacing is an argument whose
default is the legacy value; they return matplotlib figures and the calling
workflow saves them.

``GalleryFigureOptions`` and ``run_gallery`` hold the steps that every
orbit-cloud gallery workflow (Figures SM11-SM16, and the extras workflows of
the 2026-09-30 Figures 16 and S15) shares:
read the workflows/adam/adam_gallery orbits of the chosen arithmetic, draw the
figure, check the caption configuration and upstream windows, compare every
panel with its legacy orbit (``diagnostics.clouds.gallery_panel_checks``) and,
optionally, draw and check the legacy_clang companion figure.

Submitted-manuscript layout
---------------------------
The galleries of the submitted manuscript (supplement Figures SM11-SM16) were
restyled after the legacy drawing: a wider page and new subplot spacing
(a_current_draft_paper/reports/supplement_tone_typography_2026-10-08/replot.py),
math-text tick labels, enlarged markers for orbits at the origin and for a
period-two orbit with an "origin" label
(reports/figure_audit_doubling_2026-10-19/revise_figures.py, enlarge_period_two.py),
and for SM15 a panel in units of 1e-4, fixed ticks and two-decimal titles
(reports/figure_fixes_2026-11-18/sm16/render_sm16.py). The earlier steps
edited the PDF files; here every one is a documented ``GalleryFigureOptions``
field (``margins``, ``math_text``, ``title_format``, ``origin_panels``,
``period_two_panels``, ``scaled_panels``, ``panel_ticks`` and the marker
fields) whose default keeps the legacy drawing. The workflows set them in
their ``PAPER_OPTIONS``.

Not claimed
-----------
Drawing only; the plotted data are floating-point orbits and Newton solutions.
"""

import functools
import math
from dataclasses import dataclass

import numpy as np

from ..errors import require
from ..kernels.adam import FP_CONTRACT_MODES
from ..verification import check_bound, check_equal
from ..workflow import BaseOptions
from .style import BLUE, DARK_BLUE, ORANGE, apply_style

KIND_COLORS = ("#999999", "#0072B2", "#009E73", "#D55E00", "#CC79A7")
CLOUD_COLORINGS = ("uniform", "parity", "single")
UNIFORM_CLOUD_COLOR = DARK_BLUE
# Enlarged markers of the submitted figures (reportlab setFillColorRGB(0, .32, .55), radius 2.3 pt).
MARKER_COLOR = (0.0, 0.32, 0.55)
MARKER_RADIUS_PT = 2.3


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


def unit_label(name, unit):
    """Axis label of a coordinate plotted in units of a power of ten.

    Inputs
    ------
    name : math-text name, e.g. '$X_1$'
    unit : 1 or a power of ten (e.g. 1e-4)

    Outputs
    -------
    ``name`` for unit 1, else e.g. '$X_1$ ($10^{-4}$)'.
    """
    if unit == 1:
        return name
    exponent = round(math.log10(unit))
    require(unit > 0 and math.isclose(unit, 10.0 ** exponent, rel_tol=1e-12), "rmsprop_dynamics:plotting:BadUnit",
            f"unit={unit!r} is not a power of ten")
    return fr"{name} ($10^{{{exponent}}}$)"


def gallery_panel(ax, xy, beta1, coloring="uniform", stride=4, size=0.12, single_size=0.16, single_stride=3,
                  colors=(BLUE, ORANGE), uniform_color=UNIFORM_CLOUD_COLOR, single_color=DARK_BLUE, alpha=0.6,
                  single_alpha=0.65, title=True, title_format="g", unit=1.0, unit_pad=0.2):
    """Draw one orbit cloud in the X1-X2 plane (legacy ``clean``).

    Inputs
    ------
    ax       : matplotlib axes
    xy       : (n, 2) X1, X2 of consecutive G steps
    beta1    : momentum shown in the title ``beta_1 = <beta1:title_format>``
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
    title_format : format spec of beta1 in the title ('g', legacy; '.2f' gives 0.00, 0.02, ...)
    unit     : 1 (default) or a power of ten; the panel then plots X / unit, labels its
               x axis '$X_1$ ($10^{n}$)', shows no offset text and pads the limits by
               ``unit_pad`` times the data span on each side (matplotlib's default is 0.05)
    unit_pad : padding fraction of a panel with ``unit`` != 1 (0.2)

    Outputs
    -------
    None (draws on ``ax``).
    """
    require(coloring in CLOUD_COLORINGS, "rmsprop_dynamics:plotting:BadColoring", f"coloring={coloring!r}")
    xy = xy / unit if unit != 1 else xy
    if coloring == "uniform":
        points = parity_class_points(xy, stride)
        ax.scatter(points[:, 0], points[:, 1], s=size, c=uniform_color, alpha=alpha, lw=0, rasterized=True)
    elif coloring == "parity":
        points = parity_class_points(xy, stride)
        ax.scatter(xy[::stride, 0], xy[::stride, 1], s=size, c=colors[0], alpha=alpha, lw=0, rasterized=True)
        ax.scatter(xy[1::stride, 0], xy[1::stride, 1], s=size, c=colors[1], alpha=alpha, lw=0, rasterized=True)
    else:
        points = xy[::single_stride]
        ax.scatter(xy[::single_stride, 0], xy[::single_stride, 1], s=single_size, c=single_color,
                   alpha=single_alpha, lw=0, rasterized=True)
    if title:
        ax.set_title(fr"$\beta_1={beta1:{title_format}}$", fontsize=8, pad=3)
    ax.tick_params(labelsize=6, length=2, pad=1)
    ax.set_xlabel(unit_label("$X_1$", unit), fontsize=8)
    if unit != 1:
        lo, hi = points.min(axis=0), points.max(axis=0)
        span = hi - lo
        ax.set_xlim(lo[0] - unit_pad * span[0], hi[0] + unit_pad * span[0])
        ax.set_ylim(lo[1] - unit_pad * span[1], hi[1] + unit_pad * span[1])
        for axis in (ax.xaxis, ax.yaxis):
            axis.get_major_formatter().set_useOffset(False)
            axis.get_major_formatter().set_scientific(False)


def gallery_figure(gallery, h, beta1s, cols=3, coloring="uniform", width=6.8, row_height=1.85, stride=4,
                   margins=(), title_format="g", scaled_panels=(), unit_pad=0.2, panel_ticks=(), math_text=False):
    """Grid of orbit-cloud panels at one learning rate (legacy ``gallery``).

    Inputs
    ------
    gallery : kernels.adam.AdamGalleryResult
    h       : learning rate of the panels
    beta1s  : momenta in reading order
    cols    : panels per row (3)
    coloring, stride, title_format : as in ``gallery_panel``
    width, row_height : figure size in inches (6.8, 1.85 per row)
    margins : () for the legacy spacing, or (left, right, bottom, top, wspace, hspace)
              passed to ``Figure.subplots_adjust``
    scaled_panels : ((beta1, unit), ...) panels drawn in units of ``unit`` (see
              ``gallery_panel``); such a panel always gets the y label '$X_2$ ($10^{n}$)'
    unit_pad : padding fraction of the scaled panels (0.2)
    panel_ticks : ((beta1, xticks, yticks), ...) fixed tick positions in plotted
              units; an empty tuple keeps that axis's automatic ticks
    math_text : set tick labels and offsets of every ScalarFormatter in math text
              (``useMathText``; the 2026-10-08 restyle of the submitted figures)

    Outputs
    -------
    matplotlib Figure (legacy spacing: left .085, right .99, top .89/.94,
    bottom .19/.09 for one/several rows, wspace .31, hspace .47). ``fig.axes[j]``
    is the panel of ``beta1s[j]``.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, ScalarFormatter
    units = dict(scaled_panels)
    ticks = {b: (xt, yt) for b, xt, yt in panel_ticks}
    rows = int(np.ceil(len(beta1s) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(width, row_height * rows), squeeze=False)
    for j, beta1 in enumerate(beta1s):
        ax = axes.flat[j]
        unit = units.get(beta1, 1.0)
        gallery_panel(ax, gallery.panel(h, beta1), beta1, coloring, stride, title_format=title_format, unit=unit,
                      unit_pad=unit_pad)
        if j % cols == 0 or unit != 1:
            ax.set_ylabel(unit_label("$X_2$", unit), fontsize=8)
        xt, yt = ticks.get(beta1, ((), ()))
        if len(xt):
            ax.xaxis.set_major_locator(FixedLocator(list(xt)))
        if len(yt):
            ax.yaxis.set_major_locator(FixedLocator(list(yt)))
    for ax in axes.flat[len(beta1s):]:
        ax.axis("off")
    if math_text:
        for ax in axes.flat[:len(beta1s)]:
            for axis in (ax.xaxis, ax.yaxis):
                if isinstance(axis.get_major_formatter(), ScalarFormatter):
                    axis.get_major_formatter().set_useMathText(True)
    if margins:
        left, right, bottom, top, wspace, hspace = margins
        fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top, wspace=wspace, hspace=hspace)
    else:
        fig.subplots_adjust(left=.085, right=.99, top=.89 if rows == 1 else .94, bottom=.19 if rows == 1 else .09,
                            wspace=.31, hspace=.47)
    return fig


def add_page_frame(fig, inset_in):
    """Make the tight bounding box of ``fig`` span the whole figure.

    Inputs
    ------
    fig      : matplotlib Figure
    inset_in : inset of the frame from the figure edges in inches (> 0); equal to the
               ``pad_inches`` of a tight save (0.1 in ``plotting.paper``)

    Outputs
    -------
    None. Adds a rectangle with no fill and no edge (nothing is painted)
    ``inset_in`` inside the figure edges. A tight save with
    ``pad_inches = inset_in`` then keeps the whole figure as the page, as a save
    without a tight bounding box would, so the axes keep their positions on the
    page. (The PDF renderer measures text a few points differently from Agg, so
    a layout fitted to Agg text extents is otherwise cropped differently.)
    """
    from matplotlib.patches import Rectangle
    require(inset_in > 0, "rmsprop_dynamics:plotting:BadInset", f"inset_in={inset_in!r}")
    width, height = fig.get_size_inches()
    fx, fy = inset_in / width, inset_in / height
    fig.add_artist(Rectangle((fx, fy), 1 - 2 * fx, 1 - 2 * fy, transform=fig.transFigure, fill=False,
                             edgecolor="none", linewidth=0))


@functools.lru_cache(maxsize=None)
def _fixed_size_annotation_class():
    """matplotlib Annotation subclass that keeps its font size (built on first use; matplotlib is imported late)."""
    from matplotlib.text import Annotation

    class FixedSizeAnnotation(Annotation):
        """Annotation that ignores later font-size changes.

        ``plotting.paper.set_uniform_text`` sets every text object of a paper
        figure to one size; this label keeps the size it was created with.
        """

        def set_fontsize(self, fontsize):
            super().set_fontsize(getattr(self, "fixed_size", fontsize))

    return FixedSizeAnnotation


def mark_points(ax, points, radius_pt=MARKER_RADIUS_PT, color=MARKER_COLOR, label=None, label_pt=0.0,
                label_offset_pt=(5.0, 5.0)):
    """Enlarged filled-circle markers on an orbit panel, with an optional label at the first point.

    Inputs
    ------
    ax        : matplotlib axes of the panel
    points    : (k, 2) points in the panel's plotted units
    radius_pt : marker radius in points (2.3)
    color     : marker and label colour (RGB (0, .32, .55))
    label     : text placed at ``label_offset_pt`` from the first point (left, baseline), or None
    label_pt  : 0 (default) lets the label take the figure's text size; > 0 fixes the label
                at that size in points, also under the paper typography (which otherwise
                sets every text object to one size)
    label_offset_pt : (dx, dy) of the label in points

    Outputs
    -------
    None (draws on ``ax``). The markers are drawn above the cloud, unclipped, and do
    not change the axis limits.
    """
    points = np.atleast_2d(np.asarray(points, dtype=float))
    ax.plot(points[:, 0], points[:, 1], linestyle="none", marker="o", markersize=2 * radius_pt,
            markeredgewidth=0, markerfacecolor=color, markeredgecolor="none", zorder=3, clip_on=False,
            scalex=False, scaley=False)
    if label is None:
        return
    xy = (float(points[0, 0]), float(points[0, 1]))
    style = dict(xytext=tuple(label_offset_pt), textcoords="offset points", ha="left", va="baseline", color=color,
                 annotation_clip=False)
    if label_pt > 0:
        from matplotlib.transforms import IdentityTransform
        annotation = _fixed_size_annotation_class()(label, xy, fontsize=label_pt, clip_on=False, **style)
        annotation.fixed_size = label_pt
        annotation.set_transform(IdentityTransform())  # as Axes.annotate
        ax.add_artist(annotation)
    else:
        ax.annotate(label, xy, **style)


def atlas_figure(h_sorted, beta1_grid, kind_map, threshold_h, gallery, portraits, width=6.8, height=4.1,
                 colors=KIND_COLORS, labels=("origin", "period two", "invariant circles / tori",
                                             "chaotic dynamics", "other samples"), coloring="uniform"):
    """Figure 17: class map in the (h, beta1) plane plus orbit panels (legacy ``atlas``).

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
    if len(portraits) == 6:
        grid = fig.add_gridspec(3, 3, height_ratios=[3.4, 1, 1], hspace=.55, wspace=.52)
        labels = ("origin", "period two", "invariant circles / tori", "chaotic dynamics")
    else:
        grid = fig.add_gridspec(2, 5, height_ratios=[3.4, 1], hspace=.40, wspace=.22)
    ax = fig.add_subplot(grid[0, :])
    ax.pcolormesh(h_sorted * 1e6, beta1_grid, kind_map, cmap=ListedColormap(list(colors)),
                  norm=BoundaryNorm(np.arange(-.5, 5.5), 5), shading="nearest", rasterized=True)
    ax.plot(threshold_h * 1e6, beta1_grid, c="black", ls="--", lw=.8)
    ax.set(xlim=(h_sorted.min() * 1e6, h_sorted.max() * 1e6), xlabel=r"$h\;(10^{-6})$", ylabel=r"$\beta_1$")
    ax.legend([Patch(facecolor=c) for c in colors], list(labels), ncol=5, loc="upper center",
              bbox_to_anchor=(.5, 1.17), frameon=False, fontsize=6.6, columnspacing=.6, handlelength=.9)
    for j, (label, h, beta1) in enumerate(portraits):
        row, col = (j // 3 + 1, j % 3) if len(portraits) == 6 else (1, j)
        panel = fig.add_subplot(grid[row, col])
        gallery_panel(panel, gallery.panel(h, beta1), beta1, coloring)
        panel.set_title(fr"{label}: $h={h * 1e6:.2f},\;\beta_1={beta1:.2f}$", fontsize=6.9, pad=2)
        panel.set_xticks([])
        panel.set_yticks([])
        if col == 0:
            panel.set_ylabel("$X_2$")
    fig.subplots_adjust(left=.085, right=.99, top=.87, bottom=.10)
    return fig


def ftle_scan_figure(beta1, ftle, beta1_star, width=6.8, height=2.65, xlim=(0, .8), math_text=False):
    """Fig. SM17: leading FTLE per Adam step versus beta1 with the threshold beta1* (legacy ``ftle``).

    Inputs
    ------
    beta1, ftle : (n,) momenta and exponents per G step
    beta1_star  : position of the dashed origin-stability line
    width, height, xlim : figure size and beta1 axis range (legacy values)
    math_text   : tick labels in math text (``useMathText``; the 2026-10-08 restyle of the
                  submitted figure). Default False (legacy).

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
    if math_text:
        ax.xaxis.get_major_formatter().set_useMathText(True)
        ax.yaxis.get_major_formatter().set_useMathText(True)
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
    """Figure 16: X1-X3 and M1-M3 projections of selected continuation nodes (legacy ``plot_continuation``).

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
    """Fig. SM10: X and M projections of two continued branches (legacy ``plot_supplement``).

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

    Layout of the submitted manuscript (defaults keep the legacy drawing; see the module docstring)
    margins           () for the legacy spacing, or (left, right, bottom, top, wspace, hspace)
                      of ``Figure.subplots_adjust``
    title_format      format spec of beta1 in the panel titles ('g'; '.2f' gives 0.00, 0.02, ...)
    math_text         tick labels and offsets in math text (False)
    origin_panels     momenta whose orbit is at the origin; each such panel gets an enlarged
                      marker at (0, 0) and the label 'origin' (())
    period_two_panels momenta whose orbit is a period-two orbit; the first two stored states
                      get enlarged markers (())
    marker_radius_pt  radius of the enlarged markers in points (2.3)
    marker_color      RGB of the markers and the label ((0, 0.32, 0.55))
    origin_label_pt   0 (the label takes the figure's text size) or a fixed label size in
                      points that the paper typography keeps (0)
    origin_label_offset_pt  label position relative to the origin marker, in points ((5, 5))
    marker_bound      full runs check max |X| <= marker_bound for every origin panel and
                      max_k |x_{k+2} - x_k| <= marker_bound for every period-two panel (1e-12)
    scaled_panels     ((beta1, unit), ...): panels plotted in units of a power of ten, with
                      labels '$X_i$ ($10^{n}$)' and no offset text (())
    unit_pad          limit padding of the scaled panels, as a fraction of the data span (0.2)
    panel_ticks       ((beta1, xticks, yticks), ...): fixed tick positions in plotted units;
                      an empty tuple keeps that axis's automatic ticks (())
    page_frame_in     0 (default) or the inset in inches of ``add_page_frame``: with 0.1 (the
                      pad of the paper typography) the whole figure is the page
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
    margins: tuple = ()
    title_format: str = "g"
    math_text: bool = False
    origin_panels: tuple = ()
    period_two_panels: tuple = ()
    marker_radius_pt: float = MARKER_RADIUS_PT
    marker_color: tuple = MARKER_COLOR
    origin_label_pt: float = 0.0
    origin_label_offset_pt: tuple = (5.0, 5.0)
    marker_bound: float = 1e-12
    scaled_panels: tuple = ()
    unit_pad: float = 0.2
    panel_ticks: tuple = ()
    page_frame_in: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        require(self.h > 0 and len(self.beta1s) >= 1 and all(0 <= b < 1 for b in self.beta1s),
                "rmsprop_dynamics:adam_gallery_figure:BadPanels", f"h={self.h}, beta1s={self.beta1s}")
        require(self.cols >= 1 and self.stride >= 1 and self.width > 0 and self.row_height > 0 and self.dpi > 0,
                "rmsprop_dynamics:adam_gallery_figure:BadLayout", "layout values must be positive")
        require(self.cloud_band > 0 and self.occupancy_band > 1, "rmsprop_dynamics:adam_gallery_figure:BadBand",
                f"cloud_band={self.cloud_band}, occupancy_band={self.occupancy_band}")
        require(self.fp_contract in FP_CONTRACT_MODES, "rmsprop_dynamics:adam_gallery_figure:BadContract",
                f"fp_contract={self.fp_contract!r}")
        require(self.coloring in CLOUD_COLORINGS, "rmsprop_dynamics:adam_gallery_figure:BadColoring",
                f"coloring={self.coloring!r}")
        _validate_paper_layout(self)


def _validate_paper_layout(options):
    """Validate the submitted-manuscript layout fields of a GalleryFigureOptions."""
    bad = "rmsprop_dynamics:adam_gallery_figure:BadPaperLayout"
    margins = tuple(options.margins)
    require(len(margins) in (0, 6), bad, f"margins={margins!r} must be () or 6 values")
    if margins:
        left, right, bottom, top, wspace, hspace = margins
        require(0 <= left < right <= 1 and 0 <= bottom < top <= 1 and wspace >= 0 and hspace >= 0, bad,
                f"margins={margins!r}")
    try:
        format(0.5, options.title_format)
    except (TypeError, ValueError):
        require(False, bad, f"title_format={options.title_format!r}")
    panels = set(options.beta1s)
    require(set(options.origin_panels) <= panels and set(options.period_two_panels) <= panels, bad,
            "origin_panels and period_two_panels must be panel momenta")
    require(options.marker_radius_pt > 0 and options.origin_label_pt >= 0 and options.marker_bound > 0
            and len(options.marker_color) == 3 and all(0 <= c <= 1 for c in options.marker_color)
            and len(options.origin_label_offset_pt) == 2, bad, "marker fields")
    for entry in options.scaled_panels:
        require(len(entry) == 2 and entry[0] in panels and entry[1] > 0, bad, f"scaled_panels entry {entry!r}")
        unit_label("$X_1$", entry[1])  # requires a power of ten
    require(options.unit_pad >= 0 and options.page_frame_in >= 0, bad,
            f"unit_pad={options.unit_pad!r}, page_frame_in={options.page_frame_in!r}")
    for entry in options.panel_ticks:
        require(len(entry) == 3 and entry[0] in panels, bad, f"panel_ticks entry {entry!r}")


def render_gallery(gallery, options):
    """Draw the gallery figure of ``options``.

    Inputs
    ------
    gallery : kernels.adam.AdamGalleryResult
    options : GalleryFigureOptions (h, beta1s, layout, style, markers)

    Outputs
    -------
    matplotlib Figure (DejaVu Serif 8 pt preset ``serif_dejavu_8``, as the legacy script;
    STIX with style='paper'). With the default layout fields this is the legacy
    drawing; ``origin_panels`` and ``period_two_panels`` add the enlarged markers.
    """
    apply_style("serif_dejavu_8", options.style)
    fig = gallery_figure(gallery, options.h, options.beta1s, cols=options.cols, coloring=options.coloring,
                         width=options.width, row_height=options.row_height, stride=options.stride,
                         margins=options.margins, title_format=options.title_format,
                         scaled_panels=options.scaled_panels, unit_pad=options.unit_pad,
                         panel_ticks=options.panel_ticks, math_text=options.math_text)
    units = dict(options.scaled_panels)
    marker = dict(radius_pt=options.marker_radius_pt, color=tuple(options.marker_color))
    for j, beta1 in enumerate(options.beta1s):
        if beta1 in options.period_two_panels:
            mark_points(fig.axes[j], gallery.panel(options.h, beta1)[:2] / units.get(beta1, 1.0), **marker)
        if beta1 in options.origin_panels:
            mark_points(fig.axes[j], (0.0, 0.0), label="origin", label_pt=options.origin_label_pt,
                        label_offset_pt=options.origin_label_offset_pt, **marker)
    if options.page_frame_in > 0:
        add_page_frame(fig, options.page_frame_in)
    return fig


def marker_checks(gallery, options, caption):
    """Checks that the panels given enlarged markers show what the markers claim.

    Inputs
    ------
    gallery : kernels.adam.AdamGalleryResult that is plotted
    options : GalleryFigureOptions (origin_panels, period_two_panels, marker_bound)
    caption : source string of the caption

    Outputs
    -------
    list of verification.Check: for each origin panel, max |X| <= marker_bound; for
    each period-two panel, max_k |x_{k+2} - x_k| <= marker_bound over the stored states.
    """
    checks = []
    for beta1 in options.origin_panels:
        value = float(np.max(np.abs(gallery.panel(options.h, beta1))))
        checks.append(check_bound(f"origin marker, beta1={beta1:g}: orbit at the origin (max |X|)", value, caption,
                                  upper=options.marker_bound, mode="bound",
                                  note="the panel's enlarged marker sits at (0, 0)"))
    for beta1 in options.period_two_panels:
        xy = gallery.panel(options.h, beta1)
        value = float(np.max(np.abs(xy[2:] - xy[:-2])))
        checks.append(check_bound(f"period-two markers, beta1={beta1:g}: max |x_(k+2) - x_k|", value, caption,
                                  upper=options.marker_bound, mode="bound",
                                  note="the panel's two enlarged markers are the first two stored states"))
    return checks


def run_gallery(ctx, options, figure_name, reference, caption):
    """Shared step of the gallery workflows: draw the figure(s) and record the gallery checks.

    Inputs
    ------
    ctx         : workflow.WorkflowContext of the calling workflow
    options     : GalleryFigureOptions (or a subclass)
    figure_name : output name of the main figure (the paper asset's name)
    reference   : the workflow's reference_values.json, with
                  'caption' {h, beta1s, stride, burn, measure, kept} (the caption values;
                  an optional 'lengths_source' names the source of burn / measure / kept),
                  'panels' (legacy panel statistics and content hashes) and 'panels_source'
    caption     : source string of the caption (e.g. 'supplement caption fig:...')

    Outputs
    -------
    The AdamGalleryResult that was plotted. Checks recorded: config (h, beta1
    list, stride), upstream windows (full runs), the panel checks of
    ``diagnostics.clouds.gallery_panel_checks`` in the chosen arithmetic, the
    ``marker_checks`` of the marked panels (full runs), and, for the companion
    figure, the bitwise legacy_clang checks.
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
                              [expected["burn"], [expected["measure"]], expected["kept"]],
                              expected.get("lengths_source", caption)))
        if options.version != "paper":
            checks, _ = gallery_panel_checks(gallery, reference["panels"], reference["panels_source"], options.fp_contract,
                                             options.cloud_band, options.occupancy_band)
            ctx.check(*checks)
        ctx.check(*marker_checks(gallery, options, caption))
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
