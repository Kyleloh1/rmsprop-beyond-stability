"""Drawing of the autonomous-Adam figures (Section 9, Figures 15-17 and SM10-SM17) and the shared gallery step.

The drawing functions take every size, colour and spacing as an argument and return matplotlib
figures that the calling script saves.
``GalleryFigureOptions`` and ``run_gallery`` hold what the orbit-cloud gallery scripts
(Figures SM11-SM16) share: read the orbits of ``compute_adam_gallery`` in the chosen arithmetic,
draw the figure, and check the caption configuration, the upstream windows and the marked panels.

The printed galleries have a wide page, their own subplot spacing, math-text tick labels, enlarged
markers for orbits at the origin and for period-two orbits, and for SM15 a panel in units of 1e-4
with fixed ticks and two-decimal titles. Each of these is a ``GalleryFigureOptions`` field, and
each gallery script's ``Options`` subclass sets it to the printed value, so ``Options()`` draws the
figure as printed.
"""

import functools
import math
from dataclasses import dataclass

import numpy as np

from ..errors import require
from ..kernels.adam import FP_CONTRACT_MODES
from ..verification import check_bound, check_equal
from ..context import BaseOptions
from .style import BLUE, DARK_BLUE, ORANGE, apply_style

KIND_COLORS = ("#999999", "#0072B2", "#009E73", "#D55E00", "#CC79A7")
CLOUD_COLORINGS = ("uniform", "parity", "single")
UNIFORM_CLOUD_COLOR = DARK_BLUE
# Enlarged markers of the printed figures (RGB color (0, .32, .55), radius 2.3 pt).
MARKER_COLOR = (0.0, 0.32, 0.55)
MARKER_RADIUS_PT = 2.3


def parity_class_points(xy, stride=4):
    """Return the rows k of ``xy`` with k mod stride equal to 0 or 1, in increasing order.

    For an orbit of G these are the steps 0, 1, stride, stride+1, ..., equally many of each parity.
    """
    k = np.arange(xy.shape[0])
    return xy[(k % stride == 0) | (k % stride == 1)]


def unit_label(name, unit):
    """Return the label of a coordinate in units of a power of ten, e.g. '$X_1$ ($10^{-4}$)'; ``name`` for unit 1."""
    if unit == 1:
        return name
    exponent = round(math.log10(unit))
    require(unit > 0 and math.isclose(unit, 10.0 ** exponent, rel_tol=1e-12), "rmsprop_dynamics:plotting:BadUnit",
            f"unit={unit!r} is not a power of ten")
    return fr"{name} ($10^{{{exponent}}}$)"


def gallery_panel(ax, xy, beta1, coloring="uniform", stride=4, size=0.12, single_size=0.16, single_stride=3,
                  colors=(BLUE, ORANGE), uniform_color=UNIFORM_CLOUD_COLOR, single_color=DARK_BLUE, alpha=0.6,
                  single_alpha=0.65, title=True, title_format="g", unit=1.0, unit_pad=0.2):
    """Draw one orbit on ``ax`` as points in the X1-X2 plane, from xy (n, 2) = (X1, X2) of consecutive G steps.

    'uniform' draws the G steps 0, 1, 4, 5, 8, 9, ... (``stride`` = 4) in ``uniform_color``;
    'parity' draws the same points with steps 0, 4, 8, ... in colors[0] and 1, 5, 9, ... in
    colors[1], as printed (overlapping classes mix colours); 'single' draws every
    ``single_stride``-th step in ``single_color``. With ``unit`` a power of ten other than 1 the
    panel plots X/unit, labels its axis '$X_1$ ($10^{n}$)', shows no offset text and pads the limits
    by ``unit_pad`` times the data span (matplotlib's default is 0.05).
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
    """Draw a grid of orbit panels at one learning rate; ``fig.axes[j]`` is the panel of ``beta1s[j]``.

    ``gallery`` holds the stored orbits, read by ``kernels.adam.load_gallery``. ``margins`` is () for
    the default spacing (left .085, right .99, top .89/.94, bottom .19/.09 for one/several rows,
    wspace .31, hspace .47) or the six arguments of ``Figure.subplots_adjust``. ``scaled_panels`` is
    ((beta1, unit), ...), drawn as in ``gallery_panel`` with y label '$X_2$ ($10^{n}$)';
    ``panel_ticks`` is ((beta1, xticks, yticks), ...) in plotted units, an empty tuple keeping
    automatic ticks. ``math_text`` sets ``useMathText`` on every ScalarFormatter.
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
    """Add an invisible rectangle ``inset_in`` inches inside the edges of ``fig``.

    A tight save then keeps the whole figure as the page. With ``pad_inches = inset_in`` (0.1 in
    ``plotting.paper``) the axes keep their page positions, as in a save without a tight box.
    Otherwise the PDF renderer, which measures text a few points differently from Agg, would crop a
    layout fitted to Agg text extents differently.
    """
    from matplotlib.patches import Rectangle
    require(inset_in > 0, "rmsprop_dynamics:plotting:BadInset", f"inset_in={inset_in!r}")
    width, height = fig.get_size_inches()
    fx, fy = inset_in / width, inset_in / height
    fig.add_artist(Rectangle((fx, fy), 1 - 2 * fx, 1 - 2 * fy, transform=fig.transFigure, fill=False,
                             edgecolor="none", linewidth=0))


@functools.lru_cache(maxsize=None)
def _fixed_size_annotation_class():
    """Return a matplotlib Annotation subclass that keeps its font size; the class is built on first use."""
    from matplotlib.text import Annotation

    class FixedSizeAnnotation(Annotation):
        """Annotation that keeps its creation size when ``plotting.paper.set_uniform_text`` resizes all text."""

        def set_fontsize(self, fontsize):
            """Set the font size to the attribute ``fixed_size`` if there is one, otherwise to ``fontsize``."""
            super().set_fontsize(getattr(self, "fixed_size", fontsize))

    return FixedSizeAnnotation


def mark_points(ax, points, radius_pt=MARKER_RADIUS_PT, color=MARKER_COLOR, label=None, label_pt=0.0,
                label_offset_pt=(5.0, 5.0)):
    """Draw filled circles at ``points`` (k, 2) of a panel, with an optional label at the first.

    The label sits ``label_offset_pt`` from the first point (left, baseline). ``label_pt`` = 0 lets it
    take the figure's text size; a positive value fixes its size, also under the paper typography.
    The markers are drawn above the orbit, unclipped, and do not change the axis limits.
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
    """Draw Figure 17, the class of the orbit at each point of the (h, beta1) plane, with five or six orbit panels.

    ``h_sorted`` (n_h,) are the learning rates, ``beta1_grid`` (n_beta1,) the momenta, ``kind_map``
    (n_beta1, n_h) the classes 0..4 in the order of ``labels``, and ``threshold_h`` (n_beta1,) the
    dashed curve h(beta1). ``portraits`` is ((label, h, beta1), ...), the panels below the map, whose
    orbits are taken from ``gallery``; the printed figure has the six panels A-F, and then the legend
    omits the last class. ``coloring`` is as in ``gallery_panel`` ('parity' as printed).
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
    """Draw Figure SM17, the leading finite-time Lyapunov exponent per step of G_beta1 against beta1.

    The dashed vertical line at ``beta1_star`` is the linear stability boundary of the origin.
    ``math_text`` gives the math-text tick labels of the printed figure.
    """
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(width, height))
    ax.plot(beta1, ftle, c=BLUE, lw=1, marker="o", markersize=2)
    ax.axhline(0, c="black", lw=.6)
    ax.axvline(beta1_star, c=ORANGE, ls="--", lw=.8)
    ax.set(xlabel=r"$\beta_1$", ylabel="leading Lyapunov exponent\nper Adam step", xlim=xlim)
    if math_text:
        ax.xaxis.get_major_formatter().set_useMathText(True)
        ax.yaxis.get_major_formatter().set_useMathText(True)
    fig.subplots_adjust(left=.12, right=.99, top=.95, bottom=.2)
    return fig


def small_circles_figure(curves, width=6.8, height=2.0, colors=(BLUE, ORANGE)):
    """Draw Figure 15, the X1-X3 projections of circle pairs.

    ``curves`` is a list of (u, v, beta1), one panel each, with u and its image v of shape (n, 9).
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
    """Draw Figure 16, the X1-X3 and M1-M3 projections of circles continued in beta1.

    ``curves`` is a list of (u, v, beta1) as in ``small_circles_figure``, and ``last`` the triple of
    the last circle, marked by black diamonds at phase 0.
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


# Shared step of the orbit-cloud gallery scripts.
@dataclass(frozen=True)
class GalleryFigureOptions(BaseOptions):
    """Options shared by the scripts of the orbit galleries, Figures SM11-SM16.

    Each script sets h, beta1s and the fields of its printed layout.
    """

    h: float = 1.92e-6
    beta1s: tuple = (0.0,)  # momenta in reading order
    cols: int = 3
    stride: int = 4  # plotted G-step stride per parity class
    width: float = 6.8
    row_height: float = 1.85  # inches per row
    dpi: int = 300  # resolution of the rasterized scatter
    # 'off' (FMA-free reference orbits) or 'fma', whose orbits reproduce the paper's panels bit for bit
    fp_contract: str = "off"
    coloring: str = "uniform"  # 'uniform' or 'parity' (printed), the same points either way
    margins: tuple = ()  # () or the six arguments of Figure.subplots_adjust
    title_format: str = "g"  # format of beta1 in the titles; '.2f' gives 0.00, 0.02, ...
    math_text: bool = False
    origin_panels: tuple = ()  # momenta whose panel gets a marker and the label 'origin' at (0, 0)
    period_two_panels: tuple = ()  # momenta whose first two stored states get markers
    marker_radius_pt: float = MARKER_RADIUS_PT
    marker_color: tuple = MARKER_COLOR
    origin_label_pt: float = 0.0  # 0 takes the figure's text size; > 0 fixes it under the paper typography
    origin_label_offset_pt: tuple = (5.0, 5.0)
    marker_bound: float = 1e-12  # full runs check each marked orbit to this bound (marker_checks)
    scaled_panels: tuple = ()  # ((beta1, unit), ...) panels in units of a power of ten
    unit_pad: float = 0.2  # limit padding of scaled panels, a fraction of the data span
    panel_ticks: tuple = ()  # ((beta1, xticks, yticks), ...) in plotted units
    page_frame_in: float = 0.0  # inset of add_page_frame; 0.1 makes the whole figure the page, 0 adds no frame

    def __post_init__(self):
        """Check the panels, the layout, the arithmetic and the colouring."""
        super().__post_init__()
        require(self.h > 0 and len(self.beta1s) >= 1 and all(0 <= b < 1 for b in self.beta1s),
                "rmsprop_dynamics:adam_gallery_figure:BadPanels", f"h={self.h}, beta1s={self.beta1s}")
        require(self.cols >= 1 and self.stride >= 1 and self.width > 0 and self.row_height > 0 and self.dpi > 0,
                "rmsprop_dynamics:adam_gallery_figure:BadLayout", "layout values must be positive")
        require(self.fp_contract in FP_CONTRACT_MODES, "rmsprop_dynamics:adam_gallery_figure:BadContract",
                f"fp_contract={self.fp_contract!r}")
        require(self.coloring in CLOUD_COLORINGS, "rmsprop_dynamics:adam_gallery_figure:BadColoring",
                f"coloring={self.coloring!r}")
        _validate_paper_layout(self)


def _validate_paper_layout(options):
    """Check the fields of a ``GalleryFigureOptions`` that describe the printed layout."""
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
    """Draw the gallery figure of ``options``, with the enlarged markers of its marked panels, and return it.

    The font preset is ``serif_dejavu_8``, or STIX with style='paper'.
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
    """Return the checks that the orbits of marked panels lie where their markers are drawn.

    For each origin panel max |X| <= marker_bound, and for each period-two panel
    max_k |x_{k+2} - x_k| <= marker_bound over the stored states.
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
    """Draw and save the gallery figure of one script, record its checks and return the plotted gallery.

    ``ctx`` is the script's ``ScriptContext``. ``reference`` is its printed values, with 'caption' {h,
    beta1s, stride, burn, measure, kept} (an optional 'lengths_source' names the source of the
    lengths). The checks compare h, the beta1 values and the stride with the caption and, in a full
    run, the numbers of discarded, measured and stored steps of the orbits, and apply ``marker_checks``.
    """
    from ..kernels.adam import data_file, load_gallery

    expected = reference["caption"]
    gallery = load_gallery(ctx.input("outputs/compute_adam_gallery/data/" + data_file("adam_gallery", options.fp_contract)))
    # Both arithmetics' galleries are declared, so that either fp_contract runs; the other one is only
    # recorded with its hash in the receipt.
    other = "off" if options.fp_contract == "fma" else "fma"
    ctx.input("outputs/compute_adam_gallery/data/" + data_file("adam_gallery", other))
    ctx.save_figure(render_gallery(gallery, options), figure_name, dpi=options.dpi)
    ctx.check(check_equal("h", options.h, expected["h"], caption),
              check_equal("beta1 panels", list(options.beta1s), list(expected["beta1s"]), caption),
              check_equal("plotted stride", options.stride, expected["stride"], caption))
    if not options.quick:
        measures = sorted({gallery.measure_of(options.h, b) for b in options.beta1s})
        ctx.check(check_equal("upstream burn / measure / kept (G steps)", [gallery.burn, measures, gallery.kept],
                              [expected["burn"], [expected["measure"]], expected["kept"]],
                              expected.get("lengths_source", caption)))
        ctx.check(*marker_checks(gallery, options, caption))
    ctx.note(fp_contract=options.fp_contract)
    return gallery
