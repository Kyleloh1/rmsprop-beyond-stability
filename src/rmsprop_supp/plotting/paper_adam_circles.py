"""Layouts of the Adam circle figures of the submitted manuscript (Figs. 14, 15 and SM10).

These functions draw the three figures as printed, from the same curves as
the 2026-09-30 helpers of ``plotting.adam``. Each one states the producing
script it reproduces; every size, colour and spacing is an argument whose
default is the submitted value.

* Fig. 14 (``small_circles_figure_paper``): ``plotting.adam.small_circles_figure``
  with the layout repair of reports/figure_repairs_2026-09-30/replot.py
  (figure 6.8 x 2.3 in, margins, tick padding). ``WorkflowContext.save_figure``
  then sets the STIX text and the tight bounding box (``plotting.paper``), as
  reports/figure_typography_2026-09-30/replot.py did.
* Fig. 15 (``continuation_figure_paper``): ``plotting.adam.continuation_figure``
  at 6.8 x 3.1 in with the changes of
  reports/overleaf_refresh_2026-10-08_0133_EDT/plot_adam.py (no panel titles,
  one legend of three columns below the panels, five decimals for the last
  circle, new margins). Its legend is created with the Matplotlib default
  font size (10 pt), so the workflow applies the ``stix`` preset, which keeps
  that default.
* Fig. SM10 (``continued_circles_figure_paper``): the layout of
  reports/figure_fixes_2026-11-18/sm6_sm10/make_sm10.py, drawn at its printed
  size (0.95 x 6.151 in by 3.98 in, 9 pt text, ``SM10_RC``) on an uncropped
  page (``pin_page``). Colour is a function of beta1 shared by both columns:
  viridis at the piecewise-linear interpolant through the Fig. 15 pairs
  (beta1_j, 0.05 + 0.2 j).

Conventions: sizes in inches unless stated; PDF points are 1/72 in. The curves
are (u, v, beta1) triples, u = K(theta) and v = G_{beta1}(u), as returned by
``circles.adam_circle.circle_pair_curves``.

Not claimed: layout only; nothing here changes plotted data.

References: none (Matplotlib layout code).
"""

from types import MappingProxyType

import numpy as np

from .adam import continuation_figure, small_circles_figure

SM10_WIDTH_IN = 0.95 * 6.151
SM10_HEIGHT_IN = 3.98
# rcParams of make_sm10.py (passed to plotting.style.apply_style as overrides).
SM10_RC = MappingProxyType({
    "font.size": 9.0, "axes.titlesize": 9.0, "axes.labelsize": 9.0, "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0, "legend.fontsize": 9.0, "axes.linewidth": 0.7, "xtick.major.width": 0.7,
    "ytick.major.width": 0.7, "xtick.major.size": 3.0, "ytick.major.size": 3.0, "xtick.major.pad": 2.5,
    "ytick.major.pad": 2.5, "axes.labelpad": 2.5, "axes.titlepad": 4.0})
# Tick positions of the four SM10 panels (row-major), fixed in make_sm10.py.
SM10_TICKS = (((-.4, -.2, 0, .2, .4), (-.4, -.2, 0, .2, .4)),
              ((-.5, 0, .5), (-.4, -.2, 0, .2, .4)),
              ((-.4, -.2, 0, .2, .4), (-.2, 0, .2)),
              ((-.5, -.25, 0, .25, .5), (-.2, 0, .2)))
SM10_DIAMOND = MappingProxyType(dict(marker="D", s=8.0, c="black", edgecolors="white", linewidths=0.4, zorder=1.5))
FIG15_COLOR_POSITIONS = (0.05, 0.25, 0.45, 0.65, 0.85)
PAGE_FRAME_GID = "rmsprop_supp_adam_page_frame"


def small_circles_figure_paper(curves, size=(6.8, 2.3), margins=(.09, .98, .85, .25), wspace=.16, tick_pad=3.0):
    """Figure 14 as submitted: three X1-X3 panels of circle pairs.

    Inputs
    ------
    curves   : list of (u, v, beta1) per panel (``circle_pair_curves`` plus beta1)
    size     : figure size in inches ((6.8, 2.3), figure_repairs_2026-09-30 ``repair`` n = 15)
    margins  : (left, right, top, bottom) of subplots_adjust ((.09, .98, .85, .25))
    wspace   : horizontal gap (.16)
    tick_pad : tick label padding in points (3, figure_repairs_2026-09-30 ``font_style``)

    Outputs
    -------
    matplotlib Figure (text sizes are set when the workflow saves it).
    """
    fig = small_circles_figure(curves)
    fig.set_size_inches(*size)
    left, right, top, bottom = margins
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom, wspace=wspace)
    for ax in fig.axes:
        ax.tick_params(pad=tick_pad)
    return fig


def continuation_figure_paper(curves, last, size=(6.8, 3.1), margins=(.10, .98, .94, .31), wspace=.30, ncol=3,
                              last_format="{:.5f}"):
    """Figure 15 as submitted: X1-X3 and M1-M3 projections of the continued circles.

    Inputs
    ------
    curves      : list of (u, v, beta1) of the coloured circles (viridis 0.05..0.85 by rank)
    last        : (u, v, beta1) of the last circle, marked by black diamonds at phase 0
    size        : figure size in inches ((6.8, 3.1))
    margins     : (left, right, top, bottom) of subplots_adjust ((.10, .98, .94, .31))
    wspace      : horizontal gap (.30)
    ncol        : legend columns (3)
    last_format : format of the last circle's beta1 in the legend ("{:.5f}")

    Outputs
    -------
    matplotlib Figure without panel titles and with one legend below the panels
    (plot_adam.py of 2026-10-08).
    """
    fig = continuation_figure(curves, last, width=size[0], height=size[1])
    for ax in fig.axes:
        ax.set_title("")
    for legend in list(fig.legends):
        legend.remove()
    handles, labels = fig.axes[0].get_legend_handles_labels()
    labels[-1] = r"$\beta_1=" + last_format.format(last[2]) + "$"
    fig.legend(handles, labels, loc="lower center", ncol=ncol, frameon=False)
    left, right, top, bottom = margins
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom, wspace=wspace)
    return fig


def beta1_colour(beta1, knots, positions=FIG15_COLOR_POSITIONS, cmap="viridis"):
    """Colour of a circle as a function of beta1 (Fig. SM10 rule).

    Inputs
    ------
    beta1     : momentum of the circle
    knots     : increasing beta1 of the Fig. 15 circles
    positions : colormap positions of the knots ((0.05, 0.25, 0.45, 0.65, 0.85))
    cmap      : colormap name ("viridis")

    Outputs
    -------
    RGBA tuple cmap(np.interp(beta1, knots, positions)).
    """
    import matplotlib
    return matplotlib.colormaps[cmap](float(np.interp(beta1, knots, positions)))


def pin_page(fig):
    """Make the saved page of ``fig`` equal its canvas (no crop, no padding).

    Inputs
    ------
    fig : matplotlib Figure whose artists all lie on the canvas

    Outputs
    -------
    dict ``paper_typography`` arguments for ``WorkflowContext.save_figure``
    (pad_inches = 0). The figure gains one transparent rectangle covering the
    canvas (gid ``PAGE_FRAME_GID``), so the tight bounding box is the canvas.
    """
    from matplotlib.patches import Rectangle
    frame = Rectangle((0.0, 0.0), 1.0, 1.0, transform=fig.transFigure, fill=False, linewidth=0.0, alpha=0.0,
                      zorder=-10)
    frame.set_gid(PAGE_FRAME_GID)
    fig.add_artist(frame)
    return dict(pad_inches=0.0)


def continued_circles_figure_paper(columns, knots, size=(SM10_WIDTH_IN, SM10_HEIGHT_IN), line_pt=0.8,
                                   diamond=SM10_DIAMOND, ticks=SM10_TICKS,
                                   margins_in=(0.53, 0.05, 0.80, 0.22), gaps_in=(0.56, 0.44),
                                   legend_rows_in=(0.27, 0.09), label_x_pt=3.0, legend_gap_pt=5.0):
    """Figure SM10 as submitted: X and M projections of two continued branches (make_sm10.py).

    Inputs
    ------
    columns        : list of (h, curves, last) per column; curves = [(u, v, beta1), ...], last =
                     (u, v, beta1) of the last circle (black diamonds at phase 0)
    knots          : beta1 of the Fig. 15 circles (colour rule, ``beta1_colour``)
    size           : figure size in inches ((0.95 x 6.151, 3.98), the printed size)
    line_pt        : curve width in points (0.8)
    diamond        : scatter style of the last-circle markers (``SM10_DIAMOND``)
    ticks          : ((xticks, yticks), ...) per panel, row-major (``SM10_TICKS``)
    margins_in     : (left, right, bottom, top) margins in inches ((0.53, 0.05, 0.80, 0.22))
    gaps_in        : (horizontal, vertical) gaps between panels in inches ((0.56, 0.44))
    legend_rows_in : heights of the two legend rows above the bottom edge ((0.27, 0.09))
    label_x_pt     : left offset of the legend row labels in points (3)
    legend_gap_pt  : gap between the longer row label and the legends in points (5)

    Outputs
    -------
    (fig, layout) with layout a dict of the colour positions per column and the
    legend widths in points. Axis limits are autoscaled from the curves; every
    text object is created at rcParams font.size (9 pt with ``SM10_RC``).
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    width, height = size
    fig, axes = plt.subplots(2, 2, figsize=(width, height))
    legend_rows = []
    positions = []
    for col, (h, curves, last) in enumerate(columns):
        handles = []
        positions.append([float(np.interp(c[2], knots, FIG15_COLOR_POSITIONS)) for c in curves])
        for u, v, beta1 in curves:
            colour = beta1_colour(beta1, knots)
            for row, p, q in ((0, 0, 2), (1, 3, 5)):
                axes[row, col].plot(u[:, p], u[:, q], c=colour, lw=line_pt)
                axes[row, col].plot(v[:, p], v[:, q], c=colour, lw=line_pt)
            handles.append((Line2D([], [], c=colour, lw=line_pt), fr"$\beta_1={beta1:.3f}$"))
        u, v, beta1 = last
        for row, p, q in ((0, 0, 2), (1, 3, 5)):
            marker = axes[row, col].scatter([u[0, p], v[0, p]], [u[0, q], v[0, q]], **dict(diamond))
        handles.append((marker, fr"$\beta_1={beta1:.5f}$"))
        legend_rows.append((fr"$h={h * 1e7:.4f}\times10^{{-7}}$", handles))
        for row in range(2):
            ax = axes[row, col]
            ax.set_xlabel("$X_1$" if row == 0 else "$M_1$")
            ax.set_ylabel("$X_3$" if row == 0 else "$M_3$")
            if row == 0:
                ax.set_title(fr"$h={h * 1e7:.4f}\times10^{{-7}}$")
    for ax, (xticks, yticks) in zip(axes.flat, ticks):
        xlim, ylim = ax.get_xlim(), ax.get_ylim()
        ax.set_xticks(xticks)
        ax.set_yticks(yticks)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
    left_in, right_in, bottom_in, top_in = margins_in
    hgap_in, vgap_in = gaps_in
    aw = (width - left_in - right_in - hgap_in) / 2
    ah = (height - top_in - bottom_in - vgap_in) / 2
    fig.subplots_adjust(left=left_in / width, right=1 - right_in / width, bottom=bottom_in / height,
                        top=1 - top_in / height, wspace=hgap_in / aw, hspace=vgap_in / ah)
    width_pt = width * 72
    row_y = [y / height for y in legend_rows_in]
    labels = [fig.text(label_x_pt / width_pt, y, label + ":", ha="left", va="center")
              for (label, _), y in zip(legend_rows, row_y)]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    label_end_pt = max(t.get_window_extent(renderer).x1 for t in labels) * 72 / fig.dpi
    for (_, handles), y in zip(legend_rows, row_y):
        fig.legend([hd for hd, _ in handles], [lb for _, lb in handles], loc="center left",
                   bbox_to_anchor=((label_end_pt + legend_gap_pt) / width_pt, y), ncol=len(handles), frameon=False,
                   handlelength=1.0, handletextpad=0.3, columnspacing=0.6, borderaxespad=0, borderpad=0,
                   scatterpoints=1, markerscale=1.3)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    legend_widths = [lg.get_window_extent(renderer).width * 72 / fig.dpi for lg in fig.legends]
    return fig, dict(colour_positions=positions, legend_widths_pt=legend_widths)
