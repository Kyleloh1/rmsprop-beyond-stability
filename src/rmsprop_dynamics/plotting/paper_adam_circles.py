"""Layout of the Adam circle figure SM10 of the submitted manuscript.

``continued_circles_figure_paper`` draws the figure as printed, from the same
curves as the helpers of ``plotting.adam``. Every size, colour and spacing is
an argument whose default is the submitted value. The figure is drawn at its
printed size (0.95 x 6.151 in by 3.98 in, 9 pt text, ``SM10_RC``). Colour is
a function of beta1 shared by both columns: viridis at the piecewise-linear
interpolant through the Fig. 16 pairs (beta1_j, 0.05 + 0.2 j).

Conventions: sizes in inches unless stated; PDF points are 1/72 in. The curves
are (u, v, beta1) triples, u = K(theta) and v = G_{beta1}(u), as returned by
``circles.adam_circle.circle_pair_curves``.

Not claimed: layout only; nothing here changes plotted data.

References: none (Matplotlib layout code).
"""

from types import MappingProxyType

import numpy as np


SM10_WIDTH_IN = 0.95 * 6.151
SM10_HEIGHT_IN = 3.98
# rcParams of the submitted SM10 (passed to plotting.style.apply_style as overrides).
SM10_RC = MappingProxyType({
    "font.size": 9.0, "axes.titlesize": 9.0, "axes.labelsize": 9.0, "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0, "legend.fontsize": 9.0, "axes.linewidth": 0.7, "xtick.major.width": 0.7,
    "ytick.major.width": 0.7, "xtick.major.size": 3.0, "ytick.major.size": 3.0, "xtick.major.pad": 2.5,
    "ytick.major.pad": 2.5, "axes.labelpad": 2.5, "axes.titlepad": 4.0})
# Tick positions of the four SM10 panels (row-major), fixed in the submitted figure.
SM10_TICKS = (((-.4, -.2, 0, .2, .4), (-.4, -.2, 0, .2, .4)),
              ((-.5, 0, .5), (-.4, -.2, 0, .2, .4)),
              ((-.4, -.2, 0, .2, .4), (-.2, 0, .2)),
              ((-.5, -.25, 0, .25, .5), (-.2, 0, .2)))
SM10_DIAMOND = MappingProxyType(dict(marker="D", s=8.0, c="black", edgecolors="white", linewidths=0.4, zorder=1.5))
FIG15_COLOR_POSITIONS = (0.05, 0.25, 0.45, 0.65, 0.85)


def beta1_colour(beta1, knots, positions=FIG15_COLOR_POSITIONS, cmap="viridis"):
    """Colour of a circle as a function of beta1 (Fig. SM10 rule).

    Inputs
    ------
    beta1     : momentum of the circle
    knots     : increasing beta1 of the Fig. 16 circles
    positions : colormap positions of the knots ((0.05, 0.25, 0.45, 0.65, 0.85))
    cmap      : colormap name ("viridis")

    Outputs
    -------
    RGBA tuple cmap(np.interp(beta1, knots, positions)).
    """
    import matplotlib
    return matplotlib.colormaps[cmap](float(np.interp(beta1, knots, positions)))


def continued_circles_figure_paper(columns, knots, size=(SM10_WIDTH_IN, SM10_HEIGHT_IN), line_pt=0.8,
                                   diamond=SM10_DIAMOND, ticks=SM10_TICKS,
                                   margins_in=(0.53, 0.05, 0.80, 0.22), gaps_in=(0.56, 0.44),
                                   legend_rows_in=(0.27, 0.09), label_x_pt=3.0, legend_gap_pt=5.0):
    """Figure SM10 as submitted: X and M projections of two continued branches.

    Inputs
    ------
    columns        : list of (h, curves, last) per column; curves = [(u, v, beta1), ...], last =
                     (u, v, beta1) of the last circle (black diamonds at phase 0)
    knots          : beta1 of the Fig. 16 circles (colour rule, ``beta1_colour``)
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
