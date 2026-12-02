"""Figure SM5: the four circle pairs and the two tori coexisting at h = 1.0514e-6, in six projections.

Draws the circles of compute_circles_h1p0514 (resampled to max(8192, 8 M) nodes) and the tori of
compute_tori_h1p0514 (every node as a translucent point, theta1 lines at every 8th theta2 node). The caption
says both components exchanged by G are shown, so torus_components='both' (the default) adds G(K) of each
torus, evaluated node by node with model.maps.rmsprop_step; 'one' draws only the stored P-invariant
component. With style='paper' the torus legend swatches take the median colour of each torus band as
drawn, measured from a 200 dpi render, and are checked against the legend colours of the paper's figure.
In quick mode the P-invariance defect of G(K) is recorded, not judged.
"""

from dataclasses import dataclass

import numpy as np

from rmsprop_dynamics.circles import fourier as circle_fourier
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.io.checkpoints import load_circle_pair, load_torus
from rmsprop_dynamics.model.maps import rmsprop_step
from rmsprop_dynamics.model.spec import model_spec, load_exact_model
from rmsprop_dynamics.plotting.paper_projections import (SixProjectionPaperLayout, apply_six_projection_ticks,
                                                     fix_page_box, page_text_pt)
from rmsprop_dynamics.plotting.projections import SIX_PROJECTIONS, label_projection_axes
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.tori.invariance import invariance_defect
from rmsprop_dynamics.verification import check_bound, check_close, check_equal, info
from rmsprop_dynamics.context import BaseOptions, ScriptContext, model_binding

SCRIPT_ID = "figSM05_six_coexisting_sets"
TITLE = "Figure SM5: four circle pairs and two tori at h = 1.0514e-6 in six projections"
INPUTS = (
    "inputs/saved/model/exact_model.json",
    "outputs/compute_circles_h1p0514/data/C0.npz",
    "outputs/compute_circles_h1p0514/data/C1.npz",
    "outputs/compute_circles_h1p0514/data/C2.npz",
    "outputs/compute_circles_h1p0514/data/C_NS.npz",
    "outputs/compute_tori_h1p0514/data/attracting_torus.npz",
    "outputs/compute_tori_h1p0514/data/saddle_torus.npz",
)
OUTPUTS = (
    "outputs/figSM05_six_coexisting_sets/data/figure_data.npz",
    "outputs/figSM05_six_coexisting_sets/figures/six_sets_projections.pdf",
)
PAPER_FIGURES = {"six_sets_projections.pdf": "Multistability/six_sets_projections.pdf"}

CIRCLES = ("C_NS", "C0", "C1", "C2")
TORI = ("attracting", "saddle")


@dataclass(frozen=True)
class Options(BaseOptions):
    """Settings of the drawing of Figure SM5: components shown, resampling, styles and the paper's layout.

    The defaults draw the paper's figure (style='paper', width 420.73 pt, using the paper_* fields) with
    torus_components='both'.
    """
    style: str = "paper"
    design_width_pt: float = 420.73

    one_minus_beta: str = "runtime"  # 1 - beta of G for the G(K) component: 'runtime' (1.0 - 0.98) or 'literal' (0.02)
    torus_components: str = "both"  # 'both' (adds G(K), as the caption states) or 'one' (the stored component only)
    projections: tuple = SIX_PROJECTIONS  # coordinate pairs of the six panels
    circle_colors: tuple = ("#0072B2", "#E69F00", "#009E73", "#CC79A7")  # C_NS, C0, C1, C2
    torus_colors: tuple = ("#D55E00", "#7E62A3")  # attracting, saddle
    # C_NS, C0, C1, C2, attracting, saddle
    legend_labels: tuple = (r"$C_{\mathrm{NS}}$", r"$C_0$", r"$C_1$", r"$C_2$", "Attracting torus", "Saddle invariant torus")
    circle_min_nodes: int = 8192  # circles resampled to max(circle_min_nodes, circle_factor M) nodes
    circle_factor: int = 8
    torus_line_step: int = 8  # a theta1 line every this many theta2 nodes
    point_size: float = 0.12  # torus node marker size
    point_alpha: float = 0.28  # torus node alpha
    line_width: float = 0.75  # width of the torus theta1 lines
    line_alpha: float = 0.7  # alpha of the torus theta1 lines
    circle_width: float = 0.8
    legend_circle_width: float = 1.4  # legend handle width of the circles
    legend_torus_width: float = 4  # legend handle width of the tori
    legend_torus_alpha: float = .6  # legend handle alpha of the tori
    legend_fontsize: float = 8
    legend_anchor: tuple = (.5, 1.03)
    font_size: float = 8
    label_size: float = 9
    subplot_margins: tuple = (.07, .995, .13, .85)  # left, right, bottom, top
    wspace: float = .34
    hspace: float = .42
    figsize: tuple = (7.2, 3.2)
    # nodal P-invariance defect of G(K) with 'both'; only recorded in quick mode
    other_component_defect_bound: float = 1e-10
    # geometry used with style='paper' (shared with Figure SM4)
    paper_layout: SixProjectionPaperLayout = SixProjectionPaperLayout()
    paper_draw_order: tuple = ("C2", "C1", "C0", "C_NS")  # circle drawing order with style='paper' (C_NS on top)
    paper_alphas: tuple = (("C2", .65),)  # (name, alpha) of translucent circles with style='paper'
    paper_torus_colors: tuple = ("#56B4E9", "#D55E00")  # attracting, saddle with style='paper'
    paper_torus_zorder: float = 2.015  # base zorder of the tori with style='paper' (between C1 and C0)
    paper_point_alpha: float = .20  # torus point alpha with style='paper'
    paper_line_alpha: float = .25  # torus line alpha with style='paper'
    swatch_dpi: int = 200  # resolution of the render that sets the torus swatch colours
    swatch_threshold: float = .02  # a pixel is covered when a channel is below 1 - threshold
    swatch_atol: float = 2 / 255  # swatch colours vs the legend colours of the paper's figure

    def __post_init__(self):
        """Check 1-beta, the torus components, projections, labels, drawing order and swatch settings."""
        super().__post_init__()
        require(self.one_minus_beta in ("runtime", "literal"), "rmsprop_dynamics:figSM05:BadOneMinusBeta",
                f"one_minus_beta={self.one_minus_beta!r}")
        require(self.torus_components in ("one", "both"), "rmsprop_dynamics:figSM05:BadComponents",
                f"torus_components={self.torus_components!r}")
        require(len(self.projections) == 6, "rmsprop_dynamics:figSM05:BadProjections", "six projections are drawn")
        require(len(self.legend_labels) == len(CIRCLES) + len(TORI), "rmsprop_dynamics:figSM05:BadLabels",
                "one legend label per set")
        require(sorted(self.paper_draw_order) == sorted(CIRCLES), "rmsprop_dynamics:figSM05:BadDrawOrder",
                f"paper_draw_order must be a permutation of {CIRCLES}")
        require(isinstance(self.paper_layout, SixProjectionPaperLayout), "rmsprop_dynamics:figSM05:BadLayout",
                "paper_layout must be a SixProjectionPaperLayout")
        require(self.swatch_dpi > 0 and 0 < self.swatch_threshold < 1, "rmsprop_dynamics:figSM05:BadSwatch",
                "swatch_dpi > 0 and 0 < swatch_threshold < 1")


def run(options=None):
    """Draw the circles and tori of Figure SM5 in six projections and check them against the paper.

    With torus_components='both', the component G(K) of each torus is computed node by node and its
    P-invariance defect is recorded (checked only in a full run). Saves the PDF and the axis limits, and
    returns the ``ScriptResult``.
    """
    options = options or Options()
    ctx = ScriptContext(__file__, SCRIPT_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = model_spec(model, options.one_minus_beta)
    reference = ctx.reference()
    pairs = {name: load_circle_pair(ctx.input(f"outputs/compute_circles_h1p0514/data/{name}.npz"), label=name) for name in CIRCLES}
    tori = {name: load_torus(ctx.input(f"outputs/compute_tori_h1p0514/data/{name}_torus.npz"), label=name) for name in TORI}
    circles = {name: [circle_fourier.resample(np.asarray(k), max(options.circle_min_nodes,
                                                                 options.circle_factor * len(k)))
                      for k in (pair.k1, pair.k2)] for name, pair in pairs.items()}
    fields, other_defects = {}, {}
    for name, torus in tori.items():
        K = np.asarray(torus.k)
        components = [K]
        if options.torus_components == "both":
            other = rmsprop_step(K.reshape(-1, 6), torus.h, spec).reshape(K.shape)
            components.append(other)
            # G(K) is the other component: P(G(K(theta))) = G(K(theta + Omega)), same rotation vector
            other_defects[name] = float(np.max(np.abs(invariance_defect(other, torus.omega, torus.h, spec))))
        fields[name] = components
    hs = [float(p.h).hex() for p in pairs.values()] + [float(t.h).hex() for t in tori.values()]
    counts = reference["set_counts"]
    ctx.check(check_equal("h (hex) of all six sets", hs, [reference["h_hex"]] * len(hs), reference["h_source"]),
              check_equal("circle pairs and torus families drawn", [len(pairs), len(tori)],
                          [counts["circle_pairs"], counts["torus_families"]], counts["source"]),
              check_equal("projections", [list(p) for p in options.projections], reference["projections"],
                          reference["caption_source"]),
              info("torus components drawn", options.torus_components),
              info("circle nodes", {n: int(p.nodes) for n, p in pairs.items()}))
    for name, defect in other_defects.items():
        key = f"{name}: nodal P-invariance defect of the component G(K)"
        if options.quick:
            ctx.check(info(key + " (coarse quick tori, not judged)", defect))
        else:
            ctx.check(check_bound(key, defect, "Options.other_component_defect_bound",
                                  upper=options.other_component_defect_bound))
    if options.style == "paper":
        limits, swatches = _plot_paper(ctx, options, circles, fields)
        legend = reference["paper_figure"]
        if options.quick:
            ctx.check(info("torus swatch colours (quick tori, not compared)", swatches))
        else:
            ctx.check(check_close("torus swatch colours (attracting, saddle) vs the paper's Figure SM5", swatches,
                                  legend["torus_swatch_rgb"], legend["swatch_source"], atol=options.swatch_atol))
    else:
        limits = _plot(ctx, options, circles, fields)
    ctx.save_npz("figure_data.npz", axis_limits=np.asarray(limits))
    ctx.note(axis_limits=np.asarray(limits).tolist(), torus_components=options.torus_components)
    return ctx.finish(model_binding(spec, model))


def _plot(ctx, options, circles, fields):
    """Draw and save the six panels without the paper's layout and return their axis limits [[x0, x1, y0, y1]].

    ``circles[name]`` is the list of the two resampled (n, 6) components, and ``fields[name]`` the list of
    the (n1, n2, 6) components of a torus, whose nodes are drawn as points.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    apply_style("serif_9", options.style, **{"font.size": options.font_size, "axes.labelsize": options.label_size})
    fig, axes = plt.subplots(2, 3, figsize=options.figsize)
    for ax, (i, j) in zip(axes.flat, options.projections):
        for name, colour in zip(TORI, options.torus_colors):
            for K in fields[name]:
                points = K.reshape(-1, 6)
                ax.scatter(points[:, i], points[:, j], s=options.point_size, alpha=options.point_alpha, color=colour,
                           edgecolors="none", rasterized=True, zorder=1)
                for k in range(0, K.shape[1], options.torus_line_step):
                    ax.plot(K[:, k, i], K[:, k, j], color=colour, lw=options.line_width, alpha=options.line_alpha,
                            zorder=3)
        for name, colour in zip(CIRCLES, options.circle_colors):
            for curve in circles[name]:
                ax.plot(curve[:, i], curve[:, j], color=colour, lw=options.circle_width, zorder=2)
    label_projection_axes(axes, options.projections)
    limits = [[*ax.get_xlim(), *ax.get_ylim()] for ax in axes.flat]
    handles = [Line2D([0], [0], color=c, lw=options.legend_circle_width) for c in options.circle_colors]
    handles += [Line2D([0], [0], color=c, lw=options.legend_torus_width, alpha=options.legend_torus_alpha)
                for c in options.torus_colors]
    fig.legend(handles, list(options.legend_labels), loc="upper center", ncol=len(handles), frameon=False,
               fontsize=options.legend_fontsize, bbox_to_anchor=options.legend_anchor)
    left, right, bottom, top = options.subplot_margins
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top, wspace=options.wspace, hspace=options.hspace)
    ctx.save_figure(fig, "six_sets_projections.pdf")
    return limits


def _draw_tori(axes, options, fields, names, base_zorder):
    """Draw the nodes of the tori ``names`` as points and theta1 lines every torus_line_step theta2 nodes.

    ``fields[name]`` is a list of (n1, n2, 6) components; the colors and alphas are the paper_* options.
    """
    colors = dict(zip(TORI, options.paper_torus_colors))
    for ax, (i, j) in zip(axes.flat, options.projections):
        for rank, name in enumerate(names):
            for K in fields[name]:
                points = K.reshape(-1, 6)
                ax.scatter(points[:, i], points[:, j], s=options.point_size, alpha=options.paper_point_alpha,
                           color=colors[name], edgecolors="none", rasterized=True, zorder=base_zorder + .001 * rank)
                for k in range(0, K.shape[1], options.torus_line_step):
                    ax.plot(K[:, k, i], K[:, k, j], color=colors[name], lw=options.line_width,
                            alpha=options.paper_line_alpha, zorder=base_zorder + .0005 + .001 * rank)


def _swatch_colors(options, fields, limits, size):
    """Return the median RGB color of each torus as it appears in the figure, as [attracting, saddle].

    Each torus is rendered alone at ``swatch_dpi`` with the given axis limits and text size, and the median
    is taken over the pixels in which some channel is below 1 - swatch_threshold.
    """
    import matplotlib.pyplot as plt
    layout = options.paper_layout
    colors = []
    for name in TORI:
        apply_style("serif_9", options.style, **{"font.size": size})
        fig, axes = plt.subplots(2, 3, figsize=layout.figsize)
        left, right, bottom, top, wspace, hspace = layout.adjust
        fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top, wspace=wspace, hspace=hspace)
        _draw_tori(axes, options, fields, (name,), 1.0)
        for ax, lim in zip(axes.flat, limits):
            ax.set_xlim(lim[:2])
            ax.set_ylim(lim[2:])
            ax.set_axis_off()
        fig.set_dpi(options.swatch_dpi)
        fig.canvas.draw()
        rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3].astype(float) / 255
        plt.close(fig)
        covered = rgb[(1 - rgb).max(axis=2) > options.swatch_threshold]
        colors.append([float(v) for v in np.median(covered, axis=0)])
    return colors


def _plot_paper(ctx, options, circles, fields):
    """Draw and save the paper's layout of Figure SM5; return (axis limits of the panels, torus swatch colors).

    The legend shows the circles as lines and the tori in the colors measured by ``_swatch_colors``.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    layout = options.paper_layout
    left_in, _, right_in, _ = layout.page_extents_in
    size = page_text_pt(options.design_width_pt, right_in - left_in)
    apply_style("serif_9", options.style, **{"font.size": size, "axes.labelsize": size})
    fig, axes = plt.subplots(2, 3, figsize=layout.figsize)
    left, right, bottom, top, wspace, hspace = layout.adjust
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top, wspace=wspace, hspace=hspace)
    _draw_tori(axes, options, fields, TORI, options.paper_torus_zorder)
    colors, alphas = dict(zip(CIRCLES, options.circle_colors)), dict(options.paper_alphas)
    for ax, (i, j) in zip(axes.flat, options.projections):
        for rank, name in enumerate(options.paper_draw_order):
            for curve in circles[name]:
                ax.plot(curve[:, i], curve[:, j], color=colors[name], lw=options.circle_width, alpha=alphas.get(name),
                        zorder=2 + .01 * rank)
    label_projection_axes(axes, options.projections, panel_letters=layout.panel_letters)
    limits = [[*ax.get_xlim(), *ax.get_ylim()] for ax in axes.flat]
    for ax, lim in zip(axes.flat, limits):
        ax.set_xlim(lim[:2])
        ax.set_ylim(lim[2:])
    apply_six_projection_ticks(axes.flat, layout)
    swatches = _swatch_colors(options, fields, limits, size)
    apply_style("serif_9", options.style, **{"font.size": size, "axes.labelsize": size})
    handles = [Line2D([0], [0], color=colors[name], lw=options.legend_circle_width, alpha=alphas.get(name))
               for name in CIRCLES]
    handles += [Line2D([0], [0], color=rgb, lw=options.legend_torus_width) for rgb in swatches]
    fig.legend(handles, list(options.legend_labels), loc="upper center", ncol=len(handles), frameon=False,
               bbox_to_anchor=layout.legend_anchor)
    fix_page_box(fig, layout.page_extents_in)
    ctx.save_figure(fig, "six_sets_projections.pdf", paper_typography=dict(pad_inches=0))
    return limits, swatches
