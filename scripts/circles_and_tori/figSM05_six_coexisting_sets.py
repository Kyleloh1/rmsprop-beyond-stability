"""Figure SM5: four circle pairs and two tori coexisting at h = 1.0514e-6, six projections.

Paper
-----
supplement.tex, label ``fig:six-coexisting-sets``, asset
``Multistability/six_sets_projections.pdf``. Caption: "Four invariant-circle
pairs and two invariant-torus families coexist at h = 1.0514e-6 ... shaded
point sets add the attracting and saddle tori. Both components exchanged by
G_h are shown for every family."

Computation
-----------
G = normalized RMSProp map with A = A_sym, h = H_COMMON, P = G o G.
Six projections (X1,X2), (X1,X3), (X2,X3), (W1,W2), (W1,W3), (W2,W3) of

* the circle pairs C_NS, C0, C1, C2 of ``compute_circles_h1p0514``, both components,
  each resampled (``circles.fourier.resample``) to max(8192, 8M) nodes;
* the attracting and saddle tori of ``compute_tori_h1p0514``: all grid nodes as small
  translucent points plus the theta1 lines at every 8th theta2 node.

Panel letters and axis labels come from ``plotting.projections``
(shared with Figure SM4). Every number of the legacy drawing code is a
documented Options field; the font preset is ``serif_9`` at 8 pt with 9 pt
axis labels (as published).

Published figure versus caption. The published figure draws only the stored
P-invariant component K of each torus (``torus_components='one'``), although
the caption says both components exchanged by G are shown for every family.
``torus_components='both'`` (the default) adds the other component G(K)
(evaluated node by node with ``model.maps.rmsprop_step``), as the caption
describes.

Submitted version (``style='paper'``, the default)
--------------------------------------------------
The submitted asset was drawn by
``a_current_draft_paper/reports/figure_fixes_2026-11-18/sm3_sm4/replot_sm3_sm4_v2.py``
(private project). With ``style='paper'`` and ``torus_components='both'``
(both defaults) this workflow draws the same figure: the geometry of
``plotting.paper_projections.SixProjectionPaperLayout`` shared with SM3, the
circles in the SM3 order (C2 at alpha 0.65, then C1, C0, C_NS), both torus
components drawn between C1 and C0 (attracting #56B4E9, saddle #D55E00 above
it, points at alpha 0.20 and theta1 lines at alpha 0.25), no panel letters,
and legend swatches of the tori in the median colour of each torus band as
drawn (measured from a 200 dpi render of that torus alone, as the producing
script did).

Quick mode. The quick tori are coarse, so the nodal P-invariance defect of
G(K) is recorded without being judged (``info``); the full run checks it
against ``other_component_defect_bound``.

Inputs
------
outputs/compute_tori_h1p0514/data/{attracting,saddle}_torus.npz;
outputs/compute_circles_h1p0514/data/{C_NS,C0,C1,C2}.npz.

Outputs
-------
figures/six_sets_projections.pdf; data/figure_data.npz (axis limits of the
six panels).

Legacy source
-------------
RMSProp-Dynamics/investigations/symmetric_routes_to_chaos_2026-09-27/code/
plot_h10514_six_sets.py (which plotted the A_old torus fields and the A_sym
circles).
"""

from dataclasses import dataclass

import numpy as np

from rmsprop_dynamics.circles import fourier as circle_fourier
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.io.checkpoints import load_circle_pair, load_torus
from rmsprop_dynamics.model.maps import rmsprop_step
from rmsprop_dynamics.model.spec import a_sym_spec, load_exact_model
from rmsprop_dynamics.plotting.paper_projections import (SixProjectionPaperLayout, apply_six_projection_ticks,
                                                     fix_page_box, page_text_pt)
from rmsprop_dynamics.plotting.projections import SIX_PROJECTIONS, label_projection_axes
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.tori.invariance import invariance_defect
from rmsprop_dynamics.verification import check_bound, check_close, check_equal, info
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "figSM05_six_coexisting_sets"
TITLE = "Figure SM5: four circle pairs and two tori at h = 1.0514e-6 in six projections"
# Files this script reads (saved inputs, and outputs of other scripts) and writes.
INPUTS = (
    "inputs/frozen/model/exact_model.json",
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
    """Options of the Figure SM5 workflow (defaults = the paper's settings: style='paper' at the
    design width 420.73 pt and torus_components='both'; the other drawing fields keep the
    values of legacy plot_h10514_six_sets.py).

    Fields
    ------
    one_minus_beta    1 - beta of G for the G(K) component: 'runtime' (1.0 - 0.98) or 'literal'
    torus_components  'both' (add G(K), as the caption states) or 'one' (as published
                      before the submission: the stored P-invariant component only)
    projections       coordinate pairs of the six panels (plotting.projections.SIX_PROJECTIONS)
    circle_colors     C_NS, C0, C1, C2 ('#0072B2', '#E69F00', '#009E73', '#CC79A7')
    torus_colors      attracting, saddle ('#D55E00', '#7E62A3')
    legend_labels     C_NS, C0, C1, C2, attracting, saddle legend entries (published labels)
    circle_min_nodes  circles resampled to max(circle_min_nodes, circle_factor M) (8192)
    circle_factor     (8)
    torus_line_step   theta1 line every this many theta2 nodes (8)
    point_size, point_alpha, line_width, line_alpha, circle_width
                      marker size 0.12, alpha 0.28; torus lines 0.75 / 0.7; circles 0.8
    legend_circle_width, legend_torus_width, legend_torus_alpha
                      legend handle widths and torus alpha (1.4, 4, 0.6)
    legend_fontsize   (8); legend_anchor (0.5, 1.03)
    font_size, label_size  base font and axis-label sizes (8, 9)
    subplot_margins   (left, right, bottom, top) ((0.07, 0.995, 0.13, 0.85))
    wspace, hspace    (0.34, 0.42)
    figsize           ((7.2, 3.2))
    other_component_defect_bound
                      bound on the nodal P-invariance defect of G(K) with 'both' (1e-10);
                      in quick mode the defect is recorded as info (coarse quick tori)
    paper_layout      geometry with style='paper' (SixProjectionPaperLayout(), shared with SM3)
    paper_draw_order  circle drawing order with style='paper' (C2, C1, C0, C_NS)
    paper_alphas      (name, alpha) of translucent circles with style='paper' ((C2, 0.65))
    paper_torus_colors  attracting, saddle with style='paper' ('#56B4E9', '#D55E00')
    paper_torus_zorder  base zorder of the tori with style='paper' (2.015: between C1 and C0)
    paper_point_alpha, paper_line_alpha
                      torus point and line alpha with style='paper' (0.20, 0.25)
    swatch_dpi        resolution of the render that sets the torus swatch colours (200)
    swatch_threshold  a pixel is covered when a channel is below 1 - threshold (0.02)
    swatch_atol       tolerance of the swatch colours against the submitted values (2/255)
    limits_atol       tolerance of the autoscaled limits against the submitted asset (1e-12)
    """
    style: str = "paper"
    design_width_pt: float = 420.73

    one_minus_beta: str = "runtime"
    torus_components: str = "both"
    projections: tuple = SIX_PROJECTIONS
    circle_colors: tuple = ("#0072B2", "#E69F00", "#009E73", "#CC79A7")
    torus_colors: tuple = ("#D55E00", "#7E62A3")
    legend_labels: tuple = (r"$C_{\mathrm{NS}}$", r"$C_0$", r"$C_1$", r"$C_2$", "Attracting torus", "Saddle invariant torus")
    circle_min_nodes: int = 8192
    circle_factor: int = 8
    torus_line_step: int = 8
    point_size: float = 0.12
    point_alpha: float = 0.28
    line_width: float = 0.75
    line_alpha: float = 0.7
    circle_width: float = 0.8
    legend_circle_width: float = 1.4
    legend_torus_width: float = 4
    legend_torus_alpha: float = .6
    legend_fontsize: float = 8
    legend_anchor: tuple = (.5, 1.03)
    font_size: float = 8
    label_size: float = 9
    subplot_margins: tuple = (.07, .995, .13, .85)
    wspace: float = .34
    hspace: float = .42
    figsize: tuple = (7.2, 3.2)
    other_component_defect_bound: float = 1e-10
    paper_layout: SixProjectionPaperLayout = SixProjectionPaperLayout()
    paper_draw_order: tuple = ("C2", "C1", "C0", "C_NS")
    paper_alphas: tuple = (("C2", .65),)
    paper_torus_colors: tuple = ("#56B4E9", "#D55E00")
    paper_torus_zorder: float = 2.015
    paper_point_alpha: float = .20
    paper_line_alpha: float = .25
    swatch_dpi: int = 200
    swatch_threshold: float = .02
    swatch_atol: float = 2 / 255
    limits_atol: float = 1e-12

    def __post_init__(self):
        super().__post_init__()
        require(self.one_minus_beta in ("runtime", "literal"), "rmsprop_dynamics:figS02:BadOneMinusBeta",
                f"one_minus_beta={self.one_minus_beta!r}")
        require(self.torus_components in ("one", "both"), "rmsprop_dynamics:figS02:BadComponents",
                f"torus_components={self.torus_components!r}")
        require(len(self.projections) == 6, "rmsprop_dynamics:figS02:BadProjections", "six projections are drawn")
        require(len(self.legend_labels) == len(CIRCLES) + len(TORI), "rmsprop_dynamics:figS02:BadLabels",
                "one legend label per set")
        require(sorted(self.paper_draw_order) == sorted(CIRCLES), "rmsprop_dynamics:figS02:BadDrawOrder",
                f"paper_draw_order must be a permutation of {CIRCLES}")
        require(isinstance(self.paper_layout, SixProjectionPaperLayout), "rmsprop_dynamics:figS02:BadLayout",
                "paper_layout must be a SixProjectionPaperLayout")
        require(self.swatch_dpi > 0 and 0 < self.swatch_threshold < 1, "rmsprop_dynamics:figS02:BadSwatch",
                "swatch_dpi > 0 and 0 < swatch_threshold < 1")


def run(options=None):
    """Load the circles and tori, draw the six projections of Figure SM5 and record the checks."""
    options = options or Options()
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = a_sym_spec(model, options.one_minus_beta)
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
            ctx.check(check_bound(key, defect, "torus contract", upper=options.other_component_defect_bound))
    if options.style == "paper":
        limits, swatches = _plot_paper(ctx, options, circles, fields)
        submitted = reference["paper_figure"]
        if options.quick:
            ctx.check(info("autoscaled axis limits (quick tori, not compared)", limits),
                      info("torus swatch colours (quick tori, not compared)", swatches))
        else:
            ctx.check(check_close("autoscaled axis limits vs the submitted asset", limits, submitted["axis_limits"],
                                  submitted["source"], atol=options.limits_atol),
                      check_close("torus swatch colours (attracting, saddle) vs the submitted asset", swatches,
                                  submitted["torus_swatch_rgb"], submitted["swatch_source"],
                                  atol=options.swatch_atol))
    else:
        limits = _plot(ctx, options, circles, fields)
    ctx.save_npz("figure_data.npz", axis_limits=np.asarray(limits))
    ctx.note(axis_limits=np.asarray(limits).tolist(), torus_components=options.torus_components)
    return ctx.finish(model_binding(spec, model))


def _plot(ctx, options, circles, fields):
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
    """Torus marks of the submitted SM4: every node as a point and theta1 lines every torus_line_step."""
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
    """Median colour of each torus band as drawn, from a render of that torus alone at swatch_dpi."""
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
    """The submitted layout (module docstring, 'Submitted version'); returns (limits, swatch colours)."""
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
