"""Figure S2: four circle pairs and two tori coexisting at h = 1.0514e-6, six projections.

Paper
-----
supplemetary.tex, label ``fig:six-coexisting-sets``, asset
``Multistability/six_sets_projections.pdf``. Caption: "Four invariant-circle
pairs and two invariant-torus families coexist at h = 1.0514e-6 ... shaded
point sets add the attracting and saddle tori. Both components exchanged by
G_h are shown for every family."

Computation
-----------
G = normalized RMSProp map with A = A_sym, h = H_COMMON, P = G o G.
Six projections (X1,X2), (X1,X3), (X2,X3), (W1,W2), (W1,W3), (W2,W3) of

* the circle pairs C_NS, C0, C1, C2 of ``circles_h10514``, both components,
  each resampled (``circles.fourier.resample``) to max(8192, 8M) nodes;
* the attracting and saddle tori of ``tori_h10514``: all grid nodes as small
  translucent points plus the theta1 lines at every 8th theta2 node.

Panel letters and axis labels come from ``plotting.projections``
(shared with Figure S1). Every number of the legacy drawing code is a
documented Options field; the font preset is ``serif_9`` at 8 pt with 9 pt
axis labels (as published).

Published figure versus caption. The published figure draws only the stored
P-invariant component K of each torus (``torus_components='one'``, default),
although the caption says both components exchanged by G are shown for every
family. ``torus_components='both'`` adds the other component G(K) (evaluated
node by node with ``model.maps.rmsprop_step``), as the caption describes.

Inputs
------
outputs/tori_h10514/<version>/data/{attracting,saddle}_torus.npz;
outputs/circles_h10514/<version>/data/{C_NS,C0,C1,C2}.npz.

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

from rmsprop_supp.circles import fourier as circle_fourier
from rmsprop_supp.errors import require
from rmsprop_supp.io.checkpoints import load_circle_pair, load_torus
from rmsprop_supp.model.maps import rmsprop_step
from rmsprop_supp.model.spec import a_sym_spec, load_exact_model
from rmsprop_supp.plotting.projections import SIX_PROJECTIONS, label_projection_axes
from rmsprop_supp.plotting.style import apply_style
from rmsprop_supp.tori.invariance import invariance_defect
from rmsprop_supp.verification import check_bound, check_equal, info
from rmsprop_supp.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "figS02_six_coexisting_sets"
TITLE = "Figure S2: four circle pairs and two tori at h = 1.0514e-6 in six projections"
REQUIRES = ("tori_h10514", "circles_h10514")
PAPER_FIGURES = {"six_sets_projections.pdf": "Multistability/six_sets_projections.pdf"}

CIRCLES = ("C_NS", "C0", "C1", "C2")
TORI = ("attracting", "saddle")


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the Figure S2 workflow (defaults = legacy plot_h10514_six_sets.py).

    Fields
    ------
    one_minus_beta    1 - beta of G for the G(K) component: 'runtime' (1.0 - 0.98) or 'literal'
    torus_components  'one' (published: the stored P-invariant component only) or
                      'both' (add G(K), as the caption states)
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
    other_component_defect_bound, quick_other_component_defect_bound
                      bound on the nodal P-invariance defect of G(K) with 'both' (1e-10; quick 1e-8)
    """

    one_minus_beta: str = "runtime"
    torus_components: str = "one"
    projections: tuple = SIX_PROJECTIONS
    circle_colors: tuple = ("#0072B2", "#E69F00", "#009E73", "#CC79A7")
    torus_colors: tuple = ("#D55E00", "#7E62A3")
    legend_labels: tuple = (r"$C_{\mathrm{NS}}$", r"$C_0$", r"$C_1$", r"$C_2$", "Attracting torus", "Saddle torus")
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
    quick_other_component_defect_bound: float = 1e-8

    def __post_init__(self):
        super().__post_init__()
        require(self.one_minus_beta in ("runtime", "literal"), "rmsprop_supp:figS02:BadOneMinusBeta",
                f"one_minus_beta={self.one_minus_beta!r}")
        require(self.torus_components in ("one", "both"), "rmsprop_supp:figS02:BadComponents",
                f"torus_components={self.torus_components!r}")
        require(len(self.projections) == 6, "rmsprop_supp:figS02:BadProjections", "six projections are drawn")
        require(len(self.legend_labels) == len(CIRCLES) + len(TORI), "rmsprop_supp:figS02:BadLabels",
                "one legend label per set")


def run(options=None):
    """Load the circles and tori, draw the six projections of Figure S2 and record the checks."""
    options = options or Options()
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options)
    model = load_exact_model(ctx.exact_model_path())
    spec = a_sym_spec(model, options.one_minus_beta)
    reference = ctx.reference()
    circles_data = ctx.upstream("circles_h10514") / "data"
    tori_data = ctx.upstream("tori_h10514") / "data"
    pairs = {name: load_circle_pair(circles_data / f"{name}.npz", label=name) for name in CIRCLES}
    tori = {name: load_torus(tori_data / f"{name}_torus.npz", label=name) for name in TORI}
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
    bound = options.quick_other_component_defect_bound if options.quick else options.other_component_defect_bound
    for name, defect in other_defects.items():
        ctx.check(check_bound(f"{name}: nodal P-invariance defect of the component G(K)", defect,
                              "torus contract", upper=bound))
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
