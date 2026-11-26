"""Figure SM6: the saddle invariant torus and the circle C0 with a local section (Section SM5).

Paper
-----
supplement.tex, label ``fig:saddle-torus-c0``, asset ``Multistability/saddle_torus_c0.pdf``.
Caption: "Both lower panels show the same window of the section
X1 = 0.18905212 in the W1-W3 plane. In this window, the torus section is a
closed curve, and C0 crosses the section at one point inside it."

Computation
-----------
G = normalized RMSProp map with A = A_sym, h = H_COMMON, P = G o G.

* (a) the A_sym saddle invariant torus of ``compute_tori_h1p0514`` resampled to 512 x 192 and
  drawn in ``coordinates`` (W1, W2, W3) with theta1 lines every 32 theta2
  nodes; inset: its section curve (``compute_tori_h1p0514`` data/sections.npz) in
  ``inset_coordinates`` (W1, W3).
* (b) component K1 of the A_sym circle C0 of ``compute_circles_h1p0514`` resampled
  (``circles.fourier.resample``) to 4096 nodes; inset: the section of K1 by
  X1 = cut (``tori.section.circle_section``: sign changes on 2049 bracket
  nodes, Brent refinement, filter X2 > -0.5).

Section points of C0. K1 crosses the section at two filtered points. Both
insets use the window of the torus section curve (its limits padded by
``inset_margin``), and only the point nearest the mean of the torus section
falls in that window. The workflow checks that exactly one point lies in the
window, that this point lies inside the torus section curve, and that it is
the point the legacy figure drew.

Figure gate (legacy): torus off-grid defect < 1e-10 and C0 off-grid defect
< 1e-10 (``circles.quality.circle_quality``). Every number of the legacy
drawing code is a documented Options field. The text is STIX and prints at
9 pt at the design width 468 pt (``style='paper'``, plotting.paper).

Inputs
------
outputs/compute_tori_h1p0514/data/{saddle_torus.npz, sections.npz};
outputs/compute_circles_h1p0514/data/C0.npz.

Outputs
-------
figures/saddle_torus_c0.pdf; data/figure_data.npz (saddle section, all
filtered circle section points, the drawn point index).

Legacy source
-------------
RMSProp-Dynamics/investigations/symmetric_routes_to_chaos_2026-09-27/code/
plot_h10514_saddle_torus_c0.py (which plotted the A_old saddle field checked
under A_sym and the A_sym circle C0).
"""

from dataclasses import dataclass

import numpy as np

from rmsprop_dynamics.circles import fourier as circle_fourier
from rmsprop_dynamics.circles.quality import circle_quality
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.io.checkpoints import load_circle_pair, load_torus
from rmsprop_dynamics.model.spec import a_sym_spec, load_exact_model
from rmsprop_dynamics.plotting.projections import STATE_LABELS
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.tori import fourier2
from rmsprop_dynamics.tori.quality import torus_quality
from rmsprop_dynamics.tori.section import CircleSectionOptions, circle_section
from rmsprop_dynamics.verification import check_bound, check_close, check_equal, check_rounds_to, info
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "figSM06_saddle_torus_c0"
TITLE = "Figure SM6: saddle invariant torus and circle C0 at h = 1.0514e-6 with local sections"
# Files this script reads (saved inputs, and outputs of other scripts) and writes.
INPUTS = (
    "inputs/frozen/model/exact_model.json",
    "outputs/compute_circles_h1p0514/data/C0.npz",
    "outputs/compute_tori_h1p0514/data/saddle_torus.npz",
    "outputs/compute_tori_h1p0514/data/sections.npz",
)
OUTPUTS = (
    "outputs/figSM06_saddle_torus_c0/data/figure_data.npz",
    "outputs/figSM06_saddle_torus_c0/figures/saddle_torus_c0.pdf",
)
PAPER_FIGURES = {"saddle_torus_c0.pdf": "Multistability/saddle_torus_c0.pdf"}


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the Figure SM6 workflow (defaults = the paper's settings: style='paper' at the
    design width 468 pt; the drawing fields keep the values of legacy
    plot_h10514_saddle_torus_c0.py).

    Fields
    ------
    one_minus_beta         1 - beta of the gate maps: 'runtime' (1.0 - 0.98, legacy) or 'literal'
    circle_section         CircleSectionOptions (2049 bracket nodes, either direction,
                           X2 > -0.5, xtol 1e-14)
    circle_component       'K1' (legacy) or 'K2'
    surface_grid           torus resampling grid ((512, 192))
    curve_nodes            circle resampling nodes (4096)
    line_step              theta1 line every this many theta2 nodes (32)
    coordinates            drawn 3-D coordinates ((3, 4, 5) = W1, W2, W3)
    inset_coordinates      inset coordinates ((3, 5) = W1, W3)
    torus_color, circle_color  ('#D55E00', '#222222')
    surface_alpha, stride  torus surface transparency and plot_surface stride (0.8, 2)
    torus_line_width, circle_width, section_width, marker_size
                           line widths of the torus lines, C0 curve and torus section,
                           and the circle-point marker size (0.6, 1.3, 1.3, 4)
    view                   (elevation, azimuth) of the 3-D panels ((25, 35))
    box_zoom               zoom argument of Axes3D.set_box_aspect (0.93)
    margin                 relative padding of the common 3-D limits (0.04)
    inset_margin           relative padding of the common inset window around the
                           torus section curve (0.12)
    panel_rects            3-D axes rectangles [left, bottom, width, height] of (a), (b)
                           (((0.07, 0.36, 0.40, 0.54), (0.55, 0.36, 0.40, 0.54)))
    inset_rects            inset rectangles of (a), (b)
                           (((0.11, 0.09, 0.31, 0.23), (0.61, 0.09, 0.31, 0.23)))
    title_pad              3-D title padding (7); title_size 3-D title font size (10)
    inset_title_size       inset title font size (8); inset_title ('Local section (zoom)')
    tick_bins              MaxNLocator bins of 3-D axes and insets (2)
    tick_format_3d, tick_format_inset  ('%.2f', '%.3f')
    figsize                ((6.5, 4.4))
    gate_offgrid           legacy figure gate (1e-10); quick_gate_offgrid for quick tori (1e-4)
    plane_error_bound      bound on |X1 - cut| of the circle section points (1e-12)
    legacy_point_atol      tolerance of the nearest C0 section point vs legacy (1e-8)
    """
    style: str = "paper"
    design_width_pt: float = 468.0

    one_minus_beta: str = "runtime"
    circle_section: CircleSectionOptions = CircleSectionOptions()
    circle_component: str = "K1"
    surface_grid: tuple = (512, 192)
    curve_nodes: int = 4096
    line_step: int = 32
    coordinates: tuple = (3, 4, 5)
    inset_coordinates: tuple = (3, 5)
    torus_color: str = "#D55E00"
    circle_color: str = "#222222"
    surface_alpha: float = 0.8
    stride: int = 2
    torus_line_width: float = 0.6
    circle_width: float = 1.3
    section_width: float = 1.3
    marker_size: float = 4
    view: tuple = (25.0, 35.0)
    box_zoom: float = 0.93
    margin: float = 0.04
    inset_margin: float = 0.12
    panel_rects: tuple = ((.07, .36, .40, .54), (.07 + .48, .36, .40, .54))
    inset_rects: tuple = ((.11, .09, .31, .23), (.11 + .5, .09, .31, .23))
    title_pad: float = 7
    title_size: float = 10
    inset_title_size: float = 8
    inset_title: str = "Local section (zoom)"
    tick_bins: int = 2
    tick_format_3d: str = "%.2f"
    tick_format_inset: str = "%.3f"
    figsize: tuple = (6.5, 4.4)
    gate_offgrid: float = 1e-10
    quick_gate_offgrid: float = 1e-4
    plane_error_bound: float = 1e-12
    legacy_point_atol: float = 1e-8

    def __post_init__(self):
        super().__post_init__()
        require(self.one_minus_beta in ("runtime", "literal"), "rmsprop_dynamics:fig07:BadOneMinusBeta",
                f"one_minus_beta={self.one_minus_beta!r}")
        require(self.circle_component in ("K1", "K2"), "rmsprop_dynamics:fig07:BadComponent",
                f"circle_component={self.circle_component!r}")
        require(len(self.coordinates) == 3 and len(self.inset_coordinates) == 2,
                "rmsprop_dynamics:fig07:BadCoordinates", "three 3-D and two inset coordinates")


def run(options=None):
    """Load the saddle invariant torus, its section and C0, check the gate and draw Figure SM6."""
    options = options or Options()
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = a_sym_spec(model, options.one_minus_beta)
    reference = ctx.reference()
    torus = load_torus(ctx.input("outputs/compute_tori_h1p0514/data/saddle_torus.npz"), label="saddle")
    with np.load(ctx.input("outputs/compute_tori_h1p0514/data/sections.npz")) as z:
        saddle_section, cut, section_h = z["saddle"].copy(), float(z["X1"]), float(z["h"])
    pair = load_circle_pair(ctx.input("outputs/compute_circles_h1p0514/data/C0.npz"), label="C0")
    circle = np.asarray(pair.k1 if options.circle_component == "K1" else pair.k2)

    offgrid_bound = options.quick_gate_offgrid if options.quick else options.gate_offgrid
    torus_q = torus_quality(torus.k, torus.omega, torus.h, spec)
    circle_q = circle_quality(pair.k1, pair.k2, pair.omega, pair.h, spec)
    ctx.check(check_bound("saddle invariant torus off-grid defect", torus_q.offgrid, "legacy figure gate", upper=offgrid_bound),
              check_bound("C0 off-grid defect", circle_q.offgrid, "legacy figure gate", upper=offgrid_bound),
              check_equal("h (hex): torus, sections, C0", [float(torus.h).hex(), float(section_h).hex(),
                                                            float(pair.h).hex()], [reference["h_hex"]] * 3,
                          reference["h_source"]),
              check_equal("insets: drawn coordinates", list(options.inset_coordinates),
                          reference["inset_coordinates"], reference["inset_coordinates_source"]))

    section = circle_section(circle, cut, options.circle_section)
    points = np.asarray(section.points)
    require(len(points) >= 1, "rmsprop_dynamics:fig07:NoSectionPoint", "C0 does not cross the section plane")
    nearest = int(np.argmin(np.linalg.norm(points - saddle_section.mean(axis=0), axis=1)))
    window = _inset_window(saddle_section, options)
    ci, cj = options.inset_coordinates
    in_window = [k for k, q in enumerate(points)
                 if window[0][0] < q[ci] < window[0][1] and window[1][0] < q[cj] < window[1][1]]
    from matplotlib.path import Path
    inside_curve = bool(Path(saddle_section[:, [ci, cj]]).contains_point(points[nearest, [ci, cj]]))
    ctx.check(check_bound("C0 section plane error", section.max_plane_error, "brentq xtol",
                          upper=options.plane_error_bound),
              check_equal("C0 section points in the common inset window", in_window, [nearest],
                          reference["caption_source"]),
              check_equal("the C0 point lies inside the torus section curve", inside_curve, True,
                          reference["caption_source"]),
              info("C0 section points (all filtered)", points.tolist()),
              info("common inset window (W1, W3)", [list(window[0]), list(window[1])]))
    if not options.quick:
        ctx.check(check_rounds_to("section cut X1", cut, reference["section_cut"], reference["caption_source"]),
                  check_close("nearest C0 section point vs legacy", points[nearest],
                              np.asarray(reference["legacy_circle_section_point"]), reference["legacy_source"],
                              atol=options.legacy_point_atol))
    surface = fourier2.resize(np.asarray(torus.k), *options.surface_grid)
    curve = circle_fourier.resample(circle, options.curve_nodes)
    ctx.save_npz("figure_data.npz", saddle_section=saddle_section, circle_section_points=points,
                 drawn_indices=np.asarray([nearest]), X1=np.float64(cut))
    _plot(ctx, options, surface, curve, saddle_section, points[[nearest]], window)
    ctx.note(section_cut_X1=cut, nearest_circle_section_point=points[nearest].tolist(),
             circle_section_points=points.tolist(), drawn=[nearest],
             torus_quality=torus_q.as_dict(), circle_offgrid=circle_q.offgrid)
    return ctx.finish(model_binding(spec, model))


def _inset_window(saddle_section, options):
    """Limits ((W1 lo, hi), (W3 lo, hi)) of both insets: the torus section curve padded by inset_margin."""
    ci, cj = options.inset_coordinates
    bounds = saddle_section[:, [ci, cj]]
    low, high = bounds.min(axis=0), bounds.max(axis=0)
    pad = options.inset_margin * (high - low)
    return tuple((float(low[k] - pad[k]), float(high[k] + pad[k])) for k in range(2))


def _plot(ctx, options, surface, curve, saddle_section, circle_points, window):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter, MaxNLocator
    apply_style("serif_9", options.style, **{"axes.titlesize": options.title_size})
    coords = list(options.coordinates)
    ci, cj = options.inset_coordinates
    lo = np.minimum(surface.min(axis=(0, 1)), curve.min(axis=0))
    hi = np.maximum(surface.max(axis=(0, 1)), curve.max(axis=0))
    fig = plt.figure(figsize=options.figsize)
    for i in range(2):
        ax = fig.add_axes(list(options.panel_rects[i]), projection="3d")
        if i == 0:
            s = np.concatenate([surface, surface[:1]], axis=0)
            s = np.concatenate([s, s[:, :1]], axis=1)[:, :, coords]
            ax.plot_surface(s[:, :, 0], s[:, :, 1], s[:, :, 2], color=options.torus_color, alpha=options.surface_alpha,
                            rstride=options.stride, cstride=options.stride, edgecolor="none", shade=False,
                            rasterized=True)
            for j in range(0, options.surface_grid[1], options.line_step):
                ax.plot(*s[:, j, :].T, color=options.torus_color, lw=options.torus_line_width)
        else:
            ax.plot(*curve[:, coords].T, color=options.circle_color, lw=options.circle_width)
        ax.set_proj_type("ortho")
        ax.view_init(*options.view)
        ax.set_box_aspect(hi[coords] - lo[coords], zoom=options.box_zoom)
        ax.grid(False)
        for j, axis in enumerate((ax.xaxis, ax.yaxis, ax.zaxis)):
            k = coords[j]
            [ax.set_xlim, ax.set_ylim, ax.set_zlim][j](lo[k] - options.margin * (hi[k] - lo[k]),
                                                       hi[k] + options.margin * (hi[k] - lo[k]))
            axis.pane.fill = False
            axis.pane.set_edgecolor("none")
            axis.set_major_locator(MaxNLocator(options.tick_bins))
            axis.set_major_formatter(FormatStrFormatter(options.tick_format_3d))
        ax.set_xlabel(STATE_LABELS[coords[0]])
        ax.set_ylabel(STATE_LABELS[coords[1]])
        ax.set_zlabel(STATE_LABELS[coords[2]])
        ax.set_title(["(a) Saddle invariant torus", r"(b) Circle $C_0$"][i], pad=options.title_pad)
        inset = fig.add_axes(list(options.inset_rects[i]))
        ss = np.vstack([saddle_section, saddle_section[:1]])
        if i == 0:
            inset.plot(ss[:, ci], ss[:, cj], color=options.torus_color, lw=options.section_width)
        else:
            inset.plot(circle_points[:, ci], circle_points[:, cj], "o", color=options.circle_color,
                       ms=options.marker_size)
        inset.set_xlim(*window[0])
        inset.set_ylim(*window[1])
        inset.set_xlabel(STATE_LABELS[ci])
        inset.set_ylabel(STATE_LABELS[cj])
        inset.set_title(options.inset_title, fontsize=options.inset_title_size)
        inset.xaxis.set_major_locator(MaxNLocator(options.tick_bins))
        inset.yaxis.set_major_locator(MaxNLocator(options.tick_bins))
        inset.xaxis.set_major_formatter(FormatStrFormatter(options.tick_format_inset))
        inset.yaxis.set_major_formatter(FormatStrFormatter(options.tick_format_inset))
    ctx.save_figure(fig, "saddle_torus_c0.pdf")
