"""Figure SM6: the saddle invariant torus and the circle C0 with a local section (Section SM5).

Panel (a) draws the saddle torus of compute_tori_h1p0514 (resampled to 512 x 192) in (W1, W2, W3), with its
section curve at X1 = 0.18905212 as an inset in (W1, W3); panel (b) draws component K1 of C0 from
compute_circles_h1p0514 (4096 nodes) with its section points. K1 crosses the section at two points with
X2 > -0.5, and both insets show the window of the torus section curve. The checks are that exactly one C0
point lies in that window and that it lies inside the torus section curve. Figure gate: off-grid defects of
the torus and of C0 below 1e-10.
"""

from dataclasses import dataclass

import numpy as np

from rmsprop_dynamics.circles import fourier as circle_fourier
from rmsprop_dynamics.circles.quality import circle_quality
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.io.checkpoints import load_circle_pair, load_torus
from rmsprop_dynamics.model.spec import model_spec, load_exact_model
from rmsprop_dynamics.plotting.projections import STATE_LABELS
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.tori import fourier2
from rmsprop_dynamics.tori.quality import torus_quality
from rmsprop_dynamics.tori.section import CircleSectionOptions, circle_section
from rmsprop_dynamics.verification import check_bound, check_equal, check_rounds_to, info
from rmsprop_dynamics.context import BaseOptions, ScriptContext, model_binding

SCRIPT_ID = "figSM06_saddle_torus_c0"
TITLE = "Figure SM6: saddle invariant torus and circle C0 at h = 1.0514e-6 with local sections"
INPUTS = (
    "inputs/saved/model/exact_model.json",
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
    """Settings of the section of C0, the acceptance gate and the layout of Figure SM6.

    The defaults draw the paper's figure (style='paper', design width 468 pt).
    """
    style: str = "paper"
    design_width_pt: float = 468.0

    one_minus_beta: str = "runtime"  # 1 - beta of the gate maps: 'runtime' (1.0 - 0.98) or 'literal' (0.02)
    # 2049 bracket nodes, either direction, X2 > -0.5, xtol 1e-14
    circle_section: CircleSectionOptions = CircleSectionOptions()
    circle_component: str = "K1"  # 'K1' or 'K2'
    surface_grid: tuple = (512, 192)  # torus resampling grid
    curve_nodes: int = 4096  # circle resampling nodes
    line_step: int = 32  # a theta1 line every this many theta2 nodes
    coordinates: tuple = (3, 4, 5)  # W1, W2, W3
    inset_coordinates: tuple = (3, 5)  # W1, W3
    torus_color: str = "#D55E00"
    circle_color: str = "#222222"
    surface_alpha: float = 0.8
    stride: int = 2  # plot_surface stride
    torus_line_width: float = 0.6
    circle_width: float = 1.3
    section_width: float = 1.3
    marker_size: float = 4  # marker size of the circle section point
    view: tuple = (25.0, 35.0)  # elevation, azimuth of the 3-D panels
    box_zoom: float = 0.93  # zoom argument of Axes3D.set_box_aspect
    margin: float = 0.04  # relative padding of the common 3-D limits
    inset_margin: float = 0.12  # relative padding of the inset window around the torus section curve
    # 3-D axes [left, bottom, width, height] of (a), (b)
    panel_rects: tuple = ((.07, .36, .40, .54), (.07 + .48, .36, .40, .54))
    inset_rects: tuple = ((.11, .09, .31, .23), (.11 + .5, .09, .31, .23))  # inset rectangles of (a), (b)
    title_pad: float = 7
    title_size: float = 10
    inset_title_size: float = 8
    inset_title: str = "Local section (zoom)"
    tick_bins: int = 2  # MaxNLocator bins of the 3-D axes and insets
    tick_format_3d: str = "%.2f"
    tick_format_inset: str = "%.3f"
    figsize: tuple = (6.5, 4.4)
    gate_offgrid: float = 1e-10  # figure gate: off-grid defect bound
    quick_gate_offgrid: float = 1e-4  # relaxed gate for the quick tori
    plane_error_bound: float = 1e-12  # bound on |X1 - cut| of the circle section points

    def __post_init__(self):
        """Check the choice of 1-beta, the circle component and the numbers of coordinates."""
        super().__post_init__()
        require(self.one_minus_beta in ("runtime", "literal"), "rmsprop_dynamics:figSM06:BadOneMinusBeta",
                f"one_minus_beta={self.one_minus_beta!r}")
        require(self.circle_component in ("K1", "K2"), "rmsprop_dynamics:figSM06:BadComponent",
                f"circle_component={self.circle_component!r}")
        require(len(self.coordinates) == 3 and len(self.inset_coordinates) == 2,
                "rmsprop_dynamics:figSM06:BadCoordinates", "three 3-D and two inset coordinates")


def run(options=None):
    """Draw Figure SM6, the saddle torus and the circle C0 with their sections, and check the caption.

    C0 is cut by the plane X1 = cut of the torus sections, and the point nearest the mean of the torus
    section points is drawn in the inset. The checks cover the off-grid defects, the plane error and the statements
    that this point is the only C0 point in the inset window and lies inside the torus section curve.
    Returns the ``ScriptResult``.
    """
    options = options or Options()
    ctx = ScriptContext(__file__, SCRIPT_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = model_spec(model, options.one_minus_beta)
    reference = ctx.reference()
    torus = load_torus(ctx.input("outputs/compute_tori_h1p0514/data/saddle_torus.npz"), label="saddle")
    with np.load(ctx.input("outputs/compute_tori_h1p0514/data/sections.npz")) as z:
        saddle_section, cut, section_h = z["saddle"].copy(), float(z["X1"]), float(z["h"])
    pair = load_circle_pair(ctx.input("outputs/compute_circles_h1p0514/data/C0.npz"), label="C0")
    circle = np.asarray(pair.k1 if options.circle_component == "K1" else pair.k2)

    offgrid_bound = options.quick_gate_offgrid if options.quick else options.gate_offgrid
    torus_q = torus_quality(torus.k, torus.omega, torus.h, spec)
    circle_q = circle_quality(pair.k1, pair.k2, pair.omega, pair.h, spec)
    ctx.check(check_bound("saddle invariant torus off-grid defect", torus_q.offgrid, "Options.gate_offgrid",
                          upper=offgrid_bound),
              check_bound("C0 off-grid defect", circle_q.offgrid, "Options.gate_offgrid", upper=offgrid_bound),
              check_equal("h (hex): torus, sections, C0", [float(torus.h).hex(), float(section_h).hex(),
                                                            float(pair.h).hex()], [reference["h_hex"]] * 3,
                          reference["h_source"]),
              check_equal("insets: drawn coordinates", list(options.inset_coordinates),
                          reference["inset_coordinates"], reference["inset_coordinates_source"]))

    section = circle_section(circle, cut, options.circle_section)
    points = np.asarray(section.points)
    require(len(points) >= 1, "rmsprop_dynamics:figSM06:NoSectionPoint", "C0 does not cross the section plane")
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
        ctx.check(check_rounds_to("section cut X1", cut, reference["section_cut"], reference["caption_source"]))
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
    """Return the limits ((W1 low, high), (W3 low, high)) shared by the two insets.

    They are the range of the torus section curve in the inset coordinates, padded by ``inset_margin``
    times its size.
    """
    ci, cj = options.inset_coordinates
    bounds = saddle_section[:, [ci, cj]]
    low, high = bounds.min(axis=0), bounds.max(axis=0)
    pad = options.inset_margin * (high - low)
    return tuple((float(low[k] - pad[k]), float(high[k] + pad[k])) for k in range(2))


def _plot(ctx, options, surface, curve, saddle_section, circle_points, window):
    """Draw Figure SM6 and save the PDF.

    Panel (a) is the torus surface with theta1 lines and panel (b) the circle, both in (W1, W2, W3) with
    common limits. The insets show the torus section curve and the drawn circle point(s) in ``window``.
    """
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
