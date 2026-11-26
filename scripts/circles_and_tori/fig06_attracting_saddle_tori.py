"""Figure 6: attracting and saddle invariant tori at h = 1.0514e-6 with a common section (Section 7.2).

Paper
-----
main.tex, label ``fig:c0-candidate-torus``, asset
``Multistability/attracting_saddle_tori.pdf``. Caption: panels (a,b) show one
P-invariant component of each torus in X1-X2-X3; panel (c) shows the
sections at X1 = 0.18905212, selecting X2 > -0.5 and positive d X1/d theta1.

Computation
-----------
Reads the A_sym Newton-Krylov tori and their sections from the shared
workflow ``compute_tori_h1p0514`` (G = normalized RMSProp map, A = A_sym,
h = H_COMMON, P = G o G). Before drawing, the figure gate of the legacy
script is re-evaluated: nodal residual < 1e-11, off-grid defect < 1e-10 and
min tangent singular value > 1e-5 for both tori (``tori.quality``).

* (a), (b): each torus Fourier-resampled to 384 x 128 and drawn as a
  surface in the coordinates ``surface_coordinates`` (X1, X2, X3) with
  theta1 lines every 16 theta2 nodes and theta2 lines every 32 theta1 nodes;
  common box limits.
* (c): the two closed section curves (257 points) in the coordinates
  ``section_coordinates`` (W1, W3).

The grids, line steps and widths, colours, view, padding, tick counts and
formats of the legacy drawing code are documented Options fields. The figure
has one row of three panels, 6.2 x 1.75 in, with STIX text that prints at 9 pt
at the design width 468 pt (``style='paper'``, plotting.paper).

Inputs
------
outputs/compute_tori_h1p0514/data/{attracting_torus.npz, saddle_torus.npz, sections.npz}.

Outputs
-------
figures/attracting_saddle_tori.pdf; data/figure_data.npz (the section curves
and the surface bounding box actually drawn).

Legacy source
-------------
RMSProp-Dynamics/investigations/symmetric_routes_to_chaos_2026-09-27/code/
plot_h10514_torus_pair.py (which plotted the A_old fields checked under A_sym).
"""

from dataclasses import dataclass

import numpy as np

from rmsprop_dynamics.errors import require
from rmsprop_dynamics.io.checkpoints import load_torus
from rmsprop_dynamics.model.spec import a_sym_spec, load_exact_model
from rmsprop_dynamics.plotting.projections import STATE_LABELS
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.tori import fourier2
from rmsprop_dynamics.tori.quality import torus_quality
from rmsprop_dynamics.verification import check_bound, check_equal, check_rounds_to, info
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "fig06_attracting_saddle_tori"
TITLE = "Figure 6: attracting and saddle invariant tori at h = 1.0514e-6 with a common section"
# Files this script reads (saved inputs, and outputs of other scripts) and writes.
INPUTS = (
    "inputs/frozen/model/exact_model.json",
    "outputs/compute_tori_h1p0514/data/attracting_torus.npz",
    "outputs/compute_tori_h1p0514/data/saddle_torus.npz",
    "outputs/compute_tori_h1p0514/data/sections.npz",
)
OUTPUTS = (
    "outputs/fig06_attracting_saddle_tori/data/figure_data.npz",
    "outputs/fig06_attracting_saddle_tori/figures/attracting_saddle_tori.pdf",
)
PAPER_FIGURES = {"attracting_saddle_tori.pdf": "Multistability/attracting_saddle_tori.pdf"}

NAMES = ("attracting", "saddle")
TORUS_LABELS = {"attracting": "Attracting torus", "saddle": "Saddle invariant torus"}


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the Figure 6 workflow (defaults = the paper's settings: style='paper' at the
    design width 468 pt; the drawing fields keep the values of legacy plot_h10514_torus_pair.py).

    Fields
    ------
    one_minus_beta      1 - beta of the gate map: 'runtime' (1.0 - 0.98, legacy) or 'literal' (0.02)
    surface_coordinates state coordinates of panels (a,b) ((0, 1, 2) = X1, X2, X3)
    section_coordinates state coordinates of panel (c) ((3, 5) = W1, W3)
    surface_grid        resampling grid of the drawn surfaces ((384, 128))
    theta2_line_step    draw a theta1 line every this many theta2 nodes (16)
    theta1_line_step    draw a theta2 line every this many theta1 nodes (32)
    wire_width          width of those lines (0.5)
    colors              (attracting, saddle) colours ('#0072B2', '#D55E00')
    surface_alpha       surface transparency (0.75)
    stride              plot_surface rstride = cstride (2)
    view                (elevation, azimuth) of the 3-D panels ((25, -60))
    margin              relative padding of the common 3-D limits (0.04)
    tick_bins_3d        MaxNLocator bins of the 3-D axes (3)
    title_pad           title padding of the 3-D panels (4)
    section_styles      line styles of the (attracting, saddle) sections ('-', '--')
    section_width       section line width (1.5)
    tick_bins_section   MaxNLocator bins of panel (c) (4)
    section_tick_format tick format of panel (c) ('%.3f')
    legend_fontsize     legend font size (8)
    gate_nodal, gate_offgrid, gate_tangent
                        legacy figure gate (1e-11, 1e-10, 1e-5)
    quick_gate_nodal, quick_gate_offgrid
                        relaxed gate for the quick tori (1e-10, 1e-4)
    """
    style: str = "paper"
    design_width_pt: float = 468.0

    one_minus_beta: str = "runtime"
    surface_coordinates: tuple = (0, 1, 2)
    section_coordinates: tuple = (3, 5)
    surface_grid: tuple = (384, 128)
    theta2_line_step: int = 16
    theta1_line_step: int = 32
    wire_width: float = 0.5
    colors: tuple = ("#0072B2", "#D55E00")
    surface_alpha: float = 0.75
    stride: int = 2
    view: tuple = (25.0, -60.0)
    margin: float = 0.04
    tick_bins_3d: int = 3
    title_pad: float = 4
    section_styles: tuple = ("-", "--")
    section_width: float = 1.5
    tick_bins_section: int = 4
    section_tick_format: str = "%.3f"
    legend_fontsize: float = 8
    gate_nodal: float = 1e-11
    gate_offgrid: float = 1e-10
    gate_tangent: float = 1e-5
    quick_gate_nodal: float = 1e-10
    quick_gate_offgrid: float = 1e-4

    def __post_init__(self):
        super().__post_init__()
        require(self.one_minus_beta in ("runtime", "literal"), "rmsprop_dynamics:fig06:BadOneMinusBeta",
                f"one_minus_beta={self.one_minus_beta!r}")
        require(len(self.surface_coordinates) == 3 and len(self.section_coordinates) == 2
                and all(0 <= c < 6 for c in self.surface_coordinates + self.section_coordinates),
                "rmsprop_dynamics:fig06:BadCoordinates", "three surface and two section coordinates in 0..5")


def run(options=None):
    """Load the shared tori, re-check the figure gate, draw Figure 6 (module docstring)."""
    options = options or Options()
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = a_sym_spec(model, options.one_minus_beta)
    tori = {name: load_torus(ctx.input(f"outputs/compute_tori_h1p0514/data/{name}_torus.npz"), label=name) for name in NAMES}
    with np.load(ctx.input("outputs/compute_tori_h1p0514/data/sections.npz")) as z:
        sections = {name: z[name].copy() for name in NAMES}
        cut, h = float(z["X1"]), float(z["h"])

    reference = ctx.reference()
    offgrid_bound = options.quick_gate_offgrid if options.quick else options.gate_offgrid
    nodal_bound = options.quick_gate_nodal if options.quick else options.gate_nodal
    for name in NAMES:
        torus = tori[name]
        q = torus_quality(torus.k, torus.omega, torus.h, spec)
        ctx.check(check_bound(f"{name}: nodal residual", q.nodal_residual, "legacy figure gate", upper=nodal_bound),
                  check_bound(f"{name}: off-grid defect", q.offgrid, "legacy figure gate", upper=offgrid_bound),
                  check_bound(f"{name}: min tangent singular value", q.min_tangent_singular, "legacy figure gate",
                              lower=options.gate_tangent),
                  check_equal(f"{name}: h (hex)", float(torus.h).hex(), reference["h_hex"], reference["h_source"]))
    columns = list(options.surface_coordinates)
    surfaces = {name: fourier2.resize(np.asarray(tori[name].k), *options.surface_grid)[:, :, columns]
                for name in NAMES}
    lo = np.min([s.min(axis=(0, 1)) for s in surfaces.values()], axis=0)
    hi = np.max([s.max(axis=(0, 1)) for s in surfaces.values()], axis=0)
    ctx.check(check_equal("sections h (hex)", float(h).hex(), reference["h_hex"], reference["h_source"]),
              check_equal("panels (a,b): drawn coordinates", list(options.surface_coordinates),
                          reference["surface_coordinates"], reference["surface_coordinates_source"]),
              check_equal("panel (c): drawn coordinates", list(options.section_coordinates),
                          reference["section_coordinates"], reference["section_coordinates_source"]),
              info("section points", [len(sections[n]) for n in NAMES]))
    if not options.quick:
        ctx.check(check_rounds_to("section cut X1", cut, reference["section_cut"], reference["caption_source"]))
    ctx.save_npz("figure_data.npz", attracting_section=sections["attracting"], saddle_section=sections["saddle"],
                 X1=np.float64(cut), surface_lo=lo, surface_hi=hi)
    _plot(ctx, options, surfaces, sections, lo, hi)
    ctx.note(section_cut_X1=cut, surface_lo=lo.tolist(), surface_hi=hi.tolist())
    return ctx.finish(model_binding(spec, model))


def _plot(ctx, options, surfaces, sections, lo, hi):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter, MaxNLocator, NullFormatter
    apply_style("serif_9", options.style)
    fig = plt.figure(figsize=(6.2, 1.75))
    gs = fig.add_gridspec(1, 3, width_ratios=(1., 1., .78), wspace=.25)
    colors = dict(zip(NAMES, options.colors))
    n1, n2 = options.surface_grid
    pad = options.margin * (hi - lo)
    labels = [STATE_LABELS[c] for c in options.surface_coordinates]
    for j, name in enumerate(NAMES):
        ax = fig.add_subplot(gs[0, j], projection="3d")
        s = surfaces[name]
        s = np.concatenate([s, s[:1]], axis=0)
        s = np.concatenate([s, s[:, :1]], axis=1)
        ax.plot_surface(s[:, :, 0], s[:, :, 1], s[:, :, 2], color=colors[name], alpha=options.surface_alpha,
                        edgecolor="none", rstride=options.stride, cstride=options.stride, rasterized=True,
                        shade=False)
        for k in range(0, n2, options.theta2_line_step):
            ax.plot(*s[:, k, :].T, color=colors[name], lw=options.wire_width)
        for k in range(0, n1, options.theta1_line_step):
            ax.plot(*s[k, :, :].T, color=colors[name], lw=options.wire_width)
        ax.set_proj_type("ortho")
        ax.view_init(*options.view)
        ax.set_box_aspect(hi - lo, zoom=1.27)
        ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
        ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
        ax.set_zlim(lo[2] - pad[2], hi[2] + pad[2])
        for label, (x, y) in zip(labels, ((.38, .04), (.86, .02), (1.03, .49)), strict=True):
            ax.text2D(x, y, label, transform=ax.transAxes, ha="center", va="center")
        ax.set_title(f"({chr(97 + j)}) {TORUS_LABELS[name]}", pad=options.title_pad)
        ax.grid(False)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.fill = False
            axis.pane.set_edgecolor("none")
            axis.set_major_locator(MaxNLocator(options.tick_bins_3d))
            axis.set_major_formatter(NullFormatter())
    ax = fig.add_subplot(gs[0, 2])
    ci, cj = options.section_coordinates
    for name, line_style in zip(NAMES, options.section_styles):
        sec = np.vstack([sections[name], sections[name][:1]])
        ax.plot(sec[:, ci], sec[:, cj], line_style, color=colors[name], lw=options.section_width,
                label=TORUS_LABELS[name])
    ax.set_xlabel(STATE_LABELS[ci])
    ax.set_ylabel(STATE_LABELS[cj])
    ax.set_title("(c) Common section")
    ax.set_aspect("equal", adjustable="datalim")
    ax.xaxis.set_major_locator(MaxNLocator(options.tick_bins_section))
    ax.yaxis.set_major_locator(MaxNLocator(options.tick_bins_section))
    ax.xaxis.set_major_formatter(FormatStrFormatter(options.section_tick_format))
    ax.yaxis.set_major_formatter(FormatStrFormatter(options.section_tick_format))
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xticks((.273, .276, .279))
    ax.set_yticks((.281, .282, .283))
    ax.legend(frameon=False, fontsize=options.legend_fontsize, loc="upper center", bbox_to_anchor=(.5, -.40))
    fig.subplots_adjust(left=.018, right=.982, bottom=.34, top=.87)
    ctx.save_figure(fig, "attracting_saddle_tori.pdf")
