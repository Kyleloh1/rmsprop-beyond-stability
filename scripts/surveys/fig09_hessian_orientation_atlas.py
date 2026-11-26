"""Figure 9: Hessian-orientation (Euler-angle) atlas at h = 3e-6 (Section 8.1).

Paper
-----
main.tex, Section 8.1, label ``fig:euler-sweep-classification``, asset
``Parameter-Survey/hessian_orientation_atlas.pdf``. Section 8.1 classifies
the 111,600 triples with eq:survey-classification after 100,000 discarded
and 10^7 measured iterates of G from zero memory (Section SM3.4, Table SM2;
m = 1,024) and prints the counts 103,244 period two / 6,121 torus / 2,235
chaotic.

Computation
-----------
For every integer ZYX Euler triple of the six-degree grid (theta_x, theta_z in
-180..174, theta_y in -90..90; 111,600 triples, read from
inputs/frozen/surveys/E_standard_grid.npz) the Hessian is
A = Q diag(0.5, 0.8, 1.18) Q^T (``model.matrices.euler_orientation_matrix``;
this family is *not* A_sym). The survey is recomputed by
``diagnostics.paper_survey`` (family E), which also checks the counts. Each
triple runs the one-step map G with beta = 0.98, 1-beta evaluated at run
time, eps = 1e-7 and h = 3e-6, from X = (0.3, 0.4, -0.3), W = 0. It discards
100,000 iterates and measures the leading FTLE over the next 10^7 iterates,
recording the running log sum every 10^6 measured iterates. The final 1,024
states give the return errors, and the classes follow
eq:survey-classification (tau = 2e-4, delta = 1e-6).

The configuration checks compare the values the survey uses (h and the tail
of ``EulerSweepOptions``, the spectrum, the discarded and measured iterates of
``survey_protocol``, the classification thresholds, the size of the saved grid
and the start state recorded with the arrays) and the drawn grid step and
slices with reference/printed_values/fig09_hessian_orientation_atlas.json ``printed``, taken from the manuscript
(Sections 6 and 8.1, eq:canonical-initial-state, eq:survey-classification and
supplement Table SM2, tab:survey-settings).

Plot: seven theta_y slices of the classification (theta_x across, theta_z
up) and a legend panel listing the classes present, in STIX text.

Inputs
------
inputs/frozen/surveys/E_standard_grid.npz (the matrices are generated; A_sym is not used).

Outputs
-------
data/paper_survey.npz           angles, FTLE, return errors, status, class, running log sums,
                                block FTLEs
figures/hessian_orientation_atlas.pdf
"""

from dataclasses import dataclass

import numpy as np

from rmsprop_dynamics.diagnostics.paper_survey import paper_survey, survey_protocol
from rmsprop_dynamics.diagnostics.survey import SURVEY_DELTA, SURVEY_LABELS, SURVEY_TAU
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.kernels.orientation import EulerSweepOptions
from rmsprop_dynamics.model.matrices import EULER_SPECTRUM, EulerGrid
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import check_equal
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext

WORKFLOW_ID = "fig09_hessian_orientation_atlas"
TITLE = "Figure 9: Hessian-orientation (Euler-angle) atlas at h = 3e-6"
# Files this script reads (saved inputs, and outputs of other scripts) and writes.
INPUTS = (
    "inputs/frozen/checksums/survey_array_hashes.json",
    "inputs/frozen/surveys/E_standard_grid.npz",
    "inputs/frozen/surveys/survey_prior_discard_kinds.npz",
)
OUTPUTS = (
    "outputs/fig09_hessian_orientation_atlas/data/paper_survey.npz",
    "outputs/fig09_hessian_orientation_atlas/figures/hessian_orientation_atlas.pdf",
)
PAPER_FIGURES = {"hessian_orientation_atlas.pdf": "Parameter-Survey/hessian_orientation_atlas.pdf"}


@dataclass(frozen=True)
class PlotLayout:
    """Plot geometry of Figure 9 (layout of reports/figure_review_2026-09-09/figures.py).

    Fields
    ------
    figsize            (6.8, 3.8) inches
    font_size          9 (titles, labels; 'font.size', 'axes.titlesize', 'axes.labelsize')
    tick_label_size    8
    legend_font_size   9
    ticks              (-150, 0, 150) on both axes
    tick_pad           1
    cell_edge_width    0.3 (pcolormesh cell edges drawn in the face colour)
    adjust             subplots_adjust (left, bottom, top, right, wspace, hspace) =
                       (0.10, 0.13, 0.94, 0.99, 0.10, 0.26)
    suplabel_offset    supxlabel y and supylabel x (0.01)
    pad_inches         tight bounding-box padding (0.06)
    colors             colours of the classes of SURVEY_LABELS, in order
                       (#999999, #0072B2, #009E73, #D55E00, #CC79A7)
    """

    figsize: tuple = (6.8, 3.8)
    font_size: float = 9
    tick_label_size: float = 8
    legend_font_size: float = 9
    ticks: tuple = (-150, 0, 150)
    tick_pad: float = 1
    cell_edge_width: float = 0.3
    adjust: tuple = (0.10, 0.13, 0.94, 0.99, 0.10, 0.26)
    suplabel_offset: float = 0.01
    pad_inches: float = 0.06
    colors: tuple = ("#999999", "#0072B2", "#009E73", "#D55E00", "#CC79A7")

    def __post_init__(self):
        require(len(self.colors) == len(SURVEY_LABELS), "rmsprop_dynamics:fig09:BadColors",
                "colors must give one colour per survey class")
        require(len(self.adjust) == 6, "rmsprop_dynamics:fig09:BadLayout", "adjust has six entries")


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the Figure 9 workflow (defaults = the manuscript figure).

    Fields
    ------
    style, design_width_pt  'paper', 458.64 (the printed width; see plotting.paper)
    grid               EulerGrid of the drawn panels (six-degree ZYX grid, 111,600 triples)
    slices_y           theta_y values drawn (-90, -60, ..., 90)
    layout             PlotLayout
    """
    style: str = "paper"
    design_width_pt: float = 458.64

    grid: EulerGrid = EulerGrid()
    slices_y: tuple = (-90, -60, -30, 0, 30, 60, 90)
    layout: PlotLayout = PlotLayout()

    def __post_init__(self):
        super().__post_init__()
        require(len(self.slices_y) <= 7, "rmsprop_dynamics:fig09:TooManySlices", "the layout has seven panels")


def run(options=None):
    """Check the configuration, recompute the survey, draw Figure 9 (see module docstring)."""
    options = options or Options()
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options, INPUTS, OUTPUTS)
    printed = ctx.reference()["printed"]
    source = printed["source"]
    grid = options.grid
    sweep = EulerSweepOptions()
    ctx.check(check_equal("h", sweep.h, printed["h"], source),
              check_equal("spectrum", list(EULER_SPECTRUM), printed["spectrum"], source),
              check_equal("discarded / measured iterates of G", list(survey_protocol(False)[:2]),
                          [printed["discard_G"], printed["measure_G"]], source),
              check_equal("recurrence tail m", sweep.tail, printed["tail_m"], source),
              check_equal("thresholds (tau, delta)", [SURVEY_TAU, SURVEY_DELTA], [printed["tau"], printed["delta"]],
                          source),
              check_equal("grid step of the drawn panels (degrees)", grid.step_deg, printed["grid_step_deg"], source),
              check_equal("plotted theta_y slices", list(options.slices_y), printed["slices_y"], source))
    codes, data = paper_survey(ctx, "E", None)
    ctx.check(check_equal("grid size", int(len(data["angles"])), printed["total"], source),
              check_equal("drawn grid covers the survey grid", grid.size, int(len(data["angles"])), source),
              check_equal("start state", [float(v) for v in data["z0"]], printed["start"], source))
    _plot(ctx, options, data["angles"].astype(int), codes)
    return ctx.finish(dict(family="Euler orientation family A(theta)",
                           h=EulerSweepOptions().h, spectrum=EULER_SPECTRUM))


def _plot(ctx, options, angles, codes):
    """Draw seven theta_y slices (theta_x across, theta_z up) and a legend panel."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    layout = options.layout
    apply_style("stix", options.style, **{"font.size": layout.font_size, "axes.titlesize": layout.font_size,
                                          "axes.labelsize": layout.font_size,
                                          "xtick.labelsize": layout.tick_label_size,
                                          "ytick.labelsize": layout.tick_label_size})
    grid = options.grid
    palette = layout.colors
    cmap = ListedColormap(palette)
    edges_x = np.linspace(grid.x_start - grid.step_deg / 2, grid.x_start + grid.step_deg * (grid.nx - 0.5), grid.nx + 1)
    edges_z = np.linspace(grid.z_start - grid.step_deg / 2, grid.z_start + grid.step_deg * (grid.nz - 0.5), grid.nz + 1)
    fig, axes = plt.subplots(2, 4, figsize=layout.figsize)
    present = set()
    for i, (ax, y) in enumerate(zip(axes.flat, options.slices_y)):
        panel = np.full((grid.nz, grid.nx), np.nan)
        mask = angles[:, 1] == y
        kx = (angles[mask, 0] - grid.x_start) // grid.step_deg
        kz = (angles[mask, 2] - grid.z_start) // grid.step_deg
        panel[kz, kx] = codes[mask]
        present.update(int(c) for c in codes[mask])
        ax.pcolormesh(edges_x, edges_z, np.ma.masked_invalid(panel), cmap=cmap, vmin=-0.5,
                      vmax=len(SURVEY_LABELS) - 0.5, shading="flat", edgecolors="face",
                      linewidth=layout.cell_edge_width, antialiased=False)
        ax.set_aspect("equal")
        ax.set_title(rf"$\vartheta_y={y}^\circ$")
        ax.set_xticks(list(layout.ticks))
        ax.set_yticks(list(layout.ticks))
        ax.tick_params(labelleft=i % 4 == 0, labelbottom=i >= 4 or i == 3, pad=layout.tick_pad)
    legend_axis = axes.flat[7]
    legend_axis.axis("off")
    handles = [Patch(color=palette[c], label=SURVEY_LABELS[c]) for c in sorted(present)]
    legend_axis.legend(handles=handles, loc="center", frameon=False, fontsize=layout.legend_font_size)
    fig.supxlabel(r"$\vartheta_x$ (degrees)", y=layout.suplabel_offset)
    fig.supylabel(r"$\vartheta_z$ (degrees)", x=layout.suplabel_offset)
    left, bottom, top, right, wspace, hspace = layout.adjust
    fig.subplots_adjust(left=left, bottom=bottom, top=top, right=right, wspace=wspace, hspace=hspace)
    ctx.save_figure(fig, "hessian_orientation_atlas.pdf", bbox_inches="tight", pad_inches=layout.pad_inches)
