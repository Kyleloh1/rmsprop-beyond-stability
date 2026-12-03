"""Figure 9: the Hessian-orientation (Euler-angle) atlas of Section 8.1 at h = 3e-6.

For each integer ZYX Euler triple of the six-degree grid (theta_x, theta_z in -180..174, theta_y in -90..90;
111,600 triples) the Hessian is A = Q diag(0.5, 0.8, 1.18) Q^T, so this family does not use A. Each triple
runs G with beta = 0.98 (1-beta evaluated at run time), eps = 1e-7, h = 3e-6 from X = (0.3, 0.4, -0.3), W = 0,
discards 100,000 iterates, measures the leading FTLE over the next 10^7 and is classified from its final 1,024
states by the survey classification rule (tau = 2e-4, delta = 1e-6). The figure shows seven theta_y slices
(theta_x across, theta_z up) and a legend panel.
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
from rmsprop_dynamics.context import BaseOptions, ScriptContext

SCRIPT_ID = "fig09_hessian_orientation_atlas"
TITLE = "Figure 9: Hessian-orientation (Euler-angle) atlas at h = 3e-6"
INPUTS = (
    "inputs/saved/checksums/survey_array_hashes.json",
    "inputs/saved/surveys/E_grid.npz",
    "inputs/saved/surveys/survey_short_discard_kinds.npz",
)
OUTPUTS = (
    "outputs/fig09_hessian_orientation_atlas/data/paper_survey.npz",
    "outputs/fig09_hessian_orientation_atlas/figures/hessian_orientation_atlas.pdf",
)
PAPER_FIGURES = {"hessian_orientation_atlas.pdf": "Parameter-Survey/hessian_orientation_atlas.pdf"}


@dataclass(frozen=True)
class PlotLayout:
    """Sizes, ticks, spacing and colours of Figure 9; the defaults give the paper's figure."""

    figsize: tuple = (6.8, 3.8)  # inches
    font_size: float = 9  # titles and axis labels
    tick_label_size: float = 8
    legend_font_size: float = 9
    ticks: tuple = (-150, 0, 150)  # on both axes
    tick_pad: float = 1
    cell_edge_width: float = 0.3  # pcolormesh cell edges, drawn in the face colour
    adjust: tuple = (0.10, 0.13, 0.94, 0.99, 0.10, 0.26)  # subplots_adjust left, bottom, top, right, wspace, hspace
    suplabel_offset: float = 0.01  # supxlabel y and supylabel x
    pad_inches: float = 0.06  # tight bounding-box padding
    colors: tuple = ("#999999", "#0072B2", "#009E73", "#D55E00", "#CC79A7")  # one per class of SURVEY_LABELS

    def __post_init__(self):
        """Check that there is one colour per survey class and that ``adjust`` has six entries."""
        require(len(self.colors) == len(SURVEY_LABELS), "rmsprop_dynamics:fig09:BadColors",
                "colors must give one colour per survey class")
        require(len(self.adjust) == 6, "rmsprop_dynamics:fig09:BadLayout", "adjust has six entries")


@dataclass(frozen=True)
class Options(BaseOptions):
    """Settings of Figure 9: the angle grid, the plotted slices and the layout; the defaults draw the paper's figure."""
    style: str = "paper"  # 'paper' draws the figure as printed
    design_width_pt: float = 458.64  # design width in pt (the text is 9 pt at this width)

    grid: EulerGrid = EulerGrid()  # grid of the drawn panels (the six-degree ZYX grid)
    slices_y: tuple = (-90, -60, -30, 0, 30, 60, 90)  # theta_y of the panels
    layout: PlotLayout = PlotLayout()

    def __post_init__(self):
        """Check that at most seven theta_y slices are requested."""
        super().__post_init__()
        require(len(self.slices_y) <= 7, "rmsprop_dynamics:fig09:TooManySlices", "the layout has seven panels")


def run(options=None):
    """Recompute the survey over the Euler angles, draw Figure 9 and run the checks.

    ``paper_survey`` computes the FTLE per step of G and the class of every Hessian; in a full run it
    compares the arrays and class counts with the saved hashes and the paper. The settings of the sweep
    are compared with those printed.
    """
    options = options or Options()
    ctx = ScriptContext(__file__, SCRIPT_ID, options, INPUTS, OUTPUTS)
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
    """Draw Figure 9: the survey classes in seven theta_y slices (theta_x across, theta_z up) and a legend panel.

    ``angles`` (n, 3) are the degrees of the survey points and ``codes`` (n,) their classes.
    """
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
