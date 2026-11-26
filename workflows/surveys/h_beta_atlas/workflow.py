"""Figure 10: (h, beta) parameter diagram of epsilon-outside RMSProp with A_sym (Section 8.2).

Paper
-----
main.tex, Section 8.2, label ``fig:rmsprop-h-beta-diagram``, asset
``Parameter-Survey/rmsprop_h_beta_atlas.pdf``. Section 8.2 classifies the
196 x 161 grid with eq:survey-classification (tau = 2e-4, delta = 1e-6),
after 100,000 discarded and 10^7 measured iterates of G from zero memory
(Section SM3.4, Table SM2), and prints the counts 805 origin / 28,157 period
two / 1,821 torus / 771 chaotic, with 2 samples outside these classes. The
caption gives panels A-F of 20,000 states after 50,000 discarded iterates.
With output version ``paper`` the workflow recomputes this survey
(``diagnostics.paper_survey``, which checks the counts). reference_values.json
``paper_printed`` records them.

The default (v1) computation below reproduces Figure 10 of the 2026-09-30
manuscript, whose Section 7.2 printed 800 origin / 28,045 period two / 1,910
invariant circle or torus / 799 chaotic / 2 other outcomes with
tau = 1e-3 and 12,000 discarded and 8,000 measured steps
(reference_values.json ``printed``).

Computation
-----------
Grid (``kernels.atlases.h_beta_grid``): h = unique([linspace(0.1e-6, 3e-6, 193),
1e-6, 1.06e-6, 1.92e-6]) (196 values), beta = linspace(0, 0.999, 161), cells in
beta-major order. Each cell runs G for A_sym (exact rational, rounded once),
eps = 1e-7, 1-beta evaluated at run time, from X = (0.3,0.4,-0.3),
W = (0.2,0.2,0.2): 12,000 discarded and 8,000 measured steps with one tangent
vector, final 128 states for recurrence (``kernels.atlases.h_beta_atlas``;
lag medians over k = 2..127, the legacy quirk). The 2026-09-30 rule
eq:two-parameter-classification gives kinds 0..4. Each cell also gets a
status: 0 finished, 1 tangent underflow (the orbit reached exact zero
memory), 2 non-finite.

Relabelling (option ``legacy_relabel_other``, default True): the printed
counts were produced by plot_asym_h_beta_atlas.py after it relabelled kind-4
cells: stopped by tangent underflow -> origin; otherwise e2 <= 1e-6 -> period
two (``diagnostics.survey.legacy_relabel_other``). The raw kernel counts
742 / 27,999 / 1,910 / 799 / 106 are reported as well.

Panels A-F show 20,000 post-transient (X1, X2) points after 12,000 discarded
steps at the listed (h, beta) (``kernels.atlases.portrait_orbit``).

Inputs
------
inputs/frozen/model/exact_model.json (A_sym).

Outputs
-------
data/h_beta_grid.npz                      h, beta, cells (legacy input layout)
data/A_sym_h_beta_atlas_input.bin         cells as raw float64 (legacy layout)
data/A_sym_h_beta_atlas_output.bin        kernel output in the legacy struct layout
data/h_beta_atlas.npz                     ftle, e1, e2, raw kind, status, plotted kind (per cell)
data/A_sym_h_beta_portraits.npz           panels A-F
data/A_sym_h_beta_atlas_figure.json       counts and settings (legacy receipt fields)
figures/rmsprop_h_beta_atlas.pdf

Legacy source
-------------
investigations/symmetric_routes_to_chaos_2026-09-27/code/asym_h_beta_atlas.cpp and
plot_asym_h_beta_atlas.py.
"""

import hashlib
from dataclasses import dataclass, replace

import numpy as np

from rmsprop_dynamics.constants import H_STAR_OUTSIDE
from rmsprop_dynamics.diagnostics.survey import TWO_PARAMETER_LABELS, counts, legacy_relabel_other
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.io.manifest import sha256_array
from rmsprop_dynamics.kernels.atlases import (HBetaAtlasOptions, h_beta_atlas, h_beta_grid, legacy_output_bytes,
                                          portrait_orbit)
from rmsprop_dynamics.kernels.orientation import STATUS_NONFINITE, STATUS_UNDERFLOW
from rmsprop_dynamics.model.matrices import stability_threshold
from rmsprop_dynamics.model.spec import a_sym_spec, load_exact_model
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.constants import PAPER_START_Z0
from rmsprop_dynamics.diagnostics.zero_memory_checks import check_paper_arrays
from rmsprop_dynamics.diagnostics.paper_survey import mark_atlas_samples, paper_survey
from rmsprop_dynamics.verification import check_band, check_bitwise, check_close, check_equal, info
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "h_beta_atlas"
TITLE = "Figure 10: (h, beta) atlas of RMSProp"
REQUIRES = ()
PAPER_FIGURES = {"rmsprop_h_beta_atlas.pdf": "Parameter-Survey/rmsprop_h_beta_atlas.pdf"}
# Options of the submitted manuscript's version (``reproduce.py run``).
# design_width_pt is the printed width the figure was laid out for; see plotting.paper.
PAPER_OPTIONS = dict(style="paper", design_width_pt=468.0,
                     portraits=(("A", 0.14e-6, .98), ("B", 1.01e-6, .98), ("C", 1.06e-6, .98),
                                ("D", 2.70e-6, .93), ("E", 2.39e-6, .90), ("F", 3.00e-6, .50)))


@dataclass(frozen=True)
class PlotLayout:
    """Plot geometry of Figure 10 (defaults = plot_asym_h_beta_atlas.py).

    Fields
    ------
    figsize               (6.9, 4.25) inches
    font_size             8 ('font.size', 'axes.labelsize', 'axes.titlesize'; DejaVu Serif)
    height_ratios         (3.5, 1) of the atlas row and the panel row
    hspace, wspace        grid spacing (0.37, 0.17)
    h_star_line_width     0.7 (dashed line at h_*)
    legend_font_size      6.8
    legend_anchor         (0.5, 1.14) (upper centre, above the atlas)
    legend_column_spacing 0.7;  legend_handle_length 1.0
    panel_title_size      6.6;  panel_title_pad 2
    periodic_marker_size  13 (panels A and F)
    portrait_coloring     'uniform' (default: every portrait point in panel_colors[0], one
                          marker) or 'parity' (the published figure: panels A and F
                          alternate panel_colors[0] circles and panel_colors[1] squares)
    cloud_marker_size     0.08;  cloud_alpha 0.4 (panels B-E)
    panel_colors          ('#145a87', '#D55E00') even / odd steps
    adjust                subplots_adjust (left, right, top, bottom) = (0.08, 0.99, 0.88, 0.1)
    dpi                   320 (rasterized parts)
    colors                class colours (grey, blue, green, vermilion, pink)
    """

    figsize: tuple = (6.9, 4.25)
    font_size: float = 8
    height_ratios: tuple = (3.5, 1)
    hspace: float = 0.37
    wspace: float = 0.17
    h_star_line_width: float = 0.7
    legend_font_size: float = 6.8
    legend_anchor: tuple = (0.5, 1.14)
    legend_column_spacing: float = 0.7
    legend_handle_length: float = 1.0
    panel_title_size: float = 6.6
    panel_title_pad: float = 2
    periodic_marker_size: float = 13
    portrait_coloring: str = "uniform"
    cloud_marker_size: float = 0.08
    cloud_alpha: float = 0.4
    panel_colors: tuple = ("#145a87", "#D55E00")
    adjust: tuple = (0.08, 0.99, 0.88, 0.1)
    dpi: int = 320
    colors: tuple = ("#999999", "#0072B2", "#009E73", "#D55E00", "#CC79A7")


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the Figure 10 workflow (defaults = legacy values).

    Fields
    ------
    h_linspace, h_extra, beta_linspace
                         grid definition (see module docstring)
    atlas                HBetaAtlasOptions (12,000 + 8,000 G steps, m = 128,
                         lag-1 medians from k = 2, thresholds 1e-3 / 1e-6)
    legacy_relabel_other relabel kind-4 cells as the legacy plot script (True)
    portraits            (label, h, beta) of panels A-F
    periodic_panels      panels drawn as alternating points (A, F)
    portrait_burn, portrait_keep
                         discarded and kept steps of the panels (12,000; 20,000)
    h_star_line          dashed line position (H_STAR_OUTSIDE = 2e-7/1.18, the legacy HSTAR)
    h_star_rtol          relative tolerance of h_star_line vs 2 eps / lambda_max(A_sym) (1e-12;
                         the eigenvalue 1.18 is exact to about 1e-16)
    labels               legend labels (published)
    extent_band          statistical band for panel extents (0.05, absolute)
    quick_h_count, quick_beta_count, quick_burn, quick_measure, quick_portrait_keep
                         quick mode: 25 (+3) x 21 grid, 3,000 + 2,000 steps, 2,000 panel points
    layout               PlotLayout (published geometry)

    The per-class count bands are not options: they come from
    reference_values.json ('count_bands', a one-ulp sensitivity experiment).
    """

    h_linspace: tuple = (0.1e-6, 3e-6, 193)
    h_extra: tuple = (1e-6, 1.06e-6, 1.92e-6)
    beta_linspace: tuple = (0.0, 0.999, 161)
    atlas: HBetaAtlasOptions = HBetaAtlasOptions()
    legacy_relabel_other: bool = True
    portraits: tuple = (("A", 0.145e-6, 0.98), ("B", 1.006e-6, 0.98), ("C", 1.06e-6, 0.98),
                        ("D", 1.92e-6, 0.98), ("E", 2.39e-6, 0.90), ("F", 3e-6, 0.50))
    periodic_panels: tuple = ("A", "F")
    portrait_burn: int = 12_000
    portrait_keep: int = 20_000
    h_star_line: float = H_STAR_OUTSIDE
    h_star_rtol: float = 1e-12
    labels: tuple = TWO_PARAMETER_LABELS
    extent_band: float = 0.05
    quick_h_count: int = 25
    quick_beta_count: int = 21
    quick_burn: int = 3000
    quick_measure: int = 2000
    quick_portrait_keep: int = 2000
    layout: PlotLayout = PlotLayout()

    def __post_init__(self):
        super().__post_init__()
        require(self.layout.portrait_coloring in ("uniform", "parity"), "rmsprop_dynamics:fig10:BadColoring",
                f"portrait_coloring={self.layout.portrait_coloring!r}")
        require(len(self.portraits) == 6, "rmsprop_dynamics:fig10:BadPortraits", "the layout has six panels A-F")
        require(self.portrait_keep >= 2 and self.quick_portrait_keep >= 2, "rmsprop_dynamics:fig10:BadKeep",
                "panels need at least two points")
        require(len(self.layout.colors) == len(self.labels) == 5, "rmsprop_dynamics:fig10:BadLegend",
                "five classes need five colours and labels")
        require(self.extent_band >= 0, "rmsprop_dynamics:fig10:BadBand", "extent_band must be non-negative")


def run(options=None):
    """Compute the atlas and panels, draw Figure 10 and verify (see module docstring)."""
    options = options or Options()
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options)
    reference = ctx.reference()
    printed = reference["printed"]
    legacy = reference["legacy_output"]
    model = load_exact_model(ctx.exact_model_path())
    spec = a_sym_spec(model, "runtime")

    if options.version == "paper":
        kind, data = paper_survey(ctx, "R", model.a)
        h = np.unique(data["h"])
        beta = np.unique(data["beta"])
        ordering = np.lexsort((data["h"], data["beta"]))
        ctx.check(check_equal("Manuscript grid dimensions", [h.size, beta.size], [196, 161], "Figure 10"))
        portraits = {label: portrait_orbit(model.a, hh, bb, model.epsilon, PAPER_START_Z0,
                                           burn=50_000, keep=20_000)
                     for label, hh, bb in options.portraits}
        ctx.save_npz("A_sym_h_beta_portraits.npz", **portraits)
        check_paper_arrays(ctx, "A_sym_h_beta_portraits.npz")
        _plot(ctx, options, h, beta, kind[ordering], portraits)
        return ctx.finish(model_binding(spec, model))

    h, beta, cells = h_beta_grid(options.h_linspace, options.h_extra, options.beta_linspace)
    ctx.check(check_equal("grid shape (h, beta)", [h.size, beta.size], [printed["h_count"], printed["beta_count"]],
                          printed["source"]),
              check_equal("grid definition", [list(options.h_linspace), list(options.h_extra),
                                              [options.beta_linspace[0], options.beta_linspace[1]]],
                          [printed["h_uniform"], printed["h_extra"], printed["beta_range"]], printed["source"]),
              check_equal("burn / measure / m", [options.atlas.burn, options.atlas.measure, options.atlas.tail],
                          [printed["burn_G"], printed["measure_G"], printed["tail_m"]], printed["source"]),
              check_equal("thresholds (tau, delta)", [options.atlas.tau, options.atlas.delta],
                          [printed["tau"], printed["delta"]], printed["source"]),
              check_equal("start state", list(options.atlas.z0), printed["start"], printed["source"]),
              check_equal("panel parameters (label, h, beta)", [list(p) for p in options.portraits],
                          reference["legacy_receipt"]["portrait_h_beta"], reference["legacy_receipt"]["source"]),
              check_close("dashed line h_* vs 2 eps / lambda_max(A_sym)", options.h_star_line,
                          stability_threshold(model.a, model.epsilon), reference["h_star"]["source"], rtol=options.h_star_rtol,
                          mode="exact"),
              check_equal("dashed line position", options.h_star_line, reference["h_star"]["value"],
                          reference["h_star"]["source"]),
              check_bitwise("input grid bytes (sha256)", hashlib.sha256(cells.tobytes()).hexdigest(),
                            legacy["input_bin_sha256"], legacy["input_source"]),
              check_bitwise("grid h (content sha256)", sha256_array(h), legacy["grid_h_sha256"], legacy["input_source"]),
              check_bitwise("grid beta (content sha256)", sha256_array(beta), legacy["grid_beta_sha256"],
                            legacy["input_source"]))
    atlas_options = options.atlas
    keep = options.portrait_keep
    if options.quick:
        h = np.unique(np.r_[np.linspace(*options.h_linspace[:2], options.quick_h_count), list(options.h_extra)])
        beta = np.linspace(options.beta_linspace[0], options.beta_linspace[1], options.quick_beta_count)
        bb, hh = np.meshgrid(beta, h, indexing="ij")
        cells = np.column_stack([hh.ravel(), bb.ravel()])
        atlas_options = replace(atlas_options, burn=options.quick_burn, measure=options.quick_measure)
        keep = options.quick_portrait_keep
    ctx.save_npz("h_beta_grid.npz", h=h, beta=beta, cells=cells)
    ctx.save_bytes("A_sym_h_beta_atlas_input.bin", np.ascontiguousarray(cells).tobytes())

    result = h_beta_atlas(model.a, cells[:, 0], cells[:, 1], atlas_options, options.workers)
    kind = legacy_relabel_other(result.kind, result.e2, result.status, atlas_options.delta) \
        if options.legacy_relabel_other else result.kind
    raw_counts = counts(result.kind, options.labels)
    plotted_counts = counts(kind, options.labels)
    underflow = int(np.count_nonzero(result.status == STATUS_UNDERFLOW))
    nonfinite = int(np.count_nonzero(result.status == STATUS_NONFINITE))
    output_bytes = legacy_output_bytes(result)
    ctx.save_bytes("A_sym_h_beta_atlas_output.bin", output_bytes)
    ctx.save_npz("h_beta_atlas.npz", h=result.h, beta=result.beta, ftle=result.ftle, e1=result.e1, e2=result.e2,
                 kind_raw=result.kind, status=result.status, kind=kind)

    portraits = {label: portrait_orbit(model.a, hh, bb, model.epsilon, atlas_options.z0,
                                       burn=options.portrait_burn, keep=keep)
                 for label, hh, bb in options.portraits}
    ctx.save_npz("A_sym_h_beta_portraits.npz", **portraits)
    ctx.save_json("A_sym_h_beta_atlas_figure.json", dict(
        evidence="REPRODUCIBLE_FLOATING_POINT", map="gradient A_sym X; one-step G",
        h_count=int(h.size), beta_count=int(beta.size), burn_G=atlas_options.burn, measure_G=atlas_options.measure,
        tail_m=atlas_options.tail, recurrence_first_index=atlas_options.recurrence_first_index,
        counts={str(i): plotted_counts[label] for i, label in enumerate(options.labels)},
        raw_kernel_counts={str(i): raw_counts[label] for i, label in enumerate(options.labels)},
        underflow_cells=underflow, nonfinite_cells=nonfinite,
        legacy_relabel_other=options.legacy_relabel_other, labels=list(options.labels),
        portrait_h_beta=[list(p) for p in options.portraits], time_unit="G step",
        output_bin_sha256=hashlib.sha256(output_bytes).hexdigest()))
    ctx.note(counts=plotted_counts, raw_kernel_counts=raw_counts, underflow_cells=underflow, nonfinite_cells=nonfinite)
    ctx.check(check_equal("non-finite cells", nonfinite, 0, "kernel status column (no cell may diverge)", mode="exact"))

    if not options.quick:
        _full_checks(ctx, options, reference, result, kind, raw_counts, plotted_counts, underflow, output_bytes,
                     portraits)
    else:
        ctx.check(info("quick counts (reduced grid and window, not compared)", plotted_counts),
                  info("quick tangent-underflow cells", underflow))
    _plot(ctx, options, h, beta, kind, portraits)
    return ctx.finish(model_binding(spec, model))


def _full_checks(ctx, options, reference, result, kind, raw_counts, plotted_counts, underflow, output_bytes,
                 portraits):
    """Bitwise (non-decisive) and statistical checks of the full atlas."""
    legacy = reference["legacy_output"]
    source = legacy["source"]
    bands = reference["count_bands"]
    note = "legacy compiler flags unknown; the statistical count checks decide"
    for name in ("ftle", "e1", "e2"):
        ctx.check(check_bitwise(f"atlas {name} (content sha256)", sha256_array(getattr(result, name)),
                                legacy["column_sha256"][name], source, decisive=False, note=note))
    ctx.check(check_bitwise("atlas raw kind (content sha256)", sha256_array(result.kind),
                            legacy["column_sha256"]["kind"], source, decisive=False, note=note),
              check_bitwise("legacy output.bin bytes (sha256)", hashlib.sha256(output_bytes).hexdigest(),
                            legacy["output_bin_sha256"], source, decisive=False, note=note))
    if options.legacy_relabel_other:
        ctx.check(check_bitwise("plotted kind after relabel (content sha256)", sha256_array(kind),
                                legacy["column_sha256"]["kind_relabeled"], source, decisive=False, note=note))
    printed = reference["printed"]["counts"] if options.legacy_relabel_other else legacy["raw_counts"]
    printed_source = reference["printed"]["source"] if options.legacy_relabel_other else source
    for label in options.labels:
        ctx.check(check_band(f"count {label}", plotted_counts[label], printed[label],
                             printed_source + "; band: " + bands["source"], rel_band=bands["relative"][label],
                             note=f"exact equality: {plotted_counts[label] == printed[label]}"))
        ctx.check(check_band(f"raw kernel count {label}", raw_counts[label], legacy["raw_counts"][label],
                             source + "; band: " + bands["source"], rel_band=bands["raw_relative"][label],
                             note=f"exact equality: {raw_counts[label] == legacy['raw_counts'][label]}"))
    ctx.check(check_band("tangent-underflow cells (relabelled to origin)", underflow, legacy["stopped_cells"],
                         source + " (" + legacy["stopped_cells_note"] + "); band: " + bands["source"],
                         rel_band=bands["underflow_relative"],
                         note=f"exact equality: {underflow == legacy['stopped_cells']}"))
    panels = reference["legacy_portraits"]
    for label, _, _ in options.portraits:
        ctx.check(check_bitwise(f"panel {label} (content sha256)", sha256_array(portraits[label]),
                                panels["sha256"][label], panels["source"], decisive=False,
                                note="legacy used BLAS A @ x; the panel extent check decides"))
        extent = np.r_[portraits[label].min(axis=0), portraits[label].max(axis=0)]
        ctx.check(check_close(f"panel {label} extent ({panels['extent_order']})", extent, panels["extent"][label],
                              panels["source"], atol=options.extent_band, mode="statistical"))


def _plot(ctx, options, h, beta, kind, portraits):
    """Draw the published layout (plot_asym_h_beta_atlas.py)."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch
    layout = options.layout
    apply_style("serif_dejavu_8", options.style, **{"font.size": layout.font_size,
                                                    "axes.labelsize": layout.font_size,
                                                    "axes.titlesize": layout.font_size})
    paper = options.version == "paper"
    fig = plt.figure(figsize=(6.8, 5.5) if paper else layout.figsize)
    if paper:
        gs = fig.add_gridspec(3, 3, height_ratios=[2.25, 1, 1], hspace=.72, wspace=.36)
    else:
        gs = fig.add_gridspec(2, len(options.portraits), height_ratios=list(layout.height_ratios),
                              hspace=layout.hspace, wspace=layout.wspace)
    ax = fig.add_subplot(gs[0, :])
    colors = list(layout.colors)
    ax.pcolormesh(h * 1e6, beta, kind.reshape(beta.size, h.size), cmap=ListedColormap(colors),
                  norm=BoundaryNorm(np.arange(-0.5, len(colors) + 0.5, 1), len(colors)), shading="nearest",
                  rasterized=True)
    ax.axvline(options.h_star_line * 1e6, c="black", ls="--", lw=layout.h_star_line_width)
    ax.set(xlabel=r"$h\;(10^{-6})$", ylabel=r"memory decay $\beta$", xlim=(h.min() * 1e6, h.max() * 1e6))
    labels = list(options.labels)
    if paper and not options.quick:
        labels[-1] = "higher-period orbits"
    ax.legend([Patch(facecolor=c) for c in colors], labels, ncol=3 if paper else len(colors),
              loc="lower center" if paper else "upper center",
              bbox_to_anchor=(0.5, 1.02) if paper else layout.legend_anchor,
              frameon=False, fontsize=layout.legend_font_size,
              columnspacing=layout.legend_column_spacing, handlelength=layout.legend_handle_length)
    if options.version == "paper":
        mark_atlas_samples(ax, options.portraits, [(0, -6), (-6, -5), (6, -5), (6, -5), (-6, -5), (-7, 0)])
        if not options.quick:
            y, x = np.nonzero(kind.reshape(beta.size, h.size) == 4)
            ax.scatter(h[x] * 1e6, beta[y], s=13, facecolors="none", edgecolors="#CC79A7",
                       linewidths=1, zorder=4)
    even, odd = layout.panel_colors
    for j, (label, hh, bb) in enumerate(options.portraits):
        row, col = (j // 3 + 1, j % 3) if paper else (1, j)
        p = fig.add_subplot(gs[row, col])
        z = portraits[label]
        if label in options.periodic_panels and layout.portrait_coloring == "uniform":
            p.scatter(z[:, 0], z[:, 1], s=layout.periodic_marker_size, c=even, alpha=0.95, marker="o", lw=0,
                      rasterized=True)
        elif label in options.periodic_panels:
            p.scatter(z[::2, 0], z[::2, 1], s=layout.periodic_marker_size, c=even, alpha=0.95, marker="o", lw=0,
                      rasterized=True)
            p.scatter(z[1::2, 0], z[1::2, 1], s=layout.periodic_marker_size, c=odd, alpha=0.95, marker="s", lw=0,
                      rasterized=True)
        else:
            p.scatter(z[:, 0], z[:, 1], s=layout.cloud_marker_size, c=even, alpha=layout.cloud_alpha, lw=0,
                      rasterized=True)
        p.set_title(f"{label}: $h={hh * 1e6:.2f}$, $\\beta={bb:.2f}$", fontsize=layout.panel_title_size,
                    pad=layout.panel_title_pad)
        if paper:
            from matplotlib.ticker import MaxNLocator
            p.xaxis.set_major_locator(MaxNLocator(3))
            p.yaxis.set_major_locator(MaxNLocator(3))
        else:
            p.set_xticks([])
            p.set_yticks([])
        if col == 0:
            p.set_ylabel("$X_2$")
        p.set_xlabel("$X_1$")
    left, right, top, bottom = layout.adjust
    if paper:
        left, right, top, bottom = .12, .98, .86, .10
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom)
    ctx.save_figure(fig, "rmsprop_h_beta_atlas.pdf", dpi=layout.dpi)
