"""Figure SM4: six projections of the four circle pairs at h = 1.0514e-6.

Paper
-----
supplement.tex, label ``fig:same-plot-circles``, asset
``Multistability/four_circles_projections.pdf``. Caption: upper row X1-X2,
X1-X3, X2-X3; lower row W1-W2, W1-W3, W2-W3; both components exchanged by
G_h; C0, C1, C2 attracting and C_NS a saddle.

Computation
-----------
No new numerics: circles, rate sign counts and basin screen from
``compute_circles_h1p0514``. Each component is FFT-resampled to max(8192, 8 M) points
and drawn in the six coordinate projections; one shared legend. Panel letters
and axis labels come from ``plotting.projections`` (shared with Figure SM5).

Inputs
------
Upstream outputs/compute_circles_h1p0514/data/{C_NS,C0,C1,C2}.npz, normal_rates.json,
basin_screen.json.

Outputs
-------
figures/four_circles_projections.pdf

Submitted version (``style='paper'``)
-------------------------------------
The submitted asset was drawn by
``a_current_draft_paper/reports/figure_fixes_2026-11-18/sm3_sm4/replot_sm3_sm4.py``
(private project). With ``style='paper'`` this workflow draws the same figure:
the 8.0 x 4.25 in geometry of ``plotting.paper_projections.SixProjectionPaperLayout``,
the circles drawn in the order C2 (alpha 0.65), C1, C0, C_NS, no panel
letters, fixed ticks with mathtext labels, the legend lowered by 38 pt and the
fixed 573.817 x 280.425 pt page box. The autoscaled axis limits are checked
against the limits of the submitted asset.

Legacy source
-------------
RMSProp-Dynamics/investigations/symmetric_routes_to_chaos_2026-09-27/code/
plot_h10514_four_projections.py. The 2026-09-30 paper asset was that script's
unedited output.

Evidence: REPRODUCIBLE_FLOATING_POINT.
"""

import json
from dataclasses import dataclass

from rmsprop_dynamics.circles import fourier
from rmsprop_dynamics.constants import H_COMMON
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.io.checkpoints import load_circle_pair
from rmsprop_dynamics.io.manifest import sha256_file
from rmsprop_dynamics.model.spec import a_sym_spec, load_exact_model
from rmsprop_dynamics.plotting.paper_projections import (SixProjectionPaperLayout, apply_six_projection_ticks,
                                                     fix_page_box, page_text_pt)
from rmsprop_dynamics.plotting.projections import SIX_PROJECTIONS, label_projection_axes
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import check_close, check_equal, check_true, info
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "figSM04_four_circle_projections"
TITLE = "Figure SM4: six projections of the four circle pairs at h = 1.0514e-6"
# Files this script reads (saved inputs, and outputs of other scripts) and writes.
INPUTS = (
    "inputs/frozen/model/exact_model.json",
    "outputs/compute_circles_h1p0514/data/C0.npz",
    "outputs/compute_circles_h1p0514/data/C1.npz",
    "outputs/compute_circles_h1p0514/data/C2.npz",
    "outputs/compute_circles_h1p0514/data/C_NS.npz",
    "outputs/compute_circles_h1p0514/data/basin_screen.json",
    "outputs/compute_circles_h1p0514/data/normal_rates.json",
)
OUTPUTS = (
    "outputs/figSM04_four_circle_projections/figures/four_circles_projections.pdf",
)
PAPER_FIGURES = {"four_circles_projections.pdf": "Multistability/four_circles_projections.pdf"}

CIRCLES = ("C_NS", "C0", "C1", "C2")


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the Figure SM4 workflow (defaults = the paper's settings: style='paper' at the
    design width 420.73 pt, which uses the paper_* fields; the other fields keep the legacy
    plot values).

    Fields
    ------
    one_minus_beta  'runtime' or 'literal'; must match the upstream circles
                    (recorded in the model binding)
    colors, labels  per-circle colours and legend labels
    projections     (i, j) state-coordinate pairs of the six panels (SIX_PROJECTIONS)
    min_points      minimum plotted points per component (8192; also >= 8 M)
    figsize         inches (7.2, 3.2)
    line_width      0.9
    label_size      axis-label font size (9; the base font is DejaVu Serif 8 pt)
    legend_anchor   bbox_to_anchor of the shared legend (0.5, 1.03), 4 columns
    layout          subplots_adjust (left, right, bottom, top, wspace, hspace)
                    (0.07, 0.995, 0.13, 0.85, 0.34, 0.42)
    paper_layout    geometry with style='paper' (SixProjectionPaperLayout(): figure
                    size, subplot geometry, legend anchor, page box, ticks)
    paper_draw_order  drawing order with style='paper' (C2, C1, C0, C_NS: C_NS on top)
    paper_alphas    (name, alpha) of translucent circles with style='paper' ((C2, 0.65))
    limits_atol     tolerance of the autoscaled limits against the submitted asset (1e-12)
    """
    style: str = "paper"
    design_width_pt: float = 420.73

    one_minus_beta: str = "runtime"
    colors: tuple = (("C_NS", "#0072B2"), ("C0", "#E69F00"), ("C1", "#009E73"), ("C2", "#CC79A7"))
    labels: tuple = (("C_NS", r"$C_{\mathrm{NS}}$"), ("C0", r"$C_0$"), ("C1", r"$C_1$"), ("C2", r"$C_2$"))
    projections: tuple = SIX_PROJECTIONS
    min_points: int = 8192
    figsize: tuple = (7.2, 3.2)
    line_width: float = .9
    label_size: float = 9
    legend_anchor: tuple = (.5, 1.03)
    layout: tuple = (.07, .995, .13, .85, .34, .42)
    paper_layout: SixProjectionPaperLayout = SixProjectionPaperLayout()
    paper_draw_order: tuple = ("C2", "C1", "C0", "C_NS")
    paper_alphas: tuple = (("C2", .65),)
    limits_atol: float = 1e-12

    def __post_init__(self):
        super().__post_init__()
        require(sorted(self.paper_draw_order) == sorted(CIRCLES), "rmsprop_dynamics:figS01:BadDrawOrder",
                f"paper_draw_order must be a permutation of {CIRCLES}")
        require(isinstance(self.paper_layout, SixProjectionPaperLayout), "rmsprop_dynamics:figS01:BadLayout",
                "paper_layout must be a SixProjectionPaperLayout")
        require(self.one_minus_beta in ("runtime", "literal"), "rmsprop_dynamics:figS01:BadOneMinusBeta",
                f"one_minus_beta={self.one_minus_beta!r}")
        require(len(self.projections) == 6 and all(len(p) == 2 and 0 <= min(p) and max(p) < 6
                                                    for p in self.projections),
                "rmsprop_dynamics:figS01:BadProjections", "six (i, j) pairs of state indices 0..5 are required")
        require(tuple(k for k, _ in self.colors) == CIRCLES and tuple(k for k, _ in self.labels) == CIRCLES,
                "rmsprop_dynamics:figS01:BadLabels", f"colours and labels must be given for {CIRCLES}")


def caption_stability_checks(ctx, caption):
    """Checks of the caption's stability statements from the upstream receipts.

    Inputs
    ------
    ctx : the WorkflowContext (reads normal_rates.json and basin_screen.json of compute_circles_h1p0514)
    caption  : reference_values caption dict (attracting, saddle, expected_sign_counts, source)

    Outputs
    -------
    list of verification.Check (same checks as Figure 5): every normal-rate
    trial of each attracting circle has the expected sign counts and its basin
    starts stay nearest to it; every trial of the saddle has one positive count.
    """
    rates = json.loads(ctx.input("outputs/compute_circles_h1p0514/data/normal_rates.json").read_text())
    basin = json.loads(ctx.input("outputs/compute_circles_h1p0514/data/basin_screen.json").read_text())
    counts = {r["label"]: r["sign_counts"] for r in rates["rows"]}
    thresholds = {r["label"]: r["sign_threshold_per_P"] for r in rates["rows"]}
    attracting, saddle = caption["expected_sign_counts"]["attracting"], caption["expected_sign_counts"]["saddle"]
    checks = []
    for name in caption["attracting"]:
        tracked = all(c["matched_start"] for r in basin["rows"] if r["source_circle"] == name for c in r["checks"])
        checks.append(check_true(f"{name}: sign counts {attracting} in every trial and nearby starts tracked",
                                 all(c == attracting for c in counts[name]) and tracked, caption["source"],
                                 note=f"counts {counts[name]} at threshold {thresholds[name]} per P"))
    name = caption["saddle"]
    checks.append(check_true(f"{name}: sign counts {saddle} in every trial (a saddle)",
                             all(c == saddle for c in counts[name]), caption["source"],
                             note=f"counts {counts[name]} at threshold {thresholds[name]} per P"))
    return checks


def run(options=None):
    """Draw Figure SM4 from the shared circles and check the caption statements."""
    options = options or Options()
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = a_sym_spec(model, options.one_minus_beta)
    reference = ctx.reference()
    caption = reference["caption"]
    pairs = {name: load_circle_pair(ctx.input(f"outputs/compute_circles_h1p0514/data/{name}.npz"), label=name) for name in CIRCLES}
    curves = {name: tuple(fourier.resample(k, max(options.min_points, 8 * pair.nodes)) for k in (pair.k1, pair.k2))
              for name, pair in pairs.items()}
    path, limits = _plot(ctx, options, curves)
    if options.style == "paper":
        submitted = reference["paper_figure"]
        limit_check = (info("autoscaled axis limits (quick circles, not compared)", limits) if options.quick else
                       check_close("autoscaled axis limits vs the submitted asset", limits,
                                   submitted["axis_limits"], submitted["source"], atol=options.limits_atol))
        ctx.check(limit_check)
    ctx.check(*[check_equal(f"{name}: h of the circle file", pair.h.hex(), H_COMMON.hex(), caption["source"])
                for name, pair in pairs.items()],
              check_equal("projections", [list(p) for p in options.projections], caption["projections"],
                          caption["source"]),
              check_equal("legend labels", dict(options.labels), caption["legend_labels"],
                          "manuscript naming convention (C_NS, never 'Primary saddle')"),
              *caption_stability_checks(ctx, caption),
              info("paper asset sha256 (equals the legacy figure sha256)", reference["paper_asset_sha256"],
                   reference["legacy_figure_source"]),
              info("regenerated figure sha256", sha256_file(path)))
    return ctx.finish(model_binding(spec, model))


def _plot(ctx, options, curves):
    """Draw the figure; return (path, autoscaled limits [[x0, x1, y0, y1]] of the six panels)."""
    if options.style == "paper":
        return _plot_paper(ctx, options, curves)
    import matplotlib.pyplot as plt
    # DejaVu Serif is matplotlib's default 'serif' font, so this preset draws exactly as
    # the legacy 'serif' setting; only the label size is overridden, so 'stix_uniform' works.
    apply_style("serif_dejavu_8", options.style, **{"axes.labelsize": options.label_size})
    colors, labels = dict(options.colors), dict(options.labels)
    fig, axes = plt.subplots(2, 3, figsize=options.figsize)
    for panel, (ax, (i, j)) in enumerate(zip(axes.flat, options.projections)):
        for name in CIRCLES:
            for c, curve in enumerate(curves[name]):
                ax.plot(curve[:, i], curve[:, j], color=colors[name], lw=options.line_width,
                        label=labels[name] if c == 0 and panel == 0 else None)
    label_projection_axes(axes, options.projections)
    fig.legend(loc="upper center", ncol=len(CIRCLES), frameon=False, bbox_to_anchor=options.legend_anchor)
    left, right, bottom, top, wspace, hspace = options.layout
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top, wspace=wspace, hspace=hspace)
    limits = [[*ax.get_xlim(), *ax.get_ylim()] for ax in axes.flat]
    return ctx.save_figure(fig, "four_circles_projections.pdf"), limits


def _plot_paper(ctx, options, curves):
    """The submitted layout (module docstring, 'Submitted version')."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    layout = options.paper_layout
    # Legend spacing scales with the font size at which the legend is made, so the
    # final size is set first (the page box is fixed, so the size is known).
    left_in, _, right_in, _ = layout.page_extents_in
    size = page_text_pt(options.design_width_pt, right_in - left_in)
    apply_style("serif_dejavu_8", options.style, **{"font.size": size, "axes.labelsize": size})
    fig, axes = plt.subplots(2, 3, figsize=layout.figsize)
    colors, labels, alphas = dict(options.colors), dict(options.labels), dict(options.paper_alphas)
    left, right, bottom, top, wspace, hspace = layout.adjust
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top, wspace=wspace, hspace=hspace)
    for ax, (i, j) in zip(axes.flat, options.projections):
        for rank, name in enumerate(options.paper_draw_order):
            for curve in curves[name]:
                ax.plot(curve[:, i], curve[:, j], color=colors[name], lw=options.line_width, alpha=alphas.get(name),
                        zorder=2 + .01 * rank)
    label_projection_axes(axes, options.projections, panel_letters=layout.panel_letters)
    limits = [[*ax.get_xlim(), *ax.get_ylim()] for ax in axes.flat]
    for ax, lim in zip(axes.flat, limits):
        ax.set_xlim(lim[:2])
        ax.set_ylim(lim[2:])
    apply_six_projection_ticks(axes.flat, layout)
    handles = [Line2D([0], [0], color=colors[name], lw=options.line_width, alpha=alphas.get(name))
               for name in CIRCLES]
    fig.legend(handles, [labels[name] for name in CIRCLES], loc="upper center", ncol=len(CIRCLES), frameon=False,
               bbox_to_anchor=layout.legend_anchor)
    fix_page_box(fig, layout.page_extents_in)
    path = ctx.save_figure(fig, "four_circles_projections.pdf", paper_typography=dict(pad_inches=0))
    return path, limits
