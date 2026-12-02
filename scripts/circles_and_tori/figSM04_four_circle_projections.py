"""Figure SM4: six coordinate projections of the four circle pairs at h = 1.0514e-6.

Draws the circles of compute_circles_h1p0514 (each component FFT-resampled to max(8192, 8 M) points) in
X1-X2, X1-X3, X2-X3, W1-W2, W1-W3, W2-W3 and checks the caption's stability statements as Figure 5 does.
With style='paper' it draws the layout of the paper's figure (circles drawn C2 first at alpha 0.65, C_NS
last).
"""

import json
from dataclasses import dataclass

from rmsprop_dynamics.circles import fourier
from rmsprop_dynamics.constants import H_COMMON
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.io.checkpoints import load_circle_pair
from rmsprop_dynamics.io.manifest import sha256_file
from rmsprop_dynamics.model.spec import model_spec, load_exact_model
from rmsprop_dynamics.plotting.paper_projections import (SixProjectionPaperLayout, apply_six_projection_ticks,
                                                     fix_page_box, page_text_pt)
from rmsprop_dynamics.plotting.projections import SIX_PROJECTIONS, label_projection_axes
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import check_equal, check_true, info
from rmsprop_dynamics.context import BaseOptions, ScriptContext, model_binding

SCRIPT_ID = "figSM04_four_circle_projections"
TITLE = "Figure SM4: six projections of the four circle pairs at h = 1.0514e-6"
INPUTS = (
    "inputs/saved/model/exact_model.json",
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
    """Settings of the drawing of Figure SM4: colors, labels, projections, layout and the paper's layout.

    The defaults draw the paper's figure (style='paper', width 420.73 pt), which uses the paper_* fields.
    """
    style: str = "paper"
    design_width_pt: float = 420.73

    one_minus_beta: str = "runtime"  # must match the upstream circles
    colors: tuple = (("C_NS", "#0072B2"), ("C0", "#E69F00"), ("C1", "#009E73"), ("C2", "#CC79A7"))
    labels: tuple = (("C_NS", r"$C_{\mathrm{NS}}$"), ("C0", r"$C_0$"), ("C1", r"$C_1$"), ("C2", r"$C_2$"))
    projections: tuple = SIX_PROJECTIONS  # (i, j) state-coordinate pairs of the six panels
    min_points: int = 8192  # minimum plotted points per component (also at least 8 M)
    figsize: tuple = (7.2, 3.2)
    line_width: float = .9
    label_size: float = 9  # axis-label font size
    legend_anchor: tuple = (.5, 1.03)  # bbox_to_anchor of the shared legend
    layout: tuple = (.07, .995, .13, .85, .34, .42)  # subplots_adjust left, right, bottom, top, wspace, hspace
    paper_layout: SixProjectionPaperLayout = SixProjectionPaperLayout()  # geometry used with style='paper'
    paper_draw_order: tuple = ("C2", "C1", "C0", "C_NS")  # drawing order with style='paper' (C_NS on top)
    paper_alphas: tuple = (("C2", .65),)  # (name, alpha) of translucent circles with style='paper'

    def __post_init__(self):
        """Check the drawing order, the paper layout, 1-beta, the six projections, and the labels and colors."""
        super().__post_init__()
        require(sorted(self.paper_draw_order) == sorted(CIRCLES), "rmsprop_dynamics:figSM04:BadDrawOrder",
                f"paper_draw_order must be a permutation of {CIRCLES}")
        require(isinstance(self.paper_layout, SixProjectionPaperLayout), "rmsprop_dynamics:figSM04:BadLayout",
                "paper_layout must be a SixProjectionPaperLayout")
        require(self.one_minus_beta in ("runtime", "literal"), "rmsprop_dynamics:figSM04:BadOneMinusBeta",
                f"one_minus_beta={self.one_minus_beta!r}")
        require(len(self.projections) == 6 and all(len(p) == 2 and 0 <= min(p) and max(p) < 6
                                                    for p in self.projections),
                "rmsprop_dynamics:figSM04:BadProjections", "six (i, j) pairs of state indices 0..5 are required")
        require(tuple(k for k, _ in self.colors) == CIRCLES and tuple(k for k, _ in self.labels) == CIRCLES,
                "rmsprop_dynamics:figSM04:BadLabels", f"colours and labels must be given for {CIRCLES}")


def caption_stability_checks(ctx, caption):
    """Check the stability statements of the Figure SM4 caption and return the list of ``Check`` objects.

    ``caption`` holds the expected sign counts from the printed values. For each attracting circle, every
    normal-rate trial must have the expected counts and all its basin starts must stay nearest to it; for
    the saddle, every trial must have one positive count. The data come from compute_circles_h1p0514.
    """
    rates = json.loads(ctx.input("outputs/compute_circles_h1p0514/data/normal_rates.json").read_text())
    basin = json.loads(ctx.input("outputs/compute_circles_h1p0514/data/basin_screen.json").read_text())
    counts = {r["label"]: r["sign_counts"] for r in rates["rows"]}
    thresholds = {r["label"]: r["sign_threshold_per_P"] for r in rates["rows"]}
    attracting, saddle = caption["expected_sign_counts"]["attracting"], caption["expected_sign_counts"]["saddle"]
    checks = []
    for name in caption["attracting"]:
        starts = [c["matched_start"] for r in basin["rows"] if r["source_circle"] == name for c in r["checks"]]
        # An empty list of trials or basin starts fails instead of passing vacuously.
        ok = bool(counts.get(name)) and bool(starts) and all(c == attracting for c in counts[name]) and all(starts)
        checks.append(check_true(f"{name}: sign counts {attracting} in every trial and nearby starts tracked",
                                 ok, caption["source"],
                                 note=f"{len(counts.get(name, []))} trials, counts {counts.get(name)} at threshold "
                                      f"{thresholds.get(name)} per P; {len(starts)} basin starts"))
    name = caption["saddle"]
    ok = bool(counts.get(name)) and all(c == saddle for c in counts[name])
    checks.append(check_true(f"{name}: sign counts {saddle} in every trial (a saddle)",
                             ok, caption["source"],
                             note=f"{len(counts.get(name, []))} trials, counts {counts.get(name)} at threshold "
                                  f"{thresholds.get(name)} per P"))
    return checks


def run(options=None):
    """Draw the four circle pairs of Figure SM4 in six coordinate projections and check the caption.

    The curves are resampled from compute_circles_h1p0514. Returns the ``ScriptResult``.
    """
    options = options or Options()
    ctx = ScriptContext(__file__, SCRIPT_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = model_spec(model, options.one_minus_beta)
    reference = ctx.reference()
    caption = reference["caption"]
    pairs = {name: load_circle_pair(ctx.input(f"outputs/compute_circles_h1p0514/data/{name}.npz"), label=name) for name in CIRCLES}
    curves = {name: tuple(fourier.resample(k, max(options.min_points, 8 * pair.nodes)) for k in (pair.k1, pair.k2))
              for name, pair in pairs.items()}
    path, _ = _plot(ctx, options, curves)
    ctx.check(*[check_equal(f"{name}: h of the circle file", pair.h.hex(), H_COMMON.hex(), caption["source"])
                for name, pair in pairs.items()],
              check_equal("projections", [list(p) for p in options.projections], caption["projections"],
                          caption["source"]),
              check_equal("legend labels", dict(options.labels), caption["legend_labels"],
                          "Figure SM4 legend"),
              *caption_stability_checks(ctx, caption),
              info("regenerated figure sha256", sha256_file(path)))
    return ctx.finish(model_binding(spec, model))


def _plot(ctx, options, curves):
    """Draw and save the six-panel figure and return (PDF path, axis limits [[x0, x1, y0, y1]] of the panels).

    ``curves[name]`` is the pair of resampled (n, 6) components. With style='paper', ``_plot_paper`` draws it.
    """
    if options.style == "paper":
        return _plot_paper(ctx, options, curves)
    import matplotlib.pyplot as plt
    # DejaVu Serif is matplotlib's default 'serif' font, so this preset draws exactly as
    # the plain 'serif' setting; only the label size is overridden, so 'stix_uniform' works.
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
    """Draw and save the paper's layout of the figure (style='paper'); returns the same pair as ``_plot``.

    The page box is fixed, the circles are drawn in ``paper_draw_order`` with their alphas, and one legend
    for the four circles stands above the panels.
    """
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
