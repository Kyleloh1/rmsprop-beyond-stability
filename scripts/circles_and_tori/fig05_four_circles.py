"""Figure 5: the four circle pairs C_NS, C0, C1, C2 at h = 1.0514e-6 in the X1-X2 projection.

Draws the circles of compute_circles_h1p0514, each component FFT-resampled to max(8192, 8 M) points, one
panel per circle. The caption's stability statements (C0, C1, C2 attracting, C_NS with one unstable normal
direction) are checked against that script's normal-rate sign counts and basin screen.
"""

import json
from dataclasses import dataclass

from rmsprop_dynamics.circles import fourier
from rmsprop_dynamics.constants import H_COMMON
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.io.checkpoints import load_circle_pair
from rmsprop_dynamics.io.manifest import sha256_file
from rmsprop_dynamics.model.spec import model_spec, load_exact_model
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import check_equal, check_true, info
from rmsprop_dynamics.context import BaseOptions, ScriptContext, model_binding

SCRIPT_ID = "fig05_four_circles"
TITLE = "Figure 5: four circle pairs at h = 1.0514e-6 (X1-X2)"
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
    "outputs/fig05_four_circles/figures/four_circles_h10514.pdf",
)
PAPER_FIGURES = {"four_circles_h10514.pdf": "Multistability/four_circles_h10514.pdf"}

CIRCLES = ("C_NS", "C0", "C1", "C2")


@dataclass(frozen=True)
class Options(BaseOptions):
    """Settings of the drawing of Figure 5.

    The defaults draw the paper's figure (style='paper', design width 444.6 pt).
    """
    style: str = "paper"
    design_width_pt: float = 444.6

    one_minus_beta: str = "runtime"  # must match the upstream circles
    colors: tuple = (("C_NS", "#0072B2"), ("C0", "#E69F00"), ("C1", "#009E73"), ("C2", "#CC79A7"))
    # panel labels
    labels: tuple = (("C_NS", r"$C_{\mathrm{NS}}$"), ("C0", r"$C_0$"), ("C1", r"$C_1$"), ("C2", r"$C_2$"))
    min_points: int = 8192  # minimum plotted points per component (also at least 8 M)
    xlim: tuple = (-1.25, 1.30)
    ylim: tuple = (-.9, .92)
    xticks: tuple = (-1, 0, 1)
    yticks: tuple = (-.8, 0, .8)
    figsize: tuple = (6.6, 4.5)
    line_width: float = 1.1
    label_size: float = 11  # panel-label font size
    axis_label_size: float = 9
    label_position: tuple = (.04, .96)  # panel-label position in axes fractions
    layout: tuple = (.09, .99, .11, .99, .25, .30)  # subplots_adjust left, right, bottom, top, wspace, hspace

    def __post_init__(self):
        """Check the choice of 1-beta and that every circle has a color and a label."""
        super().__post_init__()
        require(self.one_minus_beta in ("runtime", "literal"), "rmsprop_dynamics:fig05:BadOneMinusBeta",
                f"one_minus_beta={self.one_minus_beta!r}")
        require(tuple(k for k, _ in self.colors) == CIRCLES and tuple(k for k, _ in self.labels) == CIRCLES,
                "rmsprop_dynamics:fig05:BadLabels", f"colours and labels must be given for {CIRCLES}")


def caption_stability_checks(ctx, caption):
    """Check the stability statements of the Figure 5 caption and return the list of ``Check`` objects.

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
    checks.append(check_true(f"{name}: sign counts {saddle} in every trial (one unstable normal direction)",
                             ok, caption["source"],
                             note=f"{len(counts.get(name, []))} trials, counts {counts.get(name)} at threshold "
                                  f"{thresholds.get(name)} per P"))
    return checks


def run(options=None):
    """Draw the four circle pairs of Figure 5 in the X1-X2 plane and check h, the caption and the axis limits.

    Returns the ``ScriptResult``.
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
    path = _plot(ctx, options, curves)
    inside = all(options.xlim[0] < c[:, 0].min() and c[:, 0].max() < options.xlim[1] and
                 options.ylim[0] < c[:, 1].min() and c[:, 1].max() < options.ylim[1]
                 for pair in curves.values() for c in pair)
    ctx.check(*[check_equal(f"{name}: h of the circle file", pair.h.hex(), H_COMMON.hex(), caption["source"])
                for name, pair in pairs.items()],
              check_equal("panel labels", dict(options.labels), caption["panel_labels"],
                          "Figure 5 panel labels"),
              *caption_stability_checks(ctx, caption),
              check_true("every plotted component lies inside the fixed axis limits", inside, "plot layout"),
              info("regenerated figure sha256", sha256_file(path),
                   "differs from the paper PDF only through metadata and rounding-level curve differences"))
    return ctx.finish(model_binding(spec, model))


def _plot(ctx, options, curves):
    """Draw the 2 x 2 panels of Figure 5, one circle pair per panel with fixed limits, and return the saved PDF's path.

    ``curves[name]`` is the pair of resampled (n, 6) components.
    """
    import matplotlib.pyplot as plt
    apply_style("serif_9", options.style, **{"axes.labelsize": options.axis_label_size})
    colors, labels = dict(options.colors), dict(options.labels)
    fig, axes = plt.subplots(2, 2, figsize=options.figsize)
    for ax, name in zip(axes.flat, CIRCLES):
        for curve in curves[name]:
            ax.plot(curve[:, 0], curve[:, 1], color=colors[name], lw=options.line_width)
        ax.text(*options.label_position, labels[name], transform=ax.transAxes, va="top", ha="left",
                fontsize=options.label_size)
        ax.set_xlim(*options.xlim)
        ax.set_ylim(*options.ylim)
        ax.set_xticks(list(options.xticks))
        ax.set_yticks(list(options.yticks))
        ax.set_xlabel(r"$X_1$")
        ax.set_ylabel(r"$X_2$")
    left, right, bottom, top, wspace, hspace = options.layout
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top, wspace=wspace, hspace=hspace)
    return ctx.save_figure(fig, "four_circles_h10514.pdf")
