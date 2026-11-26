"""Figure 5: the four circle pairs C_NS, C0, C1, C2 at h = 1.0514e-6 (X1-X2 projection).

Paper
-----
main.tex, Section 7.2, label ``fig:four-panel-circles``, asset
``Multistability/four_circles_h10514.pdf``. Caption: both components
exchanged by G in the X1-X2 projection; C0, C1, C2 attract nearby
trajectories; C_NS has one unstable normal direction.

Computation
-----------
No new numerics: the circle pairs, normal-rate sign counts and basin screen
come from ``compute_circles_h1p0514``. Each component is FFT-resampled
(scipy.signal.resample) to max(8192, 8 M) points and drawn in (X1, X2); one
panel per circle, fixed limits X1 in [-1.25, 1.30], X2 in [-0.90, 0.92].

Inputs
------
Upstream outputs/compute_circles_h1p0514/data/{C_NS,C0,C1,C2}.npz, normal_rates.json,
basin_screen.json.

Outputs
-------
figures/four_circles_h10514.pdf

Legacy source
-------------
RMSProp-Dynamics/investigations/symmetric_routes_to_chaos_2026-09-27/code/
plot_h10514_four_circles.py (plotting part). The paper asset is that script's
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
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import check_equal, check_true, info
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "fig05_four_circles"
TITLE = "Figure 5: four circle pairs at h = 1.0514e-6 (X1-X2)"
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
    "outputs/fig05_four_circles/figures/four_circles_h10514.pdf",
)
PAPER_FIGURES = {"four_circles_h10514.pdf": "Multistability/four_circles_h10514.pdf"}

CIRCLES = ("C_NS", "C0", "C1", "C2")


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the Figure 5 workflow (defaults = the paper's settings: style='paper' at the
    design width 444.6 pt; the drawing fields keep the legacy plot values).

    Fields
    ------
    one_minus_beta  'runtime' or 'literal'; must match the upstream circles
                    (recorded in the model binding)
    colors          per-circle colours (Okabe-Ito blue, yellow, green, pink)
    labels          panel labels (C_NS is never renamed 'Primary saddle')
    min_points      minimum plotted points per component (8192; also >= 8 M)
    xlim, ylim      axis limits
    xticks, yticks  tick positions
    figsize         inches (6.6, 4.5)
    line_width      1.1
    label_size      panel-label font size (11)
    axis_label_size axis-label font size (9; base font serif 9 pt)
    label_position  panel-label position in axes fractions (0.04, 0.96)
    layout          subplots_adjust (left, right, bottom, top, wspace, hspace)
                    (0.09, 0.99, 0.11, 0.99, 0.25, 0.30)
    """
    style: str = "paper"
    design_width_pt: float = 444.6

    one_minus_beta: str = "runtime"
    colors: tuple = (("C_NS", "#0072B2"), ("C0", "#E69F00"), ("C1", "#009E73"), ("C2", "#CC79A7"))
    labels: tuple = (("C_NS", r"$C_{\mathrm{NS}}$"), ("C0", r"$C_0$"), ("C1", r"$C_1$"), ("C2", r"$C_2$"))
    min_points: int = 8192
    xlim: tuple = (-1.25, 1.30)
    ylim: tuple = (-.9, .92)
    xticks: tuple = (-1, 0, 1)
    yticks: tuple = (-.8, 0, .8)
    figsize: tuple = (6.6, 4.5)
    line_width: float = 1.1
    label_size: float = 11
    axis_label_size: float = 9
    label_position: tuple = (.04, .96)
    layout: tuple = (.09, .99, .11, .99, .25, .30)

    def __post_init__(self):
        super().__post_init__()
        require(self.one_minus_beta in ("runtime", "literal"), "rmsprop_dynamics:fig05:BadOneMinusBeta",
                f"one_minus_beta={self.one_minus_beta!r}")
        require(tuple(k for k, _ in self.colors) == CIRCLES and tuple(k for k, _ in self.labels) == CIRCLES,
                "rmsprop_dynamics:fig05:BadLabels", f"colours and labels must be given for {CIRCLES}")


def caption_stability_checks(ctx, caption):
    """Checks of the caption's stability statements from the upstream receipts.

    Inputs
    ------
    ctx : the WorkflowContext (reads normal_rates.json and basin_screen.json of compute_circles_h1p0514)
    caption  : reference_values caption dict (attracting, saddle, expected_sign_counts, source)

    Outputs
    -------
    list of verification.Check: every normal-rate trial of each attracting
    circle has the expected (positive, negative) sign counts and its basin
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
    checks.append(check_true(f"{name}: sign counts {saddle} in every trial (one unstable normal direction)",
                             all(c == saddle for c in counts[name]), caption["source"],
                             note=f"counts {counts[name]} at threshold {thresholds[name]} per P"))
    return checks


def run(options=None):
    """Draw Figure 5 from the shared circles and check the caption statements."""
    options = options or Options()
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = a_sym_spec(model, options.one_minus_beta)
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
                          "manuscript naming convention (C_NS, never 'Primary saddle')"),
              *caption_stability_checks(ctx, caption),
              check_true("every plotted component lies inside the fixed axis limits", inside, "plot layout"),
              info("paper asset sha256 (equals the legacy figure sha256)", reference["paper_asset_sha256"],
                   reference["legacy_figure_source"]),
              info("regenerated figure sha256", sha256_file(path),
                   "differs from the paper PDF only through metadata and rounding-level curve differences"))
    return ctx.finish(model_binding(spec, model))


def _plot(ctx, options, curves):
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
