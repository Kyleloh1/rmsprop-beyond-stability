"""Figure S1: six projections of the four circle pairs at h = 1.0514e-6.

Paper
-----
supplemetary.tex, label ``fig:same-plot-circles``, asset
``Multistability/four_circles_projections.pdf``. Caption: upper row X1-X2,
X1-X3, X2-X3; lower row W1-W2, W1-W3, W2-W3; both components exchanged by
G_h; C0, C1, C2 attracting and C_NS a saddle.

Computation
-----------
No new numerics: circles, rate sign counts and basin screen from
``circles_h10514``. Each component is FFT-resampled to max(8192, 8 M) points
and drawn in the six coordinate projections; one shared legend. Panel letters
and axis labels come from ``plotting.projections`` (shared with Figure S2).

Inputs
------
Upstream outputs/circles_h10514/v1/data/{C_NS,C0,C1,C2}.npz, normal_rates.json,
basin_screen.json.

Outputs
-------
figures/four_circles_projections.pdf

Legacy source
-------------
RMSProp-Dynamics/investigations/symmetric_routes_to_chaos_2026-09-27/code/
plot_h10514_four_projections.py. The paper asset is that script's unedited
output.

Evidence: REPRODUCIBLE_FLOATING_POINT.
"""

import json
from dataclasses import dataclass

from rmsprop_supp.circles import fourier
from rmsprop_supp.constants import H_COMMON
from rmsprop_supp.errors import require
from rmsprop_supp.io.checkpoints import load_circle_pair
from rmsprop_supp.io.manifest import sha256_file
from rmsprop_supp.model.spec import a_sym_spec, load_exact_model
from rmsprop_supp.plotting.projections import SIX_PROJECTIONS, label_projection_axes
from rmsprop_supp.plotting.style import apply_style
from rmsprop_supp.verification import check_equal, check_true, info
from rmsprop_supp.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "figS01_four_circle_projections"
TITLE = "Figure S1: six projections of the four circle pairs at h = 1.0514e-6"
REQUIRES = ("circles_h10514",)
PAPER_FIGURES = {"four_circles_projections.pdf": "Multistability/four_circles_projections.pdf"}

CIRCLES = ("C_NS", "C0", "C1", "C2")


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the Figure S1 workflow (defaults = legacy plot values).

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
    """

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

    def __post_init__(self):
        super().__post_init__()
        require(self.one_minus_beta in ("runtime", "literal"), "rmsprop_supp:figS01:BadOneMinusBeta",
                f"one_minus_beta={self.one_minus_beta!r}")
        require(len(self.projections) == 6 and all(len(p) == 2 and 0 <= min(p) and max(p) < 6
                                                    for p in self.projections),
                "rmsprop_supp:figS01:BadProjections", "six (i, j) pairs of state indices 0..5 are required")
        require(tuple(k for k, _ in self.colors) == CIRCLES and tuple(k for k, _ in self.labels) == CIRCLES,
                "rmsprop_supp:figS01:BadLabels", f"colours and labels must be given for {CIRCLES}")


def caption_stability_checks(upstream, caption):
    """Checks of the caption's stability statements from the upstream receipts.

    Inputs
    ------
    upstream : Path of the circles_h10514 output folder
    caption  : reference_values caption dict (attracting, saddle, expected_sign_counts, source)

    Outputs
    -------
    list of verification.Check (same checks as Figure 5): every normal-rate
    trial of each attracting circle has the expected sign counts and its basin
    starts stay nearest to it; every trial of the saddle has one positive count.
    """
    rates = json.loads((upstream / "data" / "normal_rates.json").read_text())
    basin = json.loads((upstream / "data" / "basin_screen.json").read_text())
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
    """Draw Figure S1 from the shared circles and check the caption statements."""
    options = options or Options()
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options)
    model = load_exact_model(ctx.exact_model_path())
    spec = a_sym_spec(model, options.one_minus_beta)
    reference = ctx.reference()
    caption = reference["caption"]
    upstream = ctx.upstream("circles_h10514")
    pairs = {name: load_circle_pair(upstream / "data" / f"{name}.npz", label=name) for name in CIRCLES}
    curves = {name: tuple(fourier.resample(k, max(options.min_points, 8 * pair.nodes)) for k in (pair.k1, pair.k2))
              for name, pair in pairs.items()}
    path = _plot(ctx, options, curves)
    ctx.check(*[check_equal(f"{name}: h of the circle file", pair.h.hex(), H_COMMON.hex(), caption["source"])
                for name, pair in pairs.items()],
              check_equal("projections", [list(p) for p in options.projections], caption["projections"],
                          caption["source"]),
              check_equal("legend labels", dict(options.labels), caption["legend_labels"],
                          "AGENTS.md naming convention (C_NS, never 'Primary saddle')"),
              *caption_stability_checks(upstream, caption),
              info("paper asset sha256 (equals the legacy figure sha256)", reference["paper_asset_sha256"],
                   reference["legacy_figure_source"]),
              info("regenerated figure sha256", sha256_file(path)))
    return ctx.finish(model_binding(spec, model))


def _plot(ctx, options, curves):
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
    return ctx.save_figure(fig, "four_circles_projections.pdf")
