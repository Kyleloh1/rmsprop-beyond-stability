"""Figure 1: large-h radius scaling of RMSProp orbits in normalized and original coordinates.

For each h in logspace(-6, 0, 46) together with h = 8.7596e-6, we run one orbit of the epsilon-outside map
with the matrix A (1-beta evaluated at run time) from X = (0.3, 0.4, -0.3), W = 0, discard 100,000 G steps and
keep the next 10,000 states. For Y in {X, W} the radius is R_Y = q_0.95(|Y_k - mean(Y)|_2), and in original
coordinates x = h X, v = h^2 W*W before centering. The relative range over h >= 1e-4 is (max R - min R)/mean R.
Panel (b) draws no reference lines, but its axis range covers the slope-one and slope-two lines.
"""

from dataclasses import dataclass

import numpy as np

from rmsprop_dynamics.diagnostics.paper_array_checks import check_paper_arrays
from rmsprop_dynamics.constants import PAPER_START_Z0
from rmsprop_dynamics.constants import H_STAR_OUTSIDE
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.io.manifest import sha256_array
from rmsprop_dynamics.kernels.atlases import STATUS_FINITE, state_tail
from rmsprop_dynamics.kernels.sweeps import centered_radius
from rmsprop_dynamics.model.spec import model_spec, load_exact_model
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import check_bitwise, check_close, check_equal, check_true, info
from rmsprop_dynamics.context import BaseOptions, ScriptContext, model_binding

SCRIPT_ID = "fig01_high_h_scaling"
TITLE = "Figure 1: radii of orbits in normalized and original coordinates for large h"
INPUTS = (
    "inputs/saved/checksums/array_hashes_paper_runs.json",
    "inputs/saved/model/exact_model.json",
)
OUTPUTS = (
    "outputs/fig01_high_h_scaling/data/high_h_scaling.npz",
    "outputs/fig01_high_h_scaling/data/relative_ranges.json",
    "outputs/fig01_high_h_scaling/figures/normalized_radius_scaling.pdf",
)
PAPER_FIGURES = {"normalized_radius_scaling.pdf": "high-h/normalized_radius_scaling.pdf"}
RADIUS_KEYS = ("normalized_X_radius", "normalized_W_radius", "physical_x_radius", "physical_v_radius")

# Section 4.4: for large h the original spatial and memory radii grow approximately as h and h^2.
GROWTH_SOURCE = "Section 4.4 (original radii grow approximately as h and h^2)"


@dataclass(frozen=True)
class Options(BaseOptions):
    """Settings of the orbits, the radii and the layout of Figure 1; the defaults are the paper's."""
    style: str = "paper"  # 'paper' draws the figure as printed
    design_width_pt: float = 444.6  # design width in pt (the text is 9 pt at this width)

    log10_h_range: tuple = (-6.0, 0.0, 46)  # (start, stop, count) of the logspace grid of h
    extra_h: tuple = (8.7596e-6,)  # learning rates added to the grid
    start: tuple = PAPER_START_Z0  # X = (0.3, 0.4, -0.3), W = 0
    one_minus_beta: str = "runtime"  # 1-beta computed as 1.0-0.98 at run time ('runtime') or 'literal'
    # The kernel runs 2 last_return G steps and keeps the last 2 window (100,000 discarded, 10,000 kept).
    last_return: int = 55_000
    window: int = 5_000
    quantile: float = 0.95  # radius quantile
    range_threshold: float = 1e-4  # relative ranges use h >= range_threshold
    quick_log10_h_range: tuple = (-6.0, 0.0, 8)  # grid, last_return and window in quick mode
    quick_last_return: int = 13_000
    quick_window: int = 2000
    reference_lines: bool = False  # draw the slope-one and slope-two lines in panel (b); not drawn in the paper
    reference_line_style: tuple = (":", "0.5", 0.7)  # (linestyle, colour, width) of those lines
    # Factors on the curve value at the anchor sample: the slope-one line runs a factor 4 above x = hX and the
    # slope-two line a factor 4 below v, so neither is hidden under its curve.
    reference_line_offsets: tuple = (4.0, 0.25)
    # Without the lines, still extend panel (b) to their range, as in the paper's figure.
    reference_line_limits: bool = True
    figsize: tuple = (6.6, 2.7)  # inches
    dpi: int = 300
    marker_sizes: tuple = (2.5, 2.3)  # circle and square markers
    line_width: float = 0.9
    legend_fontsize: float = 7.0
    grid_alpha: float = 0.15
    subplots_adjust: tuple = (0.09, 0.98, 0.88, 0.23, 0.23)  # left, right, top, bottom, wspace

    def __post_init__(self):
        """Check the choice of 1-beta, the quantile, the windows and the reference-line offsets."""
        super().__post_init__()
        require(self.one_minus_beta in ("runtime", "literal"), "rmsprop_dynamics:fig01:BadOneMinusBeta",
                f"one_minus_beta={self.one_minus_beta!r}")
        require(0 < self.quantile < 1, "rmsprop_dynamics:fig01:BadStatistic", f"quantile={self.quantile}")
        require(self.window <= self.last_return and self.quick_window <= self.quick_last_return,
                "rmsprop_dynamics:fig01:BadWindow", "window exceeds last_return")
        require(len(self.reference_line_offsets) == 2 and all(f > 0 for f in self.reference_line_offsets),
                "rmsprop_dynamics:fig01:BadOffsets", f"reference_line_offsets={self.reference_line_offsets}")

    def learning_rates(self, quick=False):
        """Return the sorted learning rates: the logspace grid of the options together with ``extra_h``.

        ``quick`` selects the shorter grid of a quick run.
        """
        start, stop, count = self.quick_log10_h_range if quick else self.log10_h_range
        return np.unique(np.r_[np.logspace(start, stop, int(count)), np.asarray(self.extra_h, dtype=float)])


def _orbit_radii(states, h, quantile):
    """Return the centered radii of X, W, x = h X and v = h^2 W*W of one orbit, in this order.

    ``states`` is the (m, 6) array of kept states; each radius is the ``quantile`` of the distances to the mean.
    """
    x, w = states[:, :3], states[:, 3:]
    return [centered_radius(coordinates, quantile) for coordinates in (x, w, h * x, h * h * w ** 2)]


def relative_ranges(h, values, threshold):
    """Return the relative ranges (max - min)/mean of the normalized X and W radii over h >= threshold.

    ``h`` is the array of learning rates and ``values`` holds the radii under the names of RADIUS_KEYS.
    Both results are NaN when no h reaches the threshold.
    """
    large = h >= threshold
    if not large.any():
        return float("nan"), float("nan")
    rx, rw = values["normalized_X_radius"][large], values["normalized_W_radius"][large]
    return float(np.ptp(rx) / np.mean(rx)), float(np.ptp(rw) / np.mean(rw))


def run(options=None):
    """Compute the radii of one orbit per learning rate, draw Figure 1 and check the printed values.

    Each orbit is iterated from the start state, the first ``burn`` steps of G are discarded and the radii
    are taken over the kept states. Saves the radii, the relative ranges and the PDF, and returns the
    ``ScriptResult``.
    """
    options = options or Options()
    ctx = ScriptContext(__file__, SCRIPT_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = model_spec(model, options.one_minus_beta)
    h = options.learning_rates(options.quick)
    last_return, window = ((options.quick_last_return, options.quick_window) if options.quick
                           else (options.last_return, options.window))
    burn, keep = 2 * (last_return - window), 2 * window

    start = np.array(options.start)
    tail = np.empty((keep, start.size))
    rows = []
    for rate in h:
        status = state_tail(model.a, rate, spec.beta, spec.epsilon, start, burn + keep, tail)
        require(status == STATUS_FINITE, "rmsprop_dynamics:fig01:NonFiniteTrajectory", f"h={rate}")
        rows.append(_orbit_radii(tail, rate, options.quantile))
    values = dict(zip(RADIUS_KEYS, np.asarray(rows).T, strict=True))
    x_range, w_range = relative_ranges(h, values, options.range_threshold)
    ctx.save_npz("high_h_scaling.npz", h=h, **values)
    check_paper_arrays(ctx, "high_h_scaling.npz")
    ctx.save_json("relative_ranges.json", dict(
        h_threshold=options.range_threshold, X_relative_range=x_range, W_relative_range=w_range,
        burn_G=burn, measure_G=keep, first_observed_G=burn + 1, last_observed_G=burn + keep,
        observations_per_h=keep, observation_stride_G=1))
    _plot(ctx, options, h, values)

    ref = ctx.reference()
    cap = ref["paper_caption"]
    ctx.check(check_equal("radius quantile", options.quantile, cap["quantile"], cap["source"]),
              info("observation stride in G iterations (every kept state is used)", 1,
                   note=f"caption: {cap['observation_stride_G']}"),
              check_equal("1-beta for every G iteration", spec.q, 1.0 - spec.beta, "state-tail kernel"))
    if not options.quick:
        large = h >= options.range_threshold
        physical = np.column_stack([values[key] for key in RADIUS_KEYS[2:]])
        slopes = np.polyfit(np.log(h[large]), np.log(physical[large]), 1)[0]
        ctx.check(check_bitwise("h grid (content sha256)", sha256_array(h), ref["paper_arrays"]["h"],
                                ref["paper_arrays"]["source"]),
                  check_equal("discarded G iterates", burn, cap["burn_G"], cap["source"]),
                  check_equal("observations per learning rate", keep, cap["observations"], cap["source"]),
                  check_true("radii in original coordinates increase with h", bool(np.all(np.diff(physical, axis=0) > 0)),
                             GROWTH_SOURCE, mode="statistical"),
                  check_close("large-h spatial and memory log-log slopes", slopes, [1.0, 2.0], GROWTH_SOURCE,
                              atol=0.02, mode="statistical"))
        ctx.note(large_h_physical_loglog_slopes=slopes.tolist())
    ctx.note(X_relative_range=x_range, W_relative_range=w_range, h_count=len(h))
    return ctx.finish(model_binding(spec, model))


def _plot(ctx, options, h, values):
    """Draw panels (a), the normalized radii, and (b), the radii in original coordinates, against rho = h/h_*.

    Saves the PDF. Returns the log-log slopes of the two reference lines if they are drawn, else None. With
    ``reference_line_limits`` the axis range of panel (b) covers the lines without drawing them.
    """
    import matplotlib.pyplot as plt
    apply_style("serif_dejavu_8p5", options.style)
    fig, axes = plt.subplots(1, 2, figsize=options.figsize)
    rho = h / H_STAR_OUTSIDE
    ms_circle, ms_square = options.marker_sizes
    lw = options.line_width
    axes[0].semilogx(rho, values["normalized_X_radius"], "o-", ms=ms_circle, lw=lw,
                     label=r"$q_{.95}\|X-\bar X\|_2$")
    axes[0].semilogx(rho, values["normalized_W_radius"], "s--", ms=ms_square, lw=lw,
                     label=r"$q_{.95}\|W-\bar W\|_2$")
    axes[0].set(xlabel=r"$\rho=h/h_*$", ylabel="normalized radius", title="(a) Normalized coordinates")
    axes[0].legend(frameon=False, fontsize=options.legend_fontsize, loc="center right")
    axes[1].loglog(rho, values["physical_x_radius"], "o-", ms=ms_circle, lw=lw, label=r"$x=hX$")
    axes[1].loglog(rho, values["physical_v_radius"], "s--", ms=ms_square, lw=lw, label=r"$v=h^2W^{\odot2}$")
    slopes = None
    if options.reference_lines or options.reference_line_limits:
        style, colour, width = options.reference_line_style
        anchor = len(rho) // 2  # each line is anchored at the middle sample of its curve, then offset
        slopes = [] if options.reference_lines else None
        for curve, power, offset in ((values["physical_x_radius"], 1, options.reference_line_offsets[0]),
                                     (values["physical_v_radius"], 2, options.reference_line_offsets[1])):
            line = offset * curve[anchor] * (rho / rho[anchor]) ** power
            if options.reference_lines:
                axes[1].loglog(rho, line, style, c=colour, lw=width)
                slopes.append(float(np.log(line[-1] / line[0]) / np.log(rho[-1] / rho[0])))
            else:  # the axis range of the lines only (paper's figure)
                axes[1].update_datalim(np.column_stack((rho, line)))
    axes[1].set(xlabel=r"$\rho=h/h_*$", ylabel="radius", title="(b) Original coordinates")
    axes[1].legend(frameon=False, fontsize=options.legend_fontsize, loc="lower right")
    for ax in axes:
        ax.grid(alpha=options.grid_alpha)
    left, right, top, bottom, wspace = options.subplots_adjust
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom, wspace=wspace)
    ctx.save_figure(fig, "normalized_radius_scaling.pdf", dpi=options.dpi)
    return slopes
