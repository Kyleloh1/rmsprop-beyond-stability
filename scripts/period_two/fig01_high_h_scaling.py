"""Figure 1: large-h radius scaling in normalized and original coordinates.

Paper
-----
main.tex, label ``fig:high-h-scaling``, asset
``high-h/normalized_radius_scaling.pdf``. The caption defines each radius
as the 95th percentile q_0.95 of |Y_k - mean(Y)|_2, with the conversion to
(x, v) before centering in panel (b). Section SM3.4 ("Sampling for
individual figures") gives the protocol: at each learning rate, 100,000
iterates of G are discarded and the next 10,000 states are used.

Computation
-----------
For each h in logspace(-6, 0, 46) together with h = 8.7596e-6 (47 values),
one orbit of the epsilon-outside map with A = A_sym from X = (0.3, 0.4, -0.3),
W = 0 is run by the state-only kernel (``kernels.atlases.state_tail``):
100,000 G steps are discarded and the next 10,000 consecutive G states are
kept. Every step uses the same binary64 map, with 1-beta evaluated at run time.
For Y in {X, W}

    R_Y = q_0.95( |Y_k - mean(Y)|_2 )        (kernels.sweeps.centered_radius),

and in original coordinates x = h X, v = h^2 W*W before centering. The
relative range over h >= 1e-4 is (max R - min R)/mean R. Panel (b) draws no
reference lines but keeps the axis range of the slope-one and slope-two lines
of the submitted figure (``reference_line_limits``).

Checks
------
Quantile, observation stride, discarded iterates and observations per h
against Section SM3.4; the h grid bit for bit against the legacy
A_sym_high_h_scaling.npz; growth of the physical radii and their large-h
log-log slopes 1 and 2 (statistical); the arrays of high_h_scaling.npz bit for
bit against the zero-memory manuscript run of 2026-11-18
(inputs/frozen/checksums/array_hashes_zero_memory.json).

Inputs
------
inputs/frozen/model/exact_model.json (A_sym).

Outputs
-------
data/high_h_scaling.npz        h, normalized_X_radius, normalized_W_radius,
                               physical_x_radius, physical_v_radius (legacy keys)
data/relative_ranges.json
figures/normalized_radius_scaling.pdf

Legacy source
-------------
RMSProp-Dynamics/investigations/symmetric_routes_to_chaos_2026-09-27/code/
plot_asym_high_h_scaling.py (the h grid and the array keys).
"""

from dataclasses import dataclass

import numpy as np

from rmsprop_dynamics.diagnostics.zero_memory_checks import check_paper_arrays
from rmsprop_dynamics.constants import PAPER_START_Z0
from rmsprop_dynamics.constants import H_STAR_OUTSIDE, START_Z0
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.io.manifest import sha256_array
from rmsprop_dynamics.kernels.atlases import STATUS_FINITE, state_tail
from rmsprop_dynamics.kernels.sweeps import centered_radius
from rmsprop_dynamics.model.spec import a_sym_spec, load_exact_model
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import check_bitwise, check_close, check_equal, check_true
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "fig01_high_h_scaling"
TITLE = "Figure 1: normalized and physical orbit radii for large h"
# Files this script reads (saved inputs, and outputs of other scripts) and writes.
INPUTS = (
    "inputs/frozen/checksums/array_hashes_zero_memory.json",
    "inputs/frozen/model/exact_model.json",
)
OUTPUTS = (
    "outputs/fig01_high_h_scaling/data/high_h_scaling.npz",
    "outputs/fig01_high_h_scaling/data/relative_ranges.json",
    "outputs/fig01_high_h_scaling/figures/normalized_radius_scaling.pdf",
)
PAPER_FIGURES = {"normalized_radius_scaling.pdf": "high-h/normalized_radius_scaling.pdf"}
RADIUS_KEYS = ("normalized_X_radius", "normalized_W_radius", "physical_x_radius", "physical_v_radius")


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the Figure 1 workflow (defaults = the paper's settings; the h grid follows
    plot_asym_high_h_scaling.py).

    Fields
    ------
    log10_h_range   (start, stop, count) of the logspace grid (-6, 0, 46)
    extra_h         learning rates added to the grid (8.7596e-6,)
    start           initial state (X = (0.3, 0.4, -0.3), W = 0)
    one_minus_beta  1-beta of the trajectory kernel: 'runtime' (1.0-0.98, legacy kernel.cpp) or 'literal'
    last_return, window
                    the kernel runs 2 * last_return G steps and keeps the last 2 * window
                    (55,000 and 5,000: 100,000 discarded, 10,000 kept; the legacy script used
                    75,000 and 25,000)
    thin            observation stride in G steps, checked against the caption (1); every
                    kept state is used
    quantile        radius quantile (0.95)
    range_threshold relative ranges use h >= range_threshold (1e-4)
    legacy_einsum_check  not used by this computation (False)
    quick_log10_h_range, quick_last_return, quick_window
                    quick mode: (-6, 0, 8), 13,000, 2,000
    reference_lines draw slope-one and slope-two reference lines in panel (b) (False, as published;
                    the caption mentions them)
    reference_line_style (linestyle, colour, width) of those lines (':', '0.5', 0.7)
    reference_line_offsets (slope one, slope two) factors applied to the curve value at the anchor
                    sample (4, 0.25): the slope-one line runs a factor 4 above x = hX and the
                    slope-two line a factor 4 below v, so neither is hidden under its curve
    reference_line_limits with reference_lines=False, extend the autoscaled limits of panel (b) to
                    the reference lines without drawing them (True: the submitted figure was
                    drawn with the lines, which were then deleted, so its panel (b) keeps the
                    axis range of the lines)
    figsize, dpi    (6.6, 2.7), 300
    marker_sizes    (circle, square) marker sizes (2.5, 2.3)
    line_width      0.9
    legend_fontsize 7
    grid_alpha      0.15
    subplots_adjust (left, right, top, bottom, wspace) = (.09, .98, .88, .23, .23)
    """
    style: str = "paper"
    design_width_pt: float = 444.6

    log10_h_range: tuple = (-6.0, 0.0, 46)
    extra_h: tuple = (8.7596e-6,)
    start: tuple = PAPER_START_Z0
    one_minus_beta: str = "runtime"
    last_return: int = 55_000
    window: int = 5_000
    thin: int = 1
    quantile: float = 0.95
    range_threshold: float = 1e-4
    legacy_einsum_check: bool = False
    quick_log10_h_range: tuple = (-6.0, 0.0, 8)
    quick_last_return: int = 13_000
    quick_window: int = 2000
    reference_lines: bool = False
    reference_line_style: tuple = (":", "0.5", 0.7)
    reference_line_offsets: tuple = (4.0, 0.25)
    reference_line_limits: bool = True
    figsize: tuple = (6.6, 2.7)
    dpi: int = 300
    marker_sizes: tuple = (2.5, 2.3)
    line_width: float = 0.9
    legend_fontsize: float = 7.0
    grid_alpha: float = 0.15
    subplots_adjust: tuple = (0.09, 0.98, 0.88, 0.23, 0.23)

    def __post_init__(self):
        super().__post_init__()
        require(self.one_minus_beta in ("runtime", "literal"), "rmsprop_dynamics:fig01:BadOneMinusBeta",
                f"one_minus_beta={self.one_minus_beta!r}")
        require(0 < self.quantile < 1 and self.thin >= 1, "rmsprop_dynamics:fig01:BadStatistic",
                f"quantile={self.quantile}, thin={self.thin}")
        require(self.window <= self.last_return and self.quick_window <= self.quick_last_return,
                "rmsprop_dynamics:fig01:BadWindow", "window exceeds last_return")
        require(len(self.reference_line_offsets) == 2 and all(f > 0 for f in self.reference_line_offsets),
                "rmsprop_dynamics:fig01:BadOffsets", f"reference_line_offsets={self.reference_line_offsets}")

    def learning_rates(self, quick=False):
        """The sorted grid np.unique(r_[logspace(*range), extra_h]) (quick grid when ``quick``).

        Inputs
        ------
        quick : use ``quick_log10_h_range`` instead of ``log10_h_range``

        Outputs
        -------
        (n,) float64 learning rates.
        """
        start, stop, count = self.quick_log10_h_range if quick else self.log10_h_range
        return np.unique(np.r_[np.logspace(start, stop, int(count)), np.asarray(self.extra_h, dtype=float)])


def _orbit_radii(states, h, quantile):
    """Return centered radii in normalized and original coordinates."""
    x, w = states[:, :3], states[:, 3:]
    return [centered_radius(coordinates, quantile) for coordinates in (x, w, h * x, h * h * w ** 2)]


def relative_ranges(h, values, threshold):
    """(max - min)/mean of the normalized X and W radii over h >= threshold.

    Inputs
    ------
    h         : (n,) learning rates
    values    : dict from ``radii``
    threshold : smallest h included

    Outputs
    -------
    (X range, W range) as floats (NaN when no h qualifies).
    """
    large = h >= threshold
    if not large.any():
        return float("nan"), float("nan")
    rx, rw = values["normalized_X_radius"][large], values["normalized_W_radius"][large]
    return float(np.ptp(rx) / np.mean(rx)), float(np.ptp(rw) / np.mean(rw))


def run(options=None):
    """Compute the radii, draw Figure 1 and verify it (see module docstring)."""
    options = options or Options()
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = a_sym_spec(model, options.one_minus_beta)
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
              check_equal("observation stride in G iterations", options.thin, cap["observation_stride_G"],
                          cap["source"]),
              check_equal("1-beta for every G iteration", spec.q, 1.0 - spec.beta, "state-tail kernel"))
    if not options.quick:
        large = h >= options.range_threshold
        physical = np.column_stack([values[key] for key in RADIUS_KEYS[2:]])
        slopes = np.polyfit(np.log(h[large]), np.log(physical[large]), 1)[0]
        ctx.check(check_bitwise("h grid (content sha256)", sha256_array(h), ref["legacy_arrays"]["h"],
                                ref["legacy_arrays"]["source"]),
                  check_equal("discarded G iterates", burn, cap["burn_G"], cap["source"]),
                  check_equal("observations per learning rate", keep, cap["observations"], cap["source"]),
                  check_true("physical radii increase with h", bool(np.all(np.diff(physical, axis=0) > 0)),
                             cap["source"], mode="statistical"),
                  check_close("large-h spatial and memory log-log slopes", slopes, [1.0, 2.0], cap["source"],
                              atol=0.02, mode="statistical"))
        ctx.note(large_h_physical_loglog_slopes=slopes.tolist())
    ctx.note(X_relative_range=x_range, W_relative_range=w_range, h_count=len(h))
    return ctx.finish(model_binding(spec, model))


def _plot(ctx, options, h, values):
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
            else:  # the axis range of the lines only (submitted figure)
                axes[1].update_datalim(np.column_stack((rho, line)))
    axes[1].set(xlabel=r"$\rho=h/h_*$", ylabel="physical radius", title="(b) Original coordinates")
    axes[1].legend(frameon=False, fontsize=options.legend_fontsize, loc="lower right")
    for ax in axes:
        ax.grid(alpha=options.grid_alpha)
    left, right, top, bottom, wspace = options.subplots_adjust
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom, wspace=wspace)
    ctx.save_figure(fig, "normalized_radius_scaling.pdf", dpi=options.dpi)
    return slopes
