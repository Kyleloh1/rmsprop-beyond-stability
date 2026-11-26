"""Figure 1: large-h radius scaling in normalized and original coordinates.

The paper mode keeps 10,000 consecutive G states after 100,000 discarded
iterates. Its entire trajectory uses the same binary64 map. The default
workflow retains the historical protocol described below.

Paper
-----
main.tex, label ``fig:high-h-scaling``, asset
``high-h/normalized_radius_scaling.pdf``. The caption defines each radius
as the 95th percentile q_0.95 of |Y_k - mean(Y)|_2, with the conversion to
(x, v) before centering in panel (b). Section SM3.4 ("Sampling for
individual figures") gives the current protocol: at each learning rate,
100,000 iterates of G are discarded and the next 10,000 states are used.
The 2026-09-30 caption, which the default options follow, quoted 47
learning rates from 1e-6 to 1, a 100,000-step transient, a 50,000-step
measurement window sampled every fifth state (10,000 observations), and
relative ranges of 1.41% (X) and 2.23% (W) for h >= 1e-4.

Computation
-----------
For each h in logspace(-6, 0, 46) together with h = 8.7596e-6 (47 values),
one orbit of the epsilon-outside map with A = A_sym from the canonical start
is sampled after every P return, P returns 50,001..75,000
(``kernels.trajectories``, 1-beta = 1.0-0.98). These "even" states are
completed by one more G step ("odd" states, ``kernels.sweeps.odd_parity_states``
with the literals .98/.02 of the legacy script and, by default, the FMA-free
left-to-right sum), interleaved into 50,000 consecutive G states
(G steps 100,002..150,001, one step after the caption's window, as in the
legacy script) and thinned to every fifth state. For Y in {X, W}

    R_Y = q_0.95( |Y_k - mean(Y)|_2 )        (kernels.sweeps.centered_radius),

and in original coordinates x = h X, v = h^2 W*W before centering. The
relative range over h >= 1e-4 is (max R - min R)/mean R.

Legacy arithmetic tier (opt-in, on by default): the radii are recomputed
with the odd parity rounded as the legacy np.einsum did
(``matvec_order='einsum_neon'``) and compared bitwise, decisively, with the
legacy arrays. The FMA-free radii differ from them by at most 3e-16
relative; they are compared bitwise (non-decisive) and within a relative
tolerance (decisive).

Inputs
------
inputs/frozen/model/exact_model.json (A_sym).

Outputs
-------
data/high_h_scaling.npz        h, normalized_X_radius, normalized_W_radius,
                               physical_x_radius, physical_v_radius (FMA-free; legacy keys)
data/high_h_scaling_legacy_einsum.npz   the same radii with the legacy einsum rounding
data/relative_ranges.json
figures/normalized_radius_scaling.pdf

Legacy source
-------------
RMSProp-Dynamics/investigations/symmetric_routes_to_chaos_2026-09-27/code/
plot_asym_high_h_scaling.py. The legacy-arithmetic tier reproduces all five
arrays bit for bit.
"""

from dataclasses import dataclass

import numpy as np

from rmsprop_dynamics.diagnostics.zero_memory_checks import check_paper_arrays
from rmsprop_dynamics.constants import PAPER_START_Z0
from rmsprop_dynamics.constants import BETA, EPSILON, H_STAR_OUTSIDE, ONE_MINUS_BETA_LITERAL, START_Z0
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.io.manifest import sha256_array
from rmsprop_dynamics.kernels.atlases import STATUS_FINITE, state_tail
from rmsprop_dynamics.kernels.sweeps import MATVEC_ORDERS, centered_radius, interleave_parities, odd_parity_states
from rmsprop_dynamics.kernels.trajectories import TrajectoryWindowOptions, trajectory_windows
from rmsprop_dynamics.model.spec import a_sym_spec, load_exact_model
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import (check_bitwise, check_close, check_equal, check_rounds_to, check_true,
                                       info)
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "high_h_scaling"
TITLE = "Figure 1: normalized and physical orbit radii for large h"
REQUIRES = ()
PAPER_FIGURES = {"normalized_radius_scaling.pdf": "high-h/normalized_radius_scaling.pdf"}
# Options of the current manuscript's version (``reproduce.py run``).
# design_width_pt is the printed width the figure was laid out for; see plotting.paper.
PAPER_OPTIONS = dict(style="paper", design_width_pt=444.6, reference_lines=False, reference_line_limits=True,
                     last_return=55_000, window=5_000, thin=1, legacy_einsum_check=False)
RADIUS_KEYS = ("normalized_X_radius", "normalized_W_radius", "physical_x_radius", "physical_v_radius")
PAPER_OPTIONS["start"] = PAPER_START_Z0


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the Figure 1 workflow (defaults = plot_asym_high_h_scaling.py).

    Fields
    ------
    log10_h_range   (start, stop, count) of the logspace grid (-6, 0, 46)
    extra_h         learning rates added to the grid (8.7596e-6,)
    start           initial state (canonical start)
    one_minus_beta  1-beta of the trajectory kernel: 'runtime' (1.0-0.98, legacy kernel.cpp) or 'literal'
    last_return     P return of the last sample (75,000: 150,000 G steps in all)
    window          P returns sampled (every return) before last_return (25,000 = 50,000 G steps);
                    every return is needed so that the two parities interleave into consecutive G states
    thin            keep every thin-th consecutive G state (5)
    quantile        radius quantile (0.95)
    range_threshold relative ranges use h >= range_threshold (1e-4)
    odd_beta, odd_one_minus_beta, odd_epsilon
                    constants of the odd-parity step (the legacy literals .98, .02, 1e-7)
    odd_matvec_order summation order of A X in the odd-parity step: 'left_to_right' (FMA-free
                    reference arithmetic) or a legacy rounding of kernels.sweeps.MATVEC_ORDERS
    legacy_einsum_check  also compute the radii with the legacy np.einsum rounding
                    ('einsum_neon') and check them bitwise against the legacy arrays (True)
    radius_rtol     decisive relative tolerance of the FMA-free radii and relative ranges
                    against the legacy values (1e-13; observed differences <= 3e-16)
    quick_log10_h_range, quick_last_return, quick_window
                    quick mode: (-6, 0, 8), 13,000, 2,000
    reference_lines draw slope-one and slope-two reference lines in panel (b) (False, as published;
                    the caption mentions them)
    reference_line_style (linestyle, colour, width) of those lines (':', '0.5', 0.7)
    reference_line_offsets (slope one, slope two) factors applied to the curve value at the anchor
                    sample (4, 0.25): the slope-one line runs a factor 4 above x = hX and the
                    slope-two line a factor 4 below v, so neither is hidden under its curve
    reference_line_limits with reference_lines=False, extend the autoscaled limits of panel (b) to
                    the reference lines without drawing them (False; True in PAPER_OPTIONS: the
                    submitted figure was drawn with the lines, which were then deleted, so its
                    panel (b) keeps the axis range of the lines)
    figsize, dpi    (6.6, 2.7), 300
    marker_sizes    (circle, square) marker sizes (2.5, 2.3)
    line_width      0.9
    legend_fontsize 7
    grid_alpha      0.15
    subplots_adjust (left, right, top, bottom, wspace) = (.09, .98, .88, .23, .23)
    """

    log10_h_range: tuple = (-6.0, 0.0, 46)
    extra_h: tuple = (8.7596e-6,)
    start: tuple = START_Z0
    one_minus_beta: str = "runtime"
    last_return: int = 75_000
    window: int = 25_000
    thin: int = 5
    quantile: float = 0.95
    range_threshold: float = 1e-4
    odd_beta: float = BETA
    odd_one_minus_beta: float = ONE_MINUS_BETA_LITERAL
    odd_epsilon: float = EPSILON
    odd_matvec_order: str = "left_to_right"
    legacy_einsum_check: bool = True
    radius_rtol: float = 1e-13
    quick_log10_h_range: tuple = (-6.0, 0.0, 8)
    quick_last_return: int = 13_000
    quick_window: int = 2000
    reference_lines: bool = False
    reference_line_style: tuple = (":", "0.5", 0.7)
    reference_line_offsets: tuple = (4.0, 0.25)
    reference_line_limits: bool = False
    figsize: tuple = (6.6, 2.7)
    dpi: int = 300
    marker_sizes: tuple = (2.5, 2.3)
    line_width: float = 0.9
    legend_fontsize: float = 7.0
    grid_alpha: float = 0.15
    subplots_adjust: tuple = (0.09, 0.98, 0.88, 0.23, 0.23)

    def __post_init__(self):
        super().__post_init__()
        require(self.odd_matvec_order in MATVEC_ORDERS, "rmsprop_dynamics:fig01:BadOrder",
                f"odd_matvec_order={self.odd_matvec_order!r}")
        require(self.one_minus_beta in ("runtime", "literal"), "rmsprop_dynamics:fig01:BadOneMinusBeta",
                f"one_minus_beta={self.one_minus_beta!r}")
        require(0 < self.quantile < 1 and self.thin >= 1 and self.radius_rtol >= 0, "rmsprop_dynamics:fig01:BadStatistic",
                f"quantile={self.quantile}, thin={self.thin}, radius_rtol={self.radius_rtol}")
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


def radii(even, h, a, options, matvec_order):
    """Normalized and physical radii of the interleaved orbits (module docstring).

    Inputs
    ------
    even         : (n, m, 6) P-return samples, one orbit per learning rate
    h            : (n,) learning rates
    a            : (3,3) Hessian
    options      : Options (odd-parity constants, thinning, quantile)
    matvec_order : summation order of the odd-parity step

    Outputs
    -------
    dict RADIUS_KEYS -> (n,) float64
    """
    odd = odd_parity_states(even, h, a, beta=options.odd_beta, one_minus_beta=options.odd_one_minus_beta,
                            epsilon=options.odd_epsilon, matvec_order=matvec_order)
    rows = [_orbit_radii(interleave_parities(even[i], odd[i])[::options.thin], rate, options.quantile)
            for i, rate in enumerate(h)]
    return dict(zip(RADIUS_KEYS, np.asarray(rows).T, strict=True))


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


def _run_consecutive(ctx, options, model, spec, h, burn, keep):
    """Draw Figure 1 from one consecutive G window per learning rate."""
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


def run(options=None):
    """Compute the radii, draw Figure 1 and verify it (see module docstring)."""
    options = options or Options()
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options)
    model = load_exact_model(ctx.exact_model_path())
    spec = a_sym_spec(model, options.one_minus_beta)
    h = options.learning_rates(options.quick)
    last_return, window = ((options.quick_last_return, options.quick_window) if options.quick
                           else (options.last_return, options.window))

    if options.version == "paper":
        return _run_consecutive(ctx, options, model, spec, h, 2 * (last_return - window), 2 * window)

    trajectory = TrajectoryWindowOptions(checkpoints=(last_return,), window=window, stride=1, beta=spec.beta,
                                         one_minus_beta=spec.q, epsilon=spec.epsilon)
    run_result = trajectory_windows(np.tile(np.array(options.start), (len(h), 1)), h, model.a, trajectory,
                                    threads=options.workers)
    even = np.array(run_result.samples[:, 0])
    values = radii(even, h, model.a, options, options.odd_matvec_order)
    x_range, w_range = relative_ranges(h, values, options.range_threshold)
    observations = 2 * window // options.thin
    ctx.save_npz("high_h_scaling.npz", h=h, **values)
    legacy_values = None
    if options.legacy_einsum_check:
        legacy_values = radii(even, h, model.a, options, "einsum_neon")
        ctx.save_npz("high_h_scaling_legacy_einsum.npz", h=h, **legacy_values)
    ctx.save_json("relative_ranges.json", dict(
        h_threshold=options.range_threshold, X_relative_range=x_range, W_relative_range=w_range,
        burn_G=2 * (last_return - window), measure_G=2 * window, observations_per_h=observations,
        odd_matvec_order=options.odd_matvec_order))
    slopes = _plot(ctx, options, h, values)

    ref = ctx.reference()
    cap, legacy, receipt, kernel = ref["caption"], ref["legacy_arrays"], ref["legacy_receipt"], ref["legacy_kernel"]
    published = ref["published_figure"]
    if options.reference_lines:
        line_checks = (
            check_true("reference lines drawn as the caption states", options.reference_lines, cap["source"],
                       mode="config", note="D14: the figure published before 2026-09-30 drew none"),
            check_close("reference line slopes in panel (b) (log-log)", slopes, [1.0, 2.0], cap["source"],
                        atol=1e-12, mode="exact", note="caption: reference lines indicate slopes one and two"))
    else:
        line_checks = (check_equal("reference lines drawn as in the published figure", options.reference_lines,
                                   published["reference_lines"], published["source"],
                                   note=("The caption says reference lines indicate "
                                         "slopes one and two; the published figure draws none")),)
    ctx.check(*line_checks)
    ctx.check(check_equal("radius quantile", options.quantile, cap["quantile"], cap["source"]),
              check_equal("thinning (every n-th G state)", options.thin, cap["observation_stride_G"], cap["source"]),
              check_equal("relative-range threshold h", options.range_threshold, cap["range_threshold_h"],
                          cap["source"]),
              check_equal("trajectory 1-beta = legacy kernel choice", spec.q, kernel["one_minus_beta"],
                          kernel["source"]),
              check_equal("odd-parity 1-beta = legacy literal", options.odd_one_minus_beta,
                          ref["legacy_script"]["odd_one_minus_beta"], ref["legacy_script"]["source"]),
              info("caption statement on reference lines", cap["states_reference_lines"],
                   note="D14: drawn only with reference_lines=True"))
    if not options.quick:
        ctx.check(
            check_equal("number of learning rates", len(h), cap["h_count"], cap["source"]),
            check_equal("smallest h", float(h.min()), cap["h_min"], cap["source"]),
            check_equal("largest h", float(h.max()), cap["h_max"], cap["source"]),
            check_equal("transient (G steps)", 2 * (last_return - window), cap["burn_G"], cap["source"]),
            check_equal("measurement window (G steps)", 2 * window, cap["measure_G"], cap["source"]),
            check_equal("observations per h", observations, cap["observations"], cap["source"]),
            check_bitwise("h grid (content sha256)", sha256_array(h), legacy["h"], legacy["source"]),
            *[check_bitwise(f"{name}, FMA-free (content sha256)", sha256_array(v), legacy[name], legacy["source"],
                            decisive=False, note="decided by the tolerance check below and the legacy-arithmetic tier")
              for name, v in values.items()],
            *[check_close(f"{name}, FMA-free vs legacy", v, ref["legacy_values"][name], ref["legacy_values"]["source"],
                          rtol=options.radius_rtol, mode="tolerance",
                          note="the odd parity differs from the legacy einsum rounding by 1-2 ulp")
              for name, v in values.items()],
            check_rounds_to("X relative range, h >= 1e-4", x_range, cap["printed_X_range"], cap["source"]),
            check_rounds_to("W relative range, h >= 1e-4", w_range, cap["printed_W_range"], cap["source"]),
            check_close("X relative range vs legacy receipt", x_range, receipt["h_ge_1e-4_X_relative_range"],
                        receipt["source"], rtol=options.radius_rtol, mode="tolerance"),
            check_close("W relative range vs legacy receipt", w_range, receipt["h_ge_1e-4_W_relative_range"],
                        receipt["source"], rtol=options.radius_rtol, mode="tolerance"),
            check_true("physical radii grow with h (x and v monotone)",
                       bool(np.all(np.diff(values["physical_x_radius"]) > 0)
                            and np.all(np.diff(values["physical_v_radius"]) > 0)),
                       cap["source"], mode="statistical",
                       note="caption: physical spatial and memory radii scale as h and h^2"))
        if legacy_values is not None:
            ctx.check(*[check_bitwise(f"{name}, legacy einsum rounding (content sha256)", sha256_array(v),
                                      legacy[name], legacy["source"],
                                      note="opt-in legacy-arithmetic tier (decisive)")
                        for name, v in legacy_values.items()])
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
