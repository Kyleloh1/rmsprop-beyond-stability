"""Figure 11: d = 2 bifurcation diagram and a chaotic set coexisting with a period-two orbit (Section 8.3).

Uses A_2 = Q_2(0.84975) diag(0.5, 0.8) Q_2(0.84975)^T (model.matrices.a2_matrix), beta = 0.5, eps = 1e-7.
Panel (a) sweeps rho_k = 0.2 + 29.8 k/2258, h = 2.5e-7 rho (kernels.lowdim.rho_sweep), each from
X_0 = (eps/h) A_2^{-1} (0.3, 0.4), W_0 = (eps/h)(0.2, 0.2), for 10,505,000 G steps; the FTLE averages the
last 10^7 and the cloud keeps the last 160 values of X_1. In panel (b) the purple set starts there at
h = 3.75e-6 (500,000 steps discarded, 20,000 shown); the orange period-two orbit starts at (0.4, -0.4, 0.3, 0.3)
with c = eps/h = 1/37.5, one ulp above 1e-7/3.75e-6 as in the arrays behind the figure. Full runs also compute the d = 2
estimate of Table SM3 (10^7 G steps after the discarded ones) and the d = 1 sweep of the text.
"""

from dataclasses import dataclass, replace

import numpy as np

from rmsprop_dynamics.constants import C_D2_PORTRAIT, C_PERIOD2
from rmsprop_dynamics.diagnostics.long_window_checks import PAPER_MEASURE, check_long_window_arrays, paper_discard, paper_full
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.io.manifest import sha256_array
from rmsprop_dynamics.kernels.lowdim import (RhoSweepOptions, lowdim_initial, period_two_multipliers, record_orbit,
                                         rho_sweep)
from rmsprop_dynamics.kernels.orientation import STATUS_FINITE
from rmsprop_dynamics.model.matrices import A2_THETA, a2_matrix, stability_threshold
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import (check_bitwise, check_bound, check_close, check_equal, check_rounds_to, info)
from rmsprop_dynamics.context import BaseOptions, ScriptContext

SCRIPT_ID = "fig11_d2_coexistence"
TITLE = "Figure 11: d = 2 bifurcation diagram and coexisting chaotic set / period-two orbit"
INPUTS = (
    "inputs/saved/checksums/array_hashes_nonsurvey.json",
)
OUTPUTS = (
    "outputs/fig11_d2_coexistence/data/d1_sweep.npz",
    "outputs/fig11_d2_coexistence/data/d2_portrait.npz",
    "outputs/fig11_d2_coexistence/data/d2_portrait_long.npz",
    "outputs/fig11_d2_coexistence/data/d2_sweep.npz",
    "outputs/fig11_d2_coexistence/data/panel_b.json",
    "outputs/fig11_d2_coexistence/data/period2.npz",
    "outputs/fig11_d2_coexistence/figures/d2_bifurcation_coexistence.pdf",
)
PAPER_FIGURES = {"d2_bifurcation_coexistence.pdf": "Parameter-Survey/d2_bifurcation_coexistence.pdf"}
# Manuscript protocol (Section SM3.4): 505,000 discarded and 10^7 measured G steps per rho value.
_SWEEP = RhoSweepOptions()
PAPER_SWEEP = RhoSweepOptions(steps=paper_discard(_SWEEP.steps - _SWEEP.measure) + PAPER_MEASURE,
                              measure=PAPER_MEASURE)


@dataclass(frozen=True)
class PlotLayout:
    """Page size, axes positions, marker sizes and colours of Figure 11; the defaults give the figure in the paper."""

    page_points: tuple = (470.113, 222.726)  # page size in points (figure size = page/72 inches)
    font_size: float = 9  # STIX
    title_size: float = 10
    tick_size: float = 8
    cloud_axes: tuple = (42.458, 94, 185.1, 112.8)  # panel (a) axes [left, bottom, width, height] in points
    ftle_axes: tuple = (42.458, 31, 185.1, 41.5)  # FTLE strip axes in points
    # panel (b) axes as figure fractions
    portrait_axes: tuple = ((260 + 0.25 * 210.113) / 470.113, 0.14, 0.73 * 210.113 / 470.113, 0.79)
    cloud_marker_size: float = 0.09  # panel (a) cloud
    cloud_alpha: float = 0.4
    portrait_marker_size: float = 0.4  # purple set
    portrait_alpha: float = 0.55
    node_marker_size: float = 26  # orange nodes, white edge
    node_edge_width: float = 0.5
    rho_line_width: float = 1.0  # dashed rho = 1 line
    ftle_line_width: float = 0.7
    zero_line_width: float = 0.7
    rho_ticks: tuple = (5, 10, 15, 20, 25, 30)
    cloud_yticks: tuple = (-0.5, -0.25, 0, 0.25, 0.5)
    rho_limits: tuple = (0.2, 30)
    portrait_limits: tuple = ((-0.69, 0.69), (-0.78, 0.78))
    colors: tuple = (("purple", "#7350A2"), ("orange", "#D55E00"), ("grey", ".4"))


@dataclass(frozen=True)
class Options(BaseOptions):
    """Settings of the d = 2 sweep, the two orbits of panel (b) and the d = 1 sweep; the defaults are the paper's."""
    style: str = "paper"
    design_width_pt: float = 468.0

    theta: float = A2_THETA  # rotation angle of A_2
    beta: float = 0.5  # memory decay
    sweep: RhoSweepOptions = PAPER_SWEEP  # 2,259 rho values, 10,505,000 steps, FTLE over the last 10^7, cloud of 160
    portrait_h: float = 3.75e-6  # learning rate of the purple trajectory (rho = 15)
    portrait_c: float = C_D2_PORTRAIT  # eps/h of the purple trajectory, 1e-7/3.75e-6
    portrait_burn: int = 500_000  # discarded steps
    portrait_record: int = 100_000  # recorded steps after the burn-in, as in the arrays behind panel (b)
    display: int = 20_000  # displayed steps; lambda-hat averages these
    period2_start: tuple = (0.4, -0.4, 0.3, 0.3)  # orange start
    period2_c: float = C_PERIOD2  # eps/h of the orange run (1/37.5)
    period2_steps: int = 520_000  # total steps of the orange run
    tangent_value: float = 0.5  # initial tangent entries of both panel (b) runs
    table_measure: int = PAPER_MEASURE  # G steps of the Table SM3 d = 2 estimate after portrait_burn (full runs only)
    d1_sweep: bool = True  # also run the d = 1 sweep of the text
    d1_beta: float = 0.98  # memory decay of the d = 1 sweep
    d1_matrix: float = 0.8  # the 1 x 1 Hessian of the d = 1 sweep
    quick_count: int = 120  # quick mode: number of rho values
    quick_steps: int = 30_000  # quick mode: G steps per rho value
    quick_measure: int = 5_000  # quick mode: steps averaged for the FTLE
    quick_portrait_burn: int = 40_000  # quick mode: discarded steps of the purple run
    quick_period2_steps: int = 30_000  # quick mode: total steps of the orange run
    layout: PlotLayout = PlotLayout()

    def __post_init__(self):
        """Check the lengths of the recorded orbits, the shape of the orange start and the table window."""
        super().__post_init__()
        require(2 <= self.display <= self.portrait_record, "rmsprop_dynamics:fig11:BadDisplay",
                "need 2 <= display <= portrait_record")
        require(self.period2_steps > self.display and self.quick_period2_steps > self.display,
                "rmsprop_dynamics:fig11:BadPeriodTwoSteps", "the period-two run must be longer than the display")
        require(len(self.period2_start) == 4, "rmsprop_dynamics:fig11:WrongShape", "period2_start has 4 entries")
        require(self.table_measure >= 10 and self.table_measure % 10 == 0, "rmsprop_dynamics:fig11:BadTableMeasure",
                "table_measure must be a positive multiple of 10 (ten blocks)")


def run(options=None):
    """Compute the d = 2 sweep and the orbits of panel (b), draw Figure 11 and run the checks.

    The purple orbit gives the FTLE over the displayed window and the orange one a period-two orbit,
    whose recurrence error and Floquet radius (the largest modulus of its multipliers) are checked.
    A full run also computes the d = 2 estimate of Table SM3 and the d = 1 sweep. Exponents are per
    step of G.
    """
    options = options or Options()
    ctx = ScriptContext(__file__, SCRIPT_ID, options, INPUTS, OUTPUTS)
    reference = ctx.reference()
    printed = reference["printed"]
    tol = reference["tolerances"]
    a = a2_matrix(options.theta)

    sweep_options = options.sweep
    portrait_burn, portrait_record, period2_steps = options.portrait_burn, options.portrait_record, options.period2_steps
    if options.quick:
        sweep_options = replace(sweep_options, count=options.quick_count, steps=options.quick_steps,
                                measure=options.quick_measure)
        portrait_burn, portrait_record = options.quick_portrait_burn, options.display
        period2_steps = options.quick_period2_steps
    sweep = rho_sweep(a, options.beta, sweep_options, options.workers)
    ctx.save_npz("d2_sweep.npz", rho=sweep.rho, h=sweep.h, lle=sweep.lle, cloud=sweep.cloud)

    start = lowdim_initial(a, options.portrait_h, sweep_options.epsilon, sweep_options.x_rhs, sweep_options.w_start)
    portrait = record_orbit(a, start, options.beta, options.portrait_c, portrait_burn + portrait_record, portrait_burn,
                            options.tangent_value)
    ctx.save_npz("d2_portrait.npz", step=portrait.step, states=portrait.states, log_growth=portrait.log_growth)
    period_two = record_orbit(a, np.array(options.period2_start), options.beta, options.period2_c, period2_steps,
                              period2_steps - options.display, options.tangent_value)
    ctx.save_npz("period2.npz", step=period_two.step, states=period_two.states, log_growth=period_two.log_growth)

    shown = portrait.states[:options.display]
    lambda_hat = float(np.mean(portrait.log_growth[:options.display]))
    nodes = period_two.states[-2:]
    recurrence = float(np.abs(period_two.states[2:] - period_two.states[:-2]).max())
    radius = float(np.abs(period_two_multipliers(nodes[0], a, options.beta, options.period2_c)[0]))
    record = dict(h=options.portrait_h, beta=options.beta, epsilon=sweep_options.epsilon, A=a.tolist(),
                  chaos_initial_X=start[:2].tolist(), chaos_initial_W=start[2:].tolist(),
                  period2_initial_X=list(options.period2_start[:2]), period2_initial_W=list(options.period2_start[2:]),
                  burn_G=portrait_burn, displayed_consecutive_steps=options.display,
                  step_range=[portrait_burn + 1, portrait_burn + options.display], period2_nodes=nodes.tolist(),
                  period2_recurrence_error=recurrence, period2_Floquet_radius=radius,
                  chaos_display_window_FTLE=lambda_hat, chaos_full_record_FTLE=float(np.mean(portrait.log_growth)),
                  time_unit="G step")
    ctx.save_json("panel_b.json", record)
    ctx.note(lambda_hat=lambda_hat, period2_floquet_radius=radius, period2_nodes=nodes.tolist())

    src = printed["source"]
    ctx.check(check_equal("rho count", options.sweep.count, printed["rho_count"], src),
              check_close("rho range", [options.sweep.rho()[0], options.sweep.rho()[-1]], printed["rho_range"], src,
                          atol=tol["rho_range_abs"], mode="config"),
              check_rounds_to("Delta rho", options.sweep.rho_span / (options.sweep.count - 1), printed["delta_rho"], src),
              check_equal("h_* used by the sweep", options.sweep.h_star, printed["h_star"], src),
              check_close("h_* vs 2 eps / lambda_max(A_2)", options.sweep.h_star,
                          stability_threshold(a, options.sweep.epsilon), src, rtol=tol["h_star_rel"], mode="exact"),
              check_close("lambda_max(A_2)", float(np.linalg.eigvalsh(a)[-1]), printed["lambda_max"], src,
                          rtol=tol["lambda_max_rel"], mode="exact"),
              check_equal("beta", options.beta, printed["beta"], src),
              check_equal("theta", options.theta, printed["theta"], src),
              check_equal("cloud values per rho", options.sweep.cloud, printed["cloud_values"], src),
              check_equal("burn / displayed steps (panel b)", [options.portrait_burn, options.display],
                          [printed["burn_G"], printed["display_G"]], src),
              check_close("panel (b) rho = h / h_*", options.portrait_h / options.sweep.h_star, printed["rho_panel_b"],
                          src, rtol=tol["rho_panel_rel"], mode="config"),
              check_equal("panel (b) h", options.portrait_h, printed["h_panel_b"], src),
              check_equal("orange start", list(options.period2_start), printed["period2_start"], src))
    for i in range(2):
        for j in range(2):
            ctx.check(check_rounds_to(f"A_2[{i},{j}]", a[i, j], printed["A2"][i][j], src))
    purple = reference["purple_start"]
    ctx.check(check_close("purple start X_0 = A_2^-1 (0.3,0.4)/37.5", start[:2], purple["X0"], purple["source"],
                          atol=tol["start_abs"], note=tol["source"]),
              check_close("purple start W_0 = (0.2,0.2)/37.5", start[2:], purple["W0"], purple["source"],
                          atol=tol["start_abs"], note=tol["source"]))
    # The period-two orbit is attracting, so these are non-chaotic checks (also in quick mode).
    orbit_src = reference["period_two"]["source"]
    ctx.check(check_bound("period-two recurrence max |Z_k+2 - Z_k| over the displayed window", recurrence, orbit_src,
                          upper=tol["period2_recurrence_max"]),
              check_bound("period-two Floquet radius < 1 (numerically stable)", radius, orbit_src, upper=1.0))
    nonfinite = int(np.count_nonzero(sweep.status != STATUS_FINITE))
    ctx.note(d2_nonfinite_ftle=nonfinite)
    if paper_full(options):
        _table_estimate(ctx, options, reference, a, start)
    if not options.quick:
        _full_checks(ctx, options, reference, sweep_options, sweep, portrait)
    else:
        ctx.check(info("quick lambda-hat (shortened burn-in, not compared)", lambda_hat),
                  info("quick d2 sweep samples with a non-finite FTLE", nonfinite))
    _plot(ctx, options, sweep, shown, nodes)
    return ctx.finish(dict(family="A_2 = Q(theta) diag(0.5, 0.8) Q(theta)^T, d = 2 (not A)",
                           a_hex=[[float(v).hex() for v in row] for row in a], beta_hex=float(options.beta).hex(),
                           portrait_c_hex=float(options.portrait_c).hex(), period2_c_hex=float(options.period2_c).hex(),
                           epsilon_hex=float(sweep_options.epsilon).hex()))


def _full_checks(ctx, options, reference, sweep_options, sweep, portrait):
    """Run the checks of a full run: the arrays of the sweep and of panel (b) against their saved hashes, and d = 1.

    If ``options.d1_sweep``, also runs the d = 1 sweep, saves it and checks that its largest FTLE is negative.
    """
    printed = reference["printed"]
    d2 = reference["d2_sweep"]
    ctx.check(check_equal("d2 sweep table shape (rows, rho + h + FTLE + cloud)",
                          [int(sweep.rho.size), 3 + int(sweep.cloud.shape[1])],
                          [printed["rho_count"], 3 + printed["cloud_values"]], printed["source"], mode="exact"),
              check_bitwise("d2 sweep rho (content sha256)", sha256_array(sweep.rho), d2["rho_sha256"], d2["source"]),
              check_bitwise("d2 sweep h (content sha256)", sha256_array(sweep.h), d2["h_sha256"], d2["source"]))
    window = reference["paper_sweep"]
    ctx.check(check_equal("d2 sweep G steps per rho / measured steps", [sweep_options.steps, sweep_options.measure],
                          [window["steps_G"], window["measure_G"]], window["source"]),
              info("largest finite d2 FTLE (manuscript window)", float(np.nanmax(sweep.lle))))
    check_long_window_arrays(ctx, "d2_sweep.npz", "d2_portrait.npz", "period2.npz")
    pb = reference["portrait"]
    ctx.check(check_bitwise("portrait states (content sha256)", sha256_array(portrait.states), pb["states_sha256"],
                            pb["source"]),
              check_bitwise("portrait log growth (content sha256)", sha256_array(portrait.log_growth),
                            pb["log_growth_sha256"], pb["source"]))
    if options.d1_sweep:
        d1 = rho_sweep(np.array([[options.d1_matrix]]), options.d1_beta, sweep_options, options.workers)
        ctx.save_npz("d1_sweep.npz", rho=d1.rho, h=d1.h, lle=d1.lle, cloud=d1.cloud)
        check_long_window_arrays(ctx, "d1_sweep.npz")
        ctx.check(check_bound("d1: largest FTLE < 0 (origin or period two only)", float(d1.lle.max()),
                              "Section 8.3 (d = 1 statement)", upper=0.0,
                              note="finite-window FTLE; no stability proof"))
        ctx.note(d1_max_ftle=float(d1.lle.max()))


def _table_estimate(ctx, options, reference, a, start):
    """Compute and check the d = 2 entry of Table SM3, the leading FTLE per step of G at h = 3.75e-6.

    It is the mean logarithmic growth of the tangent vector over ``table_measure`` steps after
    ``portrait_burn`` discarded ones, along the orbit from ``start``, the start of the purple orbit. Saves the estimate
    with its ten block means.
    """
    total = options.portrait_burn + options.table_measure
    orbit = record_orbit(a, start, options.beta, options.portrait_c, total, options.portrait_burn,
                         options.tangent_value)
    ftle = float(np.mean(orbit.log_growth))
    blocks = orbit.log_growth.reshape(10, -1).mean(1)
    ctx.save_npz("d2_portrait_long.npz", start=start, burn_G=np.int64(options.portrait_burn),
                 measure_G=np.int64(options.table_measure), ftle=np.float64(ftle), block_means=blocks,
                 final_state=orbit.states[-1])
    check_long_window_arrays(ctx, "d2_portrait_long.npz")
    window = reference["paper_sweep"]
    ctx.check(check_equal("Table SM3 d=2: discarded / measured G steps", [options.portrait_burn, options.table_measure],
                          [window["table_burn_G"], window["table_measure_G"]], window["table_source"]),
              check_rounds_to("Table SM3 d=2 leading FTLE (per G)", ftle, window["table_ftle"], window["table_source"]),
              info("Table SM3 d=2 block means (10 blocks, per G): min, max", [float(blocks.min()), float(blocks.max())]))
    ctx.note(table_d2_ftle=ftle)


def _plot(ctx, options, sweep, shown, nodes):
    """Draw Figure 11: the bifurcation cloud and FTLE strip of panel (a), and the orbits of panel (b).

    ``shown`` holds the displayed states of the purple orbit and ``nodes`` the two states of the
    period-two orbit.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    layout = options.layout
    colors = dict(layout.colors)
    apply_style("stix", options.style, **{"font.size": layout.font_size, "axes.spines.top": False,
                                          "axes.spines.right": False})
    w, h = layout.page_points
    fig = plt.figure(figsize=(w / 72, h / 72))
    x0, y0, width, height = layout.cloud_axes
    a = fig.add_axes([x0 / w, y0 / h, width / w, height / h])
    a.scatter(np.repeat(sweep.rho, sweep.cloud.shape[1]), sweep.cloud.ravel(), s=layout.cloud_marker_size,
              c=colors["purple"], alpha=layout.cloud_alpha, linewidths=0, rasterized=True)
    a.axvline(1, c=colors["grey"], ls="--", lw=layout.rho_line_width)
    a.set_ylabel("$X_1$")
    a.set_title(r"(a) $d=2,\ \beta=%s$" % f"{options.beta:g}", loc="left", fontsize=layout.title_size)
    a.set_xlim(*layout.rho_limits)
    a.set_xticks(list(layout.rho_ticks))
    a.tick_params(labelsize=layout.tick_size, pad=2)
    a.set_yticks(list(layout.cloud_yticks))
    x0, y0, width, height = layout.ftle_axes
    b = fig.add_axes([x0 / w, y0 / h, width / w, height / h])
    b.plot(sweep.rho, sweep.lle, c=colors["purple"], lw=layout.ftle_line_width)  # NaN FTLEs leave gaps, as in the paper
    b.axhline(0, c=colors["grey"], lw=layout.zero_line_width)
    b.set_ylabel(r"$\widehat\lambda_1$")
    b.set_xlabel(r"$\rho=h/h_*$", labelpad=3)
    b.yaxis.set_major_locator(MaxNLocator(3))
    b.set_xlim(*layout.rho_limits)
    b.set_xticks(list(layout.rho_ticks))
    b.tick_params(labelsize=layout.tick_size)
    ax = fig.add_axes(list(layout.portrait_axes))
    ax.scatter(shown[:, 0], shown[:, 1], s=layout.portrait_marker_size, color=colors["purple"],
               alpha=layout.portrait_alpha, linewidths=0, rasterized=True)
    ax.scatter(nodes[:, 0], nodes[:, 1], s=layout.node_marker_size, c=colors["orange"], edgecolors="white",
               linewidths=layout.node_edge_width, zorder=5)
    ax.set(xlabel="$X_1$", ylabel="$X_2$", xlim=layout.portrait_limits[0], ylim=layout.portrait_limits[1])
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(r"(b) $\rho=%s$" % f"{options.portrait_h / options.sweep.h_star:g}", loc="left",
                 fontsize=layout.title_size)
    ctx.save_figure(fig, "d2_bifurcation_coexistence.pdf")
