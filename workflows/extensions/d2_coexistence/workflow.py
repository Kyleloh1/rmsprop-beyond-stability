"""Figure 11: d = 2 bifurcation diagram and a chaotic set coexisting with a period-two orbit (Section 8.3).

Paper
-----
main.tex, Section 8.3, label ``fig:low-dimensional-bifurcation-clouds``, asset
``Parameter-Survey/d2_bifurcation_coexistence.pdf``. The text prints A_2,
h_* = 2.5e-7, 2,259 values of rho in [0.2, 30] and Delta rho ~ 0.01320;
Section SM3.4 gives the sampling and Table SM3 the leading FTLE 4.912e-2 per
G step of the purple trajectory. The 2026-09-30 caption, which the default
options follow, printed lambda-hat_1 = 0.04824 per step over the displayed
window.

Computation
-----------
A_2 = Q(0.84975) diag(0.5, 0.8) Q(0.84975)^T in the legacy literal form
(``model.matrices.a2_matrix``; a separately specified matrix, not A_sym),
beta = 0.5, eps = 1e-7.

(a) ``kernels.lowdim.rho_sweep``: rho_k = 0.2 + 29.8 k/2258, h = 2.5e-7 rho,
    X_0 = (eps/h) A_2^{-1} (0.3, 0.4), W_0 = (eps/h)(0.2, 0.2), 525,000 G
    steps; the FTLE averages the final 20,000 steps and the cloud keeps the
    final 160 values of X_1.
(b) purple: the same start at h = 3.75e-6 (c = eps/h = 1e-7/3.75e-6),
    500,000 discarded and 20,000 displayed steps (the legacy run recorded
    100,000); lambda-hat_1 is the mean tangent log growth over the displayed
    steps. Orange: start (0.4, -0.4, 0.3, 0.3) with c = 1/37.5 (one ulp
    larger than 1e-7/3.75e-6, as in the legacy period2.cpp), 520,000 steps;
    the last two states are the period-two nodes P_1, P_2. The Floquet
    radius is the spectral radius of DP(P_1) = DG(P_2) DG(P_1)
    (``kernels.lowdim.period_two_multipliers``).
(d = 1 text claim) ``rho_sweep`` with A = [[0.8]], beta = 0.98 (option ``d1_sweep``).

Manuscript protocol (version ``paper``)
---------------------------------------
The SIADS revision of 2026-11-23 (Section SM3.4, Table SM3) computes
10,505,000 G steps per rho value, measures the FTLE over the last 10^7 and
plots the last 160 X_1 values (``PAPER_SWEEP``; the d = 1 sweep uses the same
window). Panel (b) is unchanged. In full manuscript runs the Table SM3 d = 2
estimate is the mean tangent log growth over the 10^7 G steps after the
500,000 discarded steps of the purple start (``table_measure``), saved to
data/d2_portrait_long.npz and read by ``individual_lyapunov_table``. The
arrays are checked bit for bit against the saved 10^7-iteration runs
(``diagnostics.long_window_checks``; lyapunov_10m_2026-11-23 phase1.d2() and
phase1.d2_portrait_task()).

Inputs
------
None (A_2 is generated; A_sym is not used).

Outputs
-------
data/d2_sweep.npz, data/d1_sweep.npz     rho, h, lle, cloud (legacy d2_xw.csv / d1_xw.csv)
data/d2_portrait.npz                      step, states (X1,X2,W1,W2), log_growth
data/period2.npz                          step, states, log_growth
data/d2_portrait_long.npz                 Table SM3 estimate: start, burn_G, measure_G, ftle,
                                          block_means (10 blocks), final_state (full paper runs)
data/audit.json                           the legacy audit.json fields
figures/d2_bifurcation_coexistence.pdf

Legacy source
-------------
a_current_draft_paper/reports/advisor_revision_2026-09-05/low_dimensional_xw.cpp,
reports/figure14_coexistence_2026-09-12/period2.cpp and figure.py, and the
final layout of reports/figure14_labels_2026-09-13/revise.py.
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
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext

WORKFLOW_ID = "d2_coexistence"
TITLE = "Figure 11: d = 2 bifurcation diagram and coexisting chaotic set / period-two orbit"
REQUIRES = ()
PAPER_FIGURES = {"d2_bifurcation_coexistence.pdf": "Parameter-Survey/d2_bifurcation_coexistence.pdf"}
# Options of the submitted manuscript's version (``reproduce.py run``).
# design_width_pt is the printed width the figure was laid out for; see plotting.paper.
PAPER_OPTIONS = dict(style="paper", design_width_pt=468.0)
# Manuscript protocol (Section SM3.4): 505,000 discarded and 10^7 measured G steps per rho value.
_SWEEP = RhoSweepOptions()
PAPER_SWEEP = RhoSweepOptions(steps=paper_discard(_SWEEP.steps - _SWEEP.measure) + PAPER_MEASURE,
                              measure=PAPER_MEASURE)
PAPER_OPTIONS["sweep"] = PAPER_SWEEP


@dataclass(frozen=True)
class PlotLayout:
    """Plot geometry of Figure 11 (defaults = reports/figure14_labels_2026-09-13/revise.py).

    Fields
    ------
    page_points          page size (470.113, 222.726) in points (figure size = page/72 inches)
    font_size            9 (STIX); panel titles 10; tick labels 8
    title_size, tick_size
    cloud_axes           panel (a) axes [left, bottom, width, height] in points (42.458, 94, 185.1, 112.8)
    ftle_axes            FTLE strip axes in points (42.458, 31, 185.1, 41.5)
    portrait_axes        panel (b) axes as figure fractions ((260 + 0.25 x 210.113)/W, 0.14, 0.73 x 210.113/W, 0.79)
    cloud_marker_size, cloud_alpha          0.09, 0.4 (panel (a) cloud)
    portrait_marker_size, portrait_alpha    0.4, 0.55 (purple set)
    node_marker_size, node_edge_width       26, 0.5 (orange nodes, white edge)
    rho_line_width        1 (dashed rho = 1 line); ftle_line_width 0.7; zero_line_width 0.7
    rho_ticks             (5, 10, 15, 20, 25, 30);  cloud_yticks (-0.5, -0.25, 0, 0.25, 0.5)
    rho_limits            (0.2, 30)
    portrait_limits       X1 (-0.69, 0.69), X2 (-0.78, 0.78)
    colors                purple '#7350A2', orange '#D55E00', grey '.4'
    """

    page_points: tuple = (470.113, 222.726)
    font_size: float = 9
    title_size: float = 10
    tick_size: float = 8
    cloud_axes: tuple = (42.458, 94, 185.1, 112.8)
    ftle_axes: tuple = (42.458, 31, 185.1, 41.5)
    portrait_axes: tuple = ((260 + 0.25 * 210.113) / 470.113, 0.14, 0.73 * 210.113 / 470.113, 0.79)
    cloud_marker_size: float = 0.09
    cloud_alpha: float = 0.4
    portrait_marker_size: float = 0.4
    portrait_alpha: float = 0.55
    node_marker_size: float = 26
    node_edge_width: float = 0.5
    rho_line_width: float = 1.0
    ftle_line_width: float = 0.7
    zero_line_width: float = 0.7
    rho_ticks: tuple = (5, 10, 15, 20, 25, 30)
    cloud_yticks: tuple = (-0.5, -0.25, 0, 0.25, 0.5)
    rho_limits: tuple = (0.2, 30)
    portrait_limits: tuple = ((-0.69, 0.69), (-0.78, 0.78))
    colors: tuple = (("purple", "#7350A2"), ("orange", "#D55E00"), ("grey", ".4"))


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the Figure 11 workflow (defaults = legacy values).

    Fields
    ------
    theta              rotation angle of A_2 (0.84975)
    beta               memory decay (0.5)
    sweep              RhoSweepOptions (2,259 rho values, 525,000 steps, FTLE over 20,000, 160 cloud values)
    portrait_h         learning rate of the purple trajectory (3.75e-6, rho = 15)
    portrait_c         eps/h used for the purple trajectory (C_D2_PORTRAIT = 1e-7/3.75e-6)
    portrait_burn      discarded steps (500,000)
    portrait_record    recorded steps after the burn-in (100,000, as the legacy CSV)
    display            displayed steps (20,000); lambda-hat averages these
    period2_start      orange start (0.4, -0.4, 0.3, 0.3)
    period2_c          eps/h used by period2.cpp (C_PERIOD2 = 1/37.5)
    period2_steps      total steps of the orange run (520,000)
    tangent_value      initial tangent entries of both panel-(b) runs (0.5)
    table_measure      measured G steps of the Table SM3 d = 2 estimate after portrait_burn
                       (10^7; computed in full manuscript runs only)
    d1_sweep           also run the d = 1 sweep (A = [[0.8]], beta = 0.98) for the text claim (True)
    d1_beta            memory decay of the d = 1 sweep (0.98)
    d1_matrix          the 1x1 Hessian of the d = 1 sweep (0.8)
    quick_count        quick mode: number of rho values (120)
    quick_steps        quick mode: G steps per rho value (30,000)
    quick_measure      quick mode: steps averaged for the FTLE (5,000)
    quick_portrait_burn  quick mode: discarded steps of the purple run (40,000)
    quick_period2_steps  quick mode: total steps of the orange run (30,000)
    layout             PlotLayout (published geometry)
    """

    theta: float = A2_THETA
    beta: float = 0.5
    sweep: RhoSweepOptions = RhoSweepOptions()
    portrait_h: float = 3.75e-6
    portrait_c: float = C_D2_PORTRAIT
    portrait_burn: int = 500_000
    portrait_record: int = 100_000
    display: int = 20_000
    period2_start: tuple = (0.4, -0.4, 0.3, 0.3)
    period2_c: float = C_PERIOD2
    period2_steps: int = 520_000
    tangent_value: float = 0.5
    table_measure: int = PAPER_MEASURE
    d1_sweep: bool = True
    d1_beta: float = 0.98
    d1_matrix: float = 0.8
    quick_count: int = 120
    quick_steps: int = 30_000
    quick_measure: int = 5_000
    quick_portrait_burn: int = 40_000
    quick_period2_steps: int = 30_000
    layout: PlotLayout = PlotLayout()

    def __post_init__(self):
        super().__post_init__()
        require(2 <= self.display <= self.portrait_record, "rmsprop_dynamics:fig11:BadDisplay",
                "need 2 <= display <= portrait_record")
        require(self.period2_steps > self.display and self.quick_period2_steps > self.display,
                "rmsprop_dynamics:fig11:BadPeriodTwoSteps", "the period-two run must be longer than the display")
        require(len(self.period2_start) == 4, "rmsprop_dynamics:fig11:WrongShape", "period2_start has 4 entries")
        require(self.table_measure >= 10 and self.table_measure % 10 == 0, "rmsprop_dynamics:fig11:BadTableMeasure",
                "table_measure must be a positive multiple of 10 (ten blocks)")


def run(options=None):
    """Compute the sweep and panel (b), draw Figure 11 and verify (see module docstring)."""
    options = options or Options()
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options)
    reference = ctx.reference()
    printed = reference["printed"]
    tol = reference["tolerances"]
    audit = reference["legacy_audit"]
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
                  evidence="REPRODUCIBLE_FLOATING_POINT", time_unit="G step")
    ctx.save_json("audit.json", record)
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
    ctx.check(check_close("purple start X_0 = A_2^-1 (0.3,0.4)/37.5", start[:2], audit["chaos_initial_X"],
                          audit["source"], atol=tol["start_abs"], note=tol["source"]),
              check_close("purple start W_0 = (0.2,0.2)/37.5", start[2:], audit["chaos_initial_W"], audit["source"],
                          atol=tol["start_abs"], note=tol["source"]))
    # The period-two orbit is attracting, so these are non-chaotic checks (also in quick mode).
    legacy_nodes = np.array([[float.fromhex(v) for v in row] for row in
                             reference["legacy_period2"]["last_two_states_hex"]])
    ctx.check(check_close("period-two nodes P_1, P_2 (final two states)", nodes, legacy_nodes,
                          reference["legacy_period2"]["source"], atol=tol["period2_nodes_abs"], note=tol["source"]),
              check_bound("period-two recurrence max |Z_k+2 - Z_k| over the displayed window", recurrence,
                          reference["legacy_period2"]["source"], upper=tol["period2_recurrence_max"]),
              check_close("period-two Floquet radius", radius, audit["period2_Floquet_radius"], audit["source"],
                          atol=tol["floquet_radius_abs"], note=tol["source"]),
              check_bound("period-two Floquet radius < 1 (numerically stable)", radius, audit["source"], upper=1.0))
    nonfinite = int(np.count_nonzero(sweep.status != STATUS_FINITE))
    ctx.note(d2_nonfinite_ftle=nonfinite)
    if paper_full(options):
        _table_estimate(ctx, options, reference, a, start)
    if not options.quick:
        _full_checks(ctx, options, reference, sweep_options, sweep, portrait, shown, period_two, lambda_hat, record)
    else:
        ctx.check(info("quick lambda-hat (shortened burn-in, not compared)", lambda_hat),
                  info("quick d2 sweep samples with a non-finite FTLE", nonfinite))
    _plot(ctx, options, sweep, shown, nodes)
    return ctx.finish(dict(family="A_2 = Q(theta) diag(0.5, 0.8) Q(theta)^T, d = 2 (not A_sym)",
                           a_hex=[[float(v).hex() for v in row] for row in a], beta_hex=float(options.beta).hex(),
                           portrait_c_hex=float(options.portrait_c).hex(), period2_c_hex=float(options.period2_c).hex(),
                           epsilon_hex=float(sweep_options.epsilon).hex()))


def _full_checks(ctx, options, reference, sweep_options, sweep, portrait, shown, period_two, lambda_hat, record):
    """Bitwise checks of the sweeps and panel (b), printed lambda-hat, d = 1 statement."""
    printed = reference["printed"]
    tol = reference["tolerances"]
    audit = reference["legacy_audit"]
    d2 = reference["legacy_d2_sweep"]
    bad = sweep.status != STATUS_FINITE
    bad_rho = [float(sweep.rho[bad].min()), float(sweep.rho[bad].max())] if bad.any() else []
    ctx.check(check_equal("d2 sweep table shape (rows, rho + h + FTLE + cloud)",
                          [int(sweep.rho.size), 3 + int(sweep.cloud.shape[1])], d2["shape"], d2["source"],
                          mode="exact"))
    paper = options.version == "paper"
    ctx.check(check_equal("d2 sweep samples with a non-finite FTLE", int(bad.sum()), d2["nonfinite_lle"],
                          d2["source"], mode="exact",
                          note="origin orbits whose memory underflows to exact zero inside the measured window "
                               "give NaN (legacy too); the published FTLE strip has a gap there"),
              check_equal("rho range of the non-finite FTLEs", bad_rho, d2["nonfinite_lle_rho"], d2["source"],
                          mode="exact"),
              check_equal("non-finite X_1 cloud values", int(np.count_nonzero(~np.isfinite(sweep.cloud))),
                          d2["nonfinite_cloud"], d2["source"], mode="exact"),
              check_bitwise("d2 sweep rho (content sha256)", sha256_array(sweep.rho), d2["rho_sha256"], d2["source"]),
              check_bitwise("d2 sweep h (content sha256)", sha256_array(sweep.h), d2["h_sha256"], d2["source"]))
    if paper:
        window = reference["paper_sweep"]
        ctx.check(check_equal("d2 sweep G steps per rho / measured steps", [sweep_options.steps, sweep_options.measure],
                              [window["steps_G"], window["measure_G"]], window["source"]),
                  info("largest finite d2 FTLE (manuscript window)", float(np.nanmax(sweep.lle))))
        check_long_window_arrays(ctx, "d2_sweep.npz", "d2_portrait.npz", "period2.npz")
    else:
        ctx.check(check_bound("largest finite d2 FTLE", float(np.nanmax(sweep.lle)), d2["source"],
                              lower=d2["lle_max_finite"], upper=d2["lle_max_finite"], mode="exact"),
                  check_bitwise("d2 sweep FTLE (content sha256)", sha256_array(sweep.lle), d2["lle_sha256"],
                                d2["source"]),
                  check_bitwise("d2 sweep X_1 cloud (content sha256)", sha256_array(sweep.cloud), d2["cloud_sha256"],
                                d2["source"]))
    lp = reference["legacy_portrait"]
    ctx.check(check_equal("portrait recorded steps", [int(portrait.step[0]), int(portrait.step[-1])],
                          [lp["step_first"], lp["step_last"]], lp["source"], mode="exact"),
              check_bitwise("portrait states (content sha256)", sha256_array(portrait.states), lp["states_sha256"],
                            lp["source"]),
              check_bitwise("portrait log growth (content sha256)", sha256_array(portrait.log_growth),
                            lp["log_growth_sha256"], lp["source"]),
              check_bitwise("displayed 20,000 states (content sha256)", sha256_array(shown),
                            lp["display_states_sha256"], lp["source"]),
              check_rounds_to("lambda-hat_1 over the displayed window", lambda_hat, printed["lambda_hat"],
                              printed["source"]),
              check_close("lambda-hat_1 vs legacy audit", lambda_hat, audit["chaos_display_window_FTLE"],
                          audit["source"], atol=tol["lambda_hat_abs"],
                          note="the averaged log growths are bitwise equal (checked above); the audit summed them "
                               "in another order"),
              check_close("FTLE over the 100,000 recorded steps vs legacy audit", record["chaos_full_record_FTLE"],
                          audit["chaos_100000_step_FTLE"], audit["source"], atol=tol["lambda_hat_abs"],
                          note="same log growths as the bitwise-checked portrait"))
    ctx.check(check_bitwise("period-two states (content sha256)", sha256_array(period_two.states),
                            reference["legacy_period2"]["states_sha256"], reference["legacy_period2"]["source"],
                            decisive=False, note="legacy period2 binary contains FMA; the node tolerance check decides"))
    if options.d1_sweep:
        d1 = rho_sweep(np.array([[options.d1_matrix]]), options.d1_beta, sweep_options, options.workers)
        ctx.save_npz("d1_sweep.npz", rho=d1.rho, h=d1.h, lle=d1.lle, cloud=d1.cloud)
        ref1 = reference["legacy_d1_sweep"]
        if paper:
            check_long_window_arrays(ctx, "d1_sweep.npz")
        else:
            ctx.check(check_bitwise("d1 sweep FTLE (content sha256)", sha256_array(d1.lle), ref1["lle_sha256"],
                                    ref1["source"]),
                      check_bitwise("d1 sweep X_1 cloud (content sha256)", sha256_array(d1.cloud),
                                    ref1["cloud_sha256"], ref1["source"]))
        ctx.check(check_equal("d1 sweep table shape", [int(d1.rho.size), 3 + int(d1.cloud.shape[1])], ref1["shape"],
                              ref1["source"], mode="exact"),
                  check_equal("d1 sweep samples with a non-finite FTLE",
                              int(np.count_nonzero(d1.status != STATUS_FINITE)), ref1["nonfinite_lle"],
                              ref1["source"], mode="exact"),
                  check_bound("d1: largest FTLE < 0 (origin or period two only)", float(d1.lle.max()),
                              printed["source"] + " (d = 1 statement)", upper=0.0,
                              note="finite-window FTLE; no stability proof"))
        ctx.note(d1_max_ftle=float(d1.lle.max()))


def _table_estimate(ctx, options, reference, a, start):
    """Table SM3 d = 2: mean tangent log growth over table_measure G steps after portrait_burn (purple start)."""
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
    """Draw the final published layout (figure14_labels_2026-09-13/revise.py), STIX fonts."""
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
    b.plot(sweep.rho, sweep.lle, c=colors["purple"], lw=layout.ftle_line_width)  # NaN FTLEs leave gaps, as published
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
