"""Section 7.2 text: the numerical bracket of the C0 secondary normal-rate crossing.

Paper
-----
main.tex, Section 7.2 (``sec:c0-secondary-response``): "Our computations
indicate a secondary Neimark--Sacker bifurcation of C0 near
h_NS = 1.05147235e-6. The mean of the leading pair of normal Lyapunov
exponents changes sign between h = 1.05147230e-6 and h = 1.05147240e-6."
No figure.

Computation
-----------
Two independently corrected C0 centers ("anchors") at each of three exact
binary64 learning rates h = 1.05147225e-6 (probe), 1.05147230e-6 and
1.05147240e-6:

  lower anchor  C0 at h = 1.0514e-6 (shared workflow compute_circles_h1p0514)
  upper anchor  the A_sym C0 center at h = 1.0537e-6 (frozen input)

Each anchor goes through ``circles.quality.solve_and_verify`` at each h
(legacy corrector, tol 2e-11; 384 nodes; FFT check on 4096 points; legacy
gate). Normal rates (``circles.cocycle.normal_rate_trials``):

  lower-anchor trial   phase 0,     spline grid 16384, horizon 131072
  upper-anchor trial   phase 0.713, spline grid 32768, horizon 262144

The rank-two mean (mean of the two leading weighted rates, the log-modulus of
the conjugate normal pair per P return) must have the same sign on both
anchors, be negative at 1.05147230e-6 and positive at 1.05147240e-6. Sign
counts use a zero threshold (the rates are of order 1e-9 per P return), so
they agree with the sign of each rate.

Uniform window (Table SM7 and Section 7.2): each anchor is also measured with the uniform normal-rate
window, 100,000 P returns discarded and 10^6 and 10^7 returns measured, with
the phase and spline grid of its trial (``window_pull``, ``window_horizons``;
chunks of 2^17 returns, ``diagnostics.streamed_normal_rates``). The bracket
signs are then read from those windows. The full manuscript run checks the
centers and every weighted and ordinary rate vector of the windows bit for
bit against the saved 10^7-iteration runs (``diagnostics.long_window_checks``;
lyapunov_uniform_10m_2026-11-24 phase2.c0() with PULL = 100000). The trials
with each anchor's original window and the continuation cross-check also run.

Independent checks: two-anchor rotation difference and k-d-tree set distance;
an explicit-map replay of each center at 64 random phases (default_rng(105472
+ i)) by direct Fourier evaluation (``circles.quality.direct_point_defects``),
testing the exchange and return defects; and a continuation cross-check in
which the five A_old C0 records at h = 1.05144, 1.05146, 1.05147, 1.05148,
1.05150 (x 1e-6, stored h) are corrected under A_sym and their rank-two means
(lower-anchor trial) must be negative below the bracket and positive above it.

Inputs
------
Upstream outputs/compute_circles_h1p0514/data/C0.npz;
inputs/frozen/c0_bracket/A_sym_C0_h10537_invariance_seed.npz and C0_1.0514*.npz.

Outputs
-------
data/c0_bracket.json            anchors, gates, rates, replay and cross-check
data/c0_bracket_centers.npz     the six corrected centers (legacy key layout)

Legacy source
-------------
RMSProp-Dynamics/investigations/symmetric_routes_to_chaos_2026-09-27/code/
bracket_asym_c0_secondary_normal_crossing.py and
verify_asym_c0_secondary_normal_crossing.py; report
A_SYM_C0_SECONDARY_NORMAL_CROSSING.md.

Evidence: REPRODUCIBLE_FLOATING_POINT (finite-horizon rates); the sign change
is numerical evidence consistent with a Neimark--Sacker-type normal crossing,
not a validated bifurcation.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial import cKDTree

from rmsprop_dynamics.circles.cocycle import NormalRateOptions, normal_rate_trials
from rmsprop_dynamics.circles.correct import CircleCorrectionOptions
from rmsprop_dynamics.circles.quality import (FFTVerificationOptions, InvarianceGateOptions, QualityOptions,
                                          direct_point_defects, solve_and_verify)
from rmsprop_dynamics.diagnostics.long_window_checks import (PAPER_DISCARD_FLOOR, PAPER_MEASURE, check_long_window_arrays,
                                                    check_long_window_values, row_key)
from rmsprop_dynamics.diagnostics.streamed_normal_rates import CHUNK, streamed_circle_normal_rates
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.io.checkpoints import load_circle_pair
from rmsprop_dynamics.model.spec import a_sym_spec, load_exact_model
from rmsprop_dynamics.verification import check_bound, check_close, check_equal, check_rounds_to, check_true, info
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "text_c0_secondary_bracket"
TITLE = "Section 7.2 text: C0 secondary normal-rate sign bracket [1.05147230, 1.05147240]e-6"
# Files this script reads (saved inputs, and outputs of other scripts) and writes.
INPUTS = (
    "inputs/frozen/c0_bracket/A_sym_C0_h10537_invariance_seed.npz",
    "inputs/frozen/c0_bracket/C0_1.05144000.npz",
    "inputs/frozen/c0_bracket/C0_1.05146000.npz",
    "inputs/frozen/c0_bracket/C0_1.05147000.npz",
    "inputs/frozen/c0_bracket/C0_1.05148000.npz",
    "inputs/frozen/c0_bracket/C0_1.05150000.npz",
    "inputs/frozen/checksums/array_hashes_nonsurvey.json",
    "inputs/frozen/model/exact_model.json",
    "outputs/compute_circles_h1p0514/data/C0.npz",
)
OUTPUTS = (
    "outputs/text_c0_secondary_bracket/data/c0_bracket.json",
    "outputs/text_c0_secondary_bracket/data/c0_bracket_centers.npz",
)
PAPER_FIGURES = {}

H_HEX = ("0x1.1a409f714a58cp-20", "0x1.1a40a052786c0p-20", "0x1.1a40a214d4929p-20")
CONTINUATION_SEEDS = ("c0_bracket/C0_1.05144000.npz", "c0_bracket/C0_1.05146000.npz",
                      "c0_bracket/C0_1.05147000.npz", "c0_bracket/C0_1.05148000.npz",
                      "c0_bracket/C0_1.05150000.npz")


@dataclass(frozen=True)
class QuickSettings:
    """Reduced settings of the quick run.

    Fields
    ------
    lower_trial  (0, 4096, 16384);  upper_trial (0.713, 4096, 16384);  rate_pull 1024;
    continuation  False (the continuation cross-check is skipped)
    window_pull, window_horizons  (1024, (4096, 16384)), used when the uniform windows are on
    """

    lower_trial: tuple = (0.0, 4096, 16384)
    upper_trial: tuple = (0.713, 4096, 16384)
    rate_pull: int = 1024
    continuation: bool = False
    window_pull: int = 1024
    window_horizons: tuple = (4096, 16384)


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the C0 bracket workflow (defaults = the paper's settings: the legacy
    values, with the uniform normal-rate windows of Table SM7 on).

    Fields
    ------
    one_minus_beta      'runtime' (1.0-0.98, the legacy model.py convention) or 'literal'
    h_hex               probe, lower and upper bracket learning rates (hex)
    upper_anchor        frozen A_sym C0 center at h = 1.0537e-6
    correction          CircleCorrectionOptions (legacy tol 2e-11, 18 iterations)
    quality             QualityOptions (m = max(2048, 4M))
    verification        FFTVerificationOptions (m = 4096 for 384 nodes, as the legacy script)
    gate                InvarianceGateOptions (legacy)
    lower_trial         (phase, grid, horizon) of the lower-anchor rates (0, 16384, 131072)
    upper_trial         (phase, grid, horizon) of the upper-anchor rates (0.713, 32768, 262144)
    rate_pull, rate_frame_seed   (8192, 2)
    sign_threshold      |rate| counted as a sign, per P return (0: strict sign)
    window_pull, window_horizons   uniform normal-rate windows measured on both anchors with the phase
                        and grid of their trials ((100,000, (10^6, 10^7)), the manuscript's
                        windows; (0, ()) turns them off)
    window_chunk        returns per chunk of those windows (2^17; part of the summation order)
    replay_phases       direct replay phases per center (64)
    replay_seed         base seed of the replay phases (105472; + h index)
    replay_bound        bound on the replay defects (1e-10, legacy assertion)
    legacy_rate_atol    rank-two means vs the legacy receipt (1e-13)
    legacy_rho_atol     rho_P vs the legacy receipt (1e-14)
    rotation_difference_bound   two-anchor rho_P difference bound (1e-12)
    set_distance_rtol   two-anchor set distance vs the legacy receipt (1e-6)
    return_defect_bound independent return defects of both anchors (1e-14; report: below 3.89e-15)
    continuation_seeds  A_old C0 records near the crossing (stored h)
    quick_settings      QuickSettings used when quick = True
    """

    one_minus_beta: str = "runtime"
    h_hex: tuple = H_HEX
    upper_anchor: str = "c0_bracket/A_sym_C0_h10537_invariance_seed.npz"
    correction: CircleCorrectionOptions = CircleCorrectionOptions()
    quality: QualityOptions = QualityOptions()
    verification: FFTVerificationOptions = FFTVerificationOptions(min_test_nodes=4096)
    gate: InvarianceGateOptions = InvarianceGateOptions()
    lower_trial: tuple = (0.0, 16384, 131072)
    upper_trial: tuple = (0.713, 32768, 262144)
    rate_pull: int = 8192
    rate_frame_seed: int = 2
    sign_threshold: float = 0.0
    window_pull: int = PAPER_DISCARD_FLOOR
    window_horizons: tuple = (PAPER_MEASURE // 10, PAPER_MEASURE)
    window_chunk: int = CHUNK
    replay_phases: int = 64
    replay_seed: int = 105472
    replay_bound: float = 1e-10
    legacy_rate_atol: float = 1e-13
    legacy_rho_atol: float = 1e-14
    rotation_difference_bound: float = 1e-12
    set_distance_rtol: float = 1e-6
    return_defect_bound: float = 1e-14
    continuation_seeds: tuple = CONTINUATION_SEEDS
    quick_settings: QuickSettings = QuickSettings()

    def __post_init__(self):
        super().__post_init__()
        require(self.one_minus_beta in ("runtime", "literal"), "rmsprop_dynamics:txt_c0:BadOneMinusBeta",
                f"one_minus_beta={self.one_minus_beta!r}")
        require(len(self.h_hex) == 3 and len(self.lower_trial) == 3 and len(self.upper_trial) == 3,
                "rmsprop_dynamics:txt_c0:BadOptions", "three h values and (phase, grid, horizon) trials are required")
        require(self.window_pull >= 0 and self.window_chunk >= 1 and all(int(n) >= 2 for n in self.window_horizons),
                "rmsprop_dynamics:txt_c0:BadWindows", "window_pull >= 0, window_chunk >= 1 and horizons >= 2")


def _trial(k1, k2, omega, h, spec, trial, options):
    phase, grid, horizon = trial
    rate_options = NormalRateOptions(frame_seed=options.rate_frame_seed, grid=grid, pull=options.rate_pull,
                                     horizons=(horizon,), sign_threshold=options.sign_threshold)
    return normal_rate_trials(k1, k2, omega, h, spec, (phase,), rate_options).trials[0]


def _window(k1, k2, omega, h, spec, trial, options):
    phase, grid, _ = trial
    return streamed_circle_normal_rates(k1, k2, omega, h, spec, phase=phase, grid=grid, pull=options.window_pull,
                                        horizons=tuple(options.window_horizons), frame_seed=options.rate_frame_seed,
                                        sign_threshold=options.sign_threshold, chunk=options.window_chunk)


def _set_distance(left, right):
    a = np.concatenate((left.k1, left.k2), axis=0)
    b = np.concatenate((right.k1, right.k2), axis=0)
    return float(max(cKDTree(b).query(a)[0].max(), cKDTree(a).query(b)[0].max()))


def run(options=None):
    """Correct both anchors at three h values, sample the normal pair and verify the bracket."""
    options = options or Options()
    if options.quick:
        q = options.quick_settings
        windows = bool(options.window_horizons)
        options = replace(options, lower_trial=q.lower_trial, upper_trial=q.upper_trial, rate_pull=q.rate_pull,
                          continuation_seeds=options.continuation_seeds if q.continuation else (),
                          window_pull=q.window_pull if windows else 0,
                          window_horizons=tuple(q.window_horizons) if windows else ())
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = a_sym_spec(model, options.one_minus_beta)
    reference = ctx.reference()
    legacy = reference["legacy_bracket"]
    paper = reference["paper"]
    low = load_circle_pair(ctx.input("outputs/compute_circles_h1p0514/data/C0.npz"), label="C0 at 1.0514e-6")
    high = load_circle_pair(ctx.frozen(options.upper_anchor), label="C0 at 1.0537e-6")
    ctx.check(check_equal("bracket lower h", float.fromhex(options.h_hex[1]), float(paper["bracket"]["lower"]),
                          paper["bracket"]["source"]),
              check_equal("bracket upper h", float.fromhex(options.h_hex[2]), float(paper["bracket"]["upper"]),
                          paper["bracket"]["source"]))

    rows, arrays, window_values = [], {}, {}
    for i, h_hex in enumerate(options.h_hex):
        h = float.fromhex(h_hex)
        lo = solve_and_verify(low.k1, low.k2, low.omega, h, spec, options.correction, options.quality,
                              options.verification, options.gate)
        hi = solve_and_verify(high.k1, high.k2, high.omega, h, spec, options.correction, options.quality,
                              options.verification, options.gate)
        for tag, center in (("lower", lo.correction), ("upper", hi.correction)):
            arrays[f"{i}_{tag}_K1"] = center.k1
            arrays[f"{i}_{tag}_K2"] = center.k2
            arrays[f"{i}_{tag}_omega"] = np.float64(center.omega)
        a, b = lo.correction, hi.correction
        first = _trial(a.k1, a.k2, a.omega, h, spec, options.lower_trial, options)
        second = _trial(b.k1, b.k2, b.omega, h, spec, options.upper_trial, options)
        theta = np.random.default_rng(options.replay_seed + i).uniform(0, 2 * np.pi, options.replay_phases)
        replay = float(np.max([*direct_point_defects(a.k1, a.k2, a.omega, h, spec, theta),
                               *direct_point_defects(b.k1, b.k2, b.omega, h, spec, theta)]))
        row = dict(h_hex=h_hex, h=h, lower_anchor=lo.record(), upper_anchor=hi.record(),
                   two_anchor_rotation_difference=float(abs(a.omega - b.omega) / np.pi),
                   two_anchor_sampled_set_distance=_set_distance(a, b),
                   lower_center_normal_trial=first, upper_center_changed_trial=second,
                   rank_two_mean_sign_agreement=bool(np.sign(first["rank2_mean"]) == np.sign(second["rank2_mean"])),
                   direct_replay_max_defect=replay)
        if options.window_horizons:
            row["lower_center_window_trials"] = _window(a.k1, a.k2, a.omega, h, spec, options.lower_trial, options)
            row["upper_center_window_trials"] = _window(b.k1, b.k2, b.omega, h, spec, options.upper_trial, options)
            for anchor in ("lower", "upper"):
                for trial in row[f"{anchor}_center_window_trials"]:
                    for field in ("weighted", "ordinary"):
                        window_values[row_key(h_hex, anchor, trial["horizon"], field)] = trial[field]
        rows.append(row)
        _check_row(ctx, options, row, legacy["rows"][i], legacy["source"])

    signs = [np.sign(r["lower_center_normal_trial"]["rank2_mean"]) for r in rows]
    if options.window_horizons:
        _check_windows(ctx, options, rows, paper)
    if not options.quick:
        ctx.check(check_true("rank-two mean < 0 at 1.05147230e-6 and > 0 at 1.05147240e-6 (both anchors)",
                             signs[1] < 0 < signs[2] and rows[1]["rank_two_mean_sign_agreement"]
                             and rows[2]["rank_two_mean_sign_agreement"], paper["bracket"]["source"], mode="exact"),
                  check_rounds_to("crossing h (bracket midpoint)",
                                  (float.fromhex(options.h_hex[1]) + float.fromhex(options.h_hex[2])) / 2,
                                  paper["crossing_h"]["printed"], paper["crossing_h"]["source"]))
    continuation = _continuation(ctx, options, spec) if options.continuation_seeds else []
    ctx.save_npz("c0_bracket_centers.npz", **arrays)
    check_long_window_arrays(ctx, "c0_bracket_centers.npz")
    if options.window_horizons:
        check_long_window_values(ctx, "normal rates", window_values)
    ctx.save_json("c0_bracket.json", dict(
        status="NUMERICAL_C0_RANK_TWO_NORMAL_SIGN_BRACKET", evidence="REPRODUCIBLE_FLOATING_POINT",
        time_unit="per P return", sign_threshold_per_P=options.sign_threshold,
        window=dict(pull=options.window_pull, horizons=list(options.window_horizons), chunk=options.window_chunk),
        lower_h_hex=options.h_hex[1],
        upper_h_hex=options.h_hex[2], rows=rows, continuation_cross_check=continuation,
        scope=("Finite return-cocycle signs on two independently corrected same-h numerical C0 centers. The bracket "
               "is numerical only. It does not validate a Neimark-Sacker bifurcation, torus, branch uniqueness or "
               "chaotic attractor.")))
    return ctx.finish(model_binding(spec, model))


def _check_windows(ctx, options, rows, paper):
    """Bracket signs of the rank-two means in the uniform windows (both anchors, every horizon)."""
    for horizon in options.window_horizons:
        means = [[next(t["rank2_mean"] for t in r[f"{anchor}_center_window_trials"] if t["horizon"] == horizon)
                  for anchor in ("lower", "upper")] for r in rows]
        agree = all(np.sign(lower) == np.sign(upper) for lower, upper in means)
        ctx.check(info(f"rank-two means (lower, upper anchor) per h, {options.window_pull} + {horizon} P returns",
                       means))
        if options.quick:
            continue
        ctx.check(check_true(f"window {options.window_pull} + {horizon}: rank-two mean < 0 at 1.05147230e-6 and > 0 "
                             "at 1.05147240e-6 on both anchors",
                             agree and means[1][0] < 0 < means[2][0], paper["bracket"]["source"], mode="exact"))


def _check_row(ctx, options, row, legacy_row, source):
    label = f"h = {row['h']:.8e}"
    ctx.check(check_true(f"{label}: lower anchor passes the invariance gate",
                         row["lower_anchor"]["numerical_invariance_gate_pass"], "legacy gate"),
              check_true(f"{label}: upper anchor passes the invariance gate",
                         row["upper_anchor"]["numerical_invariance_gate_pass"], "legacy gate"),
              check_bound(f"{label}: direct replay defect ({options.replay_phases} phases per center)",
                          row["direct_replay_max_defect"], "legacy verifier assertion", upper=options.replay_bound),
              info(f"{label}: Newton iterations (lower, upper)",
                   [row["lower_anchor"]["corrector"]["iterations"], row["upper_anchor"]["corrector"]["iterations"]],
                   f"legacy {legacy_row['lower_iterations']}, {legacy_row['upper_iterations']}"),
              info(f"{label}: sign counts (lower, upper) at threshold {options.sign_threshold}",
                   [[row["lower_center_normal_trial"]["count_positive"],
                     row["lower_center_normal_trial"]["count_negative"]],
                    [row["upper_center_changed_trial"]["count_positive"],
                     row["upper_center_changed_trial"]["count_negative"]]]))
    if options.quick:
        ctx.check(info(f"{label}: rank-two means (quick horizons)", [row["lower_center_normal_trial"]["rank2_mean"],
                                                                     row["upper_center_changed_trial"]["rank2_mean"]]))
        return
    ctx.check(check_true(f"{label}: rank-two mean signs agree on both anchors", row["rank_two_mean_sign_agreement"],
                         source, mode="exact"),
              check_close(f"{label}: lower-anchor rank-two mean vs legacy", row["lower_center_normal_trial"]["rank2_mean"],
                          legacy_row["lower_trial"]["rank2_mean"], source, atol=options.legacy_rate_atol),
              check_close(f"{label}: upper-anchor rank-two mean vs legacy", row["upper_center_changed_trial"]["rank2_mean"],
                          legacy_row["upper_trial"]["rank2_mean"], source, atol=options.legacy_rate_atol),
              check_close(f"{label}: rho_P (lower anchor) vs legacy", row["lower_anchor"]["rho_P"],
                          legacy_row["lower_rho_P"], source, atol=options.legacy_rho_atol),
              check_bound(f"{label}: two-anchor rotation difference", row["two_anchor_rotation_difference"], source,
                          upper=options.rotation_difference_bound,
                          note=f"legacy {legacy_row['two_anchor_rotation_difference']:.2e}"),
              check_close(f"{label}: two-anchor sampled set distance vs legacy", row["two_anchor_sampled_set_distance"],
                          legacy_row["two_anchor_sampled_set_distance"], source, rtol=options.set_distance_rtol),
              check_bound(f"{label}: independent return defects (both anchors)",
                          max(row["lower_anchor"]["independent_offgrid"]["return_offgrid"],
                              row["upper_anchor"]["independent_offgrid"]["return_offgrid"]),
                          "A_SYM_C0_SECONDARY_NORMAL_CROSSING.md (below 3.89e-15)",
                          upper=options.return_defect_bound))


def _continuation(ctx, options, spec):
    """Correct the A_old C0 records near the crossing under A_sym and sample their normal pair."""
    lower, upper = float.fromhex(options.h_hex[1]), float.fromhex(options.h_hex[2])
    rows = []
    for relative in options.continuation_seeds:
        seed = load_circle_pair(ctx.frozen(relative))
        h = seed.stored_h
        verified = solve_and_verify(seed.k1, seed.k2, seed.omega, h, spec, options.correction, options.quality,
                                    options.verification, options.gate)
        result = verified.correction
        trial = _trial(result.k1, result.k2, result.omega, h, spec, options.lower_trial, options)
        expected = -1.0 if h < lower else 1.0 if h > upper else 0.0
        rows.append(dict(seed=relative, h=h, h_hex=float(h).hex(), gate_pass=verified.gate.passed,
                         iterations=result.iterations, rho_P=result.omega / np.pi, rank2_mean=trial["rank2_mean"],
                         weighted=trial["weighted"], expected_sign=expected))
        ctx.check(check_true(f"continuation cross-check h = {h:.5e}: gate and rank-two sign {expected:+.0f}",
                             verified.gate.passed and np.sign(trial["rank2_mean"]) == expected,
                             "A_old C0 record corrected under A_sym", mode="exact",
                             note=f"rank-two mean {trial['rank2_mean']:.4e} per P"))
    return rows
