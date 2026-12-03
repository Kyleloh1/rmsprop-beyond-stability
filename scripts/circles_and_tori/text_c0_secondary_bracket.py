"""Section 7.2: the numerical bracket of the C0 secondary normal-rate crossing near h = 1.05147235e-6.

Two independently corrected C0 centers, the lower anchor from compute_circles_h1p0514 (h = 1.0514e-6) and
the upper anchor from the saved C0 center at h = 1.0537e-6, are re-solved at h = 1.05147225e-6 (probe),
1.05147230e-6 and 1.05147240e-6. The mean of the two leading weighted normal rates (the log-modulus of the
conjugate normal pair per P return) must have the same sign on both anchors, negative at 1.05147230e-6 and
positive at 1.05147240e-6. The signs are decided by one trial per anchor (8,192 P returns discarded, then
131,072 measured on the lower anchor and 262,144 on the upper) and repeated on windows that discard
100,000 P returns and measure 10^6 and 10^7. Independent checks are a direct evaluation of each center at 64 random phases and a continuation
cross-check on five saved C0 starting guesses near the crossing, after Newton correction.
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
from rmsprop_dynamics.model.spec import model_spec, load_exact_model
from rmsprop_dynamics.verification import check_bound, check_equal, check_rounds_to, check_true, info
from rmsprop_dynamics.context import BaseOptions, ScriptContext, model_binding

SCRIPT_ID = "text_c0_secondary_bracket"
TITLE = "Section 7.2 text: C0 secondary normal-rate sign bracket [1.05147230, 1.05147240]e-6"
INPUTS = (
    "inputs/saved/c0_bracket/C0_h10537_invariance_seed.npz",
    "inputs/saved/c0_bracket/C0_1.05144000.npz",
    "inputs/saved/c0_bracket/C0_1.05146000.npz",
    "inputs/saved/c0_bracket/C0_1.05147000.npz",
    "inputs/saved/c0_bracket/C0_1.05148000.npz",
    "inputs/saved/c0_bracket/C0_1.05150000.npz",
    "inputs/saved/checksums/array_hashes_nonsurvey.json",
    "inputs/saved/model/exact_model.json",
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
    """Reduced trial settings of a quick run, which also skips the continuation cross-check."""

    lower_trial: tuple = (0.0, 4096, 16384)  # (phase, grid, horizon)
    upper_trial: tuple = (0.713, 4096, 16384)
    rate_pull: int = 1024
    continuation: bool = False
    window_pull: int = 1024
    window_horizons: tuple = (4096, 16384)


@dataclass(frozen=True)
class Options(BaseOptions):
    """Settings of the C0 solves, normal-rate trials and checks at the probe and bracket learning rates.

    The defaults are the paper's.
    """

    one_minus_beta: str = "runtime"  # 'runtime' (1.0 - 0.98) or 'literal' (0.02)
    h_hex: tuple = H_HEX  # probe, lower and upper bracket learning rates (hex)
    upper_anchor: str = "c0_bracket/C0_h10537_invariance_seed.npz"  # saved C0 center at h = 1.0537e-6
    correction: CircleCorrectionOptions = CircleCorrectionOptions()  # tolerance 2e-11, 18 iterations
    quality: QualityOptions = QualityOptions()  # m = max(2048, 4M)
    verification: FFTVerificationOptions = FFTVerificationOptions(min_test_nodes=4096)  # m = 4096 for 384 nodes
    gate: InvarianceGateOptions = InvarianceGateOptions()  # off-grid < 1e-10, tail < 1e-8, tangent > 1e-8, memory > 0
    lower_trial: tuple = (0.0, 16384, 131072)  # (phase, grid, horizon) of the lower-anchor rates
    upper_trial: tuple = (0.713, 32768, 262144)  # (phase, grid, horizon) of the upper-anchor rates
    rate_pull: int = 8192
    rate_frame_seed: int = 2
    sign_threshold: float = 0.0  # |rate| per P return counted as a sign (0: strict sign; the rates are about 1e-9)
    # uniform windows on both anchors, with the phase and grid of their trials; (0, ()) turns them off
    window_pull: int = PAPER_DISCARD_FLOOR
    window_horizons: tuple = (PAPER_MEASURE // 10, PAPER_MEASURE)
    window_chunk: int = CHUNK  # returns per chunk of those windows (fixes the summation order)
    direct_phases: int = 64  # random phases per center of the direct defect evaluation
    direct_seed: int = 105472  # those phases from default_rng(direct_seed + h index)
    direct_bound: float = 1e-10  # bound on the direct defects
    rotation_difference_bound: float = 1e-12  # two-anchor rho_P difference bound
    return_defect_bound: float = 1e-14  # independent return defects of both anchors
    continuation_seeds: tuple = CONTINUATION_SEEDS  # saved C0 starting guesses near the crossing (stored h)
    quick_settings: QuickSettings = QuickSettings()

    def __post_init__(self):
        """Check the choice of 1-beta, the number of learning rates and trial fields, and the window settings."""
        super().__post_init__()
        require(self.one_minus_beta in ("runtime", "literal"), "rmsprop_dynamics:txt_c0:BadOneMinusBeta",
                f"one_minus_beta={self.one_minus_beta!r}")
        require(len(self.h_hex) == 3 and len(self.lower_trial) == 3 and len(self.upper_trial) == 3,
                "rmsprop_dynamics:txt_c0:BadOptions", "three h values and (phase, grid, horizon) trials are required")
        require(self.window_pull >= 0 and self.window_chunk >= 1 and all(int(n) >= 2 for n in self.window_horizons),
                "rmsprop_dynamics:txt_c0:BadWindows", "window_pull >= 0, window_chunk >= 1 and horizons >= 2")


def _trial(k1, k2, omega, h, spec, trial, options):
    """Return the normal-rate trial of one circle, as a dict, for the (phase, grid, horizon) tuple ``trial``.

    The rates are per P return; the discarded returns, frame seed and sign threshold come from the options.
    """
    phase, grid, horizon = trial
    rate_options = NormalRateOptions(frame_seed=options.rate_frame_seed, grid=grid, pull=options.rate_pull,
                                     horizons=(horizon,), sign_threshold=options.sign_threshold)
    return normal_rate_trials(k1, k2, omega, h, spec, (phase,), rate_options).trials[0]


def _window(k1, k2, omega, h, spec, trial, options):
    """Return the normal-rate trials of one circle for the uniform window, one per horizon of the options.

    Phase and grid are taken from ``trial``. The rates are computed in chunks so that long windows fit in memory.
    """
    phase, grid, _ = trial
    return streamed_circle_normal_rates(k1, k2, omega, h, spec, phase=phase, grid=grid, pull=options.window_pull,
                                        horizons=tuple(options.window_horizons), frame_seed=options.rate_frame_seed,
                                        sign_threshold=options.sign_threshold, chunk=options.window_chunk)


def _set_distance(left, right):
    """Return the Hausdorff distance between the node sets of two circle pairs, K1 and K2 taken together."""
    a = np.concatenate((left.k1, left.k2), axis=0)
    b = np.concatenate((right.k1, right.k2), axis=0)
    return float(max(cKDTree(b).query(a)[0].max(), cKDTree(a).query(b)[0].max()))


def run(options=None):
    """Compute the normal rates of C0 at the probe and at both ends of the bracket, and check the sign change.

    At each h the lower and the upper anchor are Newton-corrected independently, their rotation numbers,
    node sets and normal rates are compared, and the mean of the two leading rates is recorded. The
    saved centers and the JSON record are written, and the ``ScriptResult`` is returned.
    """
    options = options or Options()
    if options.quick:
        q = options.quick_settings
        windows = bool(options.window_horizons)
        options = replace(options, lower_trial=q.lower_trial, upper_trial=q.upper_trial, rate_pull=q.rate_pull,
                          continuation_seeds=options.continuation_seeds if q.continuation else (),
                          window_pull=q.window_pull if windows else 0,
                          window_horizons=tuple(q.window_horizons) if windows else ())
    ctx = ScriptContext(__file__, SCRIPT_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = model_spec(model, options.one_minus_beta)
    paper = ctx.reference()["paper"]
    low = load_circle_pair(ctx.input("outputs/compute_circles_h1p0514/data/C0.npz"), label="C0 at 1.0514e-6")
    high = load_circle_pair(ctx.saved(options.upper_anchor), label="C0 at 1.0537e-6")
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
        theta = np.random.default_rng(options.direct_seed + i).uniform(0, 2 * np.pi, options.direct_phases)
        direct_defect = float(np.max([*direct_point_defects(a.k1, a.k2, a.omega, h, spec, theta),
                                      *direct_point_defects(b.k1, b.k2, b.omega, h, spec, theta)]))
        row = dict(h_hex=h_hex, h=h, lower_anchor=lo.record(), upper_anchor=hi.record(),
                   two_anchor_rotation_difference=float(abs(a.omega - b.omega) / np.pi),
                   two_anchor_sampled_set_distance=_set_distance(a, b),
                   lower_center_normal_trial=first, upper_center_changed_trial=second,
                   rank_two_mean_sign_agreement=bool(np.sign(first["rank2_mean"]) == np.sign(second["rank2_mean"])),
                   direct_point_max_defect=direct_defect)
        if options.window_horizons:
            row["lower_center_window_trials"] = _window(a.k1, a.k2, a.omega, h, spec, options.lower_trial, options)
            row["upper_center_window_trials"] = _window(b.k1, b.k2, b.omega, h, spec, options.upper_trial, options)
            for anchor in ("lower", "upper"):
                for trial in row[f"{anchor}_center_window_trials"]:
                    for field in ("weighted", "ordinary"):
                        window_values[row_key(h_hex, anchor, trial["horizon"], field)] = trial[field]
        rows.append(row)
        _check_row(ctx, options, row, paper["bracket"]["source"])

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
    continuation = _continuation(ctx, options, spec, paper["bracket"]["source"]) if options.continuation_seeds else []
    ctx.save_npz("c0_bracket_centers.npz", **arrays)
    check_long_window_arrays(ctx, "c0_bracket_centers.npz")
    if options.window_horizons:
        check_long_window_values(ctx, "normal rates", window_values)
    ctx.save_json("c0_bracket.json", dict(
        status="numerical sign change of the two leading normal rates bracketed",
        time_unit="per P return", sign_threshold_per_P=options.sign_threshold,
        window=dict(pull=options.window_pull, horizons=list(options.window_horizons), chunk=options.window_chunk),
        lower_h_hex=options.h_hex[1],
        upper_h_hex=options.h_hex[2], rows=rows, continuation_cross_check=continuation,
        scope=("Finite return-cocycle signs on two independently corrected same-h numerical C0 centers. The bracket "
               "is numerical only. It does not validate a Neimark-Sacker bifurcation, torus, branch uniqueness or "
               "chaotic attractor.")))
    return ctx.finish(model_binding(spec, model))


def _check_windows(ctx, options, rows, paper):
    """Check the signs of the rank-two means in the uniform windows, for both anchors and every horizon.

    The rank-two mean is the mean of the two leading weighted rates. It must be negative at
    1.05147230e-6, positive at 1.05147240e-6 and equal in sign on both anchors.
    """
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


def _check_row(ctx, options, row, source):
    """Check one learning rate: gates, direct defects and, in a full run, the agreement of the two anchors.

    A quick run only records the rank-two means instead of comparing the anchors. ``source`` names the
    statement of the paper.
    """
    label = f"h = {row['h']:.8e}"
    ctx.check(check_true(f"{label}: lower anchor passes the invariance gate",
                         row["lower_anchor"]["numerical_invariance_gate_pass"], "Options.gate"),
              check_true(f"{label}: upper anchor passes the invariance gate",
                         row["upper_anchor"]["numerical_invariance_gate_pass"], "Options.gate"),
              check_bound(f"{label}: direct defect ({options.direct_phases} random phases per center)",
                          row["direct_point_max_defect"], "Options.direct_bound", upper=options.direct_bound),
              info(f"{label}: Newton iterations (lower, upper)",
                   [row["lower_anchor"]["corrector"]["iterations"], row["upper_anchor"]["corrector"]["iterations"]]),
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
              check_bound(f"{label}: two-anchor rotation difference", row["two_anchor_rotation_difference"],
                          "Options.rotation_difference_bound", upper=options.rotation_difference_bound),
              check_bound(f"{label}: independent return defects (both anchors)",
                          max(row["lower_anchor"]["independent_offgrid"]["return_offgrid"],
                              row["upper_anchor"]["independent_offgrid"]["return_offgrid"]),
                          "Options.return_defect_bound", upper=options.return_defect_bound))


def _continuation(ctx, options, spec, paper_source):
    """Correct the saved C0 guesses near the crossing, sample their rates and return one record each.

    Each guess is solved at its stored h. Its rank-two mean rate must be negative below the bracket and
    positive above it.
    """
    lower, upper = float.fromhex(options.h_hex[1]), float.fromhex(options.h_hex[2])
    rows = []
    for relative in options.continuation_seeds:
        seed = load_circle_pair(ctx.saved(relative))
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
                             f"{paper_source} (sign change between the bracket ends)", mode="exact",
                             note=f"rank-two mean {trial['rank2_mean']:.4e} per P"))
    return rows
