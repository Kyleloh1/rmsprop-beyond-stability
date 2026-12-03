"""The primary circle C_NS solved at four saved pseudo-arclength continuation records.

h0p5579 and h0p6043 are the circles of Figure 4 (b, c); h0p6303 and h0p7809 seed the Adam continuations of
Section SM8.1, and h0p7809 also that of Section 9.1. Route A evaluates each centered Fourier record on 64 nodes (96 for h0p7809) and Newton-corrects
it with tolerance 1e-14, since every record already meets the default 2e-11 and would come back
unchanged; it then re-solves on twice the nodes and measures normal rates. Route B rebuilds h0p5579
independently from the complex period-two multipliers at h_c, by continuation in the amplitude and then
in h, and compares it with route A after phase alignment.
"""

from dataclasses import dataclass, replace

import numpy as np

from rmsprop_dynamics.circles import fourier
from rmsprop_dynamics.circles.cocycle import NormalRateOptions, normal_rate_trials
from rmsprop_dynamics.circles.continuation import (AmplitudeCorrectionOptions, continue_in_amplitude, continue_in_h,
                                               correct_circle_pair_amplitude, seed_from_floquet)
from rmsprop_dynamics.circles.correct import CircleCorrectionOptions, correct_circle_pair
from rmsprop_dynamics.circles.project import project_points
from rmsprop_dynamics.circles.quality import (FFTVerificationOptions, InvarianceGateOptions, QualityOptions,
                                          exchange_defect_at_phases, solve_and_verify)
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.model.maps import rmsprop_return_jacobian, rmsprop_step
from rmsprop_dynamics.model.spec import model_spec, load_exact_model
from rmsprop_dynamics.period_two.crossing import (PrimaryCrossingOptions, PrimaryOrbitOptions, primary_crossing,
                                              primary_orbits)
from rmsprop_dynamics.period_two.symmetric import period_two_nodes
from rmsprop_dynamics.verification import check_bound, check_close, check_rounds_to, check_true, info
from rmsprop_dynamics.context import BaseOptions, ScriptContext, model_binding

SCRIPT_ID = "compute_primary_circles"
TITLE = "Primary circle C_NS at the PALC-record learning rates"
INPUTS = (
    "inputs/saved/model/exact_model.json",
    "inputs/saved/primary_circles/palc_records.npz",
)
OUTPUTS = (
    "outputs/compute_primary_circles/data/h0p6043.npz",
    "outputs/compute_primary_circles/data/h0p6303.npz",
    "outputs/compute_primary_circles/data/h0p7809.npz",
    "outputs/compute_primary_circles/data/h0p5579.npz",
    "outputs/compute_primary_circles/data/h0p5579_route_B.npz",
    "outputs/compute_primary_circles/data/primary_circles.json",
)
PAPER_FIGURES = {}

RECORDS = (("h0p5579", 64), ("h0p6043", 64), ("h0p6303", 64), ("h0p7809", 96))
FIGURE4_RECORDS = ("h0p5579", "h0p6043")
ATTRACTING = (("positive", 0), ("negative", 5))


@dataclass(frozen=True)
class QuickSettings:
    """Normal-rate settings of a quick run: shorter horizons, shorter discarded window and a coarser grid."""

    rate_horizons: tuple = (8192, 16384)
    rate_pull: int = 1024
    rate_grid: int = 4096


@dataclass(frozen=True)
class Options(BaseOptions):
    """Settings of the corrections, normal rates and the second construction (route B) of the primary circle."""

    one_minus_beta: str = "runtime"  # 'runtime' (1.0 - 0.98) or 'literal' (0.02)
    records: tuple = RECORDS  # (record id, nodes M) pairs
    correction: CircleCorrectionOptions = CircleCorrectionOptions(tolerance=1e-14)  # Newton tolerance 1e-14
    quality: QualityOptions = QualityOptions()  # m = max(2048, 4M)
    verification: FFTVerificationOptions = FFTVerificationOptions(min_test_nodes=4096)  # m = max(4096, 4M)
    gate: InvarianceGateOptions = InvarianceGateOptions()  # off-grid < 1e-10, tail < 1e-8, tangent > 1e-8, memory > 0
    resolution_factor: int = 2  # the record is also solved on factor*M nodes
    resolution_bound: float = 1e-12  # max node difference between the M- and factor*M-node solutions
    figure4_phases: int = 512  # Figure 4 circle: defect at 2 pi (j + offset)/figure4_phases, bound of Section SM3.2
    figure4_offset: float = 0.213
    # grid 16384, pull 8192, frame seed 2, sign threshold 1e-7 per P return
    rates: NormalRateOptions = NormalRateOptions(horizons=(65536, 131072), sign_threshold=1e-7)
    rate_phases: tuple = (0.0, 0.713)  # normal-rate start phases
    crossing: PrimaryCrossingOptions = PrimaryCrossingOptions()  # Brent search for h_c on (5.494, 5.58) x 1e-7
    orbits: PrimaryOrbitOptions = PrimaryOrbitOptions()  # period-two orbits by sequential hybr solves
    # period-two orbits solved at the h of Figure 4 panels (a) and (b), below and above h_c
    period_two_h: tuple = (5.4946134739e-7, 5.579260172307548e-7)
    orbit_defect_bound: float = 2e-14  # period-two exchange defect bound
    route_b_nodes: int = 64  # grid of the route-B circle
    route_b_amplitude: float = 1e-3  # first amplitude s0; the second is 2 s0
    route_b_growth: float = 1.25  # amplitude factor per continuation step
    route_b_max_steps: int = 400  # cap on amplitude-continuation steps
    # switch to continuation in h once (h - h_c)/(h_D - h_c) exceeds this (h_D: h of h0p5579)
    route_b_switch: float = 0.25
    route_b_h_steps: int = 8  # steps of the continuation in h
    # tolerance 1e-14, 40 iterations
    route_b_amplitude_options: AmplitudeCorrectionOptions = AmplitudeCorrectionOptions()
    route_b_omega_atol: float = 1e-12  # route-B omega vs route A
    route_b_target: float = 1e-10  # max node distance to route A after alignment
    route_b_projection_points: int = 1024  # points per component for the projection distance
    quick_settings: QuickSettings = QuickSettings()

    def __post_init__(self):
        """Check the choice of 1-beta, the record names and the ranges of the route-B continuation settings."""
        super().__post_init__()
        require(self.one_minus_beta in ("runtime", "literal"), "rmsprop_dynamics:compute_primary_circles:BadOneMinusBeta",
                f"one_minus_beta={self.one_minus_beta!r}")
        require(all(r[0] in ("h0p5579", "h0p6043", "h0p6303", "h0p7809") for r in self.records),
                "rmsprop_dynamics:compute_primary_circles:BadRecords", f"records={self.records}")
        require(self.route_b_growth > 1 and 0 < self.route_b_switch < 1 and self.route_b_h_steps >= 1
                and self.route_b_nodes % 2 == 0, "rmsprop_dynamics:compute_primary_circles:BadRouteB",
                "route-B continuation options out of range (even route_b_nodes required)")


def run(options=None):
    """Compute the primary circle C_NS at the learning rates of the saved records and cross-check one of them.

    Each record is corrected by ``_route_a``; ``_route_b`` recomputes h0p5579 from the period-two
    orbit. The circles and the JSON summary are saved. Returns the ``ScriptResult``.
    """
    options = options or Options()
    if options.quick:
        q = options.quick_settings
        options = replace(options, rates=replace(options.rates, horizons=tuple(q.rate_horizons), pull=q.rate_pull,
                                                 grid=q.rate_grid))
    ctx = ScriptContext(__file__, SCRIPT_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = model_spec(model, options.one_minus_beta)
    paper = ctx.reference()["paper"]
    records_path = ctx.saved("primary_circles/palc_records.npz")
    with np.load(records_path) as data:
        records = {rid: dict(h=float(data[f"{rid.replace('-', '_')}_h"]),
                             omega=float(data[f"{rid.replace('-', '_')}_omega"]),
                             N=int(data[f"{rid.replace('-', '_')}_N"]),
                             gamma=data[f"{rid.replace('-', '_')}_Gamma"].copy())
                   for rid, _ in options.records}

    rows, solved = [], {}
    for rid, nodes in options.records:
        row, result = _route_a(ctx, options, spec, rid, nodes, records[rid], paper)
        rows.append(row)
        solved[rid] = result
    cross = _route_b(ctx, options, spec, solved.get("h0p5579"), records.get("h0p5579"), paper)
    ctx.save_json("primary_circles.json", dict(
        map="G(X,W) with gradient A X; P = G o G",
        tolerance_note=(f"Newton tolerance {options.correction.tolerance} (the default 2e-11 would accept the saved "
                        "records unchanged); rounding floor about 3e-16 to 5e-16 on these grids"),
        records=rows, route_b_cross_check=cross,
        omega=dict((r["id"], r["omega"]) for r in rows),
        max_distance_to_starting_guess=dict((r["id"], r["max_node_distance_to_starting_guess"]) for r in rows)))
    return ctx.finish(model_binding(spec, model))


def _route_a(ctx, options, spec, rid, nodes, record, paper):
    """Correct one saved record of C_NS, save the circle pair and return (JSON row, correction result).

    ``record`` holds h, omega, the number N of modes and the centered Fourier coefficients of the pair,
    which are evaluated on ``nodes`` points and Newton-corrected. The function also measures the
    exchange defect of the record and of the corrected pair, the difference from a solution on
    ``resolution_factor`` times as many nodes, and the normal rates per P return in every trial.
    """
    h = record["h"]
    k1, k2 = fourier.centered_to_grid(record["gamma"], nodes)
    theta4 = 2 * np.pi * (np.arange(options.figure4_phases) + options.figure4_offset) / options.figure4_phases
    values = fourier.evaluate_centered(record["gamma"], theta4)
    shifted = fourier.evaluate_centered(record["gamma"], theta4 + record["omega"])
    record_defect = float(np.max([np.max(np.abs(rmsprop_step(values[:, :6], h, spec) - shifted[:, 6:])),
                                  np.max(np.abs(rmsprop_step(values[:, 6:], h, spec) - shifted[:, :6]))]))
    verified = solve_and_verify(k1, k2, record["omega"], h, spec, options.correction, options.quality,
                                options.verification, options.gate)
    result = verified.correction
    figure4 = exchange_defect_at_phases(result.k1, result.k2, result.omega, h, spec, theta4)
    fine_k1, fine_k2 = fourier.centered_to_grid(record["gamma"], options.resolution_factor * nodes)
    fine = correct_circle_pair(fine_k1, fine_k2, record["omega"], h, spec, options.correction)
    resolution = float(np.max([np.max(np.abs(fine.k1 - fourier.resample(result.k1, fine.nodes))),
                               np.max(np.abs(fine.k2 - fourier.resample(result.k2, fine.nodes)))]))
    guess_distance = float(np.max([np.max(np.abs(result.k1 - k1)), np.max(np.abs(result.k2 - k2))]))
    trials = normal_rate_trials(result.k1, result.k2, result.omega, h, spec, options.rate_phases, options.rates)
    attracting = trials.all_counts(dict(ATTRACTING))
    key = rid.replace("-", "_")
    ctx.save_npz(f"{key}.npz", K1=result.k1, K2=result.k2, omega=np.float64(result.omega), h=np.float64(h))
    row = dict(id=rid, h=h, h_hex=float(h).hex(), record_N=record["N"], record_omega=record["omega"], nodes=nodes,
               omega=result.omega, rho_P=result.omega / np.pi,
               **{k: v for k, v in verified.record().items() if k != "rho_P"},
               record_exchange_defect_512=record_defect, figure4_exchange_defect_512=figure4,
               resolution_control=dict(nodes=fine.nodes, iterations=fine.iterations, max_node_difference=resolution,
                                       omega_difference=fine.omega - result.omega),
               max_node_distance_to_starting_guess=guess_distance, normal_rate_trials=list(trials.trials),
               sign_threshold_per_P=trials.sign_threshold, sign_counts=list(trials.sign_counts),
               all_normal_rates_negative=attracting)
    # correct_circle_pair raises on failure, so convergence is recorded, not judged.
    ctx.check(info(f"{rid}: Newton converged (tol {options.correction.tolerance})", result.converged,
                   "the corrector raises on failure"),
              info(f"{rid}: Newton iterations", result.iterations),
              info(f"{rid}: residual (initial, final)", [result.initial_residual, result.residual]),
              info(f"{rid}: omega (record, corrected)", [record["omega"], result.omega]),
              info(f"{rid}: max node distance to the starting guess", guess_distance),
              info(f"{rid}: tail ratio on {nodes} nodes", verified.quality.tail, "node-count justification"),
              check_true(f"{rid}: numerical invariance gate", verified.gate.passed,
                         f"Options.gate {verified.gate.as_dict()['thresholds']}"),
              check_bound(f"{rid}: changed-resolution control ({fine.nodes} nodes) max node difference", resolution,
                          "Options.resolution_bound", upper=options.resolution_bound),
              check_true(f"{rid}: all normal rates negative (every trial)", attracting,
                         paper["C_NS_attracting"]["source"],
                         note=f"threshold {trials.sign_threshold} per P; counts {list(trials.sign_counts)}"))
    if rid in FIGURE4_RECORDS:
        bound = paper["figure4_defect_bound"]
        ctx.check(check_bound(f"{rid}: Figure 4 exchange defect ({options.figure4_phases} phases, offset "
                              f"{options.figure4_offset})", figure4, bound["source"], upper=bound["value"]))
    return row, result


def _route_b(ctx, options, spec, route_a, record, paper):
    """Compute h0p5579 again from the period-two orbit at h_c, compare it with route A and return a JSON record.

    At h_c, where a complex pair of multipliers of DP crosses the unit circle, two small circles are
    built from the eigenvector and corrected with h as an unknown. The branch is continued in the amplitude,
    then in h up to h0p5579, and compared with the route-A pair after a phase alignment.
    Returns None, recording only an ``info`` check, when h0p5579 is not among the records (``route_a`` is None).
    """
    if route_a is None:
        ctx.check(info("route B", "skipped: h0p5579 not among the records"))
        return None
    h_target = record["h"]
    crossing = primary_crossing(spec, options.crossing)
    h_c = crossing.h_c
    orbits = primary_orbits(list(options.period_two_h), spec, options.orbits)
    for i, h in enumerate(options.period_two_h):
        ctx.check(check_bound(f"period-two exchange defect at h = {h:.7e}", orbits.exchange_residual[i],
                              "Options.orbit_defect_bound", upper=options.orbit_defect_bound))
    ctx.check(check_rounds_to("h_c (period_two.crossing.primary_crossing)", h_c, paper["h_c"]["printed"],
                              paper["h_c"]["source"]))
    z, _ = period_two_nodes(crossing.x, spec.a)
    values, vectors = np.linalg.eig(rmsprop_return_jacobian(z, h_c, spec))
    k = int(np.argmax(np.abs(values) * (values.imag > 0)))
    mu, v = values[k], vectors[:, k] / np.linalg.norm(vectors[:, k])
    direction = np.real(v) / np.linalg.norm(np.real(v))
    first = []
    for s in (options.route_b_amplitude, 2 * options.route_b_amplitude):
        # K1(0) - K1(pi) = 2 r Re(v), so the amplitude condition <K1(0) - K1(pi), a> = s
        # with a = Re(v)/|Re(v)| holds for the linear seed when r = s / (2 |Re(v)|).
        k1, k2, omega = seed_from_floquet(z, h_c, spec, mu, v, s / (2 * np.linalg.norm(np.real(v))),
                                          options.route_b_nodes)
        result = correct_circle_pair_amplitude(k1, k2, omega, h_c, spec, direction, s,
                                               options.route_b_amplitude_options)
        require(result.converged, "rmsprop_dynamics:compute_primary_circles:RouteBSeedFailed", f"amplitude {s}: {result.failure}")
        first.append(result)
    switch = h_c + options.route_b_switch * (h_target - h_c)
    amplitudes = list(2 * options.route_b_amplitude
                      * options.route_b_growth ** np.arange(1, options.route_b_max_steps + 1))
    branch = continue_in_amplitude(first[0], first[1], amplitudes, spec, direction, options.route_b_amplitude_options,
                                   stop_h=switch)
    require(branch.reached_stop_h, "rmsprop_dynamics:compute_primary_circles:RouteBAmplitude",
            "amplitude continuation ended before the switch h")
    chain = branch.chain
    start = chain[-1].h
    h_values = list(start + (h_target - start) * np.arange(1, options.route_b_h_steps + 1) / options.route_b_h_steps)
    h_values[-1] = h_target
    continued = continue_in_h((chain[-2].k1, chain[-2].k2, chain[-2].omega, chain[-2].h),
                              (chain[-1].k1, chain[-1].k2, chain[-1].omega, chain[-1].h), h_values, spec,
                              replace(options.correction, raise_on_failure=False))
    last = continued.final
    aligned = fourier.align_pair_phase((route_a.k1, route_a.k2), (last.k1, last.k2))
    recorrected = correct_circle_pair(aligned.k1, aligned.k2, last.omega, h_target, spec, options.correction,
                                      anchor=route_a.phase_anchor, direction=route_a.phase_direction)
    recorrected_distance = float(np.max([np.max(np.abs(recorrected.k1 - route_a.k1)),
                                         np.max(np.abs(recorrected.k2 - route_a.k2))]))
    points = np.vstack([fourier.resample(last.k1, options.route_b_projection_points),
                        fourier.resample(last.k2, options.route_b_projection_points)])
    set_distance = float(np.max(project_points(route_a.k1, route_a.k2, points).distance))
    ctx.save_npz("h0p5579_route_B.npz", K1=last.k1, K2=last.k2, omega=np.float64(last.omega), h=np.float64(h_target))
    # continue_in_h ends at h_target by construction and raises on a failed step: recorded, not judged.
    ctx.check(info("route B: final h (hex)", float(last.h).hex(), f"h0p5579 h {float(h_target).hex()}"),
              info("route B: final Newton converged", last.converged, "continue_in_h raises on failure"),
              check_close("route B: omega vs route A", last.omega, route_a.omega, "route A (h0p5579)",
                          atol=options.route_b_omega_atol),
              check_bound("route B: max node distance to route A after phase alignment", aligned.max_node_distance,
                          "Options.route_b_target (cross-check target)", upper=options.route_b_target),
              info("route B: max node distance after re-solving with route A's phase condition", recorrected_distance),
              info("route B: max distance of route-B points to the route-A curves (projection)", set_distance))
    return dict(h_c=h_c, h_c_hex=h_c.hex(), h_c_source="rmsprop_dynamics.period_two.crossing.primary_crossing",
                h_c_printed=paper["h_c"]["printed"], crossing_modulus_at_root=crossing.modulus_at_root,
                period_two_moduli=dict(low=float(orbits.leading_modulus[0]), high=float(orbits.leading_modulus[1])),
                critical_multiplier=[float(mu.real), float(mu.imag)], critical_multiplier_modulus=float(abs(mu)),
                seed_omega=float(np.angle(mu) / 2), amplitude_direction=direction.tolist(),
                amplitude_chain=[dict(amplitude=c.amplitude, h=c.h, omega=c.omega, iterations=c.iterations,
                                      residual=c.residual) for c in chain],
                h_chain=[dict(h=s.h, omega=s.omega, iterations=s.iterations, residual=s.residual,
                              predictor_distance=s.predictor_distance) for s in continued.steps],
                final=dict(h=last.h, h_hex=float(last.h).hex(), omega=last.omega, residual=last.residual,
                           converged=last.converged),
                omega_difference_to_route_A=float(last.omega - route_a.omega),
                alignment=dict(shift=aligned.shift, swapped=aligned.swapped,
                               max_node_distance=aligned.max_node_distance),
                recorrected_with_route_A_phase=dict(iterations=recorrected.iterations,
                                                    max_node_distance=recorrected_distance,
                                                    omega_difference=recorrected.omega - route_a.omega),
                projection_set_distance=set_distance, target=options.route_b_target)
