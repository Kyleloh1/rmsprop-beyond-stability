"""The primary circle C_NS solved under A_sym at four saved pseudo-arclength continuation records.

D-0003 and A-0009 are the circles of Figure 4 (b, c); A-0011 and A-0055 seed the Adam continuation of
Section 9.1. Route A evaluates each centered Fourier record on 64 nodes (96 for A-0055) and Newton-corrects
it under A_sym with tolerance 1e-14, since every record already meets the default 2e-11 and would come back
unchanged; it then re-solves on twice the nodes and measures normal rates. Route B rebuilds D-0003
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
from rmsprop_dynamics.model.spec import a_sym_spec, load_exact_model
from rmsprop_dynamics.period_two.crossing import (PrimaryCrossingOptions, PrimaryOrbitOptions, primary_crossing,
                                              primary_orbits)
from rmsprop_dynamics.period_two.symmetric import period_two_nodes
from rmsprop_dynamics.verification import check_bound, check_close, check_rounds_to, check_true, info
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "compute_primary_circles"
TITLE = "Primary circle C_NS at the PALC-record learning rates"
INPUTS = (
    "inputs/frozen/model/exact_model.json",
    "inputs/frozen/primary_circles/palc_records.npz",
)
OUTPUTS = (
    "outputs/compute_primary_circles/data/A_0009.npz",
    "outputs/compute_primary_circles/data/A_0011.npz",
    "outputs/compute_primary_circles/data/A_0055.npz",
    "outputs/compute_primary_circles/data/D_0003.npz",
    "outputs/compute_primary_circles/data/D_0003_route_B.npz",
    "outputs/compute_primary_circles/data/primary_circles.json",
)
PAPER_FIGURES = {}

RECORDS = (("D-0003", 64), ("A-0009", 64), ("A-0011", 64), ("A-0055", 96))
FIGURE4_RECORDS = ("D-0003", "A-0009")
ATTRACTING = (("positive", 0), ("negative", 5))


@dataclass(frozen=True)
class QuickSettings:
    """Reduced normal-rate settings of the quick run."""

    rate_horizons: tuple = (8192, 16384)
    rate_pull: int = 1024
    rate_grid: int = 4096


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the primary-circle workflow; the defaults are the paper's settings."""

    one_minus_beta: str = "runtime"  # 'runtime' (1.0 - 0.98) or 'literal' (0.02)
    records: tuple = RECORDS  # (record id, nodes M) pairs
    correction: CircleCorrectionOptions = CircleCorrectionOptions(tolerance=1e-14)  # Newton tolerance 1e-14
    quality: QualityOptions = QualityOptions()  # m = max(2048, 4M)
    verification: FFTVerificationOptions = FFTVerificationOptions(min_test_nodes=4096)  # m = max(4096, 4M)
    gate: InvarianceGateOptions = InvarianceGateOptions()  # off-grid < 1e-10, tail < 1e-8, tangent > 1e-8, memory > 0
    resolution_factor: int = 2  # the record is also solved on factor*M nodes
    resolution_bound: float = 1e-12  # max node difference between the M- and factor*M-node solutions
    figure4_phases: int = 512  # Figure 4 caption check at the phases 2 pi (j + offset)/figure4_phases
    figure4_offset: float = 0.213
    record_defect_atol: float = 1e-15  # record defect vs the saved value
    # grid 16384, pull 8192, frame seed 2, sign threshold 1e-7 per P return
    rates: NormalRateOptions = NormalRateOptions(horizons=(65536, 131072), sign_threshold=1e-7)
    rate_phases: tuple = (0.0, 0.713)  # normal-rate start phases
    crossing: PrimaryCrossingOptions = PrimaryCrossingOptions()  # Brent search for h_c on (5.494, 5.58) x 1e-7
    orbits: PrimaryOrbitOptions = PrimaryOrbitOptions()  # period-two orbits by sequential hybr solves
    hc_rtol: float = 1e-12  # h_c vs the independent value 5.52222459685552e-7
    modulus_atol: float = 1e-13  # period-two multiplier moduli vs the saved values
    orbit_defect_bound: float = 2e-14  # period-two exchange defect bound
    route_b_nodes: int = 64  # grid of the route-B circle
    route_b_amplitude: float = 1e-3  # first amplitude s0; the second is 2 s0
    route_b_growth: float = 1.25  # amplitude factor per continuation step
    route_b_max_steps: int = 400  # cap on amplitude-continuation steps
    # switch to continuation in h once (h - h_c)/(h_D - h_c) exceeds this (h_D: h of D-0003)
    route_b_switch: float = 0.25
    route_b_h_steps: int = 8  # steps of the continuation in h
    # tolerance 1e-14, 40 iterations
    route_b_amplitude_options: AmplitudeCorrectionOptions = AmplitudeCorrectionOptions()
    route_b_omega_atol: float = 1e-12  # route-B omega vs route A
    route_b_target: float = 1e-10  # max node distance to route A after alignment
    route_b_projection_points: int = 1024  # points per component for the projection distance
    quick_settings: QuickSettings = QuickSettings()

    def __post_init__(self):
        super().__post_init__()
        require(self.one_minus_beta in ("runtime", "literal"), "rmsprop_dynamics:compute_primary_circles:BadOneMinusBeta",
                f"one_minus_beta={self.one_minus_beta!r}")
        require(all(r[0] in ("D-0003", "A-0009", "A-0011", "A-0055") for r in self.records),
                "rmsprop_dynamics:compute_primary_circles:BadRecords", f"records={self.records}")
        require(self.route_b_growth > 1 and 0 < self.route_b_switch < 1 and self.route_b_h_steps >= 1
                and self.route_b_nodes % 2 == 0, "rmsprop_dynamics:compute_primary_circles:BadRouteB",
                "route-B continuation options out of range (even route_b_nodes required)")


def run(options=None):
    """Correct the four records, check them and run the route-B cross-check."""
    options = options or Options()
    if options.quick:
        q = options.quick_settings
        options = replace(options, rates=replace(options.rates, horizons=tuple(q.rate_horizons), pull=q.rate_pull,
                                                 grid=q.rate_grid))
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = a_sym_spec(model, options.one_minus_beta)
    reference = ctx.reference()
    legacy = reference["legacy_primary_birth"]
    paper = reference["paper"]
    records_path = ctx.frozen("primary_circles/palc_records.npz")
    with np.load(records_path) as data:
        records = {rid: dict(h=float(data[f"{rid.replace('-', '_')}_h"]),
                             omega=float(data[f"{rid.replace('-', '_')}_omega"]),
                             N=int(data[f"{rid.replace('-', '_')}_N"]),
                             gamma=data[f"{rid.replace('-', '_')}_Gamma"].copy())
                   for rid, _ in options.records}

    rows, solved = [], {}
    for rid, nodes in options.records:
        row, result = _route_a(ctx, options, spec, rid, nodes, records[rid], legacy, paper)
        rows.append(row)
        solved[rid] = result
    cross = _route_b(ctx, options, spec, solved.get("D-0003"), records.get("D-0003"), legacy, paper)
    ctx.save_json("primary_circles.json", dict(
        map="G(X,W) with gradient A_sym X; P = G o G",
        tolerance_note=(f"Newton tolerance {options.correction.tolerance} (legacy 2e-11 would accept the A_old records "
                        "unchanged); rounding floor about 3e-16 to 5e-16 on these grids"),
        records=rows, route_b_cross_check=cross,
        omega=dict((r["id"], r["omega"]) for r in rows),
        max_distance_to_A_old_guess=dict((r["id"], r["max_node_distance_to_A_old_guess"]) for r in rows)))
    return ctx.finish(model_binding(spec, model))


def _route_a(ctx, options, spec, rid, nodes, record, legacy, paper):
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
               record_A_sym_exchange_defect_512=record_defect, figure4_exchange_defect_512=figure4,
               resolution_control=dict(nodes=fine.nodes, iterations=fine.iterations, max_node_difference=resolution,
                                       omega_difference=fine.omega - result.omega),
               max_node_distance_to_A_old_guess=guess_distance, normal_rate_trials=list(trials.trials),
               sign_threshold_per_P=trials.sign_threshold, sign_counts=list(trials.sign_counts),
               all_normal_rates_negative=attracting)
    source = "PALC record (A_old) corrected under A_sym"
    # correct_circle_pair raises on failure, so convergence is recorded, not judged.
    ctx.check(info(f"{rid}: Newton converged (tol {options.correction.tolerance})", result.converged,
                   "the corrector raises on failure"),
              info(f"{rid}: Newton iterations", result.iterations),
              info(f"{rid}: residual (initial, final)", [result.initial_residual, result.residual]),
              info(f"{rid}: omega (record, corrected)", [record["omega"], result.omega]),
              info(f"{rid}: max node distance to A_old guess", guess_distance),
              info(f"{rid}: tail ratio on {nodes} nodes", verified.quality.tail, "node-count justification"),
              check_true(f"{rid}: numerical invariance gate", verified.gate.passed, source),
              check_bound(f"{rid}: changed-resolution control ({fine.nodes} nodes) max node difference", resolution,
                          "Options.resolution_bound", upper=options.resolution_bound),
              check_true(f"{rid}: all normal rates negative (every trial)", attracting,
                         paper["C_NS_attracting"]["source"],
                         note=f"threshold {trials.sign_threshold} per P; counts {list(trials.sign_counts)}"))
    if rid in FIGURE4_RECORDS:
        bound = paper["figure4_defect_bound"]
        ctx.check(check_bound(f"{rid}: Figure 4 exchange defect ({options.figure4_phases} phases, offset "
                              f"{options.figure4_offset})", figure4, bound["source"], upper=bound["value"]),
                  check_close(f"{rid}: A_old record evaluated under A_sym (legacy check)", record_defect,
                              legacy["record_A_sym_exchange_defect"][rid], legacy["source"],
                              atol=options.record_defect_atol, note="legacy evaluated A X through BLAS"))
    return row, result


def _route_b(ctx, options, spec, route_a, record, legacy, paper):
    if route_a is None:
        ctx.check(info("route B", "skipped: D-0003 not among the records"))
        return None
    h_target = record["h"]
    crossing = primary_crossing(spec, options.crossing)
    h_c = crossing.h_c
    low, high = paper["modulus_low"], paper["modulus_high"]
    orbits = primary_orbits([low["h"], high["h"]], spec, options.orbits)
    for i, label in enumerate((low, high)):
        ctx.check(check_rounds_to(f"period-two leading modulus at h = {label['h_printed']}",
                                  orbits.leading_modulus[i], label["printed"], label["source"]),
                  check_bound(f"period-two exchange defect at h = {label['h_printed']}", orbits.exchange_residual[i],
                              "legacy assertion (plot_asym_primary_birth.py)", upper=options.orbit_defect_bound))
    ctx.check(check_rounds_to("h_c (period_two.crossing.primary_crossing)", h_c, paper["h_c"]["printed"],
                              paper["h_c"]["source"]),
              check_close("h_c vs the audit value", h_c, paper["h_c"]["value"], paper["h_c"]["source"],
                          rtol=options.hc_rtol),
              check_close("period-two moduli vs legacy receipt", np.asarray(orbits.leading_modulus),
                          np.asarray(legacy["leading_period_two_multiplier_modulus"][:2]), legacy["source"],
                          atol=options.modulus_atol))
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
    ctx.save_npz("D_0003_route_B.npz", K1=last.k1, K2=last.k2, omega=np.float64(last.omega), h=np.float64(h_target))
    # continue_in_h ends at h_target by construction and raises on a failed step: recorded, not judged.
    ctx.check(info("route B: final h (hex)", float(last.h).hex(), f"D-0003 h {float(h_target).hex()}"),
              info("route B: final Newton converged", last.converged, "continue_in_h raises on failure"),
              check_close("route B: omega vs route A", last.omega, route_a.omega, "route A (D-0003)",
                          atol=options.route_b_omega_atol),
              check_bound("route B: max node distance to route A after phase alignment", aligned.max_node_distance,
                          "Options.route_b_target (cross-check target)", upper=options.route_b_target),
              info("route B: max node distance after re-solving with route A's phase condition", recorrected_distance),
              info("route B: max distance of route-B points to the route-A curves (projection)", set_distance))
    return dict(h_c=h_c, h_c_hex=h_c.hex(), h_c_source="rmsprop_dynamics.period_two.crossing.primary_crossing",
                h_c_reference=paper["h_c"]["value"], crossing_modulus_at_root=crossing.modulus_at_root,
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
