"""The four circle pairs C_NS, C0, C1, C2 at h = 1.0514e-6, used by Table 1, Figures 5 and SM4 and Section 7.2.

Each saved circle is a starting guess for Newton's method; it is corrected under A at exactly
h = H_COMMON = 0x1.1a3ba86837a39p-20 (C1 and C2 resampled from 1024 to 2048 nodes) and passed through the
invariance gate. The saved C0 and C_NS guesses store h one ulp lower; that value is recorded, never used.
Normal rates are measured at phases 0 and 0.713 over 10^6 and 10^7 P returns after 100,000 discarded ones.
The basin screen iterates starts at distance 1e-6 from C0, C1, C2 for 5e6 P returns and projects the orbits
onto each circle.
"""

from dataclasses import dataclass, field, replace

import numpy as np

from rmsprop_dynamics.circles import fourier
from rmsprop_dynamics.circles.cocycle import NormalRateOptions, normal_rate_trials
from rmsprop_dynamics.circles.correct import CircleCorrectionOptions
from rmsprop_dynamics.circles.project import CircleProjector, ProjectionOptions
from rmsprop_dynamics.circles.quality import FFTVerificationOptions, InvarianceGateOptions, QualityOptions, solve_and_verify
from rmsprop_dynamics.constants import H_COMMON, H_COMMON_SEED_FILES
from rmsprop_dynamics.diagnostics.long_window_checks import (PAPER_DISCARD_FLOOR, PAPER_MEASURE, check_long_window_arrays,
                                                    check_long_window_values, row_key)
from rmsprop_dynamics.diagnostics.streamed_normal_rates import CHUNK, streamed_circle_rate_trials
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.io.checkpoints import load_circle_pair
from rmsprop_dynamics.kernels.trajectories import TrajectoryWindowOptions, trajectory_windows
from rmsprop_dynamics.model.spec import model_spec, load_exact_model
from rmsprop_dynamics.verification import check_bound, check_equal, check_rounds_to, check_true, info
from rmsprop_dynamics.context import BaseOptions, ScriptContext, model_binding

SCRIPT_ID = "compute_circles_h1p0514"
TITLE = "Circle pairs C_NS, C0, C1, C2 at h = 1.0514e-6"
INPUTS = (
    "inputs/saved/checksums/array_hashes_nonsurvey.json",
    "inputs/saved/circles_h1p0514/C0_1.05140000.npz",
    "inputs/saved/circles_h1p0514/C1_1.05140000.npz",
    "inputs/saved/circles_h1p0514/C2_1.05140000.npz",
    "inputs/saved/circles_h1p0514/C_NS_1.05140000.npz",
    "inputs/saved/model/exact_model.json",
)
OUTPUTS = (
    "outputs/compute_circles_h1p0514/data/C0.npz",
    "outputs/compute_circles_h1p0514/data/C1.npz",
    "outputs/compute_circles_h1p0514/data/C2.npz",
    "outputs/compute_circles_h1p0514/data/C_NS.npz",
    "outputs/compute_circles_h1p0514/data/basin_screen.json",
    "outputs/compute_circles_h1p0514/data/basin_screen_orbits.npz",
    "outputs/compute_circles_h1p0514/data/invariance.json",
    "outputs/compute_circles_h1p0514/data/normal_rates.json",
)
PAPER_FIGURES = {}
# Manuscript normal-rate protocol (Tables 1, SM4, SM5): 100,000 P returns discarded, 10^6 and 10^7 measured.
PAPER_RATES = NormalRateOptions(pull=PAPER_DISCARD_FLOOR, horizons=(PAPER_MEASURE // 10, PAPER_MEASURE),
                                sign_threshold=1e-7)

CIRCLES = ("C_NS", "C0", "C1", "C2")
SEEDS = (("C_NS", "circles_h1p0514/C_NS_1.05140000.npz", None),
         ("C0", "circles_h1p0514/C0_1.05140000.npz", None),
         ("C1", "circles_h1p0514/C1_1.05140000.npz", 2048),
         ("C2", "circles_h1p0514/C2_1.05140000.npz", 2048))


@dataclass(frozen=True)
class QuickSettings:
    """Reduced settings of a quick run, which takes seconds instead of minutes; each replaces a field of ``Options``."""

    seed_nodes: object = None  # nodes of C1, C2 (None: the native 1024, aliased, off-grid defect about 1.8e-9)
    max_offgrid: float = 1e-8  # relaxed off-grid gate bound for those grids
    rate_horizons: tuple = (8192, 16384)
    rate_pull: int = 1024
    rate_grid: int = 4096
    table_horizon: int = 16384
    basin_checkpoints: tuple = (20_000, 50_000)
    basin_bounds: tuple = (("C0", (1e-4, 1e-4)), ("C1", (1e-4, 1e-4)), ("C2", (1e-4, 1e-4)))
    projection_grid: int = 8192


@dataclass(frozen=True)
class Options(BaseOptions):
    """Settings of the circle solves, the normal-rate trials and the basin screen; the defaults are the paper's."""

    h_hex: str = H_COMMON.hex()  # learning rate as a hex float
    one_minus_beta: str = "runtime"  # 'runtime' (1.0 - 0.98) or 'literal' (0.02)
    seeds: tuple = SEEDS  # (name, saved path, nodes or None) per circle
    correction: CircleCorrectionOptions = CircleCorrectionOptions()  # Newton tolerance 2e-11, 18 iterations
    quality: QualityOptions = QualityOptions()  # m = max(2048, 4M), three offsets
    # FFT check on max(4096, 4M) points
    verification: FFTVerificationOptions = FFTVerificationOptions(min_test_nodes=4096)
    gate: InvarianceGateOptions = InvarianceGateOptions()  # max defect < 1e-10, tail < 1e-8, tangent > 1e-8, memory > 0
    rates: NormalRateOptions = PAPER_RATES  # grid 16384, frame seed 2, sign threshold 1e-7 per P return
    rate_phases: tuple = (0.0, 0.713)  # normal-rate start phases
    # the Table 1 leading rate is the first weighted rate of this (horizon, phase) trial
    table_horizon: int = PAPER_MEASURE
    table_phase: float = 0.0
    rate_chunk: int = CHUNK  # n > 0: form and reduce the cocycle in chunks of n returns; 0: all at once
    basin_circles: tuple = ("C0", "C1", "C2")  # circles screened
    basin_phase_nodes: tuple = (20, 100)  # K1 nodes of the basin starts
    basin_amplitude: float = 1e-6  # norm of the start displacement
    basin_seed: int = 10514  # default_rng seed of the displacement directions
    basin_checkpoints: tuple = (1_000_000, 5_000_000)  # P returns at which the sample windows end
    basin_window: int = 4096  # window length and sample stride (P returns)
    basin_stride: int = 64
    # max distance to the own circle at each checkpoint; C0 contracts only at about -1.2e-6 per P
    basin_bounds: tuple = (("C0", (1e-5, 1e-7)), ("C1", (1e-10, 1e-10)), ("C2", (1e-10, 1e-10)))
    projection: ProjectionOptions = field(default_factory=ProjectionOptions)  # grid 32768, 8 Newton steps
    quick_settings: QuickSettings = QuickSettings()

    def __post_init__(self):
        """Check the starting guesses, the choice of 1-beta, the Table 1 trial and the basin bounds.

        The Table 1 trial must be among the computed (horizon, phase) trials, and each screened circle
        needs one distance bound per checkpoint.
        """
        super().__post_init__()
        require(tuple(s[0] for s in self.seeds) == CIRCLES, "rmsprop_dynamics:compute_circles_h1p0514:BadSeeds",
                f"seeds must be given for {CIRCLES}")
        require(self.one_minus_beta in ("runtime", "literal"), "rmsprop_dynamics:compute_circles_h1p0514:BadOneMinusBeta",
                f"one_minus_beta={self.one_minus_beta!r}")
        require(self.rate_chunk >= 0, "rmsprop_dynamics:compute_circles_h1p0514:BadChunk", f"rate_chunk={self.rate_chunk}")
        require(self.table_horizon in self.rates.horizons and self.table_phase in self.rate_phases,
                "rmsprop_dynamics:compute_circles_h1p0514:BadTableTrial", "the Table 1 trial must be among the computed trials")
        bounds = dict(self.basin_bounds)
        require(set(bounds) == set(self.basin_circles)
                and all(len(b) == len(self.basin_checkpoints) for b in bounds.values()),
                "rmsprop_dynamics:compute_circles_h1p0514:BadBasinBounds", "one bound per basin circle and checkpoint")


def _quick(options):
    """Return the options with ``quick_settings`` applied if this is a quick run, and unchanged otherwise."""
    if not options.quick:
        return options
    q = options.quick_settings
    seeds = tuple((name, path, q.seed_nodes if nodes else None) for name, path, nodes in options.seeds)
    return replace(options, seeds=seeds, gate=replace(options.gate, max_offgrid=q.max_offgrid),
                   rates=replace(options.rates, horizons=tuple(q.rate_horizons), pull=q.rate_pull, grid=q.rate_grid),
                   table_horizon=q.table_horizon, basin_checkpoints=tuple(q.basin_checkpoints),
                   basin_bounds=q.basin_bounds, projection=replace(options.projection, grid=q.projection_grid))


def run(options=None):
    """Compute the circle pairs C_NS, C0, C1, C2 at h = H_COMMON with their normal rates and the basin screen.

    Each saved guess is corrected by Newton's method under A, its invariance errors are measured, and
    the pair is saved. The normal rates and the basin screen are then computed from the corrected pairs.
    Returns the ``ScriptResult``.
    """
    options = _quick(options or Options())
    ctx = ScriptContext(__file__, SCRIPT_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = model_spec(model, options.one_minus_beta)
    reference = ctx.reference()
    paper = reference["paper"]
    h = float.fromhex(options.h_hex)
    ctx.check(check_equal("h (hex)", h.hex(), paper["h"]["hex"], paper["h"]["source"]),
              check_equal("h == 1.0514e-6", h, float(paper["h"]["value"]), paper["h"]["source"]))

    pairs, rows = {}, []
    for name, relative, nodes in options.seeds:
        seed = load_circle_pair(ctx.saved(relative), h=h, label=name)
        verified = solve_and_verify(seed.k1, seed.k2, seed.omega, h, spec, replace(options.correction, nodes=nodes),
                                    options.quality, options.verification, options.gate)
        result = verified.correction
        seed_k1 = fourier.resample(seed.k1, result.nodes) if nodes else seed.k1
        seed_k2 = fourier.resample(seed.k2, result.nodes) if nodes else seed.k2
        guess_distance = float(np.max([np.max(np.abs(result.k1 - seed_k1)), np.max(np.abs(result.k2 - seed_k2))]))
        pairs[name] = result
        ctx.save_npz(f"{name}.npz", K1=result.k1, K2=result.k2, omega=np.float64(result.omega), h=np.float64(h))
        row = dict(label=name, seed=relative, seed_sha256=seed.source_sha256, seed_h_hex=float(seed.stored_h).hex(),
                   seed_nodes=seed.nodes, h_hex=h.hex(), nodes=result.nodes, omega=result.omega,
                   rho_P=result.omega / np.pi, **{k: v for k, v in verified.record().items() if k != "rho_P"},
                   max_node_distance_to_starting_guess=guess_distance)
        rows.append(row)
        _check_circle(ctx, options, name, row, verified, paper)
    check_long_window_arrays(ctx, *(f"{name}.npz" for name in CIRCLES))
    ctx.save_json("invariance.json", dict(
        map="G(X,W) with gradient A X; P = G o G",
        newton_tolerance=options.correction.tolerance,
        h_hex=h.hex(), seed_file_h_note=(f"the saved C_NS and C0 guesses store h = {H_COMMON_SEED_FILES.hex()} "
                                         f"(one ulp below H_COMMON); all corrections use {h.hex()}"),
        rows=rows))

    _normal_rates(ctx, options, spec, h, pairs, reference)
    _basin_screen(ctx, options, spec, h, pairs, reference)
    return ctx.finish(model_binding(spec, model))


def _check_circle(ctx, options, name, row, verified, paper):
    """Record the Newton data of one circle and check that it passes the invariance gate.

    ``row`` is the circle's entry of invariance.json and ``verified`` the result of ``solve_and_verify``.
    A full run also checks the off-grid exchange defect of the independent FFT evaluation and the node
    count against the bound and the count of the paper.
    """
    result = verified.correction
    # correct_circle_pair raises on failure (raise_on_failure=True), so convergence is recorded, not judged.
    ctx.check(info(f"{name}: Newton converged", result.converged, "the corrector raises on failure"),
              info(f"{name}: Newton iterations", result.iterations),
              info(f"{name}: residual (initial, final)", [result.initial_residual, result.residual]),
              info(f"{name}: seed h (hex)", row["seed_h_hex"], "stored in the saved starting guess"),
              info(f"{name}: max node distance to the starting guess", row["max_node_distance_to_starting_guess"]),
              check_true(f"{name}: numerical invariance gate", verified.gate.passed,
                         f"Options.gate {verified.gate.as_dict()['thresholds']}"))
    if options.quick:
        return
    independent = verified.independent
    bound, nodes = paper["independent_offgrid_bound"], paper["nodes"]
    ctx.check(check_bound(f"{name}: independent off-grid exchange defect", independent.offgrid,
                          bound["source"], upper=bound["value"]),
              check_equal(f"{name}: nodes", result.nodes, nodes[name], nodes["source"], mode="config"))


def _normal_rates(ctx, options, spec, h, pairs, reference):
    """Measure the five normal Lyapunov exponents of each circle per P return; write and check normal_rates.json.

    One trial is made for each start phase and horizon of the options. A circle is called attracting
    when all five rates are negative in every trial, and a saddle when exactly one is positive in every
    trial, a rate counting as signed when its modulus exceeds the sign threshold. The sign counts and, in
    a full run, the leading rate of the Table 1 trial are compared with the paper.
    """
    paper = reference["paper"]
    expected_counts = paper["expected_sign_counts"]
    rows, values = [], {}
    for name in CIRCLES:
        result = pairs[name]
        if options.rate_chunk:
            trials = streamed_circle_rate_trials(result.k1, result.k2, result.omega, h, spec, options.rate_phases,
                                                 options.rates, options.rate_chunk)
        else:
            trials = normal_rate_trials(result.k1, result.k2, result.omega, h, spec, options.rate_phases,
                                        options.rates)
        for trial in trials.trials:
            for field in ("weighted", "ordinary"):
                values[row_key(name, repr(float(trial["phase"])), trial["horizon"], field)] = trial[field]
        table = trials.trial(options.table_horizon, options.table_phase)
        expected = dict(expected_counts[name])
        classification = ("saddle: one unstable normal direction" if trials.all_counts(dict(positive=1, negative=4))
                          else "attracting" if trials.all_counts(dict(positive=0, negative=5)) else "mixed")
        rows.append(dict(label=name, nodes=result.nodes, trials=list(trials.trials),
                         sign_threshold_per_P=trials.sign_threshold, sign_counts=list(trials.sign_counts),
                         classification=classification,
                         table_leading_rate=dict(horizon=options.table_horizon, phase=options.table_phase,
                                                 value=table["weighted"][0], rank2_mean=table["rank2_mean"]),
                         leading_rate_spread_over_trials=trials.leading_spread))
        ctx.check(check_true(f"{name}: normal sign counts {expected} in every trial", trials.all_counts(expected),
                             expected_counts["source"], mode="exact",
                             note=f"threshold {trials.sign_threshold} per P return; counts {list(trials.sign_counts)}"))
        if options.quick:
            continue
        printed = paper["leading_normal_rate"][name]
        ctx.check(check_rounds_to(f"{name}: leading normal rate (h {options.table_horizon}, phase {options.table_phase})",
                                  table["weighted"][0], printed, paper["leading_normal_rate"]["source"]),
                  info(f"{name}: leading-rate spread over trials", trials.leading_spread))
    check_long_window_values(ctx, "normal rates", values)
    ctx.save_json("normal_rates.json", dict(
        time_unit="per P return", h_hex=h.hex(),
        method="weighted Birkhoff averages of QR log growth of the 5x5 normal return cocycle (circles.cocycle)",
        options=dict(phases=list(options.rate_phases), horizons=list(options.rates.horizons), grid=options.rates.grid,
                     pull=options.rates.pull, frame_seed=options.rates.frame_seed,
                     sign_threshold=options.rates.sign_threshold, chunk=options.rate_chunk),
        rows=rows))


def _basin_screen(ctx, options, spec, h, pairs, reference):
    """Iterate starts near C0, C1 and C2 and check that each orbit stays nearest the circle it started at.

    Each start is a K1 node plus a random displacement of norm ``basin_amplitude``. At every checkpoint
    (a number of P returns) the samples of the window ending there are projected onto all screened
    circles; the nearest circle is the one with the smallest maximum distance, and the maximum distance
    to the own circle must stay below the bound of the options. Writes basin_screen.json and the orbits.
    """
    paper = reference["paper"]
    rng = np.random.default_rng(options.basin_seed)
    starts, labels, nodes = [], [], []
    for name in options.basin_circles:
        k1 = pairs[name].k1
        for node in options.basin_phase_nodes:
            direction = rng.normal(size=6)
            direction /= np.linalg.norm(direction)
            starts.append(k1[node % len(k1)] + options.basin_amplitude * direction)
            labels.append(name)
            nodes.append(node)
    starts = np.array(starts)
    trajectory_options = TrajectoryWindowOptions(checkpoints=tuple(options.basin_checkpoints),
                                                 window=options.basin_window, stride=options.basin_stride,
                                                 beta=spec.beta, one_minus_beta=spec.q, epsilon=spec.epsilon)
    orbits = trajectory_windows(starts, h, spec.a, trajectory_options, threads=options.workers)
    projectors = {name: CircleProjector(pairs[name].k1, pairs[name].k2, options.projection)
                  for name in options.basin_circles}
    rows = []
    for i, label in enumerate(labels):
        checks = []
        for j, count in enumerate(options.basin_checkpoints):
            points = orbits.samples[i, j]
            distances = {}
            for name in options.basin_circles:
                projection = projectors[name].project(points)
                distances[name] = dict(maximum=float(np.max(projection.distance)),
                                       median=float(np.median(projection.distance)),
                                       projection=projection.diagnostics())
            winner = min(options.basin_circles, key=lambda n: distances[n]["maximum"])
            checks.append(dict(returns_per_P=int(count), distances=distances, nearest_circle=winner,
                               matched_start=bool(winner == label)))
        rows.append(dict(start_index=i, source_circle=label, source_component="K1", phase_node=nodes[i],
                         checks=checks))
    ctx.save_npz("basin_screen_orbits.npz", starts=orbits.starts, h=orbits.h, checkpoints=orbits.checkpoints,
                 samples=orbits.samples, ends=orbits.ends, ftle_blocks=orbits.ftle_blocks)
    ctx.save_json("basin_screen.json", dict(
        h_hex=h.hex(), random_generator=f"numpy.default_rng({options.basin_seed})",
        displacement_norm=options.basin_amplitude, starts=starts.tolist(), window=options.basin_window,
        stride=options.basin_stride, distance_bounds=dict((k, list(v)) for k, v in options.basin_bounds), rows=rows))
    tracked = [c["matched_start"] for r in rows for c in r["checks"]]
    matched = bool(tracked) and all(tracked)
    ctx.check(check_true("basin screen: every start stays nearest its source circle at every checkpoint", matched,
                         paper["basin_returns"]["source"], mode="exact"))
    bounds = dict(options.basin_bounds)
    for row in rows:
        for j, check in enumerate(row["checks"]):
            own = check["distances"][row["source_circle"]]["maximum"]
            ctx.check(check_bound(f"basin start {row['start_index']} ({row['source_circle']}, node {row['phase_node']}) "
                                  f"at {check['returns_per_P']}: max distance to own circle", own,
                                  "Options.basin_bounds", upper=bounds[row["source_circle"]][j], mode="statistical"))
    if options.quick:
        ctx.check(info("basin screen: final checkpoint (quick run)", int(options.basin_checkpoints[-1])))
        return
    ctx.check(check_equal("basin screen: final checkpoint (P returns)", int(options.basin_checkpoints[-1]),
                          paper["basin_returns"]["value"], paper["basin_returns"]["source"]))
