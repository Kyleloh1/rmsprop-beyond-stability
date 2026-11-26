"""Shared: the four A_sym circle pairs C_NS, C0, C1, C2 at h = 1.0514e-6.

Paper
-----
Used by Table 1 (``tab:asym-common-circles``), Figure 5
(``fig:four-panel-circles``), Figure SM4 (``fig:same-plot-circles``), the
Section 7.2 C0 bracket and the torus / six-set figures. Numbers checked here:
Section 7.2 (C0, C1, C2 attracting, C_NS a saddle; nearby starts track each
attracting circle for five million P returns), the Table 1 entries (checked
again in common_circles_table), and two bounds of the 2026-09-30 text,
Section 6 ("independent off-grid defects below 3e-14") and Section 6.2
("off-grid P defects below 3e-14").

Computation
-----------
1. Seeds (A_old solutions used only as Newton initial guesses):
   C_NS and C0 at their native 384 nodes; C1 and C2 resampled from 1024 to
   2048 nodes (scipy.signal.resample), as in the legacy port.
2. ``circles.quality.solve_and_verify`` under A_sym at exactly h = H_COMMON =
   0x1.1a3ba86837a39p-20: Newton correction (tol 2e-11, 18 iterations,
   in-place LU), on-grid-offset quality, FFT check on max(4096, 4M) points and
   the legacy gate (max defect < 1e-10, tail < 1e-8, tangent > 1e-8,
   memory > 0). The C0 and C_NS seed files store h one ulp lower
   (0x1.1a3ba86837a38p-20); that value is recorded, never used.
3. Normal rates (``circles.cocycle.normal_rate_trials``) for all four
   circles: phases 0 and 0.713, horizons 65536 and 131072 P returns, frame
   seed 2, spline grid 16384, pull 8192; a rate counts as a sign beyond
   1e-7 per P return (stored in every trial). The Table 1 leading rate is the
   first weighted rate of the (131072, phase 0) trial.
4. Basin screen: for C0, C1, C2 and nodes 20 and 100 of K1, a start
   K1[node] + 1e-6 u (u a unit normal vector from default_rng(10514), drawn in
   that order) is iterated for 5e6 P returns (kernels.trajectories); the 64
   samples of the final 4096 returns before 1e6 and 5e6 are projected onto
   each circle pair (circles.project).

Manuscript version (``paper``)
------------------------------
The SIADS revision of 2026-11-24 (Table 1, Tables SM4 and SM5) discards
100,000 P returns and measures 10^6 and 10^7 returns at phases 0 and 0.713
(``PAPER_RATES``); the Table 1 rate is the first weighted rate of the
(10^7, phase 0) trial. The cocycle is formed and reduced in chunks of 2^17
returns (``rate_chunk``, ``diagnostics.streamed_normal_rates``), as in the
computation of the manuscript values. The full manuscript run checks the
circle pairs and every weighted and ordinary rate vector bit for bit against
the saved 10^7-iteration runs (``diagnostics.long_window_checks``; lyapunov_uniform_10m_2026-11-24
phase2.circles() with PULL = 100000).

Inputs
------
inputs/frozen/model/exact_model.json; inputs/frozen/circles_h1p0514/*.npz.

Outputs
-------
data/C_NS.npz, C0.npz, C1.npz, C2.npz   circle pairs (K1, K2, omega, h)
data/invariance.json                   Newton, quality and gate records
data/normal_rates.json                 normal-rate trials, sign counts, Table 1 rate
data/basin_screen.json                 basin screen distances
data/basin_screen_orbits.npz           the sampled basin-screen orbits

Legacy source
-------------
RMSProp-Dynamics/investigations/symmetric_routes_to_chaos_2026-09-27/code/
port_h10514_three_circles.py, plot_h10514_four_circles.py (C_NS correction),
classify_h10514_three_circle_normals.py, screen_h10514_three_basins.py, and the
unsaved heredoc AF.normal_rates(K1,K2,omega,h,horizons=(65536,131072)) that
produced the C_NS rate (now saved code here).

Evidence: REPRODUCIBLE_FLOATING_POINT (Newton residuals, sampled defects and
finite-horizon normal rates; no interval enclosure).
"""

from dataclasses import dataclass, field, replace
from pathlib import Path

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
from rmsprop_dynamics.io.manifest import sha256_array
from rmsprop_dynamics.kernels.trajectories import TrajectoryWindowOptions, trajectory_windows
from rmsprop_dynamics.model.spec import a_sym_spec, load_exact_model
from rmsprop_dynamics.verification import (check_band, check_bitwise, check_bound, check_close, check_equal,
                                       check_rounds_to, check_true, info)
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "circles_h1p0514"
TITLE = "Circle pairs C_NS, C0, C1, C2 at h = 1.0514e-6"
REQUIRES = ()
PAPER_FIGURES = {}
# Options of the submitted manuscript's version (``reproduce.py run``).
# design_width_pt is the printed width the figure was laid out for; see plotting.paper.
# Manuscript normal-rate protocol (Tables 1, SM4, SM5): 100,000 P returns discarded, 10^6 and 10^7 measured.
PAPER_RATES = NormalRateOptions(pull=PAPER_DISCARD_FLOOR, horizons=(PAPER_MEASURE // 10, PAPER_MEASURE),
                                sign_threshold=1e-7)
PAPER_OPTIONS = dict(rates=PAPER_RATES, table_horizon=PAPER_MEASURE, rate_chunk=CHUNK)

CIRCLES = ("C_NS", "C0", "C1", "C2")
SEEDS = (("C_NS", "circles_h1p0514/C_NS_filled_1.051400000000_accepted.npz", None),
         ("C0", "circles_h1p0514/C0_1.05140000.npz", None),
         ("C1", "circles_h1p0514/C1_1.05140000.npz", 2048),
         ("C2", "circles_h1p0514/C2_1.05140000.npz", 2048))


@dataclass(frozen=True)
class QuickSettings:
    """Reduced settings of the quick run (seconds instead of minutes).

    Fields
    ------
    seed_nodes      nodes of C1, C2 (None = the native 1024; these grids are
                    aliased, FFT off-grid defect about 1.8e-9)
    max_offgrid     relaxed off-grid gate bound for those grids (1e-8)
    rate_horizons   (8192, 16384);  rate_pull 1024;  rate_grid 4096
    table_horizon   16384
    basin_checkpoints  (20000, 50000)
    basin_bounds    per-circle distance bounds at those checkpoints (1e-4 for all)
    projection_grid 8192
    """

    seed_nodes: object = None
    max_offgrid: float = 1e-8
    rate_horizons: tuple = (8192, 16384)
    rate_pull: int = 1024
    rate_grid: int = 4096
    table_horizon: int = 16384
    basin_checkpoints: tuple = (20_000, 50_000)
    basin_bounds: tuple = (("C0", (1e-4, 1e-4)), ("C1", (1e-4, 1e-4)), ("C2", (1e-4, 1e-4)))
    projection_grid: int = 8192


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of the shared circle workflow (defaults = legacy values).

    Fields
    ------
    h_hex               learning rate as a hex float (H_COMMON = 1.0514e-6)
    one_minus_beta      'runtime' (1.0-0.98, the legacy model.py and kernel.cpp
                        convention) or 'literal' (0.02)
    seeds               (name, frozen path, nodes or None) per circle; C1, C2
                        are resampled to 2048 nodes
    correction          CircleCorrectionOptions (tol 2e-11, 18 iterations)
    quality             QualityOptions (m = max(2048, 4M), three offsets)
    verification        FFTVerificationOptions (m = max(4096, 4M), as the legacy scripts)
    gate                InvarianceGateOptions (1e-10, 1e-8, 1e-8, 0)
    rates               NormalRateOptions (grid 16384, pull 8192, horizons
                        (65536, 131072), frame seed 2, sign threshold 1e-7 per P)
    rate_phases         normal-rate start phases (0, 0.713)
    table_horizon, table_phase   trial whose first weighted rate is the Table 1
                        leading rate (131072, 0)
    rate_chunk          0 (default): the cocycle of each trial is formed at once
                        (``circles.cocycle.normal_rate_trials``); n > 0: it is formed and
                        reduced in chunks of n returns (``diagnostics.streamed_normal_rates``,
                        the manuscript computation with n = 2^17)
    basin_circles       circles screened (C0, C1, C2)
    basin_phase_nodes   K1 nodes of the starts (20, 100)
    basin_amplitude     displacement norm (1e-6)
    basin_seed          numpy default_rng seed of the directions (10514)
    basin_checkpoints   P returns at which windows end (1e6, 5e6)
    basin_window, basin_stride   window length and stride (4096, 64)
    basin_bounds        per circle, the bound on the max distance to its own
                        circle at each checkpoint: C0 (1e-5, 1e-7) (C0
                        contracts only at about -1.2e-6 per P), C1 and C2
                        (1e-10, 1e-10)
    projection          ProjectionOptions (grid 32768, 8 Newton steps)
    legacy_omega_atol   omega vs legacy checkpoint (1e-14)
    legacy_node_atol    node values vs legacy checkpoint (1e-12, the stated target)
    legacy_rate_atol, legacy_rate_rtol   weighted rates vs legacy receipt (1e-10, 1e-8)
    legacy_start_atol   basin starts vs legacy (1e-13)
    legacy_c0_distance_rtol   C0 basin distances vs legacy (1e-9; C0 is bitwise legacy)
    legacy_distance_band      C1/C2 basin distances vs legacy (5e-11, projection accuracy)
    quick_settings      QuickSettings used when quick = True
    """

    h_hex: str = H_COMMON.hex()
    one_minus_beta: str = "runtime"
    seeds: tuple = SEEDS
    correction: CircleCorrectionOptions = CircleCorrectionOptions()
    quality: QualityOptions = QualityOptions()
    verification: FFTVerificationOptions = FFTVerificationOptions(min_test_nodes=4096)
    gate: InvarianceGateOptions = InvarianceGateOptions()
    rates: NormalRateOptions = NormalRateOptions(horizons=(65536, 131072), sign_threshold=1e-7)
    rate_phases: tuple = (0.0, 0.713)
    table_horizon: int = 131072
    table_phase: float = 0.0
    rate_chunk: int = 0
    basin_circles: tuple = ("C0", "C1", "C2")
    basin_phase_nodes: tuple = (20, 100)
    basin_amplitude: float = 1e-6
    basin_seed: int = 10514
    basin_checkpoints: tuple = (1_000_000, 5_000_000)
    basin_window: int = 4096
    basin_stride: int = 64
    basin_bounds: tuple = (("C0", (1e-5, 1e-7)), ("C1", (1e-10, 1e-10)), ("C2", (1e-10, 1e-10)))
    projection: ProjectionOptions = field(default_factory=ProjectionOptions)
    legacy_omega_atol: float = 1e-14
    legacy_node_atol: float = 1e-12
    legacy_rate_atol: float = 1e-10
    legacy_rate_rtol: float = 1e-8
    legacy_start_atol: float = 1e-13
    legacy_c0_distance_rtol: float = 1e-9
    legacy_distance_band: float = 5e-11
    quick_settings: QuickSettings = QuickSettings()

    def __post_init__(self):
        super().__post_init__()
        require(tuple(s[0] for s in self.seeds) == CIRCLES, "rmsprop_dynamics:circles_h1p0514:BadSeeds",
                f"seeds must be given for {CIRCLES}")
        require(self.one_minus_beta in ("runtime", "literal"), "rmsprop_dynamics:circles_h1p0514:BadOneMinusBeta",
                f"one_minus_beta={self.one_minus_beta!r}")
        require(self.rate_chunk >= 0, "rmsprop_dynamics:circles_h1p0514:BadChunk", f"rate_chunk={self.rate_chunk}")
        require(self.table_horizon in self.rates.horizons and self.table_phase in self.rate_phases,
                "rmsprop_dynamics:circles_h1p0514:BadTableTrial", "the Table 1 trial must be among the computed trials")
        bounds = dict(self.basin_bounds)
        require(set(bounds) == set(self.basin_circles)
                and all(len(b) == len(self.basin_checkpoints) for b in bounds.values()),
                "rmsprop_dynamics:circles_h1p0514:BadBasinBounds", "one bound per basin circle and checkpoint")


def _quick(options):
    """Apply options.quick_settings when quick = True (module docstring)."""
    if not options.quick:
        return options
    q = options.quick_settings
    seeds = tuple((name, path, q.seed_nodes if nodes else None) for name, path, nodes in options.seeds)
    return replace(options, seeds=seeds, gate=replace(options.gate, max_offgrid=q.max_offgrid),
                   rates=replace(options.rates, horizons=tuple(q.rate_horizons), pull=q.rate_pull, grid=q.rate_grid),
                   table_horizon=q.table_horizon, basin_checkpoints=tuple(q.basin_checkpoints),
                   basin_bounds=q.basin_bounds, projection=replace(options.projection, grid=q.projection_grid))


def run(options=None):
    """Correct, verify and classify the four circles; run the basin screen."""
    options = _quick(options or Options())
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options)
    model = load_exact_model(ctx.exact_model_path())
    spec = a_sym_spec(model, options.one_minus_beta)
    reference = ctx.reference()
    legacy = reference["legacy_circles"]
    paper = reference["paper"]
    h = float.fromhex(options.h_hex)
    ctx.check(check_equal("h (hex)", h.hex(), paper["h"]["hex"], paper["h"]["source"]),
              check_equal("h == 1.0514e-6", h, float(paper["h"]["value"]), paper["h"]["source"]))

    pairs, rows = {}, []
    for name, relative, nodes in options.seeds:
        seed = load_circle_pair(ctx.frozen(relative), h=h, label=name)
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
                   max_node_distance_to_A_old_seed=guess_distance)
        rows.append(row)
        _check_circle(ctx, options, name, row, verified, legacy[name], paper)
    check_long_window_arrays(ctx, *(f"{name}.npz" for name in CIRCLES))
    ctx.save_json("invariance.json", dict(
        evidence="REPRODUCIBLE_FLOATING_POINT", map="G(X,W) with gradient A_sym X; P = G o G",
        newton_tolerance=options.correction.tolerance,
        h_hex=h.hex(), seed_file_h_note=(f"C_NS and C0 seed files store h = {H_COMMON_SEED_FILES.hex()} "
                                         f"(one ulp below H_COMMON); all corrections use {h.hex()}"),
        rows=rows))

    _normal_rates(ctx, options, spec, h, pairs, reference)
    _basin_screen(ctx, options, spec, h, pairs, reference)
    return ctx.finish(model_binding(spec, model))


def _check_circle(ctx, options, name, row, verified, legacy, paper):
    result = verified.correction
    source = legacy["source"]
    # correct_circle_pair raises on failure (raise_on_failure=True), so convergence is recorded, not judged.
    ctx.check(info(f"{name}: Newton converged", result.converged, "the corrector raises on failure"),
              info(f"{name}: Newton iterations", result.iterations,
                   f"legacy iterations {legacy['corrector_iterations']}"),
              info(f"{name}: residual (initial, final)", [result.initial_residual, result.residual],
                   f"legacy nodal residual {legacy['nodal_residual']}"),
              info(f"{name}: seed h (hex)", row["seed_h_hex"], "stored in the frozen A_old seed"),
              info(f"{name}: max node distance to A_old seed", row["max_node_distance_to_A_old_seed"]),
              check_true(f"{name}: numerical invariance gate", verified.gate.passed,
                         f"legacy gate {verified.gate.as_dict()['thresholds']}"))
    if options.quick:
        return
    independent = verified.independent
    ctx.check(check_bound(f"{name}: independent off-grid exchange defect", independent.offgrid,
                          paper["independent_offgrid_bound"]["source"], upper=paper["independent_offgrid_bound"]["value"]),
              check_bound(f"{name}: independent off-grid P defect", independent.return_offgrid,
                          paper["offgrid_P_defect_bound"]["source"], upper=paper["offgrid_P_defect_bound"]["value"]),
              check_equal(f"{name}: nodes", result.nodes, legacy["nodes"], source, mode="config"),
              check_close(f"{name}: omega vs legacy A_sym", result.omega, legacy["omega"], source,
                          atol=options.legacy_omega_atol),
              check_close(f"{name}: fingerprint K1 nodes vs legacy A_sym", result.k1[legacy["fingerprint_nodes"]],
                          np.asarray(legacy["fingerprint_K1"]), source, atol=options.legacy_node_atol,
                          note="16 equally spaced nodes; target max node difference below 1e-12"),
              check_close(f"{name}: fingerprint K2 nodes vs legacy A_sym", result.k2[legacy["fingerprint_nodes"]],
                          np.asarray(legacy["fingerprint_K2"]), source, atol=options.legacy_node_atol),
              check_bitwise(f"{name}: K1 content sha256", sha256_array(result.k1), legacy["K1_content_sha256"],
                            source, decisive=False,
                            note="legacy A X used BLAS; the fingerprint and full-node tolerance checks decide"),
              check_bitwise(f"{name}: K2 content sha256", sha256_array(result.k2), legacy["K2_content_sha256"],
                            source, decisive=False,
                            note="legacy A X used BLAS; the fingerprint and full-node tolerance checks decide"))
    legacy_root = ctx.paths.legacy_root  # RMSPROP_LEGACY_ROOT, optional; never required
    if legacy_root is not None:
        # Reference sources are recorded as 'RMSProp-Dynamics/<path>'; drop the leading
        # project-folder name to resolve the file under RMSPROP_LEGACY_ROOT.
        path = Path(legacy_root) / Path(*Path(source).parts[1:])
        if path.is_file():
            with np.load(path) as z:
                difference = float(np.max([np.max(np.abs(result.k1 - z["K1"])), np.max(np.abs(result.k2 - z["K2"]))]))
            row["max_node_distance_to_legacy_A_sym"] = difference
            ctx.check(check_bound(f"{name}: max node difference to legacy A_sym checkpoint (all nodes)",
                                  difference, f"{source} (optional, RMSPROP_LEGACY_ROOT)",
                                  upper=options.legacy_node_atol))
            return
    ctx.check(info(f"{name}: full legacy node comparison", "skipped",
                   "set RMSPROP_LEGACY_ROOT to compare every node with the legacy checkpoint"))


def _normal_rates(ctx, options, spec, h, pairs, reference):
    legacy = reference["legacy_normal_rates"]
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
        if name in legacy["trials"] and ctx.options.version != "paper":
            reference_trials = {(t["horizon"], t["phase"]): t for t in legacy["trials"][name]}
            ours = np.array([t["weighted"] for t in trials.trials])
            theirs = np.array([reference_trials[(t["horizon"], t["phase"])]["weighted"] for t in trials.trials])
            ctx.check(check_close(f"{name}: weighted normal rates vs legacy ({len(trials.trials)} trials x 5)", ours,
                                  theirs, legacy["source"], atol=options.legacy_rate_atol,
                                  rtol=options.legacy_rate_rtol))
    check_long_window_values(ctx, "normal rates", values)
    ctx.save_json("normal_rates.json", dict(
        evidence="REPRODUCIBLE_FLOATING_POINT", time_unit="per P return", h_hex=h.hex(),
        method="weighted Birkhoff averages of QR log growth of the 5x5 normal return cocycle (circles.cocycle)",
        options=dict(phases=list(options.rate_phases), horizons=list(options.rates.horizons), grid=options.rates.grid,
                     pull=options.rates.pull, frame_seed=options.rates.frame_seed,
                     sign_threshold=options.rates.sign_threshold, chunk=options.rate_chunk),
        C_NS_note=reference["C_NS_rate_provenance"], rows=rows))


def _basin_screen(ctx, options, spec, h, pairs, reference):
    legacy = reference["legacy_basin_screen"]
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
        evidence="REPRODUCIBLE_FLOATING_POINT", h_hex=h.hex(), random_generator=f"numpy.default_rng({options.basin_seed})",
        displacement_norm=options.basin_amplitude, starts=starts.tolist(), window=options.basin_window,
        stride=options.basin_stride, distance_bounds=dict((k, list(v)) for k, v in options.basin_bounds), rows=rows,
        not_claimed="Finite orbits approaching a circle; no basin or attraction theorem."))
    matched = all(c["matched_start"] for r in rows for c in r["checks"])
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
    shape = [len(rows), [len(r["checks"]) for r in rows]]
    legacy_shape = [len(legacy["rows"]), [len(r["checks"]) for r in legacy["rows"]]]
    ctx.check(check_equal("basin screen: starts and checkpoints match the legacy screen", shape, legacy_shape,
                          legacy["source"], mode="exact"))
    if shape != legacy_shape:
        return
    ctx.check(check_close("basin screen: starts vs legacy", starts, np.asarray(legacy["starts"]), legacy["source"],
                          atol=options.legacy_start_atol,
                          note="starts are built from the corrected circles; C1/C2 differ at rounding level"))
    for row, old in zip(rows, legacy["rows"]):
        for check, old_check in zip(row["checks"], old["checks"]):
            require(check["returns_per_P"] == old_check["returns_per_P"], "rmsprop_dynamics:circles_h1p0514:CheckpointMismatch",
                    "basin checkpoints differ from the legacy screen")
            own = check["distances"][row["source_circle"]]["maximum"]
            key = (f"basin start {row['start_index']} ({row['source_circle']}, node {row['phase_node']}) "
                   f"at {check['returns_per_P']}: max distance vs legacy")
            if row["source_circle"] == "C0":
                # C0 is bitwise equal to the legacy checkpoint, so the start and orbit are too.
                ctx.check(check_close(key, own, old_check["own_distance_maximum"], legacy["source"],
                                      rtol=options.legacy_c0_distance_rtol))
            else:
                ctx.check(check_band(key, own, old_check["own_distance_maximum"], legacy["source"],
                                     abs_band=options.legacy_distance_band,
                                     note="distances at the projection-accuracy level (about 1e-11)"))
