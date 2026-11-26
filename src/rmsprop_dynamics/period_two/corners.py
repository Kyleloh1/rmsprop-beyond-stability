"""Continuation of symmetric period-two orbits from the four asymptotic corners (Figure 2).

Computation
-----------
For each geometric corner class s in (s1, s2, s3, s4) = ((+++), (++-), (+-+), (+--)):

1. check admissibility s_i (A s)_i > 0;
2. correct the asymptotic seed X_s(c) = s/2 - c s/|A s| at kappa = 4e-4, 2e-4,
   1e-4 (rho = 2500, 5000, 1e4) by bounded least squares;
3. continue the kappa = 1e-4 seed in both kappa directions by pseudo-arclength
   continuation (``continuation.continue_seed``) toward smaller h;
4. evaluate residuals and Floquet multipliers at every node, refine folds and
   stability changes (``continuation.analyze_path``);
5. assemble the plotted path exactly as the published figure: node 0 carries
   the corner marker; the node nearest (in X) to the first accepted fold
   carries the fold marker and ends sheet 1; the last node carries the
   threshold marker when the path reached the origin, otherwise the
   numerical-endpoint marker.

Conventions
-----------
rho = h/h_* with h_* = 2 eps / lambda_max(A); kappa = 1/rho. Multipliers per P = G o G.
X and -X are the two nodes of one orbit; ``align_representatives`` chooses the
sign continuously along a path for plotting (MATLAB alignCornerNodeRepresentatives).

Arithmetic
----------
binary64 throughout (see ``symmetric`` and ``continuation``); marker placement
uses Euclidean distances in X.

Not claimed
-----------
Floating-point continuation. "Fold", "threshold" and "endpoint" are numerical
labels; a continuation endpoint at kappa_min is not a limit of the family.

Legacy source
-------------
period_two_synthesis.seed_stage / continuation_stage (corner seeds and PALC),
focused_revision.build_corner_points (markers and sheets) and
plot_focused_period_two_revision.m (alignCornerNodeRepresentatives, plotStatusRuns).
"""

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from ..errors import require
from ..results import History, ResultBase, freeze
from .continuation import (BranchAnalysis, CrossingOptions, FoldOptions, PalcOptions, PalcPath, analyze_path,
                           continue_seed)
from .symmetric import (CORNER_LABELS, FULL_GATE, REDUCED_GATE, CornerClass, CornerSeed, SeedOptions,
                        StabilityOptions, _positive, corner_classes, corner_seeds)


@dataclass(frozen=True)
class CornerContinuationOptions:
    """Options of the four-corner continuation.

    Fields (defaults = legacy values)
    ------
    corners          labels to continue ('s1','s2','s3','s4')
    seed_kappas      corner-seed parameters (4e-4, 2e-4, 1e-4); the last seeds the PALC
    seed             SeedOptions of the corner least-squares corrections
    palc             PalcOptions (ds0 0.012, ds_max 0.035, max_steps 5000, kappa_min 1e-4)
    stability        StabilityOptions (strict 1e-6, loose 1e-4)
    folds            FoldOptions (Levenberg-Marquardt refinement)
    crossing         CrossingOptions (unit-circle crossings)
    refine_crossings refine stability changes that do not straddle a fold
    reduced_gate     reduced-residual gate (legacy REDUCED_GATE 2e-10)
    full_gate        one-step full-map residual gate (legacy FULL_GATE 2e-10)
    """

    corners: tuple = CORNER_LABELS
    seed_kappas: tuple = (4.0e-4, 2.0e-4, 1.0e-4)
    seed: SeedOptions = SeedOptions()
    palc: PalcOptions = PalcOptions()
    stability: StabilityOptions = StabilityOptions()
    folds: FoldOptions = FoldOptions()
    crossing: CrossingOptions = CrossingOptions()
    refine_crossings: bool = True
    reduced_gate: float = REDUCED_GATE
    full_gate: float = FULL_GATE

    def __post_init__(self):
        require(isinstance(self.corners, tuple) and set(self.corners) <= set(CORNER_LABELS) and len(self.corners) > 0,
                "rmsprop_dynamics:period_two:BadCorners", f"corners={self.corners}")
        require(len(self.seed_kappas) > 0 and all(0 < k < 1 for k in self.seed_kappas),
                "rmsprop_dynamics:period_two:BadSeedKappas", f"seed_kappas={self.seed_kappas}")
        require(self.seed_kappas[-1] >= self.palc.kappa_min, "rmsprop_dynamics:period_two:BadSeedKappas",
                "the continuation seed kappa must not lie below kappa_min")
        require(isinstance(self.seed, SeedOptions) and isinstance(self.palc, PalcOptions)
                and isinstance(self.stability, StabilityOptions) and isinstance(self.folds, FoldOptions)
                and isinstance(self.crossing, CrossingOptions), "rmsprop_dynamics:period_two:BadCornerOptions",
                "nested options have the wrong types")
        require(isinstance(self.refine_crossings, bool) and _positive(self.reduced_gate) and _positive(self.full_gate),
                "rmsprop_dynamics:period_two:BadCornerOptions", "refine_crossings must be bool and gates positive")


@dataclass(frozen=True)
class CornerPath(ResultBase):
    """One corner-seeded path with its plotted markers.

    Fields (besides ResultBase)
    ------
    corner       CornerClass
    seeds        CornerSeed (corrected large-h seeds and asymptotic errors)
    path         PalcPath
    analysis     BranchAnalysis
    order        (n,) int node order from the corner (0 = corner); the merged
                 PalcPath of a corner seed already starts at the corner, so
                 this is 0..n-1
    sheet        (n,) int, 1 up to and including the fold node, 2 after it
    fold_index   node index (in ``order``) nearest the first accepted fold, or -1
    markers      tuple of (index, label) with label in 'full_corner', 'fold',
                 'threshold', 'unresolved'
    endpoint     'threshold' (origin reached) or 'unresolved'
    """

    corner: CornerClass = None
    seeds: CornerSeed = None
    path: PalcPath = None
    analysis: BranchAnalysis = None
    order: np.ndarray = None
    sheet: np.ndarray = None
    fold_index: int = -1
    markers: tuple = ()
    endpoint: str = ""

    @property
    def rho(self):
        """rho of the ordered nodes."""
        return np.asarray(self.analysis.rho)[self.order]

    @property
    def x(self):
        """Canonical X of the ordered nodes (n,3)."""
        return np.asarray(self.analysis.x)[self.order]

    @property
    def w(self):
        """W = |A X| of the ordered nodes (n,3)."""
        return np.asarray(self.analysis.w)[self.order]

    @property
    def status(self):
        """Line-style status of the ordered nodes."""
        return tuple(self.analysis.status[i] for i in self.order)

    @property
    def fold(self):
        """First accepted FoldPoint or None."""
        folds = self.analysis.accepted_folds
        return folds[0] if folds else None


def corner_path_markers(analysis, path, fold, order):
    """Sheets and markers of a corner path (legacy focused_revision.build_corner_points).

    Inputs
    ------
    analysis : BranchAnalysis;  path : PalcPath (merged order starting at the corner)
    fold : FoldPoint or None;  order : (n,) node order from the corner

    Outputs
    -------
    (sheet (n,) int, fold_index, markers tuple of (index, label), endpoint label);
    the endpoint is 'threshold' when the kappa-increasing run stopped at the
    origin ('origin_threshold'), otherwise 'unresolved'.
    """
    n = len(order)
    x = np.asarray(analysis.x)[order]
    sheet = np.ones(n, dtype=int)
    markers = []
    fold_index = -1
    if fold is not None:
        fold_index = int(np.argmin(np.linalg.norm(x - np.asarray(fold.x), axis=1)))
        sheet[fold_index + 1:] = 2
        markers.append((fold_index, "fold"))
    markers.insert(0, (0, "full_corner"))
    endpoint = "threshold" if path.reasons[1] == "origin_threshold" else "unresolved"
    markers.append((n - 1, endpoint))
    return sheet, fold_index, tuple(markers), endpoint


def align_representatives(x):
    """Choose X or -X at each node so consecutive nodes are close (plotting only).

    Equations
    ---------
    X_j <- -X_j when ||X_j + X_{j-1}|| < ||X_j - X_{j-1}|| (after the previous
    node's choice). MATLAB alignCornerNodeRepresentatives.

    Inputs / Outputs
    ----------------
    (n,d) array -> (n,d) array.
    """
    x = np.array(x, dtype=float, copy=True)
    for j in range(1, len(x)):
        if np.linalg.norm(x[j] + x[j - 1]) < np.linalg.norm(x[j] - x[j - 1]):
            x[j] = -x[j]
    return x


def status_runs(status):
    """Index ranges of constant line-style status (MATLAB plotStatusRuns).

    Each run of equal status [start, end) is drawn over nodes
    max(0, start-1) .. min(n-1, end), so consecutive runs share their joining nodes.

    Inputs
    ------
    status : sequence of 'attracting' | 'unstable' | 'undefined'

    Outputs
    -------
    list of (status, first_index, last_index_inclusive) to draw.
    """
    n = len(status)
    runs = []
    start = 0
    for i in range(1, n + 1):
        if i == n or status[i] != status[start]:
            runs.append((status[start], max(0, start - 1), min(n - 1, i)))
            start = i
    return runs


@dataclass(frozen=True)
class CornerContinuation(ResultBase):
    """Result of ``continue_from_corners``.

    Fields (besides ResultBase; converged = every requested corner produced a
    path whose residual gates pass)
    ------
    problem      PeriodTwoProblem
    classes      tuple of CornerClass (all four)
    paths        read-only mapping label -> CornerPath (requested corners only)
    """

    problem: object = None
    classes: tuple = ()
    paths: object = None


def continue_from_corners(problem, options=CornerContinuationOptions()):
    """Seed at the asymptotic corners and continue toward smaller h (Figure 2).

    Inputs
    ------
    problem : PeriodTwoProblem (d = 3);  options : CornerContinuationOptions

    Outputs
    -------
    CornerContinuation.

    Legacy source
    -------------
    period_two_synthesis.seed_stage/continuation_stage restricted to the corner
    seeds (Case A there used the A_old Euler matrix; here the map is the one in
    ``problem.spec``), focused_revision.build_corner_points.
    """
    classes = corner_classes(problem.a)
    paths = {}
    history = History()
    for k, cls in enumerate(classes):
        if cls.label not in options.corners:
            continue
        seeds = corner_seeds(problem, cls, options.seed_kappas, options.seed)
        require(seeds.accepted[-1], "rmsprop_dynamics:period_two:SeedFailed",
                f"corner {cls.label}: least-squares seed at kappa={options.seed_kappas[-1]} not accepted")
        x0, k0 = np.array(seeds.x[-1]), float(options.seed_kappas[-1])
        path = continue_seed(problem, x0, k0, options.palc)
        analysis = analyze_path(problem, path, options.stability, options.folds, options.crossing,
                                options.refine_crossings, options.reduced_gate, options.full_gate)
        # The merged path starts with the end of the kappa-decreasing run, i.e. at the corner.
        require(path.kappa[0] <= k0, "rmsprop_dynamics:period_two:NotFromCorner",
                f"corner {cls.label}: merged path does not start at the corner")
        order = np.arange(path.size)
        folds = analysis.accepted_folds
        sheet, fold_index, markers, endpoint = corner_path_markers(analysis, path, folds[0] if folds else None,
                                                                   order)
        history = history.append(k, "nodes", path.size, cls.label)
        paths[cls.label] = CornerPath(schema="rmsprop-period-two-corner-path-v1", converged=analysis.converged,
                                      residual=analysis.residual, history=path.history, corner=cls, seeds=seeds,
                                      path=path, analysis=analysis, order=freeze(order, dtype=int),
                                      sheet=freeze(sheet, dtype=int),
                                      fold_index=fold_index, markers=markers, endpoint=endpoint)
    return CornerContinuation(schema="rmsprop-period-two-corner-continuation-v1",
                              converged=all(p.converged for p in paths.values()),
                              residual=max(p.residual for p in paths.values()), history=history,
                              problem=problem, classes=classes, paths=MappingProxyType(paths))
