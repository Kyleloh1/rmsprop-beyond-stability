"""Continuation of symmetric period-two orbits from the four asymptotic corners (Figure 2).

For each corner class s1 = (+++), s2 = (++-), s3 = (+-+), s4 = (+--) the admissibility margins are
checked, the seed s/2 - c s/|A s| is corrected at kappa = 4e-4, 2e-4, 1e-4 (rho = 2500, 5000, 1e4),
the kappa = 1e-4 seed is continued toward smaller h, and every node is evaluated with its folds and
stability changes. The plotted path has the corner marker at node 0, the fold marker at the node
nearest in X to the first accepted fold (the end of sheet 1), and at the last node the threshold
marker when the path reached the origin, otherwise the numerical-endpoint marker. An endpoint at
kappa_min is not a limit of the family.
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
    """Options of the four-corner continuation; the defaults are the values of the saved runs."""

    corners: tuple = CORNER_LABELS
    seed_kappas: tuple = (4.0e-4, 2.0e-4, 1.0e-4)  # corner-seed parameters; the last seeds the continuation
    seed: SeedOptions = SeedOptions()
    palc: PalcOptions = PalcOptions()
    stability: StabilityOptions = StabilityOptions()
    folds: FoldOptions = FoldOptions()
    crossing: CrossingOptions = CrossingOptions()
    refine_crossings: bool = True  # refine stability changes that do not straddle a fold
    reduced_gate: float = REDUCED_GATE  # reduced-residual gate
    full_gate: float = FULL_GATE  # one-step full-map residual gate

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
    """One corner-seeded path with its plotted markers."""

    corner: CornerClass = None
    seeds: CornerSeed = None  # corrected large-h seeds and asymptotic errors
    path: PalcPath = None
    analysis: BranchAnalysis = None
    order: np.ndarray = None  # (n,) node order from the corner; the merged path already starts there, so 0..n-1
    sheet: np.ndarray = None  # (n,) 1 up to and including the fold node, 2 after it
    fold_index: int = -1  # node nearest the first accepted fold, or -1
    markers: tuple = ()  # (index, label), label 'full_corner', 'fold', 'threshold' or 'unresolved'
    endpoint: str = ""  # 'threshold' (origin reached) or 'unresolved'

    @property
    def rho(self):
        """rho of the ordered nodes."""
        return np.asarray(self.analysis.rho)[self.order]

    @property
    def x(self):
        """Canonical X of the ordered nodes, (n, 3)."""
        return np.asarray(self.analysis.x)[self.order]

    @property
    def w(self):
        """W = |A X| of the ordered nodes, (n, 3)."""
        return np.asarray(self.analysis.w)[self.order]

    @property
    def status(self):
        """Line-style status of the ordered nodes."""
        return tuple(self.analysis.status[i] for i in self.order)

    @property
    def fold(self):
        """First accepted FoldPoint, or None."""
        folds = self.analysis.accepted_folds
        return folds[0] if folds else None


def corner_path_markers(analysis, path, fold, order):
    """Sheets and markers of a corner path: (sheet, fold_index, markers, endpoint).

    The endpoint is 'threshold' when the kappa-increasing run stopped at the origin, otherwise
    'unresolved'.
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
    """Flip X_j to -X_j where that brings it closer to the previous node (plotting only); (n, d) -> (n, d)."""
    x = np.array(x, dtype=float, copy=True)
    for j in range(1, len(x)):
        if np.linalg.norm(x[j] + x[j - 1]) < np.linalg.norm(x[j] - x[j - 1]):
            x[j] = -x[j]
    return x


def status_runs(status):
    """Runs of constant line-style status as (status, first, last) node indices to draw.

    A run [start, end) is drawn over nodes max(0, start-1) .. min(n-1, end), so consecutive runs share
    their joining nodes.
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
    """Result of continue_from_corners; converged means every requested path passes its residual gates."""

    problem: object = None
    classes: tuple = ()  # all four CornerClass
    paths: object = None  # read-only mapping label -> CornerPath, requested corners only


def continue_from_corners(problem, options=CornerContinuationOptions()):
    """Seed at the asymptotic corners of a d = 3 problem and continue toward smaller h (Figure 2)."""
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
        # The merged path starts with the end of the kappa-decreasing run, which is at the corner.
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
