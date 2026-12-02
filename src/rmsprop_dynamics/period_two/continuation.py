"""Pseudo-arclength continuation of symmetric period-two orbits, with fold and stability analysis.

The branch r(X, kappa) = 0 of symmetric.reduced_residual is followed in y = (X/x_scale, kappa/k_scale)
with kappa = 1/rho = h_*/h in (0, 1], which stays bounded where rho does not. The tangent t is the
last right singular vector of the scaled Jacobian, oriented along the previous tangent; the
predictor is y + ds t, and the corrector is Newton on F(y) = [R(y); t . (y - y_pred)] = 0 with a
backtracking line search. A fold is a sign change of the kappa component of t, refined by
Levenberg-Marquardt on [r; det D_X r] = 0. A stability change is a change of the strict unstable
count between consecutive defined nodes; when one count is zero it is refined by brentq on
max|mu| - 1 at fixed-rho corrections. Multipliers are per P = G o G return.

Step control (thresholds in PalcOptions): a failed corrector halves ds; an accepted step grows ds
after a quick, small, low-curvature correction away from a support boundary, a fold and the unit
circle, shrinks it after many iterations or high curvature, and otherwise caps it near those
features. A run stops on landing at kappa_min, at the origin (kappa >= 1 and small X), at the
computational boundary, on returning to its first point (closed isola) or after max_steps. A stop
caused by a threshold, cap or corrector failure does not mean that the family ends there.

Three details of the saved runs are kept. The corrector tests ||F||_inf < corrector_tol only at the
start of each iteration, so a corrector that would converge on its last update counts as failed.
The kappa_min landing accepts a cost strictly below 1e-18, the corner seeds a cost <= 1e-18. A
multiplier evaluation that raises counts as near the unit circle in the step control (the saved
runs caught every exception; here only RmspropError and LinAlgError are caught, and such nodes are
listed in PalcPath.near_unit_fallbacks).
"""

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
from numpy.linalg import norm, svd
from scipy.optimize import brentq, least_squares, linear_sum_assignment, root

from ..errors import RmspropError, require
from ..model.maps import matvec
from ..results import History, ResultBase, freeze, freeze_complex
from .symmetric import (FULL_GATE, REDUCED_GATE, SeedOptions, StabilityOptions, _positive, canonicalize,
                        evaluate_orbit, period_two_multipliers, reduced_residual, solve_reduced_least_squares)

LANDING_OPTIONS = SeedOptions(bound=0.499999999, xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=800,
                              max_cost=1e-18, accept_equal=False)


@dataclass(frozen=True)
class PalcOptions:
    """Settings of the pseudo-arclength continuation: steps, scales, corrector, step control, stopping rules.

    The defaults are the values of the saved runs.
    """

    ds0: float = 0.012  # initial step in y
    ds_min: float = 2.0e-6
    ds_max: float = 0.035
    max_steps: int = 5000  # step attempts per direction
    kappa_min: float = 1.0e-4  # lower landing parameter (rho = 1e4)
    x_scale: float = 0.5
    k_scale: float = 1.0
    corrector_tol: float = 2.0e-11  # sup-norm tolerance on the augmented residual F
    corrector_max_iter: int = 18  # Newton iterations; the last update is not tested
    line_search_min: float = 2.0 ** -12  # smallest line-search factor
    corrector_kappa_box: tuple = (-0.05, 1.05)  # open kappa interval allowed during correction
    corrector_x_box: float = 0.505  # max|X| allowed during correction
    landing: SeedOptions = LANDING_OPTIONS  # kappa_min landing solve (accepts cost < 1e-18)
    landing_clip: float = 0.499999998  # clip of the landing initial guess
    origin_x_tol: float = 1.0e-2  # a point with kappa >= 1 and ||X||_inf below this is set to the origin
    grow_max_iter: int = 4  # grow ds by grow_factor after at most this many iterations,
    grow_correction_ratio: float = 0.1  # a correction below this times ds,
    grow_curvature: float = 4.0  # and tangent curvature |t_new - t|/ds below this
    grow_factor: float = 1.25
    shrink_min_iter: int = 8  # shrink ds by shrink_factor after more iterations than this,
    shrink_curvature: float = 10.0  # or curvature above this
    shrink_factor: float = 0.65
    near_boundary_tol: float = 3.0e-5  # min(|X|, |A X|) below this is near a support boundary
    near_fold_tol: float = 0.08  # |t_kappa| below this is near a fold
    near_unit_tol: float = 5.0e-3  # some |mu| within this of 1 is near the unit circle
    boundary_fold_cap: float = 0.004  # ds cap near a boundary or fold
    near_unit_cap: float = 0.006  # ds cap near the unit circle
    # Floor of the curvature shrink. With 0, the rule of the saved runs, the s1 corner traversal of
    # Figure 2 stalls at ds_min after its fold (5002 nodes, 'max_steps'); Figure 2 uses 1e-3.
    curvature_ds_floor: float = 0.0
    stop_kappa_high: float = 1.015  # after acceptance, stop when kappa leaves (stop_kappa_low, stop_kappa_high)
    stop_kappa_low: float = -0.005
    stop_x: float = 0.50001  # or max|X| >= stop_x
    isola_min_points: int = 50  # closed isola: more points than this,
    isola_min_arc: float = 0.5  # arclength above this,
    isola_distance_factor: float = 3.0  # and within this times ds of the first point
    stability: StabilityOptions = StabilityOptions()  # used by the near-unit-circle test

    def __post_init__(self):
        """Check the signs, ranges and types of all settings."""
        area = "rmsprop_dynamics:period_two:BadPalcOptions"
        require(_positive(self.ds_min) and self.ds_min <= self.ds0 <= self.ds_max, area,
                "need 0 < ds_min <= ds0 <= ds_max")
        for name in ("max_steps", "corrector_max_iter", "isola_min_points", "grow_max_iter", "shrink_min_iter"):
            value = getattr(self, name)
            require(isinstance(value, (int, np.integer)) and value > 0, area, f"{name}={value} must be a positive int")
        require(_positive(self.kappa_min) and self.kappa_min < 1, area, f"kappa_min={self.kappa_min}")
        for name in ("x_scale", "k_scale", "corrector_tol", "line_search_min", "corrector_x_box", "landing_clip",
                     "origin_x_tol", "grow_correction_ratio", "grow_curvature", "shrink_curvature",
                     "near_boundary_tol", "near_fold_tol", "near_unit_tol", "boundary_fold_cap", "near_unit_cap",
                     "stop_x", "isola_min_arc", "isola_distance_factor"):
            require(_positive(getattr(self, name)), area, f"{name}={getattr(self, name)} must be positive")
        require(self.line_search_min <= 1, area, "line_search_min must be <= 1")
        require(len(self.corrector_kappa_box) == 2 and self.corrector_kappa_box[0] < self.corrector_kappa_box[1],
                area, f"corrector_kappa_box={self.corrector_kappa_box}")
        require(self.landing_clip < 0.5 and self.stop_x > 0.5, area, "need landing_clip < 1/2 < stop_x")
        require(self.grow_factor >= 1 and 0 < self.shrink_factor < 1, area, "need grow_factor >= 1 > shrink_factor > 0")
        require(np.isfinite(self.curvature_ds_floor) and 0 <= self.curvature_ds_floor <= self.ds_max, area,
                f"curvature_ds_floor={self.curvature_ds_floor}")
        require(self.stop_kappa_low < self.kappa_min < self.stop_kappa_high, area,
                "need stop_kappa_low < kappa_min < stop_kappa_high")
        require(isinstance(self.landing, SeedOptions) and isinstance(self.stability, StabilityOptions), area,
                "landing must be SeedOptions and stability StabilityOptions")


def scaled_y(x, kappa, options=PalcOptions()):
    """Return the scaled continuation variable y = (X/x_scale, kappa/k_scale) of a point, shape (d+1,)."""
    return np.r_[np.asarray(x, dtype=float) / options.x_scale, kappa / options.k_scale]


def physical_y(y, options=PalcOptions()):
    """Return the point (X, kappa) of a scaled variable y of shape (d+1,); the inverse of ``scaled_y``."""
    return options.x_scale * y[:-1], options.k_scale * float(y[-1])


def _scaled_system(y, problem, options):
    """Return r at the scaled point y and its (d, d+1) Jacobian with respect to y."""
    x, kappa = physical_y(y, options)
    r, jx, jk = reduced_residual(x, problem.c_from_kappa(kappa), problem.a, jacobian=True,
                                 dc=0.5 * problem.lambda_max)
    return r, np.c_[jx * options.x_scale, jk * options.k_scale]


def tangent_at(y, problem, previous=None, options=PalcOptions()):
    """Return the unit tangent of the branch at the scaled point y, shape (d+1,).

    It is the last right singular vector of the scaled Jacobian; its sign is chosen so that its inner
    product with ``previous`` is not negative, when ``previous`` is given.
    """
    _, j = _scaled_system(y, problem, options)
    _, _, vh = svd(j, full_matrices=True)
    t = vh[-1]
    t = t / norm(t)
    if previous is not None and np.dot(t, previous) < 0:
        t = -t
    return t


def palc_correct(y_pred, tangent, problem, options=PalcOptions()):
    """Correct a predicted point to the branch by Newton's method on F(y) = [R(y); t . (y - y_pred)] = 0.

    Returns (y, converged, iterations, last_correction_norm). Each update is damped by the first
    alpha = 1, 1/2, ... >= line_search_min whose trial point stays in the corrector box and reduces
    ||F||_2. converged is True when ||F||_inf < corrector_tol at the start of an iteration; as in the
    saved runs the last update is never tested, so after corrector_max_iter updates the result is not
    converged. A singular system or a failed line search also returns converged = False.
    """
    y = y_pred.copy()
    correction_norm = np.inf
    k_low, k_high = options.corrector_kappa_box
    for it in range(options.corrector_max_iter):
        r, j = _scaled_system(y, problem, options)
        g = np.r_[r, np.dot(tangent, y - y_pred)]
        if norm(g, np.inf) < options.corrector_tol:
            return y, True, it, correction_norm
        jac = np.vstack([j, tangent])
        try:
            delta = np.linalg.solve(jac, -g)
        except np.linalg.LinAlgError:
            return y, False, it, correction_norm
        correction_norm = norm(delta)
        alpha = 1.0
        old = norm(g)
        accepted = False
        while alpha >= options.line_search_min:
            yt = y + alpha * delta
            xt, kt = physical_y(yt, options)
            if not (k_low < kt < k_high and np.max(np.abs(xt)) < options.corrector_x_box):
                alpha *= 0.5
                continue
            rt = reduced_residual(xt, problem.c_from_kappa(kt), problem.a)
            gt = np.r_[rt, np.dot(tangent, yt - y_pred)]
            if norm(gt) < old:
                y = yt
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            return y, False, it, correction_norm
    return y, False, options.corrector_max_iter, correction_norm


def _near_unit(x, kappa, problem, options):
    """Return (near_unit, fallback) for the step control at one point of a branch.

    near_unit is True when some multiplier has | |mu| - 1 | < near_unit_tol or none is finite. fallback is
    True when the multipliers could not be evaluated, and near_unit is then set to True.
    """
    try:
        values, _ = period_two_multipliers(canonicalize(x), problem.h_from_kappa(kappa), problem.spec,
                                           options.stability)
    except (RmspropError, np.linalg.LinAlgError):
        return True, True
    finite = values[np.isfinite(values)]
    return (not len(finite)) or bool(np.min(np.abs(np.abs(finite) - 1.0)) < options.near_unit_tol), False


def continue_direction(problem, x0, k0, direction, options=PalcOptions()):
    """Follow the branch from (x0, k0), starting with kappa increasing (+1, smaller h) or decreasing (-1).

    Returns (points, reason, history). Each point is a dict with y, tangent, ds, iterations, correction
    and near_unit_fallback, the first being the starting point. reason says why the run stopped:
    'max_steps', 'corrector_failed', 'kappa_min', 'origin_threshold', 'computational_boundary' or
    'closed_isola' (the module docstring explains them). The branch may turn around at a fold.
    """
    require(direction in (-1, 1, -1.0, 1.0), "rmsprop_dynamics:period_two:BadDirection", f"direction={direction}")
    require(np.isfinite(k0) and 0 < k0 <= 1, "rmsprop_dynamics:period_two:BadKappa", f"k0={k0}")
    y = scaled_y(x0, k0, options)
    t = tangent_at(y, problem, options=options)
    if direction * t[-1] < 0:
        t = -t
    ds = options.ds0
    points = [dict(y=y.copy(), tangent=t.copy(), ds=0.0, iterations=0, correction=0.0, near_unit_fallback=False)]
    history = History()
    reason = "max_steps"
    total_arc = 0.0
    for attempt in range(options.max_steps):
        y_pred = y + ds * t
        y_new, ok, nit, corr = palc_correct(y_pred, t, problem, options)
        if not ok:
            history = history.append(attempt, "rejected_ds", ds)
            ds *= 0.5
            if ds < options.ds_min:
                reason = "corrector_failed"
                break
            continue
        t_new = tangent_at(y_new, problem, t, options)
        curvature = norm(t_new - t) / max(ds, 1.0e-15)
        x, kappa = physical_y(y_new, options)
        stop_after_accept = None
        if kappa <= options.kappa_min:
            landing = least_squares(
                lambda q: reduced_residual(q, problem.c_from_kappa(options.kappa_min), problem.a),
                np.clip(x, -options.landing_clip, options.landing_clip),
                bounds=(-options.landing.bound, options.landing.bound), xtol=options.landing.xtol,
                ftol=options.landing.ftol, gtol=options.landing.gtol, max_nfev=options.landing.max_nfev)
            if options.landing.accepts(landing.cost):
                x, kappa = canonicalize(landing.x), options.kappa_min
                y_new = scaled_y(x, kappa, options)
                t_new = tangent_at(y_new, problem, t, options)
                stop_after_accept = "kappa_min"
        if kappa >= 1.0 and norm(x, np.inf) < options.origin_x_tol:
            x, kappa = np.zeros_like(x), 1.0
            y_new = scaled_y(x, kappa, options)
            stop_after_accept = "origin_threshold"
        if kappa <= 0.0 or np.max(np.abs(x)) >= 0.5:
            reason = "computational_boundary"
            break
        total_arc += norm(y_new - y)
        u = matvec(problem.a, x)
        near_boundary = min(np.min(np.abs(x)), np.min(np.abs(u))) < options.near_boundary_tol
        near_fold = abs(t_new[-1]) < options.near_fold_tol
        near_unit, fallback = _near_unit(x, kappa, problem, options)
        points.append(dict(y=y_new.copy(), tangent=t_new.copy(), ds=ds, iterations=nit, correction=corr,
                           near_unit_fallback=fallback))
        history = history.append(attempt, "accepted_ds", ds, f"iterations={nit}")
        if fallback:
            history = history.append(attempt, "near_unit_fallback", 1.0, "multiplier evaluation raised")
        y, t = y_new, t_new
        if (nit <= options.grow_max_iter and corr < options.grow_correction_ratio * ds
                and curvature < options.grow_curvature and not (near_boundary or near_fold or near_unit)):
            ds = min(options.ds_max, options.grow_factor * ds)
        elif nit > options.shrink_min_iter:
            ds = max(options.ds_min, options.shrink_factor * ds)
        elif curvature > options.shrink_curvature:
            ds = max(options.ds_min, min(ds, max(options.curvature_ds_floor, options.shrink_factor * ds)))
        else:
            cap = options.ds_max
            if near_boundary or near_fold:
                cap = min(cap, options.boundary_fold_cap)
            if near_unit:
                cap = min(cap, options.near_unit_cap)
            ds = min(ds, cap)
        if stop_after_accept is not None:
            reason = stop_after_accept
            break
        if kappa > options.stop_kappa_high or kappa < options.stop_kappa_low or np.max(np.abs(x)) >= options.stop_x:
            reason = "computational_boundary"
            break
        if (len(points) > options.isola_min_points and total_arc > options.isola_min_arc
                and norm(y_new - points[0]["y"]) < options.isola_distance_factor * ds):
            reason = "closed_isola"
            break
    return points, reason, history


@dataclass(frozen=True)
class PalcPath(ResultBase):
    """A branch continued from one point in both kappa directions, with all its nodes in one order."""

    y: np.ndarray = None  # (n, d+1) scaled points in branch order
    x: np.ndarray = None  # (n, d) as continued, not canonicalized
    kappa: np.ndarray = None
    tangent: np.ndarray = None  # (n, d+1) unit tangents oriented along the merged order
    ds: np.ndarray = None  # (n,) step that produced each point, 0 for the seed
    iterations: np.ndarray = None
    correction: np.ndarray = None  # (n,) last corrector update norm
    arc: np.ndarray = None  # (n,) cumulative scaled arclength
    seed_index: int = 0  # index of the seed in the merged order
    reasons: tuple = ()  # stop reasons of the kappa-decreasing and kappa-increasing runs
    near_unit_fallbacks: tuple = ()  # nodes whose step-control multiplier evaluation raised (none in Figure 2)

    @property
    def rho(self):
        """The normalized learning rate rho = h/h_* = 1/kappa at each node, shape (n,)."""
        return 1.0 / self.kappa

    @property
    def size(self):
        """Number n of nodes on the path."""
        return len(self.kappa)


def continue_seed(problem, x0, k0, options=PalcOptions()):
    """Continue a branch from (x0, k0) in both kappa directions and merge the two runs into a ``PalcPath``.

    The path runs from the end of the kappa-decreasing run (reversed, tangents flipped) through the
    starting point to the end of the kappa-increasing run. For a corner seed at kappa_min the first point
    is the kappa_min landing of the decreasing run and the second is the seed, as in the saved runs.
    """
    down, down_reason, down_history = continue_direction(problem, x0, k0, -1.0, options)
    up, up_reason, up_history = continue_direction(problem, x0, k0, +1.0, options)
    left = [dict(p, tangent=-p["tangent"]) for p in reversed(down[1:])]
    merged = left + up
    y = np.array([p["y"] for p in merged])
    arc = np.r_[0.0, np.cumsum(norm(np.diff(y, axis=0), axis=1))]
    xs = options.x_scale * y[:, :-1]
    kappas = options.k_scale * y[:, -1]
    history = History(tuple(e for e in down_history.entries) + tuple(e for e in up_history.entries))
    return PalcPath(schema="rmsprop-period-two-palc-path-v1", converged=None, residual=None, history=history,
                    y=freeze(y), x=freeze(xs), kappa=freeze(kappas),
                    tangent=freeze([p["tangent"] for p in merged]), ds=freeze([p["ds"] for p in merged]),
                    iterations=freeze([p["iterations"] for p in merged], dtype=int),
                    correction=freeze([p["correction"] for p in merged]), arc=freeze(arc),
                    seed_index=len(left), reasons=(down_reason, up_reason),
                    near_unit_fallbacks=tuple(i for i, p in enumerate(merged) if p["near_unit_fallback"]))


def match_multipliers(values):
    """Reorder the multipliers at each node so that every column varies continuously along the branch.

    ``values`` is an (n, m) array with one set of multipliers per node, and the result has its shape; a
    row with a non-finite entry becomes NaN. The first finite set is sorted by (|mu|, arg mu, Re, Im), and
    each later one is permuted by a minimum-cost assignment of |mu_prev - mu_new|.
    """
    values = np.asarray(values, dtype=complex)
    if not len(values):
        return values.copy()
    m = values.shape[1]
    out = np.full_like(values, np.nan + 1j * np.nan)
    last = None
    for i, current in enumerate(values):
        if not np.all(np.isfinite(current)):
            continue
        if last is None:
            order = np.lexsort((current.imag, current.real, np.angle(current), np.abs(current)))
            arranged = current[order]
        else:
            cost = np.abs(last[:, None] - current[None, :])
            rows, cols = linear_sum_assignment(cost)
            arranged = np.empty(m, complex)
            arranged[rows] = current[cols]
        out[i] = arranged
        last = arranged
    return out


@dataclass(frozen=True)
class FoldOptions:
    """Settings of the Levenberg-Marquardt refinement of a fold and of its acceptance test (saved-run values)."""

    ftol: float = 1.0e-13  # scipy root(method='lm') tolerances
    xtol: float = 1.0e-13
    kappa_range: tuple = (0.0, 1.02)  # open interval for the refined kappa
    min_norm: float = 1.0e-4  # ||X||_2 must exceed this
    max_move: float = 5.0e-2  # bound on ||canon(X) - canon(X0)||_2
    max_residual: float = 1.0e-8  # bound on ||r||_inf
    max_det: float = 1.0e-7  # bound on |det D_X r|
    dedupe_tol: float = 1.0e-5  # folds of one branch closer than this in (X, kappa) are merged

    def __post_init__(self):
        """Check that the tolerances are positive and ``kappa_range`` is an interval."""
        area = "rmsprop_dynamics:period_two:BadFoldOptions"
        for name in ("ftol", "xtol", "min_norm", "max_move", "max_residual", "max_det", "dedupe_tol"):
            require(_positive(getattr(self, name)), area, f"{name}={getattr(self, name)} must be positive")
        require(len(self.kappa_range) == 2 and self.kappa_range[0] < self.kappa_range[1], area,
                f"kappa_range={self.kappa_range}")


@dataclass(frozen=True)
class FoldPoint(ResultBase):
    """A refined fold of the reduced equation; converged means the acceptance test passed."""

    x: np.ndarray = None  # refined fold, canonical
    kappa: float = float("nan")
    rho: float = float("nan")
    h: float = float("nan")
    x_guess: np.ndarray = None  # continuation node used as the initial guess
    kappa_guess: float = float("nan")
    bracket: tuple = ()  # (i, i+1) indices of the tangent sign change
    guess_index: int = -1
    defect: float = float("nan")  # ||[r; det D_X r]||_inf at the refined point


def refine_fold(problem, x0, k0, options=FoldOptions()):
    """Refine a fold from a nearby node (x0, k0) by solving r = 0, det D_X r = 0 for (X, kappa).

    Returns (x, kappa, accepted, defect): the canonical X, kappa, whether the acceptance test of
    ``options`` passed, and the sup norm of the two equations at the refined point.
    """
    x0 = np.asarray(x0, dtype=float)

    def fun(v):
        """Return the d+1 values [r(X); det D_X r] at v = (X, kappa)."""
        x, k = v[:-1], v[-1]
        r, jx, _ = reduced_residual(x, problem.c_from_kappa(k), problem.a, jacobian=True)
        return np.r_[r, np.linalg.det(jx)]

    sol = root(fun, np.r_[x0, k0], method="lm", options={"ftol": options.ftol, "xtol": options.xtol})
    x, k = sol.x[:-1], float(sol.x[-1])
    c = problem.c_from_kappa(k)
    moved = norm(canonicalize(x) - canonicalize(x0))
    ok = bool(sol.success and options.kappa_range[0] < k < options.kappa_range[1] and norm(x) > options.min_norm
              and moved < options.max_move
              and norm(reduced_residual(x, c, problem.a), np.inf) < options.max_residual
              and abs(np.linalg.det(reduced_residual(x, c, problem.a, jacobian=True)[1])) < options.max_det)
    return canonicalize(x), k, ok, float(norm(fun(sol.x), np.inf))


@dataclass(frozen=True)
class CrossingOptions:
    """Settings for locating the rho where the spectral radius passes 1 between two nodes of a branch."""

    xtol: float = 2.0e-12  # brentq tolerances in rho
    rtol: float = 2.0e-12
    max_iter: int = 200
    min_norm: float = 1.0e-12  # a correction with ||X||_inf below this is rejected
    # least-squares settings of the fixed-rho corrections
    corrector: SeedOptions = SeedOptions(bound=0.499999999, xtol=2e-14, ftol=2e-14, gtol=2e-14, max_nfev=1200)

    def __post_init__(self):
        """Check that the tolerances are positive and the types are right."""
        area = "rmsprop_dynamics:period_two:BadCrossingOptions"
        require(_positive(self.xtol) and _positive(self.rtol) and _positive(self.min_norm), area,
                "xtol, rtol and min_norm must be positive")
        require(isinstance(self.max_iter, (int, np.integer)) and self.max_iter > 0, area,
                f"max_iter={self.max_iter}")
        require(isinstance(self.corrector, SeedOptions), area, "corrector must be SeedOptions")


@dataclass(frozen=True)
class UnitCrossing:
    """Outcome of ``refine_unit_crossing``: the crossing found, or why none was found."""

    refined: bool
    reason: str = ""  # '' when refined, otherwise why not
    rho: float = float("nan")  # NaN when not refined
    x: np.ndarray = None  # (d,) corrected orbit at rho, None when not refined
    multipliers: np.ndarray = None  # (2d,) complex multipliers at rho


class _CorrectionFailed(Exception):
    """Raised inside ``refine_unit_crossing`` when an orbit or its multipliers cannot be computed at some rho."""

    def __init__(self, rho):
        """Store the value rho at which the correction failed."""
        super().__init__(f"fixed-rho correction failed at rho={rho!r}")
        self.rho = rho


def _correct_at(problem, x_guess, rho, options, stability):
    """Return the orbit X at rho, corrected from x_guess by least squares, and its multipliers.

    Raises ``_CorrectionFailed`` when the correction is not accepted, X is close to the origin, or a
    multiplier is not finite.
    """
    kappa = 1.0 / rho
    sol = solve_reduced_least_squares(x_guess, problem.c_from_kappa(kappa), problem.a, options.corrector,
                                      canonical=True)
    if not sol.converged or norm(sol.x, np.inf) < options.min_norm:
        raise _CorrectionFailed(rho)
    values, _ = period_two_multipliers(np.array(sol.x), problem.h_from_kappa(kappa), problem.spec, stability)
    if not np.all(np.isfinite(values)):
        raise _CorrectionFailed(rho)
    return np.array(sol.x), values


def refine_unit_crossing(problem, x_a, rho_a, x_b, rho_b, options=CrossingOptions(),
                         stability=StabilityOptions()):
    """Locate the rho at which the spectral radius max|mu| passes 1 between two nodes without a fold between them.

    The nodes are (x_a, rho_a) and (x_b, rho_b). brentq solves max|mu(X(rho))| - 1 = 0, where X(rho) is the
    orbit found by least squares at rho from the linear interpolant of the nodes. If the function has no
    sign change between the nodes, as when the number of unstable multipliers is nonzero at both, or a
    correction fails, the returned ``UnitCrossing`` has refined = False and gives the reason.
    """
    x_a, x_b = np.asarray(x_a, dtype=float), np.asarray(x_b, dtype=float)

    def guess(rho):
        """Return the linear interpolant of the two nodes at rho."""
        alpha = (rho - rho_a) / (rho_b - rho_a)
        return (1.0 - alpha) * x_a + alpha * x_b

    def f(rho):
        """Return max|mu| - 1 of the orbit at rho."""
        _, values = _correct_at(problem, guess(rho), rho, options, stability)
        return float(np.max(np.abs(values)) - 1.0)

    try:
        fa, fb = f(rho_a), f(rho_b)
        if fa * fb > 0:
            return UnitCrossing(False, f"no sign change of max|mu|-1 on the bracket ({fa:.3e}, {fb:.3e})")
        rho = brentq(f, rho_a, rho_b, xtol=options.xtol, rtol=options.rtol, maxiter=options.max_iter)
        x, values = _correct_at(problem, guess(rho), rho, options, stability)
    except _CorrectionFailed as failure:
        return UnitCrossing(False, str(failure))
    return UnitCrossing(True, "", float(rho), freeze(x), freeze_complex(values))


@dataclass(frozen=True)
class StabilityChange:
    """A change of the number of strictly unstable multipliers between two consecutive nodes where it is defined."""

    bracket: tuple  # (i, j) node indices, j > i
    rho_bracket: tuple
    dimension: tuple  # strict unstable counts at i and j
    types: tuple  # unstable types at i and j
    across_fold: bool  # the kappa tangent component changes sign in between
    refined: bool = False  # refined by refine_unit_crossing
    reason: str = ""  # '' when refined, otherwise why not
    kind: str = ""  # 'complex_pair' when the multiplier nearest the unit circle has |Im| > real_imag_tol
    rho: float = float("nan")  # refined crossing, NaN when not refined
    h: float = float("nan")
    x: np.ndarray = None
    critical: np.ndarray = None  # (2,) the two multipliers nearest the unit circle, None when not refined


@dataclass(frozen=True)
class BranchAnalysis(ResultBase):
    """Residuals, multipliers and stability at every node of a ``PalcPath``, with its folds and stability changes.

    residual is the largest two-step residual; converged means that the largest reduced residual and the
    largest one-step residual are both below their bounds (reduced_pass and full_pass in ``gates``).
    """

    x: np.ndarray = None  # (n, d) canonical representatives
    w: np.ndarray = None  # (n, d) |A X|
    kappa: np.ndarray = None
    rho: np.ndarray = None
    c: np.ndarray = None
    h: np.ndarray = None
    reduced_residual: np.ndarray = None
    gradient_residual: np.ndarray = None
    one_step_residual: np.ndarray = None
    two_step_residual: np.ndarray = None
    multipliers: np.ndarray = None  # (n, 2d) complex, matched along the branch
    spectral_radius: np.ndarray = None
    unstable_strict: np.ndarray = None  # (n,) float, NaN when undefined
    unstable_loose: np.ndarray = None
    unstable_type: tuple = ()
    status: tuple = ()  # 'attracting', 'unstable' or 'undefined' per node
    tolerance_sensitive: np.ndarray = None
    dkappa_ds: np.ndarray = None  # (n,) kappa component of the tangent
    folds: tuple = ()  # accepted folds deduplicated; rejected ones kept with converged=False
    stability_changes: tuple = ()
    gates: object = None  # maxima of the residuals and the reduced and one-step pass flags

    @property
    def accepted_folds(self):
        """The folds whose refinement passed the acceptance test, in branch order."""
        return tuple(f for f in self.folds if f.converged)


def _stability_change(problem, rows, path, cls, strict, dk, i, j, crossing, stability, refine):
    """Return the ``StabilityChange`` between nodes i and j, whose counts of unstable multipliers differ.

    The crossing of the unit circle is located with ``refine_unit_crossing`` unless a fold lies between the
    nodes, both counts are nonzero or ``refine`` is False; the reason is then recorded.
    """
    across = bool(np.any(dk[i:j] * dk[i + 1:j + 1] < 0))
    record = dict(bracket=(i, j), rho_bracket=(1.0 / path.kappa[i], 1.0 / path.kappa[j]),
                  dimension=(int(strict[i]), int(strict[j])),
                  types=(cls[i]["unstable_type"], cls[j]["unstable_type"]), across_fold=across)
    if across:
        return StabilityChange(**record, reason="across a fold (refined by refine_fold)")
    if min(strict[i], strict[j]) > 0:
        return StabilityChange(**record, reason="both unstable counts nonzero: max|mu| stays above 1, "
                                                "not refinable by max|mu| - 1")
    if not refine:
        return StabilityChange(**record, reason="crossing refinement disabled")
    found = refine_unit_crossing(problem, rows[i].x, 1.0 / path.kappa[i], rows[j].x, 1.0 / path.kappa[j],
                                 crossing, stability)
    if not found.refined:
        return StabilityChange(**record, reason=found.reason)
    values = np.asarray(found.multipliers)
    order = np.argsort(np.abs(np.abs(values) - 1.0))
    kind = "complex_pair" if abs(values[order[0]].imag) > stability.real_imag_tol else "real"
    return StabilityChange(**record, refined=True, kind=kind, rho=found.rho,
                           h=problem.h_from_kappa(1.0 / found.rho), x=found.x,
                           critical=freeze_complex(values[order[:2]]))


def analyze_path(problem, path, stability=StabilityOptions(), folds=FoldOptions(), crossing=CrossingOptions(),
                 refine_crossings=True, reduced_gate=REDUCED_GATE, full_gate=FULL_GATE):
    """Evaluate every node of a ``PalcPath``, refine its folds and locate its stability changes.

    Returns a ``BranchAnalysis``. At each sign change of the kappa component t_kappa of the tangent, the
    node with the smaller |t_kappa| starts refine_fold, and accepted folds within dedupe_tol of an
    accepted fold are dropped. A change of the unstable count to or from zero, not across a fold, is
    located when refine_crossings is set. reduced_gate and full_gate are the upper bounds that the
    reduced residual and the one-step residual of G must satisfy.
    """
    require(_positive(reduced_gate) and _positive(full_gate), "rmsprop_dynamics:period_two:BadGate",
            "gates must be positive")
    n = path.size
    rows = []
    for i in range(n):
        kappa = float(path.kappa[i])
        c = problem.c_from_kappa(kappa)
        h = problem.h_from_kappa(kappa)
        rows.append(evaluate_orbit(path.x[i], h, problem.spec, c=c, options=stability, canonical=True))
    values = match_multipliers(np.array([r.multipliers for r in rows]))
    cls = [r.classification for r in rows]
    strict = np.array([np.nan if q["unstable_strict"] is None else q["unstable_strict"] for q in cls], dtype=float)
    loose = np.array([np.nan if q["unstable_loose"] is None else q["unstable_loose"] for q in cls], dtype=float)
    dk = np.array(path.tangent)[:, -1]
    history = History()

    fold_list, accepted = [], []
    for i in range(n - 1):
        if dk[i] * dk[i + 1] < 0:
            g = i if abs(dk[i]) < abs(dk[i + 1]) else i + 1
            xg, kg = np.array(rows[g].x), float(path.kappa[g])
            xf, kf, ok, defect = refine_fold(problem, xg, kg, folds)
            if ok and any(norm(np.r_[xf, kf] - old) < folds.dedupe_tol for old in accepted):
                continue
            if ok:
                accepted.append(np.r_[xf, kf])
            history = history.append(i, "fold_defect", defect, "accepted" if ok else "rejected")
            fold_list.append(FoldPoint(schema="rmsprop-period-two-fold-v1", converged=ok, residual=defect,
                                       x=freeze(xf), kappa=kf, rho=1.0 / kf, h=problem.h_from_kappa(kf),
                                       x_guess=freeze(xg), kappa_guess=kg, bracket=(i, i + 1), guess_index=g,
                                       defect=defect))

    defined = [i for i in range(n) if cls[i]["unstable_type"] != "undefined"]
    changes = [_stability_change(problem, rows, path, cls, strict, dk, i, j, crossing, stability, refine_crossings)
               for i, j in zip(defined[:-1], defined[1:]) if strict[i] != strict[j]]

    red = np.array([r.reduced_residual_inf for r in rows])
    one = np.array([r.one_step_residual for r in rows])
    two = np.array([r.two_step_residual for r in rows])
    gates = MappingProxyType(dict(
        max_reduced_residual=float(red.max()), max_one_step_residual=float(one.max()),
        max_two_step_residual=float(two.max()), reduced_gate=reduced_gate, full_gate=full_gate,
        reduced_pass=bool(red.max() < reduced_gate), full_pass=bool(one.max() < full_gate)))
    return BranchAnalysis(
        schema="rmsprop-period-two-branch-analysis-v1", converged=gates["reduced_pass"] and gates["full_pass"],
        residual=float(two.max()), history=history,
        x=freeze([r.x for r in rows]), w=freeze([r.z_even[problem.dimension:] for r in rows]),
        kappa=freeze(path.kappa), rho=freeze(1.0 / np.asarray(path.kappa)),
        c=freeze([r.c for r in rows]), h=freeze([r.h for r in rows]), reduced_residual=freeze(red),
        gradient_residual=freeze([r.gradient_residual_inf for r in rows]), one_step_residual=freeze(one),
        two_step_residual=freeze(two), multipliers=freeze_complex(values),
        spectral_radius=freeze([q["spectral_radius"] for q in cls]), unstable_strict=freeze(strict),
        unstable_loose=freeze(loose), unstable_type=tuple(q["unstable_type"] for q in cls),
        status=tuple(q["status"] for q in cls),
        tolerance_sensitive=freeze([q["tolerance_sensitive"] for q in cls], dtype=bool),
        dkappa_ds=freeze(dk), folds=tuple(fold_list), stability_changes=tuple(changes), gates=gates)
