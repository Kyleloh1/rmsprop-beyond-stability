"""Pseudo-arclength continuation of symmetric period-two orbits.

Continuation variables
----------------------
The branch is followed in the scaled variables y = (X / x_scale, kappa / k_scale)
with kappa = 1/rho = h_*/h in (0, 1] (the legacy PALC coordinate; kappa is
bounded, whereas rho = h/h_* runs to infinity). Every stored point also records
rho = 1/kappa, c = (0.5 kappa) L and h = eps/c.

Equations
---------
    R(y)  = r( x_scale y_X , kappa )                  reduced residual (3 equations)
    tangent t: unit null vector of DR(y) (last right singular vector), oriented
               to continue the previous tangent
    predictor  y_pred = y + ds t
    corrector  Newton on  F(y) = [ R(y) ; t . (y - y_pred) ] = 0  with a
               backtracking line search (accept the first alpha = 1, 1/2, ...
               >= 2^-12 that keeps the trial point in the corrector box and
               reduces ||F||_2)
    fold       a sign change of the kappa component of t between consecutive
               points; refined by Levenberg-Marquardt on
               [ r(X, kappa) ; det D_X r(X, kappa) ] = 0
    crossing   a change of the strict unstable count between consecutive defined
               nodes of one sheet with one count zero; refined by brentq on
               max|mu| - 1 at fixed-rho corrections

Legacy-faithful details (kept on purpose)
-----------------------------------------
* The corrector tests ||F||_inf < corrector_tol at the start of each of its
  corrector_max_iter iterations only, so the update made in the last iteration
  is never tested: a corrector that would converge on that last update is
  reported as failed (legacy ``palc_correct``).
* The kappa_min landing accepts a least-squares cost strictly below 1e-18
  (legacy ``landing.cost < 1e-18``), whereas corner seeds accept cost <= 1e-18
  (legacy ``corner_seed``); both rules are ``SeedOptions.accept_equal``.
* A multiplier evaluation that raises (undefined Jacobian or a failed
  eigenvalue computation) counts as "near the unit circle" in the step control
  (the legacy code caught every exception); here only RmspropError and
  numpy.linalg.LinAlgError are caught and every such node is recorded in
  ``PalcPath.near_unit_fallbacks``.

Step control (legacy ``continue_direction``)
--------------------------------------------
* corrector failure: halve ds; stop ('corrector_failed') below ds_min;
* accepted step (legacy rule; see PalcOptions.curvature_ds_floor for the one
  optional departure): grow ds by 1.25 (<= ds_max) when the corrector took <= 4
  iterations, its correction was < 0.1 ds, the tangent curvature
  |t_new - t|/ds < 4 and the point is not near a support boundary
  (min(|X|,|AX|) < 3e-5), a fold (|t_kappa| < 0.08) or the unit circle
  (some |mu| within 5e-3 of 1, or multipliers undefined); shrink by 0.65
  (>= ds_min) after > 8 iterations or curvature > 10; otherwise cap ds at
  0.004 near a boundary or fold and at 0.006 near the unit circle;
* landing: when kappa <= kappa_min, re-solve at exactly kappa_min and stop
  ('kappa_min'); when kappa >= 1 and ||X||_inf < 1e-2, set the point to the
  origin at kappa = 1 and stop ('origin_threshold');
* stop at the computational boundary (kappa <= 0 or max|X| >= 1/2 before the
  point is accepted; kappa > 1.015, kappa < -0.005 or max|X| >= 0.50001 after);
* closed-isola rule: stop ('closed_isola') after more than 50 points, total
  arclength > 0.5 and a return to within 3 ds of the first point.

Conventions
-----------
Multipliers are per P = G o G return (see ``symmetric``). A continuation
endpoint caused by a threshold, cap or corrector failure is not evidence that
the family terminates there.

Arithmetic
----------
binary64; SVD and linear solves through NumPy/LAPACK.

Not claimed
-----------
Floating-point continuation; a tangent sign change is numerical fold evidence,
not an interval theorem. No completeness of the solution set is claimed.

Legacy source
-------------
period_two_core.py: scaled_y, physical_y, tangent_at, palc_correct,
continue_direction, continue_seed, refine_fold, match_eigenvalues,
interpolate_branch_at_kappa; period_two_synthesis.analyze_case (fold and
stability-change detection).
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
    """Options of the pseudo-arclength continuation (defaults = legacy values).

    Fields
    ------
    ds0, ds_min, ds_max   initial, minimum and maximum step in y (0.012, 2e-6, 0.035)
    max_steps             step attempts per direction (5000, the value of
                          period_two_synthesis.continuation_stage; the function
                          default of continue_direction was 1800)
    kappa_min             lower landing parameter (1e-4, i.e. rho = 1e4)
    x_scale, k_scale      y = (X/x_scale, kappa/k_scale) (0.5, 1.0)
    corrector_tol         sup-norm tolerance of the augmented residual (2e-11)
    corrector_max_iter    Newton iterations (18; the last update is not tested)
    line_search_min       smallest line-search factor (2^-12)
    corrector_kappa_box   admissible open interval (kappa_low, kappa_high) during
                          correction (-0.05, 1.05)
    corrector_x_box       admissible max|X| during correction (0.505)
    landing               SeedOptions of the kappa_min landing solve (bound 0.499999999,
                          tolerances 1e-14, 800 evaluations, accept cost < 1e-18)
    landing_clip          clip of the landing initial guess (0.499999998)
    origin_x_tol          ||X||_inf below which a point with kappa >= 1 is set to the origin (1e-2)
    grow_max_iter, grow_correction_ratio, grow_curvature, grow_factor   (4, 0.1, 4.0, 1.25)
    shrink_min_iter, shrink_curvature, shrink_factor                    (8, 10.0, 0.65)
    near_boundary_tol, near_fold_tol, near_unit_tol                     (3e-5, 0.08, 5e-3)
    boundary_fold_cap, near_unit_cap                                    (0.004, 0.006)
    curvature_ds_floor    NOT LEGACY. The curvature shrink (|dt|/ds > shrink_curvature)
                          does not reduce ds below this value (default 0.0 = the legacy
                          rule, shrink down to ds_min). With the legacy rule the s1
                          corner traversal of Figure 2 stalls at ds_min after its fold
                          (legacy arc A-B01, 5002 nodes, 'max_steps'); Figure 2 uses 1e-3
    stop_kappa_high, stop_kappa_low, stop_x                              (1.015, -0.005, 0.50001)
    isola_min_points, isola_min_arc, isola_distance_factor              (50, 0.5, 3.0)
    stability             StabilityOptions used by the near-unit-circle test
    """

    ds0: float = 0.012
    ds_min: float = 2.0e-6
    ds_max: float = 0.035
    max_steps: int = 5000
    kappa_min: float = 1.0e-4
    x_scale: float = 0.5
    k_scale: float = 1.0
    corrector_tol: float = 2.0e-11
    corrector_max_iter: int = 18
    line_search_min: float = 2.0 ** -12
    corrector_kappa_box: tuple = (-0.05, 1.05)
    corrector_x_box: float = 0.505
    landing: SeedOptions = LANDING_OPTIONS
    landing_clip: float = 0.499999998
    origin_x_tol: float = 1.0e-2
    grow_max_iter: int = 4
    grow_correction_ratio: float = 0.1
    grow_curvature: float = 4.0
    grow_factor: float = 1.25
    shrink_min_iter: int = 8
    shrink_curvature: float = 10.0
    shrink_factor: float = 0.65
    near_boundary_tol: float = 3.0e-5
    near_fold_tol: float = 0.08
    near_unit_tol: float = 5.0e-3
    boundary_fold_cap: float = 0.004
    near_unit_cap: float = 0.006
    curvature_ds_floor: float = 0.0
    stop_kappa_high: float = 1.015
    stop_kappa_low: float = -0.005
    stop_x: float = 0.50001
    isola_min_points: int = 50
    isola_min_arc: float = 0.5
    isola_distance_factor: float = 3.0
    stability: StabilityOptions = StabilityOptions()

    def __post_init__(self):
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


# ---------------------------------------------------------------------------
# Scaled variables, tangent and corrector
# ---------------------------------------------------------------------------
def scaled_y(x, kappa, options=PalcOptions()):
    """Scaled continuation variable y = (X / x_scale, kappa / k_scale).

    Inputs
    ------
    x : (d,) float64;  kappa : float;  options : PalcOptions (x_scale, k_scale)

    Outputs
    -------
    (d+1,) float64.
    """
    return np.r_[np.asarray(x, dtype=float) / options.x_scale, kappa / options.k_scale]


def physical_y(y, options=PalcOptions()):
    """Physical point (X, kappa) of a scaled continuation variable (inverse of ``scaled_y``).

    Inputs
    ------
    y : (d+1,) float64;  options : PalcOptions (x_scale, k_scale)

    Outputs
    -------
    (X (d,) float64, kappa float).
    """
    return options.x_scale * y[:-1], options.k_scale * float(y[-1])


def _scaled_system(y, problem, options):
    x, kappa = physical_y(y, options)
    r, jx, jk = reduced_residual(x, problem.c_from_kappa(kappa), problem.a, jacobian=True,
                                 dc=0.5 * problem.lambda_max)
    return r, np.c_[jx * options.x_scale, jk * options.k_scale]


def tangent_at(y, problem, previous=None, options=PalcOptions()):
    """Unit tangent of the branch at y (last right singular vector of the scaled Jacobian).

    Inputs
    ------
    y : (d+1,) scaled point;  problem : PeriodTwoProblem
    previous : (d+1,) or None; the tangent is flipped when its dot product with
               ``previous`` is negative;  options : PalcOptions

    Outputs
    -------
    (d+1,) unit vector.

    Legacy source
    -------------
    period_two_core.tangent_at.
    """
    _, j = _scaled_system(y, problem, options)
    _, _, vh = svd(j, full_matrices=True)
    t = vh[-1]
    t = t / norm(t)
    if previous is not None and np.dot(t, previous) < 0:
        t = -t
    return t


def palc_correct(y_pred, tangent, problem, options=PalcOptions()):
    """Newton corrector on the pseudo-arclength system (legacy ``palc_correct``).

    Equations
    ---------
    F(y) = [ R(y) ; t . (y - y_pred) ];  y <- y + alpha delta with
    DF delta = -F, alpha the first of 1, 1/2, ... >= line_search_min whose
    trial point stays in the corrector box and reduces ||F||_2.

    Inputs
    ------
    y_pred : (d+1,) predictor;  tangent : (d+1,) t;  problem : PeriodTwoProblem
    options : PalcOptions (corrector_tol, corrector_max_iter, line_search_min, boxes)

    Outputs
    -------
    (y, converged, iterations, last_correction_norm). converged is True when
    ||F||_inf < corrector_tol is found at the start of one of the
    corrector_max_iter iterations. The update made in the last iteration is
    never tested (legacy behaviour): after corrector_max_iter updates the
    result is reported as not converged with iterations = corrector_max_iter.
    A singular DF or a failed line search also returns converged = False.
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
    """(near_unit, fallback): fallback is True when the evaluation raised and near_unit was forced."""
    try:
        values, _ = period_two_multipliers(canonicalize(x), problem.h_from_kappa(kappa), problem.spec,
                                           options.stability)
    except (RmspropError, np.linalg.LinAlgError):
        return True, True
    finite = values[np.isfinite(values)]
    return (not len(finite)) or bool(np.min(np.abs(np.abs(finite) - 1.0)) < options.near_unit_tol), False


def continue_direction(problem, x0, k0, direction, options=PalcOptions()):
    """Follow the branch from (x0, k0) with the initial kappa direction ``direction`` (+1 or -1).

    Inputs
    ------
    problem : PeriodTwoProblem;  x0 : (d,) solution at k0;  k0 : kappa in (0, 1]
    direction : +1 (toward smaller h) or -1 (toward larger h); PALC may turn
                around at a fold;  options : PalcOptions

    Outputs
    -------
    (points, reason, history): points is a list of dicts with y, tangent, ds,
    iterations, correction and near_unit_fallback (True when the multiplier
    evaluation of the step control raised); reason is the stop reason
    ('max_steps', 'corrector_failed', 'kappa_min', 'origin_threshold',
    'computational_boundary', 'closed_isola').

    Legacy source
    -------------
    period_two_core.continue_direction (same step control and stop rules).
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
    """A continued branch through one seed (both initial kappa directions merged).

    Fields (besides ResultBase)
    ------
    y             (n, d+1) scaled points, ordered along the branch
    x, kappa      (n, d) and (n,) physical points (x as continued, not canonicalized)
    tangent       (n, d+1) unit tangents oriented along the merged order
    ds            (n,) step that produced each point (0 for the seed)
    iterations    (n,) int corrector iterations
    correction    (n,) last corrector update norm
    arc           (n,) cumulative scaled arclength
    seed_index    index of the seed in the merged order
    reasons       (reason in the kappa-decreasing direction, reason in the increasing one)
    near_unit_fallbacks  tuple of node indices (merged order) whose step-control
                  multiplier evaluation raised and was counted as near the unit
                  circle (empty for every Figure 2 path)
    """

    y: np.ndarray = None
    x: np.ndarray = None
    kappa: np.ndarray = None
    tangent: np.ndarray = None
    ds: np.ndarray = None
    iterations: np.ndarray = None
    correction: np.ndarray = None
    arc: np.ndarray = None
    seed_index: int = 0
    reasons: tuple = ()
    near_unit_fallbacks: tuple = ()

    @property
    def rho(self):
        """rho = 1/kappa at each point."""
        return 1.0 / self.kappa

    @property
    def size(self):
        """Number of points."""
        return len(self.kappa)


def continue_seed(problem, x0, k0, options=PalcOptions()):
    """Continue a branch through a seed in both initial kappa directions and merge.

    Inputs
    ------
    problem : PeriodTwoProblem;  x0 : (d,) solution of r = 0 at k0
    k0 : kappa of the seed in (0, 1];  options : PalcOptions

    Outputs
    -------
    PalcPath ordered from the end of the kappa-decreasing run (reversed, with
    flipped tangents) through the seed to the end of the kappa-increasing run.
    For a corner seed at kappa_min the first point is the kappa_min landing of
    the decreasing run and the second is the seed itself (legacy behaviour).

    Legacy source
    -------------
    period_two_core.continue_seed.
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


# ---------------------------------------------------------------------------
# Branch analysis: multipliers, folds, stability changes
# ---------------------------------------------------------------------------
def match_multipliers(values):
    """Order multipliers continuously along a branch (legacy ``match_eigenvalues``).

    The first finite set is sorted lexicographically by (|mu|, arg mu, Re, Im);
    each later finite set is permuted by minimum-cost assignment of
    |mu_prev - mu_new| (scipy linear_sum_assignment). Undefined sets stay NaN.

    Inputs
    ------
    values : (n, m) complex

    Outputs
    -------
    (n, m) complex, matched columns.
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
    """Levenberg-Marquardt fold refinement and acceptance (defaults = legacy ``refine_fold``).

    Fields
    ------
    ftol, xtol        scipy.optimize.root(method='lm') tolerances (1e-13)
    kappa_range       accepted open interval for the refined kappa (0, 1.02)
    min_norm          ||X||_2 must exceed this (1e-4)
    max_move          ||canon(X) - canon(X0)||_2 < max_move (5e-2)
    max_residual      ||r||_inf < max_residual (1e-8)
    max_det           |det D_X r| < max_det (1e-7)
    dedupe_tol        folds on one branch closer than this in (X, kappa) are merged (1e-5)
    """

    ftol: float = 1.0e-13
    xtol: float = 1.0e-13
    kappa_range: tuple = (0.0, 1.02)
    min_norm: float = 1.0e-4
    max_move: float = 5.0e-2
    max_residual: float = 1.0e-8
    max_det: float = 1.0e-7
    dedupe_tol: float = 1.0e-5

    def __post_init__(self):
        area = "rmsprop_dynamics:period_two:BadFoldOptions"
        for name in ("ftol", "xtol", "min_norm", "max_move", "max_residual", "max_det", "dedupe_tol"):
            require(_positive(getattr(self, name)), area, f"{name}={getattr(self, name)} must be positive")
        require(len(self.kappa_range) == 2 and self.kappa_range[0] < self.kappa_range[1], area,
                f"kappa_range={self.kappa_range}")


@dataclass(frozen=True)
class FoldPoint(ResultBase):
    """A refined fold (limit point) of the reduced equation.

    Fields (besides ResultBase; converged = the legacy acceptance test passed)
    ------
    x, kappa, rho, h        refined fold (x canonical)
    x_guess, kappa_guess    continuation node used as the initial guess
    bracket                 (i, i+1) indices of the tangent sign change
    guess_index             index of the node used as the guess
    defect                  ||[r ; det D_X r]||_inf at the refined point
    """

    x: np.ndarray = None
    kappa: float = float("nan")
    rho: float = float("nan")
    h: float = float("nan")
    x_guess: np.ndarray = None
    kappa_guess: float = float("nan")
    bracket: tuple = ()
    guess_index: int = -1
    defect: float = float("nan")


def refine_fold(problem, x0, k0, options=FoldOptions()):
    """Refine a fold from a nearby node by solving r = 0, det D_X r = 0 (legacy ``refine_fold``).

    Inputs
    ------
    problem : PeriodTwoProblem;  x0 : (d,) node near the fold;  k0 : its kappa
    options : FoldOptions

    Outputs
    -------
    (x canonical (d,), kappa, accepted bool, defect float).
    """
    x0 = np.asarray(x0, dtype=float)

    def fun(v):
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
    """Refinement of a unit-circle crossing of the spectral radius between two nodes.

    Fields
    ------
    xtol, rtol     brentq tolerances in rho (2e-12, 2e-12)
    max_iter       brentq iteration cap (200)
    min_norm       a correction with ||X||_inf below this is rejected (1e-12,
                   legacy correct_fixed)
    corrector      SeedOptions of the fixed-rho corrections (legacy correct_fixed:
                   bound 0.499999999, tolerances 2e-14, 1200 evaluations, cost <= 1e-18)
    """

    xtol: float = 2.0e-12
    rtol: float = 2.0e-12
    max_iter: int = 200
    min_norm: float = 1.0e-12
    corrector: SeedOptions = SeedOptions(bound=0.499999999, xtol=2e-14, ftol=2e-14, gtol=2e-14, max_nfev=1200)

    def __post_init__(self):
        area = "rmsprop_dynamics:period_two:BadCrossingOptions"
        require(_positive(self.xtol) and _positive(self.rtol) and _positive(self.min_norm), area,
                "xtol, rtol and min_norm must be positive")
        require(isinstance(self.max_iter, (int, np.integer)) and self.max_iter > 0, area,
                f"max_iter={self.max_iter}")
        require(isinstance(self.corrector, SeedOptions), area, "corrector must be SeedOptions")


@dataclass(frozen=True)
class UnitCrossing:
    """Outcome of ``refine_unit_crossing``.

    Fields
    ------
    refined      True when a crossing rho was found
    reason       '' when refined, otherwise why not ('no sign change of max|mu|-1 ...',
                 'fixed-rho correction failed at rho=...')
    rho          refined rho (NaN when not refined)
    x            (d,) corrected orbit at rho (None when not refined)
    multipliers  (2d,) complex multipliers at rho (None when not refined)
    """

    refined: bool
    reason: str = ""
    rho: float = float("nan")
    x: np.ndarray = None
    multipliers: np.ndarray = None


class _CorrectionFailed(Exception):
    def __init__(self, rho):
        super().__init__(f"fixed-rho correction failed at rho={rho!r}")
        self.rho = rho


def _correct_at(problem, x_guess, rho, options, stability):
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
    """Locate rho where the spectral radius crosses 1 between two nodes of one sheet.

    Equations
    ---------
    f(rho) = max|mu(X(rho))| - 1, with X(rho) the fixed-rho least-squares
    correction of the linear interpolant of the two nodes; brentq on f. This
    locates crossings where the strict unstable count changes to or from zero;
    a change between two nonzero counts leaves max|mu| > 1 and has no root.

    Inputs
    ------
    problem : PeriodTwoProblem
    x_a, rho_a, x_b, rho_b : bracketing nodes ((d,) and float; same sheet, no fold between)
    options : CrossingOptions;  stability : StabilityOptions

    Outputs
    -------
    UnitCrossing. refined = False with a reason when f has no sign change on the
    bracket or when a fixed-rho correction fails (the failure is caught and
    recorded; brentq is never called with a non-finite value).

    Legacy source
    -------------
    Replaces the interpolated 'neimark_sacker_candidate' events of
    period_two_synthesis.analyze_case by a bracketed root.
    """
    x_a, x_b = np.asarray(x_a, dtype=float), np.asarray(x_b, dtype=float)

    def guess(rho):
        alpha = (rho - rho_a) / (rho_b - rho_a)
        return (1.0 - alpha) * x_a + alpha * x_b

    def f(rho):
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
    """A change of the strict unstable dimension between consecutive defined nodes.

    Fields
    ------
    bracket          (i, j) node indices (j > i)
    rho_bracket      (rho_i, rho_j)
    dimension        (strict count at i, at j)
    types            (unstable type at i, at j)
    across_fold      True when the kappa tangent component changes sign in between
    refined          True when the crossing was refined by ``refine_unit_crossing``
    reason           '' when refined, otherwise why not (across a fold: the fold is
                     refined by ``refine_fold``; both counts nonzero: max|mu| stays
                     above 1; refinement disabled; or the UnitCrossing reason)
    kind             'complex_pair' when the single multiplier nearest the unit
                     circle at the refined point has |Im| > real_imag_tol, 'real'
                     otherwise ('' when not refined)
    rho, h           refined crossing (NaN when not refined)
    x                (d,) refined orbit (None when not refined)
    critical         (2,) complex: the multiplier nearest the unit circle and the
                     next nearest (for a complex crossing, the conjugate pair);
                     None when not refined
    """

    bracket: tuple
    rho_bracket: tuple
    dimension: tuple
    types: tuple
    across_fold: bool
    refined: bool = False
    reason: str = ""
    kind: str = ""
    rho: float = float("nan")
    h: float = float("nan")
    x: np.ndarray = None
    critical: np.ndarray = None


@dataclass(frozen=True)
class BranchAnalysis(ResultBase):
    """Full-map diagnostics at every node of a PalcPath.

    Fields (besides ResultBase; residual = max two-step residual; converged =
    reduced_pass and full_pass)
    ------
    x               (n,d) canonical representatives
    w               (n,d) |A X|
    kappa, rho, c, h            (n,) parameters
    reduced_residual, gradient_residual, one_step_residual, two_step_residual   (n,)
    multipliers     (n,2d) complex, matched along the branch (``match_multipliers``)
    spectral_radius (n,)
    unstable_strict, unstable_loose   (n,) float (NaN when undefined)
    unstable_type   tuple of str per node
    status          tuple of 'attracting' | 'unstable' | 'undefined' per node
    tolerance_sensitive  (n,) bool
    dkappa_ds       (n,) kappa component of the tangent
    folds           tuple of FoldPoint (refined and accepted ones deduplicated;
                    rejected refinements are kept with converged=False)
    stability_changes  tuple of StabilityChange
    gates           read-only mapping: max_reduced_residual, max_one_step_residual,
                    max_two_step_residual, reduced_gate, full_gate, reduced_pass
                    (max reduced < reduced_gate) and full_pass (max one-step
                    full-map residual < full_gate, the legacy full_map_gate; the
                    two-step residual is reported, not gated)
    """

    x: np.ndarray = None
    w: np.ndarray = None
    kappa: np.ndarray = None
    rho: np.ndarray = None
    c: np.ndarray = None
    h: np.ndarray = None
    reduced_residual: np.ndarray = None
    gradient_residual: np.ndarray = None
    one_step_residual: np.ndarray = None
    two_step_residual: np.ndarray = None
    multipliers: np.ndarray = None
    spectral_radius: np.ndarray = None
    unstable_strict: np.ndarray = None
    unstable_loose: np.ndarray = None
    unstable_type: tuple = ()
    status: tuple = ()
    tolerance_sensitive: np.ndarray = None
    dkappa_ds: np.ndarray = None
    folds: tuple = ()
    stability_changes: tuple = ()
    gates: object = None

    @property
    def accepted_folds(self):
        """Folds whose refinement passed the acceptance test."""
        return tuple(f for f in self.folds if f.converged)


def _stability_change(problem, rows, path, cls, strict, dk, i, j, crossing, stability, refine):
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
    """Evaluate every node of a PalcPath, refine folds and locate stability changes.

    Inputs
    ------
    problem : PeriodTwoProblem;  path : PalcPath
    stability : StabilityOptions;  folds : FoldOptions;  crossing : CrossingOptions
    refine_crossings : refine unit-circle crossings (count change to or from zero,
                       not across a fold) with ``refine_unit_crossing``
    reduced_gate, full_gate : acceptance thresholds of the reduced residual and of
                       the one-step full-map residual (legacy 2e-10 and 2e-10)

    Outputs
    -------
    BranchAnalysis.

    Fold detection (legacy analyze_case)
    ------------------------------------
    For each consecutive pair with t_kappa(i) t_kappa(i+1) < 0 the node with the
    smaller |t_kappa| seeds ``refine_fold``; accepted folds closer than
    dedupe_tol to an earlier accepted fold of the same branch are dropped.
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
