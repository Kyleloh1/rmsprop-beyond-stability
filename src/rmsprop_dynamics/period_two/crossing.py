"""Leading Floquet multiplier of the primary period-two orbit and its unit-modulus crossing (Figure 4).

Computation
-----------
At a learning rate h the primary symmetric period-two orbit is found by
solving the gradient form of the reduced equation

    A X - 2 c X / (1 - 2|X|) = 0,        c = eps / h,

with MINPACK hybr (scipy.optimize.root, tol 1e-12) from a fixed initial guess
X0 = (0.2756, -0.3633, -0.2570). Its nodes are z = (X, |A X|) and
p = (-X, |A X|); the leading multiplier modulus is

    mu_max(h) = max | eig( DG(p) DG(z) ) |          (per P = G o G return).

The primary crossing h_c solves mu_max(h) = 1. Following the legacy
computation, the root is found in scaled units z = h / 1e-7 by

    brentq( z -> mu_max(z 1e-7) - 1, 5.494, 5.58, xtol = 1e-13 ),

restarting the orbit solve from the same X0 at every evaluation.

Conventions
-----------
State order (X1..X3, W1..W3); code F = paper G; multipliers per P return.
On this branch the leading multipliers are a complex-conjugate pair, so the
crossing is consistent with a Neimark-Sacker-type crossing.

Arithmetic
----------
binary64; A X by ``model.maps.matvec`` (explicit sums; the legacy used BLAS
``A @ v``), Jacobians by ``model.maps.rmsprop_jacobian``.

Not claimed
-----------
Floating-point root finding. The crossing is a numerical complex-multiplier
crossing, not a validated Neimark-Sacker bifurcation.

Public interface (stable; also used by scripts/circles_and_tori/compute_primary_circles)
---------------------------------------------------------
PRIMARY_X0, PrimaryOrbitOptions, PrimaryOrbits, primary_orbits,
ModulusEvaluation, evaluate_leading_modulus, leading_modulus,
PrimaryCrossingOptions, PrimaryCrossing, primary_crossing, gradient_residual_inf.
Convergence is never assumed: ``leading_modulus`` raises
``rmsprop_dynamics:period_two:OrbitNotConverged`` when the hybr solve fails, and the
``converged`` flag of every result is the conjunction of all its solves.

Legacy source
-------------
investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_asym_primary_birth.py
(sequential node solves) and the root solve for h_c, which was run as an
unsaved shell command on 2026-09-28 and is saved here as code for the first
time.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from ..errors import require
from ..results import History, ResultBase, freeze, freeze_complex
from .symmetric import (StabilityOptions, _positive, evaluate_orbit, gradient_residual, period_two_multipliers,
                        solve_gradient_hybr)

PRIMARY_X0 = (0.2756, -0.3633, -0.2570)


def _valid_x0(x0):
    return len(x0) == 3 and all(np.isfinite(v) for v in x0)


@dataclass(frozen=True)
class PrimaryOrbitOptions:
    """Options of the primary period-two solves.

    Fields (defaults = legacy values)
    ------
    x0         initial guess (0.2756, -0.3633, -0.2570)
    root_tol   scipy.optimize.root tolerance (1e-12)
    sequential True: each h in a list starts from the previous solution
               (plot_asym_primary_birth.py); False: every solve starts at x0
    """

    x0: tuple = PRIMARY_X0
    root_tol: float = 1.0e-12
    sequential: bool = True

    def __post_init__(self):
        require(_valid_x0(self.x0), "rmsprop_dynamics:period_two:BadX0", "x0 must have three finite entries")
        require(_positive(self.root_tol), "rmsprop_dynamics:period_two:BadTol", f"root_tol={self.root_tol}")
        require(isinstance(self.sequential, bool), "rmsprop_dynamics:period_two:BadSequential", "sequential must be bool")


@dataclass(frozen=True)
class PrimaryOrbits(ResultBase):
    """Primary period-two orbits at a list of learning rates.

    Fields (besides ResultBase; converged = every hybr solve succeeded)
    ------
    h                  (m,) learning rates
    x                  (m,3) solutions X
    z_even, z_odd      (m,6) nodes (X,|AX|) and (-X,|AX|)
    gradient_residual  (m,) ||A X - 2cX/(1-2|X|)||_inf
    exchange_residual  (m,) max(||G(z)-p||, ||G(p)-z||)_inf
    multipliers        (m,6) complex eigenvalues of DG(p) DG(z)
    leading_modulus    (m,) max |mu|
    solve_converged    (m,) tuple of bool, hybr success per h
    """

    h: np.ndarray = None
    x: np.ndarray = None
    z_even: np.ndarray = None
    z_odd: np.ndarray = None
    gradient_residual: np.ndarray = None
    exchange_residual: np.ndarray = None
    multipliers: np.ndarray = None
    leading_modulus: np.ndarray = None
    solve_converged: tuple = ()


def primary_orbits(h_values, spec, options=PrimaryOrbitOptions()):
    """Solve the primary period-two orbit and its multipliers at each h.

    Inputs
    ------
    h_values : sequence of learning rates > 0;  spec : RMSPropMapSpec (its 1-beta
               choice is part of the spec);  options : PrimaryOrbitOptions

    Outputs
    -------
    PrimaryOrbits; converged = every hybr solve reported success.
    """
    require(len(h_values) > 0 and all(_positive(h) for h in h_values), "rmsprop_dynamics:period_two:BadH",
            f"h_values={h_values}")
    x = np.array(options.x0, dtype=float)
    rows = []
    ok = []
    history = History()
    for i, h in enumerate(h_values):
        c = spec.epsilon / h
        start = x if options.sequential else np.array(options.x0, dtype=float)
        sol = solve_gradient_hybr(start, c, spec.a, options.root_tol, h=h)
        x = np.array(sol.x)
        orbit = evaluate_orbit(x, h, spec, c=c, canonical=False)
        rows.append(orbit)
        ok.append(bool(sol.converged))
        history = history.append(i, "gradient_residual_inf", sol.gradient_residual_inf,
                                 f"h={h!r}; hybr success={sol.converged}")
    return PrimaryOrbits(schema="rmsprop-period-two-primary-orbits-v1", converged=all(ok),
                         residual=max(r.gradient_residual_inf for r in rows), history=history,
                         h=freeze(list(h_values)), x=freeze([r.x for r in rows]),
                         z_even=freeze([r.z_even for r in rows]), z_odd=freeze([r.z_odd for r in rows]),
                         gradient_residual=freeze([r.gradient_residual_inf for r in rows]),
                         exchange_residual=freeze([r.one_step_residual for r in rows]),
                         multipliers=freeze_complex([r.multipliers for r in rows]),
                         leading_modulus=freeze([r.classification["spectral_radius"] for r in rows]),
                         solve_converged=tuple(ok))


@dataclass(frozen=True)
class ModulusEvaluation:
    """One evaluation of mu_max(h).

    Fields
    ------
    h            learning rate
    x            (3,) hybr solution from x0
    converged    hybr success and all multipliers finite
    modulus      max |eig(DG(p) DG(z))| (NaN when the multipliers are undefined)
    multipliers  (6,) complex
    gradient_residual_inf  ||A X - 2cX/(1-2|X|)||_inf
    """

    h: float
    x: np.ndarray
    converged: bool
    modulus: float
    multipliers: np.ndarray
    gradient_residual_inf: float


def evaluate_leading_modulus(h, spec, x0=PRIMARY_X0, root_tol=1.0e-12):
    """Solve the primary orbit from x0 at h and return its leading multiplier modulus with status.

    Inputs
    ------
    h : learning rate > 0;  spec : RMSPropMapSpec
    x0 : (3,) initial guess (legacy PRIMARY_X0);  root_tol : hybr tolerance (1e-12)

    Outputs
    -------
    ModulusEvaluation (never raises on non-convergence; check ``converged``).
    """
    require(_positive(h) and _valid_x0(x0) and _positive(root_tol), "rmsprop_dynamics:period_two:BadModulusInput",
            f"h={h}, x0={x0}, root_tol={root_tol}")
    sol = solve_gradient_hybr(np.array(x0, dtype=float), spec.epsilon / h, spec.a, root_tol, h=h)
    values, _ = period_two_multipliers(np.array(sol.x), h, spec, StabilityOptions())
    finite = bool(np.all(np.isfinite(values)))
    modulus = float(np.max(np.abs(values))) if finite else float("nan")
    return ModulusEvaluation(float(h), freeze(sol.x), bool(sol.converged and finite), modulus,
                             freeze_complex(values), sol.gradient_residual_inf)


def leading_modulus(h, spec, x0=PRIMARY_X0, root_tol=1.0e-12):
    """mu_max(h) = max |eig(DG(p) DG(z))| of the primary orbit solved from x0.

    Inputs
    ------
    h : learning rate > 0;  spec : RMSPropMapSpec
    x0 : (3,) initial guess (legacy PRIMARY_X0);  root_tol : hybr tolerance (1e-12)

    Outputs
    -------
    float. Raises RmspropError ``rmsprop_dynamics:period_two:OrbitNotConverged`` when
    the hybr solve fails or the multipliers are undefined.

    Legacy source
    -------------
    The ``modulus`` function of the h_c heredoc (which did not check convergence).
    """
    ev = evaluate_leading_modulus(h, spec, x0, root_tol)
    require(ev.converged, "rmsprop_dynamics:period_two:OrbitNotConverged",
            f"primary period-two solve from x0 failed at h={h!r}")
    return ev.modulus


@dataclass(frozen=True)
class PrimaryCrossingOptions:
    """Options of the primary crossing root.

    Fields (defaults = legacy heredoc)
    ------
    bracket   scaled bracket (5.494, 5.58) in units of ``scale``
    scale     1e-7 (h = z scale)
    xtol      brentq absolute tolerance in scaled units (1e-13)
    x0        orbit initial guess, reused at every evaluation
    root_tol  hybr tolerance (1e-12)
    """

    bracket: tuple = (5.494, 5.58)
    scale: float = 1.0e-7
    xtol: float = 1.0e-13
    x0: tuple = PRIMARY_X0
    root_tol: float = 1.0e-12

    def __post_init__(self):
        require(len(self.bracket) == 2 and _positive(self.bracket[0]) and self.bracket[0] < self.bracket[1],
                "rmsprop_dynamics:period_two:BadBracket", f"bracket={self.bracket}")
        require(_positive(self.scale) and _positive(self.xtol) and _positive(self.root_tol),
                "rmsprop_dynamics:period_two:BadCrossingOptions", "scale, xtol and root_tol must be positive")
        require(_valid_x0(self.x0), "rmsprop_dynamics:period_two:BadX0", "x0 must have three finite entries")


@dataclass(frozen=True)
class PrimaryCrossing(ResultBase):
    """The unit-modulus crossing of the primary period-two orbit.

    Fields (besides ResultBase; residual = |mu_max(h_c) - 1|; converged = every
    evaluation (bracket ends, brentq iterates and the final solve at h_c) had a
    successful hybr solve and finite multipliers)
    ------
    h_c                 crossing learning rate
    z_c                 scaled root (h_c = z_c scale)
    modulus_at_root     mu_max(h_c)
    bracket_moduli      (mu_max at the two bracket ends)
    evaluations         number of mu_max evaluations inside brentq
    failed_evaluations  number of evaluations (all kinds) whose solve did not converge
    critical            (2,) complex multipliers of largest modulus at h_c
    x                   (3,) orbit at h_c
    """

    h_c: float = float("nan")
    z_c: float = float("nan")
    modulus_at_root: float = float("nan")
    bracket_moduli: tuple = ()
    evaluations: int = 0
    failed_evaluations: int = 0
    critical: np.ndarray = None
    x: np.ndarray = None


def primary_crossing(spec, options=PrimaryCrossingOptions()):
    """Locate h_c with mu_max(h_c) = 1 (see module docstring).

    Inputs
    ------
    spec : RMSPropMapSpec;  options : PrimaryCrossingOptions

    Outputs
    -------
    PrimaryCrossing (history: every evaluated (z, mu_max - 1, converged)).
    Raises ``rmsprop_dynamics:period_two:NoBracket`` when mu_max - 1 has no sign
    change on the bracket and ``rmsprop_dynamics:period_two:NonFinite`` when an
    evaluation has undefined multipliers.
    """
    inner = []

    def evaluate(z):
        ev = evaluate_leading_modulus(z * options.scale, spec, options.x0, options.root_tol)
        require(np.isfinite(ev.modulus), "rmsprop_dynamics:period_two:NonFinite",
                f"undefined multipliers at h={z * options.scale!r}")
        return ev

    def f(z):
        ev = evaluate(z)
        inner.append((z, ev))
        return ev.modulus - 1.0

    left, right = evaluate(options.bracket[0]), evaluate(options.bracket[1])
    require((left.modulus - 1.0) * (right.modulus - 1.0) < 0, "rmsprop_dynamics:period_two:NoBracket",
            f"mu_max - 1 has no sign change on {options.bracket} x {options.scale}")
    z_c = brentq(f, options.bracket[0], options.bracket[1], xtol=options.xtol)
    h_c = z_c * options.scale
    final = evaluate(z_c)
    values = np.asarray(final.multipliers)
    lead = values[np.argsort(-np.abs(values))[:2]]
    everything = [left, right, final] + [ev for _, ev in inner]
    failed = sum(not ev.converged for ev in everything)
    hist = History()
    for i, (z, ev) in enumerate(inner):
        hist = hist.append(i, "modulus_minus_one", ev.modulus - 1.0, f"z={z!r}; converged={ev.converged}")
    return PrimaryCrossing(schema="rmsprop-period-two-primary-crossing-v1", converged=failed == 0,
                           residual=abs(final.modulus - 1.0), history=hist, h_c=float(h_c), z_c=float(z_c),
                           modulus_at_root=final.modulus, bracket_moduli=(left.modulus, right.modulus),
                           evaluations=len(inner), failed_evaluations=failed, critical=freeze_complex(lead),
                           x=freeze(final.x))


def gradient_residual_inf(x, h, spec):
    """Sup norm of the gradient-form residual at c = eps/h (the legacy assert quantity).

    Inputs
    ------
    x : (3,) orbit node X;  h : learning rate > 0;  spec : RMSPropMapSpec

    Outputs
    -------
    float ||A X - 2cX/(1-2|X|)||_inf.
    """
    return float(np.max(np.abs(gradient_residual(x, spec.epsilon / h, spec.a))))
