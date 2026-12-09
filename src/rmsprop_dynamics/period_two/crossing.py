"""Leading Floquet multiplier of the period-two orbit on the branch s4 and its unit-modulus crossing (Figure 4).

At learning rate h the primary orbit solves A X - 2cX/(1 - 2|X|) = 0, c = eps/h, by MINPACK hybr
(tol 1e-12) from X0 = (0.2756, -0.3633, -0.2570); its nodes are z = (X, |A X|) and p = (-X, |A X|),
and mu_max(h) = max |eig(DG(p) DG(z))| per P = G o G return. The crossing h_c solves mu_max = 1;
as in the saved runs it is found in units z = h/1e-7 by brentq on [5.494, 5.58] with xtol 1e-13,
restarting the orbit solve from X0 at every evaluation. The leading multipliers there are a
complex-conjugate pair. scripts/circles_and_tori/compute_primary_circles also uses this module.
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
    """Return True when x0 has three finite entries."""
    return len(x0) == 3 and all(np.isfinite(v) for v in x0)


@dataclass(frozen=True)
class PrimaryOrbitOptions:
    """Settings of the solves for the period-two orbit on the branch s4; the defaults are the values of the saved runs."""

    x0: tuple = PRIMARY_X0
    root_tol: float = 1.0e-12  # scipy.optimize.root tolerance
    sequential: bool = True  # True: each h starts from the previous solution; False: every solve starts at x0

    def __post_init__(self):
        """Check the initial guess, the tolerance and the type of ``sequential``."""
        require(_valid_x0(self.x0), "rmsprop_dynamics:period_two:BadX0", "x0 must have three finite entries")
        require(_positive(self.root_tol), "rmsprop_dynamics:period_two:BadTol", f"root_tol={self.root_tol}")
        require(isinstance(self.sequential, bool), "rmsprop_dynamics:period_two:BadSequential", "sequential must be bool")


@dataclass(frozen=True)
class PrimaryOrbits(ResultBase):
    """Period-two orbits on the branch s4 at a list of learning rates; converged means every hybr solve succeeded."""

    h: np.ndarray = None
    x: np.ndarray = None  # (m, 3) solutions X
    z_even: np.ndarray = None  # (m, 6) nodes (X, |A X|) and (-X, |A X|)
    z_odd: np.ndarray = None
    gradient_residual: np.ndarray = None  # (m,) ||A X - 2cX/(1 - 2|X|)||_inf
    exchange_residual: np.ndarray = None  # (m,) max of ||G(z) - p||_inf and ||G(p) - z||_inf
    multipliers: np.ndarray = None  # (m, 6) complex eigenvalues of DG(p) DG(z)
    leading_modulus: np.ndarray = None  # (m,) max |mu|
    solve_converged: tuple = ()  # hybr success per h


def primary_orbits(h_values, spec, options=PrimaryOrbitOptions()):
    """Compute the period-two orbit on the branch s4 and its Floquet multipliers at each learning rate in ``h_values``.

    Returns a ``PrimaryOrbits``. Each orbit solves the gradient form of the equation with
    solve_gradient_hybr, starting from the previous solution or, with sequential = False, from options.x0.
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
    """The primary orbit at one h and its largest multiplier modulus mu_max(h), per return of P."""

    h: float
    x: np.ndarray  # (3,) hybr solution from x0
    converged: bool  # hybr success and all multipliers finite
    modulus: float  # NaN when the multipliers are undefined
    multipliers: np.ndarray
    gradient_residual_inf: float


def evaluate_leading_modulus(h, spec, x0=PRIMARY_X0, root_tol=1.0e-12):
    """Solve the primary orbit from x0 at h and return its largest multiplier modulus as a ``ModulusEvaluation``.

    A solve that fails, or multipliers that are undefined, give converged = False instead of an error.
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
    """Return mu_max(h), the largest multiplier modulus per return of P of the primary orbit solved from x0.

    Raises ``RmspropError`` with the id OrbitNotConverged when the solve fails.
    """
    ev = evaluate_leading_modulus(h, spec, x0, root_tol)
    require(ev.converged, "rmsprop_dynamics:period_two:OrbitNotConverged",
            f"period-two solve on the branch s4 from x0 failed at h={h!r}")
    return ev.modulus


@dataclass(frozen=True)
class PrimaryCrossingOptions:
    """Settings of the root search for h_c; the defaults are the values of the saved runs."""

    bracket: tuple = (5.494, 5.58)  # in units of scale
    scale: float = 1.0e-7  # h = z scale
    xtol: float = 1.0e-13  # brentq absolute tolerance in scaled units
    x0: tuple = PRIMARY_X0  # orbit initial guess, reused at every evaluation
    root_tol: float = 1.0e-12

    def __post_init__(self):
        """Check the bracket, the scale, the tolerances and the initial guess."""
        require(len(self.bracket) == 2 and _positive(self.bracket[0]) and self.bracket[0] < self.bracket[1],
                "rmsprop_dynamics:period_two:BadBracket", f"bracket={self.bracket}")
        require(_positive(self.scale) and _positive(self.xtol) and _positive(self.root_tol),
                "rmsprop_dynamics:period_two:BadCrossingOptions", "scale, xtol and root_tol must be positive")
        require(_valid_x0(self.x0), "rmsprop_dynamics:period_two:BadX0", "x0 must have three finite entries")


@dataclass(frozen=True)
class PrimaryCrossing(ResultBase):
    """The learning rate h_c at which mu_max of the period-two orbit on the branch s4 equals 1.

    residual is |mu_max(h_c) - 1|. converged means every evaluation (bracket ends, brentq iterates and
    the final solve) had a successful hybr solve and finite multipliers.
    """

    h_c: float = float("nan")
    z_c: float = float("nan")  # scaled root, h_c = z_c scale
    modulus_at_root: float = float("nan")
    bracket_moduli: tuple = ()  # mu_max at the two bracket ends
    evaluations: int = 0  # mu_max evaluations inside brentq
    failed_evaluations: int = 0  # evaluations of any kind whose solve did not converge
    critical: np.ndarray = None  # (2,) multipliers of largest modulus at h_c
    x: np.ndarray = None  # (3,) orbit at h_c


def primary_crossing(spec, options=PrimaryCrossingOptions()):
    """Find h_c with mu_max(h_c) = 1 by brentq on options.bracket; returns a ``PrimaryCrossing``.

    The unknown is z = h/scale, the orbit is solved from the same x0 at every evaluation, and the history
    records every brentq evaluation. Raises ``RmspropError`` with the id NoBracket when mu_max - 1 has no
    sign change on the bracket and NonFinite when an evaluation has undefined multipliers.
    """
    inner = []

    def evaluate(z):
        """Return the ``ModulusEvaluation`` at h = z scale, or raise if its modulus is not finite."""
        ev = evaluate_leading_modulus(z * options.scale, spec, options.x0, options.root_tol)
        require(np.isfinite(ev.modulus), "rmsprop_dynamics:period_two:NonFinite",
                f"undefined multipliers at h={z * options.scale!r}")
        return ev

    def f(z):
        """Return mu_max - 1 at h = z scale and record the evaluation in ``inner``."""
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
    """Return the sup norm ||A X - 2cX/(1 - 2|X|)||_inf of the gradient-form residual at c = eps/h."""
    return float(np.max(np.abs(gradient_residual(x, spec.epsilon / h, spec.a))))
