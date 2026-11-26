"""Antipodal period-two orbits of the autonomous Adam map and the unit-modulus crossing of their multipliers.

The Adam circle branches of ``circles.adam_palc`` shrink toward a period-two
orbit of G_{beta1} (supplement Section SM8.1). This module computes that orbit
in closed form up to a three-dimensional root, the eigenvalues of its return
Jacobian DP = DG(z') DG(z) (the Floquet multipliers of the orbit), and the
beta1 at which a complex-conjugate pair of them has modulus one.

Equations
---------
The orbit has the form z = (x, -r g, |g|), z' = (-x, r g, |g|) with g = A x
and r = (1 - beta1)/(1 + beta1); then G(z) = z' and G(z') = z exactly when

    A x - (2 c x) / (r - 2 |x|) = 0      componentwise, c = eps/h, |x_i| < r/2.

(M' = beta1 M + (1-beta1) g gives r g from -r g; W' = W when W = |g|; and
X' = x - r g/(|g| + c) = -x is the displayed equation.) The root is found by
Newton's method with the analytic Jacobian

    A - 2 c r diag((r - 2|x|)^-2).

The crossing is the root in beta1 of mu(beta1) - 1, where mu is the modulus of
the complex-conjugate eigenvalue of DP (|Im| > 1e-6) nearest the unit circle,
found by Brent's method in a bracket.

Conventions
-----------
* State order (X1, X2, X3, M1, M2, M3, W1, W2, W3); the code name F equals the
  paper's G_{beta1}; P = G o G; multipliers are eigenvalues of DP (per P return).
* The matrix and constants are those of the given ``AdamMapSpec`` (A_sym).

Arithmetic
----------
binary64. The map and its Jacobian are ``model.adam.adam_step`` and
``model.adam.adam_jacobian``; A x in the root equation uses ``model.maps.matvec``;
eigenvalues come from LAPACK (numpy.linalg.eigvals) and are not bitwise
reproducible across machines.

Not claimed
-----------
Floating-point root finding and eigenvalues only; no interval enclosure. A
modulus crossing of a complex pair is a numerical diagnostic; it is not a
validated Neimark-Sacker bifurcation (the non-degeneracy conditions are not
checked).

References
----------
Yu. A. Kuznetsov (2004), Elements of Applied Bifurcation Theory, 3rd ed.,
Applied Mathematical Sciences 112, Springer, doi:10.1007/978-1-4757-3978-7
(multipliers of a cycle of a map and the Neimark-Sacker condition).
R. P. Brent (1973), Algorithms for Minimization without Derivatives,
Prentice-Hall (the bracketing root finder, scipy.optimize.brentq).

Legacy source
-------------
investigations/full_palc_reproduction_2026-10-07/code/adam_endpoint_check.py
(solve_cycle, the brentq crossing).
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from ..errors import require
from ..model.adam import AdamMapSpec, adam_jacobian, adam_step
from ..model.maps import matvec
from ..numerics import fp_flags_silenced, require_finite


@dataclass(frozen=True)
class AdamPeriodTwoOptions:
    """Options of the period-two solve and the crossing search.

    Fields
    ------
    tol            max-norm residual of the root equation accepted as converged (1e-12)
    max_newton     Newton steps (50)
    imag_floor     |Im mu| above which an eigenvalue counts as complex (1e-6)
    xtol           absolute beta1 tolerance of Brent's method (5e-15)
    exchange_bound bound of max |G(z) - z'|, |G(z') - z| accepted for a solved orbit (1e-12)
    """

    tol: float = 1e-12
    max_newton: int = 50
    imag_floor: float = 1e-6
    xtol: float = 5e-15
    exchange_bound: float = 1e-12

    def __post_init__(self):
        require(self.tol > 0 and self.max_newton >= 1 and self.imag_floor > 0 and self.xtol > 0
                and self.exchange_bound > 0, "rmsprop_dynamics:adam_period_two:BadOptions", "options must be positive")


def antipodal_period_two(h, beta1, spec, guess, options=AdamPeriodTwoOptions()):
    """Solve the antipodal period-two orbit of G_{beta1} near ``guess`` (module docstring).

    Inputs
    ------
    h, beta1 : parameters;  spec : AdamMapSpec
    guess    : (3,) initial spatial point x (for example the mean X of a small circle)
    options  : AdamPeriodTwoOptions

    Outputs
    -------
    dict state z (9,), partner z' (9,), residual (max-norm of the root equation),
    exchange (max of |G(z) - z'| and |G(z') - z|), newton_steps, multipliers
    (eigenvalues of DG(z') DG(z), complex (9,)). Raises
    rmsprop_dynamics:adam_period_two:NoConvergence when Newton fails or the
    exchange defect exceeds ``options.exchange_bound``.
    """
    require(isinstance(spec, AdamMapSpec), "rmsprop_dynamics:adam_period_two:BadSpec", "spec must be an AdamMapSpec")
    c = spec.epsilon / h
    r = (1.0 - beta1) / (1.0 + beta1)
    x = np.array(guess, dtype=float, copy=True)

    def fun(v):
        return matvec(spec.a, v) - 2.0 * c * v / (r - 2.0 * np.abs(v))

    residual = float(np.max(np.abs(fun(x))))
    steps = 0
    while residual >= options.tol and steps < options.max_newton:
        require(np.all(np.abs(x) < r / 2), "rmsprop_dynamics:adam_period_two:NoConvergence",
                f"Newton left the domain |x_i| < r/2 at step {steps}")
        jac = spec.a - 2.0 * c * r * np.diag((r - 2.0 * np.abs(x)) ** -2)
        x = x - np.linalg.solve(jac, fun(x))
        residual = float(np.max(np.abs(fun(x))))
        steps += 1
    require(residual < options.tol and np.all(np.abs(x) < r / 2), "rmsprop_dynamics:adam_period_two:NoConvergence",
            f"period-two Newton: residual {residual:.3e} after {steps} steps")
    g = matvec(spec.a, x)
    state = np.concatenate([x, -r * g, np.abs(g)])
    partner = np.concatenate([-x, r * g, np.abs(g)])
    exchange = max(float(np.max(np.abs(adam_step(state, h, beta1, spec) - partner))),
                   float(np.max(np.abs(adam_step(partner, h, beta1, spec) - state))))
    require(exchange < options.exchange_bound, "rmsprop_dynamics:adam_period_two:NoConvergence",
            f"period-two exchange defect {exchange:.3e}")
    j1, _ = adam_jacobian(state, h, beta1, spec)
    j2, _ = adam_jacobian(partner, h, beta1, spec)
    with fp_flags_silenced():
        multipliers = np.linalg.eigvals(j2 @ j1)
    require_finite(multipliers, "rmsprop_dynamics:adam_period_two:NonFinite", "non-finite multipliers")
    return dict(state=state, partner=partner, residual=residual, exchange=exchange, newton_steps=steps,
                multipliers=multipliers)


def complex_pair_modulus(multipliers, imag_floor=1e-6):
    """Modulus of the complex-conjugate multiplier nearest the unit circle.

    Inputs
    ------
    multipliers : complex array of eigenvalues
    imag_floor  : |Im| above which an eigenvalue counts as complex (1e-6)

    Outputs
    -------
    float |mu| of the complex eigenvalue whose modulus is closest to 1.
    """
    values = np.asarray(multipliers)
    complex_values = values[np.abs(values.imag) > imag_floor]
    require(complex_values.size > 0, "rmsprop_dynamics:adam_period_two:NoComplexPair", "no complex multiplier")
    return float(np.abs(complex_values[np.argmin(np.abs(np.abs(complex_values) - 1.0))]))


def complex_pair_crossing(h, bracket, spec, guess, options=AdamPeriodTwoOptions()):
    """beta1 at which a complex pair of period-two multipliers has modulus one.

    Inputs
    ------
    h       : learning rate;  spec : AdamMapSpec
    bracket : (beta1_low, beta1_high) with mu - 1 of opposite signs at the ends
    guess   : (3,) spatial initial point of every period-two solve
    options : AdamPeriodTwoOptions

    Outputs
    -------
    dict beta1 (the root), modulus (at the root), multipliers (at the root),
    ends ([beta1, modulus] at both bracket ends), orbit (``antipodal_period_two``
    at the root).
    """
    def excess(beta1):
        orbit = antipodal_period_two(h, beta1, spec, guess, options)
        return complex_pair_modulus(orbit["multipliers"], options.imag_floor) - 1.0

    low, high = float(bracket[0]), float(bracket[1])
    ends = [[low, excess(low) + 1.0], [high, excess(high) + 1.0]]
    require((ends[0][1] - 1.0) * (ends[1][1] - 1.0) < 0, "rmsprop_dynamics:adam_period_two:NoBracket",
            f"no sign change of |mu| - 1 on {bracket}: {ends}")
    root = brentq(excess, low, high, xtol=options.xtol)
    orbit = antipodal_period_two(h, root, spec, guess, options)
    return dict(beta1=float(root), modulus=complex_pair_modulus(orbit["multipliers"], options.imag_floor),
                multipliers=orbit["multipliers"], ends=ends, orbit=orbit)
