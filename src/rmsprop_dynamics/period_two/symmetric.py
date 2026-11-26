"""Symmetric period-two orbits of the normalized RMSProp map.

A symmetric period-two orbit of G has the two nodes

    z_even = ( X, |A X|),     z_odd = (-X, |A X|),     G(z_even) = z_odd,  G(z_odd) = z_even,

where X solves the reduced equation (componentwise)

    A X = 2 c X / (1 - 2|X|),      c = eps/h,      |X_i| < 1/2.                    (R)

Equivalent residual forms
-------------------------
reduced form (legacy ``reduced``; sign-consistent, used by continuation)
    r(X)  = 2 X - u / (|u| + c),                      u = A X
    D_X r = 2 I - diag( c/(|u|+c)^2 ) A
gradient form (legacy ``smooth_residual``; the gradient of
    Phi_c(X) = X^T A X / 2 - c sum_i p(X_i),  p(t) = -log(1-2|t|)/2 - |t|)
    s(X)  = A X - 2 c X / (1 - 2|X|)
    D_X s = A - 2 c diag( (1-2|X|)^-2 )
Both vanish on the same set: r = 0 forces sign(X_i) = sign(u_i), and then
|u_i| (1-2|X_i|) = 2 c |X_i| is (R).

Parameters
----------
With L = lambda_max(A) and the stability threshold h_* = 2 eps / L,

    rho   = h / h_*                     (the paper's continuation parameter)
    kappa = 1 / rho = h_*/h             (the legacy PALC coordinate, in (0, 1])
    c     = kappa L / 2 = eps / h.

Corners
-------
For a sign vector s in {-1,+1}^d with s_i (A s)_i > 0 for every i ("admissible"),
the large-h (c -> 0) asymptotics give the corner seed

    X_s(c) = s/2 - c s / |A s| + O(c^2).

Modulo the antipodal symmetry X -> -X there are four geometric classes in d = 3:
s1 = (+++), s2 = (++-), s3 = (+-+), s4 = (+--).

Stability
---------
Floquet multipliers of the orbit for the return map P = G o G are the
eigenvalues of M = DG(z_odd) DG(z_even). They are undefined where some memory
coordinate W'_i = |u_i| vanishes (the square root is not differentiable
there): every multiplier is then reported as NaN.

Conventions
-----------
* State order (X1, X2, X3, W1, W2, W3); code name F (legacy) = paper name G;
  P = G o G. Multipliers are per P return.
* Map parameters come from an explicit ``RMSPropMapSpec``; the figures use
  ``a_sym_spec(model, 'runtime')`` (1-beta evaluated as 1.0-0.98, the
  convention of the legacy period-two code ``period_two_core.map_step``).

Arithmetic
----------
IEEE binary64. A X is formed with ``model.maps.matvec`` (explicit left-to-right
sums, no BLAS); the legacy code used ``A @ x``. The two can differ in the last
bit; every quantity below is a floating-point diagnostic.

Not claimed
-----------
Floating-point computation only; no interval enclosure. No existence,
uniqueness, completeness or stability statement is proved.

Legacy source
-------------
RMSProp-Dynamics/paper_empirical_bifurcation/scripts/experiments/period_two/
period_two_core.py (reduced, smooth_residual, corner_classes, corner_seed,
orbit_data, canonicalize) and focused_revision.py (correct_fixed,
multiplier_type).
"""


from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np
from scipy.optimize import least_squares, root

from ..errors import require
from ..model.maps import matvec, rmsprop_jacobian, rmsprop_step
from ..model.spec import RMSPropMapSpec
from ..results import History, ResultBase, freeze, freeze_complex

# Legacy acceptance gates and tolerances (period_two_core.py module constants).
REDUCED_GATE = 2.0e-10      # sup-norm gate on the reduced residual r
FULL_GATE = 2.0e-10         # sup-norm gate on the one-step full-map residual (legacy full_map_gate)
STRICT_TOL = 1.0e-6         # |mu| > 1 + STRICT_TOL counts as unstable (strict)
LOOSE_TOL = 1.0e-4          # |mu| > 1 + LOOSE_TOL counts as unstable (loose)
SUPPORT_TOL = 2.0e-7        # |X_i| <= SUPPORT_TOL is an inactive coordinate
ZERO_MEMORY_TOL = 1.0e-15   # min |W'| <= this: the one-step Jacobian is undefined
REAL_IMAG_TOL = 1.0e-8      # |Im mu| <= this: a multiplier is classified real

CORNER_LABELS = ("s1", "s2", "s3", "s4")
CORNER_SIGNS = ((1.0, 1.0, 1.0), (1.0, 1.0, -1.0), (1.0, -1.0, 1.0), (1.0, -1.0, -1.0))


def _positive(value):
    return isinstance(value, (int, float, np.floating, np.integer)) and np.isfinite(value) and value > 0


# ---------------------------------------------------------------------------
# Problem definition
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PeriodTwoProblem:
    """The symmetric period-two problem for one map specification.

    Fields
    ------
    spec        RMSPropMapSpec (placement 'outside'); gives A, beta, 1-beta, eps.
                The 1-beta choice ('runtime' 1.0-0.98 or 'literal' 0.02) is made
                when the spec is built (``model.spec.a_sym_spec``)
    lambda_max  L = largest eigenvalue of A. ``None`` (default) evaluates
                ``numpy.linalg.eigvalsh(A)[-1]`` as the legacy ``Case.L`` did;
                for A_sym this is 1.18 up to about 1e-16
    h_star      2 eps / L (derived)

    Parameter maps (legacy ``c_from_kappa`` / ``transforms``, same operation order)
    ------------------------------------------------------------------------------
    c(kappa) = (0.5 kappa) L,   h(kappa) = eps / c(kappa),   rho = 1/kappa
    """

    spec: RMSPropMapSpec
    lambda_max: object = None
    h_star: float = field(init=False)

    def __post_init__(self):
        require(isinstance(self.spec, RMSPropMapSpec), "rmsprop_dynamics:period_two:BadSpec",
                "spec must be an RMSPropMapSpec")
        require(self.spec.placement == "outside", "rmsprop_dynamics:period_two:Placement",
                "symmetric period-two orbits are implemented for epsilon outside the square root")
        a = self.spec.a
        require(np.array_equal(a, a.T), "rmsprop_dynamics:period_two:NotSymmetric", "A must be symmetric")
        lam = float(np.linalg.eigvalsh(a)[-1]) if self.lambda_max is None else float(self.lambda_max)
        require(np.isfinite(lam) and lam > 0, "rmsprop_dynamics:period_two:BadLambda", f"lambda_max={lam}")
        object.__setattr__(self, "lambda_max", lam)
        object.__setattr__(self, "h_star", 2.0 * self.spec.epsilon / lam)

    @property
    def a(self):
        """The matrix A (read-only)."""
        return self.spec.a

    @property
    def dimension(self):
        """Number of parameters d."""
        return self.spec.dimension

    def c_from_kappa(self, kappa):
        """c = 0.5 kappa L (legacy operation order)."""
        return 0.5 * kappa * self.lambda_max

    def h_from_kappa(self, kappa):
        """h = eps / c(kappa)."""
        return self.spec.epsilon / self.c_from_kappa(kappa)

    def rho_from_h(self, h):
        """rho = h / h_*."""
        return h / self.h_star

    def describe(self):
        """JSON-friendly record (map spec, L and h_* with hex bit patterns)."""
        return dict(spec=self.spec.describe(), lambda_max=self.lambda_max,
                    lambda_max_hex=float(self.lambda_max).hex(), h_star=self.h_star,
                    h_star_hex=float(self.h_star).hex())


def canonicalize(x, tol=1.0e-12):
    """Antipodal representative of an orbit: flip X so its first coordinate with |X_i| > tol is positive.

    Inputs
    ------
    x   : (d,) float64, one node X of the orbit (the other node is -X)
    tol : float, coordinates with |X_i| <= tol are skipped (1e-12, legacy)

    Outputs
    -------
    (d,) float64 copy, X or -X.

    Legacy source
    -------------
    period_two_core.canonicalize.
    """
    x = np.asarray(x, dtype=float).copy()
    nz = np.flatnonzero(np.abs(x) > tol)
    if nz.size and x[nz[0]] < 0:
        x *= -1.0
    return x


def sign_pattern(x, tol=SUPPORT_TOL):
    """Sign pattern of X as a string such as '+-0'.

    Inputs
    ------
    x   : (d,) float64
    tol : float, '0' is written when |X_i| <= tol (SUPPORT_TOL = 2e-7, legacy)

    Outputs
    -------
    str of length d over '+', '-', '0'.
    """
    return "".join("+" if v > tol else "-" if v < -tol else "0" for v in np.asarray(x, dtype=float))


def support_class(x, tol=SUPPORT_TOL):
    """Support class of X: 'full', 'partial' or 'origin'.

    Inputs
    ------
    x   : (d,) float64
    tol : float, a coordinate is active when |X_i| > tol (2e-7, legacy)

    Outputs
    -------
    'full' (every coordinate active), 'partial' (some) or 'origin' (none).
    """
    support = np.abs(np.asarray(x, dtype=float)) > tol
    if support.all():
        return "full"
    return "partial" if support.any() else "origin"


# ---------------------------------------------------------------------------
# Residuals
# ---------------------------------------------------------------------------
def reduced_residual(x, c, a, jacobian=False, dc=None):
    """Reduced residual r(X) = 2X - u/(|u|+c), u = A X, and optionally its derivatives.

    Equations
    ---------
        r     = 2 X - u / (|u| + c)
        D_X r = 2 I - diag( c/(|u|+c)^2 ) A
        d r / d(parameter) = (dc) u / (|u|+c)^2      (dc = dc/dparameter)

    Inputs
    ------
    x  : (d,) float64
    c  : float, eps/h
    a  : (d,d) float64 symmetric
    jacobian : bool, also return the derivatives
    dc : float or None, derivative of c with respect to the continuation
         parameter; for kappa, dc = L/2 (legacy ``jk = 0.5 L u/d^2``)

    Outputs
    -------
    r (d,), or (r, D_X r (d,d), dr/dparameter (d,) or None) when ``jacobian``.

    Legacy source
    -------------
    period_two_core.reduced (with kappa, dc = 0.5 L).
    """
    x = np.asarray(x, dtype=float)
    u = matvec(a, x)
    d = np.abs(u) + c
    r = 2.0 * x - u / d
    if not jacobian:
        return r
    jx = 2.0 * np.eye(len(x)) - (c / d ** 2)[:, None] * a
    jp = None if dc is None else dc * u / d ** 2
    return r, jx, jp


def gradient_residual(x, c, a, jacobian=False):
    """Gradient-form residual s(X) = A X - 2 c X/(1-2|X|) (the gradient of Phi_c).

    Equations
    ---------
        s     = A X - 2 c X / (1 - 2|X|)
        D_X s = A - 2 c diag( (1-2|X|)^-2 )

    Inputs
    ------
    x : (d,) float64 with |X_i| < 1/2;  c : eps/h;  a : (d,d)
    jacobian : bool, also return D_X s

    Outputs
    -------
    s (d,), or (s, D_X s (d,d)) when ``jacobian``.

    Arithmetic
    ----------
    The division is evaluated as ((2 c) X) / (1 - 2|X|), the order of the
    legacy Figure 4 script (``A@v-2*c*v/(1-2*np.abs(v))``).

    Legacy source
    -------------
    period_two_core.smooth_residual (with kappa L = 2c); plot_asym_primary_birth.py.
    """
    x = np.asarray(x, dtype=float)
    den = 1.0 - 2.0 * np.abs(x)
    s = matvec(a, x) - 2 * c * x / den
    if not jacobian:
        return s
    return s, a - np.diag(2.0 * c * den ** -2)


# ---------------------------------------------------------------------------
# Corners and seeds
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CornerClass:
    """One geometric corner class s (first sign +1).

    Fields
    ------
    label    's1'..'s4'
    sign     (d,) read-only signs
    margins  (d,) read-only s_i (A s)_i
    status   'admissible' | 'nonadmissible' | 'numerically_degenerate'
    """

    label: str
    sign: np.ndarray
    margins: np.ndarray
    status: str

    def __post_init__(self):
        object.__setattr__(self, "sign", freeze(self.sign))
        object.__setattr__(self, "margins", freeze(self.margins))

    @property
    def sign_text(self):
        """'+++' style string."""
        return "".join("+" if v > 0 else "-" for v in self.sign)


def corner_classes(a, tol=1.0e-12):
    """The four geometric corner classes in d = 3 and their admissibility.

    Equations
    ---------
    margin_i = s_i (A s)_i; admissible when every margin > tol, nonadmissible
    when some margin < -tol, numerically degenerate otherwise.

    Inputs
    ------
    a : (3,3) float64;  tol : float (1e-12, legacy)

    Outputs
    -------
    tuple of CornerClass in the order s1=(+++), s2=(++-), s3=(+-+), s4=(+--).

    Legacy source
    -------------
    period_two_core.corner_classes (same order: product([1,-1],repeat=2) for s2,s3).
    """
    a = np.asarray(a, dtype=float)
    require(a.shape == (3, 3), "rmsprop_dynamics:period_two:NotThreeD", "corner classes are defined for d = 3")
    out = []
    for label, sign in zip(CORNER_LABELS, CORNER_SIGNS):
        s = np.array(sign)
        margins = s * matvec(a, s)
        if np.all(margins > tol):
            status = "admissible"
        elif np.any(margins < -tol):
            status = "nonadmissible"
        else:
            status = "numerically_degenerate"
        out.append(CornerClass(label, s, margins, status))
    return tuple(out)


def corner_asymptotic(sign, c, a):
    """Asymptotic corner approximation X_s(c) = s/2 - c s/|A s|.

    Inputs
    ------
    sign : (d,) sign vector s;  c : eps/h;  a : (d,d)

    Outputs
    -------
    (d,) float64, the legacy ``corner_seed`` initial guess.
    """
    s = np.asarray(sign, dtype=float)
    return s / 2.0 - c * s / np.abs(matvec(a, s))


@dataclass(frozen=True)
class SeedOptions:
    """Bounded least-squares corrector (corner seeds, fixed-parameter corrections, landings).

    Fields (defaults = legacy ``corner_seed``)
    ------
    bound         box |X_i| <= bound for scipy.optimize.least_squares (0.499999999)
    xtol, ftol, gtol   least_squares tolerances (1e-14)
    max_nfev      evaluation cap (1000)
    max_cost      acceptance threshold on the least-squares cost 0.5 ||r||_2^2 (1e-18)
    accept_equal  True: accept when cost <= max_cost (legacy corner_seed, which
                  rejects cost > 1e-18); False: accept only when cost < max_cost
                  (legacy continue_direction landing, ``landing.cost < 1e-18``)
    """

    bound: float = 0.499999999
    xtol: float = 1.0e-14
    ftol: float = 1.0e-14
    gtol: float = 1.0e-14
    max_nfev: int = 1000
    max_cost: float = 1.0e-18
    accept_equal: bool = True

    def __post_init__(self):
        require(_positive(self.bound) and self.bound < 0.5, "rmsprop_dynamics:period_two:BadBound",
                f"bound={self.bound}")
        require(all(_positive(v) for v in (self.xtol, self.ftol, self.gtol, self.max_cost)),
                "rmsprop_dynamics:period_two:BadSeedOptions", "tolerances and max_cost must be positive")
        require(isinstance(self.max_nfev, (int, np.integer)) and self.max_nfev > 0, "rmsprop_dynamics:period_two:BadSeedOptions",
                f"max_nfev={self.max_nfev}")
        require(isinstance(self.accept_equal, bool), "rmsprop_dynamics:period_two:BadSeedOptions",
                "accept_equal must be a bool")

    def accepts(self, cost):
        """True when a least-squares cost passes the acceptance rule (see ``accept_equal``)."""
        return bool(cost <= self.max_cost) if self.accept_equal else bool(cost < self.max_cost)


@dataclass(frozen=True)
class FixedParameterSolution(ResultBase):
    """Solution of the period-two equation at one fixed parameter.

    Fields (besides ResultBase)
    ------
    x                     (d,) solution (canonicalized when requested)
    x0                    (d,) initial guess
    c, h                  parameter values used (h NaN when not supplied)
    method                'least_squares' | 'hybr' | 'newton'
    least_squares_cost    0.5 ||r||_2^2 reported by scipy least_squares (NaN for the
                          other methods)
    reduced_residual_inf  ||r(x)||_inf of the reduced form
    gradient_residual_inf ||s(x)||_inf of the gradient form
    evaluations           residual evaluations (least_squares, hybr) or Newton iterations
    converged             least_squares: ``SeedOptions.accepts(least_squares_cost)``;
                          hybr: scipy ``success``; newton: ||r||_inf <= tol
    residual              the sup-norm residual of the equation that was solved
                          (reduced form for least_squares and newton, gradient form for hybr)
    """

    x: np.ndarray = None
    x0: np.ndarray = None
    c: float = float("nan")
    h: float = float("nan")
    method: str = ""
    least_squares_cost: float = float("nan")
    reduced_residual_inf: float = float("nan")
    gradient_residual_inf: float = float("nan")
    evaluations: int = 0


def _solution(x, x0, c, h, a, method, converged, residual_form, history, cost=float("nan"), evaluations=0):
    red = float(np.max(np.abs(reduced_residual(x, c, a))))
    grad = float(np.max(np.abs(gradient_residual(x, c, a))))
    return FixedParameterSolution(schema="rmsprop-period-two-fixed-solution-v1", converged=bool(converged),
                                  residual=red if residual_form == "reduced" else grad, history=history,
                                  x=freeze(x), x0=freeze(x0), c=float(c), h=float(h), method=method,
                                  least_squares_cost=float(cost), reduced_residual_inf=red,
                                  gradient_residual_inf=grad, evaluations=int(evaluations))


def solve_reduced_least_squares(x0, c, a, options=SeedOptions(), canonical=True, h=float("nan")):
    """Bounded least-squares solve of r(X) = 0 at fixed c (legacy ``corner_seed``/``correct_fixed``).

    Equations
    ---------
    minimize 0.5 ||r(X)||^2 subject to |X_i| <= bound, r as in ``reduced_residual``;
    scipy.optimize.least_squares (trust-region reflective, 2-point Jacobian).

    Inputs
    ------
    x0 : (d,) initial guess;  c : eps/h;  a : (d,d);  options : SeedOptions
    canonical : return the antipodal representative (legacy behaviour)
    h : recorded only

    Outputs
    -------
    FixedParameterSolution (method 'least_squares').

    Legacy source
    -------------
    period_two_core.corner_seed; focused_revision.correct_fixed.
    """
    x0 = np.asarray(x0, dtype=float)
    sol = least_squares(lambda x: reduced_residual(x, c, a), x0, bounds=(-options.bound, options.bound),
                        xtol=options.xtol, ftol=options.ftol, gtol=options.gtol, max_nfev=options.max_nfev)
    x = canonicalize(sol.x) if canonical else np.array(sol.x)
    history = History().append(int(sol.nfev), "least_squares_cost", sol.cost, f"status={sol.status}")
    return _solution(x, x0, c, h, a, "least_squares", options.accepts(sol.cost), "reduced", history,
                     cost=sol.cost, evaluations=sol.nfev)


def solve_gradient_hybr(x0, c, a, tol=1.0e-12, h=float("nan")):
    """Solve s(X) = A X - 2cX/(1-2|X|) = 0 with MINPACK hybr (legacy Figure 4 recipe).

    Equations
    ---------
    scipy.optimize.root(s, x0, tol=tol) with the default method 'hybr' and a
    finite-difference Jacobian, exactly as ``plot_asym_primary_birth.py``.

    Inputs
    ------
    x0 : (d,);  c : eps/h;  a : (d,d);  tol : root tolerance (1e-12);  h : recorded

    Outputs
    -------
    FixedParameterSolution (method 'hybr', x not canonicalized; converged is
    scipy's ``success`` flag).

    Legacy source
    -------------
    investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_asym_primary_birth.py:main.
    """
    x0 = np.asarray(x0, dtype=float)
    sol = root(lambda v: gradient_residual(v, c, a), x0, tol=tol)
    x = np.array(sol.x)
    history = History().append(int(sol.nfev), "hybr_success", float(sol.success), str(sol.message))
    return _solution(x, x0, c, h, a, "hybr", sol.success, "gradient", history, evaluations=sol.nfev)


def solve_reduced_newton(x0, c, a, tol=1.0e-14, max_iter=30):
    """Plain Newton iteration on r(X) = 0 with the analytic Jacobian D_X r.

    Equations
    ---------
    X_{k+1} = X_k - (D_X r(X_k))^{-1} r(X_k), stopped when ||r||_inf <= tol.

    Inputs
    ------
    x0 : (d,);  c : eps/h;  a : (d,d);  tol : float > 0;  max_iter : int > 0

    Outputs
    -------
    FixedParameterSolution (method 'newton'; history: residual per iteration).
    """
    require(_positive(tol) and int(max_iter) > 0, "rmsprop_dynamics:period_two:BadNewton",
            f"tol={tol}, max_iter={max_iter}")
    x0 = np.asarray(x0, dtype=float)
    x = x0.copy()
    history = History()
    converged = False
    iterations = 0
    for it in range(int(max_iter) + 1):
        r, jx, _ = reduced_residual(x, c, a, jacobian=True)
        res = float(np.max(np.abs(r)))
        history = history.append(it, "reduced_residual_inf", res)
        iterations = it
        if res <= tol:
            converged = True
            break
        if it == max_iter:
            break
        x = x - np.linalg.solve(jx, r)
    return _solution(x, x0, c, float("nan"), a, "newton", converged, "reduced", history, evaluations=iterations)


@dataclass(frozen=True)
class CornerSeed(ResultBase):
    """Corrected corner seeds of one corner class.

    Fields (besides ResultBase; converged = every seed accepted)
    ------
    corner       CornerClass
    kappas       (m,) seed parameters (legacy 4e-4, 2e-4, 1e-4)
    x            (m,d) corrected seeds (NaN rows when a correction failed)
    asymptotic   (m,d) X_s(c) = s/2 - c s/|A s|
    asymptotic_error  (m,) ||x - asymptotic||_2 (should scale like c^2)
    accepted     (m,) tuple of bool, least-squares acceptance
    """

    corner: CornerClass = None
    kappas: np.ndarray = None
    x: np.ndarray = None
    asymptotic: np.ndarray = None
    asymptotic_error: np.ndarray = None
    accepted: tuple = ()


def corner_seeds(problem, corner, kappas=(4.0e-4, 2.0e-4, 1.0e-4), options=SeedOptions()):
    """Correct the asymptotic corner approximation at several large-h parameters.

    Equations
    ---------
    x0 = s/2 - c s/|A s| with c = (0.5 kappa) L, then least squares on r(X) = 0
    (``solve_reduced_least_squares``); the error ||x - x0|| is O(c^2).

    Inputs
    ------
    problem : PeriodTwoProblem;  corner : CornerClass (must be admissible)
    kappas : parameters in (0, 1) (legacy corner_kappas = [4e-4, 2e-4, 1e-4]; the
             last seeds the continuation, rho = 1e4);  options : SeedOptions

    Outputs
    -------
    CornerSeed.

    Legacy source
    -------------
    period_two_synthesis.seed_stage (corners) and period_two_core.corner_seed.
    """
    require(corner.status == "admissible", "rmsprop_dynamics:period_two:NotAdmissible",
            f"corner {corner.label} is {corner.status}")
    require(len(kappas) > 0 and all(0 < k < 1 for k in kappas), "rmsprop_dynamics:period_two:BadSeedKappas",
            f"kappas={kappas}")
    xs, asym, err, ok = [], [], [], []
    history = History()
    for i, kappa in enumerate(kappas):
        c = problem.c_from_kappa(kappa)
        x0 = corner_asymptotic(corner.sign, c, problem.a)
        sol = solve_reduced_least_squares(x0, c, problem.a, options, canonical=True,
                                          h=problem.h_from_kappa(kappa))
        accepted = bool(sol.converged)
        xs.append(np.array(sol.x) if accepted else np.full(problem.dimension, np.nan))
        asym.append(x0)
        err.append(float(np.linalg.norm(np.array(sol.x) - x0)) if accepted else float("nan"))
        ok.append(accepted)
        history = history.append(i, "least_squares_cost", sol.least_squares_cost, f"kappa={kappa!r}")
    return CornerSeed(schema="rmsprop-period-two-corner-seed-v1", converged=all(ok),
                      residual=None, history=history, corner=corner, kappas=freeze(kappas), x=freeze(xs),
                      asymptotic=freeze(asym), asymptotic_error=freeze(err), accepted=tuple(ok))


# ---------------------------------------------------------------------------
# Full-map orbit evaluation and Floquet multipliers
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StabilityOptions:
    """Thresholds of the stability classification (defaults = legacy constants).

    Fields
    ------
    strict_tol       |mu| > 1 + strict_tol is unstable in the strict count (1e-6)
    loose_tol        |mu| > 1 + loose_tol is unstable in the loose count (1e-4)
    real_imag_tol    |Im mu| <= real_imag_tol is a real multiplier (1e-8)
    zero_memory_tol  min |W'_i| <= this makes the Jacobian undefined (1e-15)
    """

    strict_tol: float = STRICT_TOL
    loose_tol: float = LOOSE_TOL
    real_imag_tol: float = REAL_IMAG_TOL
    zero_memory_tol: float = ZERO_MEMORY_TOL

    def __post_init__(self):
        require(_positive(self.strict_tol) and _positive(self.loose_tol) and self.strict_tol <= self.loose_tol,
                "rmsprop_dynamics:period_two:BadTolerances", "need 0 < strict_tol <= loose_tol")
        require(_positive(self.real_imag_tol), "rmsprop_dynamics:period_two:BadTolerances",
                f"real_imag_tol={self.real_imag_tol}")
        require(np.isfinite(self.zero_memory_tol) and self.zero_memory_tol >= 0,
                "rmsprop_dynamics:period_two:BadTolerances", f"zero_memory_tol={self.zero_memory_tol}")


def period_two_nodes(x, a, w=None):
    """The two nodes of the symmetric orbit through X.

    Inputs
    ------
    x : (d,) float64;  a : (d,d) float64
    w : (d,) or None; memory coordinates to use instead of |A X| (default None:
        |A X| with ``model.maps.matvec``). Used only to replicate legacy tables
        whose W was formed with another matrix product.

    Outputs
    -------
    (z_even, z_odd), each (2d,): z_even = (X, W), z_odd = (-X, W), W = |A X|.
    """
    x = np.asarray(x, dtype=float)
    w = np.abs(matvec(a, x)) if w is None else np.asarray(w, dtype=float)
    require(w.shape == x.shape, "rmsprop_dynamics:period_two:BadW", "w must have the shape of x")
    return np.concatenate((x, w)), np.concatenate((-x, w))


def period_two_multipliers(x, h, spec, options=StabilityOptions(), w=None):
    """Floquet multipliers of the symmetric orbit: eig( DG(z_odd) DG(z_even) ).

    Equations
    ---------
    M = DG(z_odd) DG(z_even) with DG from ``model.maps.rmsprop_jacobian``;
    multipliers = numpy.linalg.eigvals(M) (unordered, per P = G o G return).

    Inputs
    ------
    x : (d,) solution of the reduced equation;  h : learning rate;
    spec : RMSPropMapSpec;  options : StabilityOptions (zero_memory_tol)
    w : (d,) or None, memory coordinates of the nodes (default |A X|; see
        ``period_two_nodes``)

    Outputs
    -------
    (multipliers (2d,) complex, M (2d,2d)); both NaN when some |W'_i| at either
    node is <= zero_memory_tol (legacy ``map_jacobian`` raised there).

    Legacy source
    -------------
    period_two_core.orbit_data (``direct = dm @ dp``); plot_asym_primary_birth.py
    (``eig(jacobian(p,h) @ jacobian(z,h))``).
    """
    z_even, z_odd = period_two_nodes(x, spec.a, w)
    n = 2 * spec.dimension
    for z in (z_even, z_odd):
        w_new = rmsprop_step(z, h, spec)[spec.dimension:]
        if np.min(np.abs(w_new)) <= options.zero_memory_tol:
            return np.full(n, np.nan + 1j * np.nan), np.full((n, n), np.nan)
    m = rmsprop_jacobian(z_odd, h, spec) @ rmsprop_jacobian(z_even, h, spec)
    return np.linalg.eigvals(m).astype(complex), m


def classify_multipliers(values, options=StabilityOptions()):
    """Stability counts and type of a multiplier set (legacy analyze_case / multiplier_type).

    Inputs
    ------
    values : (n,) complex multipliers (NaN when undefined);  options : StabilityOptions

    Outputs
    -------
    dict with
      available            all multipliers finite
      unstable_strict      #{|mu| > 1 + strict_tol} (None when unavailable)
      unstable_loose       #{|mu| > 1 + loose_tol}
      tolerance_sensitive  strict count != loose count
      unstable_type        'undefined' (unavailable or tolerance sensitive) |
                           'none' | 'real' | 'complex_pair' | 'mixed', from the
                           strictly unstable multipliers (real: |Im| <= real_imag_tol)
      spectral_radius      max |mu| (NaN when unavailable)
      status               'undefined' | 'attracting' (strict count 0) | 'unstable';
                           the line-style status of the published figure
    """
    values = np.asarray(values, dtype=complex)
    available = bool(np.all(np.isfinite(values)))
    if not available:
        return dict(available=False, unstable_strict=None, unstable_loose=None, tolerance_sensitive=False,
                    unstable_type="undefined", spectral_radius=float("nan"), status="undefined")
    mod = np.abs(values)
    strict = int(np.sum(mod > 1.0 + options.strict_tol))
    loose = int(np.sum(mod > 1.0 + options.loose_tol))
    sensitive = strict != loose
    if sensitive:
        kind = "undefined"
    elif strict == 0:
        kind = "none"
    else:
        unstable = values[mod > 1.0 + options.strict_tol]
        real = bool(np.any(np.abs(unstable.imag) <= options.real_imag_tol))
        cplx = bool(np.any(np.abs(unstable.imag) > options.real_imag_tol))
        kind = "mixed" if real and cplx else "real" if real else "complex_pair"
    status = "undefined" if kind == "undefined" else ("attracting" if strict == 0 else "unstable")
    return dict(available=True, unstable_strict=strict, unstable_loose=loose, tolerance_sensitive=sensitive,
                unstable_type=kind, spectral_radius=float(np.max(mod)), status=status)


@dataclass(frozen=True)
class PeriodTwoOrbit(ResultBase):
    """Full-map evaluation of one symmetric period-two orbit.

    Fields (besides ResultBase; ``residual`` = two-step residual)
    ------
    x                 (d,) canonical representative (or x as given, canonical=False)
    z_even, z_odd     (2d,) nodes (X,|AX|), (-X,|AX|)
    c, h              parameters
    reduced_residual_inf, gradient_residual_inf   ||r||_inf, ||s||_inf
    one_step_residual max(||G(z_even)-z_odd||, ||G(z_odd)-z_even||)_inf
    two_step_residual max(||G^2(z_even)-z_even||, ||G^2(z_odd)-z_odd||)_inf
    multipliers       (2d,) complex, unordered (NaN when undefined)
    monodromy         (2d,2d) M = DG(z_odd) DG(z_even)
    classification    read-only mapping from ``classify_multipliers``
    sign, support     sign pattern and support class of x
    """

    x: np.ndarray = None
    z_even: np.ndarray = None
    z_odd: np.ndarray = None
    c: float = float("nan")
    h: float = float("nan")
    reduced_residual_inf: float = float("nan")
    gradient_residual_inf: float = float("nan")
    one_step_residual: float = float("nan")
    two_step_residual: float = float("nan")
    multipliers: np.ndarray = None
    monodromy: np.ndarray = None
    classification: object = None
    sign: str = ""
    support: str = ""


def evaluate_orbit(x, h, spec, c=None, options=StabilityOptions(), canonical=True):
    """Evaluate residuals and Floquet multipliers of the orbit through X.

    Equations
    ---------
    see module docstring; one- and two-step residuals use ``model.maps.rmsprop_step``.

    Inputs
    ------
    x : (d,) approximate solution;  h : learning rate > 0;  spec : RMSPropMapSpec
    c : eps/h used in the reduced residual; None evaluates spec.epsilon / h
        (the PALC analysis passes the legacy c = 0.5 kappa L)
    options : StabilityOptions;  canonical : canonicalize x first (legacy)

    Outputs
    -------
    PeriodTwoOrbit.

    Legacy source
    -------------
    period_two_core.orbit_data.
    """
    require(_positive(h), "rmsprop_dynamics:period_two:BadH", f"h={h}")
    x = canonicalize(x) if canonical else np.asarray(x, dtype=float).copy()
    c = spec.epsilon / h if c is None else c
    z_even, z_odd = period_two_nodes(x, spec.a)
    g_even, g_odd = rmsprop_step(z_even, h, spec), rmsprop_step(z_odd, h, spec)
    one = max(float(np.max(np.abs(g_even - z_odd))), float(np.max(np.abs(g_odd - z_even))))
    two = max(float(np.max(np.abs(rmsprop_step(g_even, h, spec) - z_even))),
              float(np.max(np.abs(rmsprop_step(g_odd, h, spec) - z_odd))))
    values, m = period_two_multipliers(x, h, spec, options)
    cls = MappingProxyType(classify_multipliers(values, options))
    return PeriodTwoOrbit(schema="rmsprop-period-two-orbit-v1", converged=None, residual=two,
                          x=freeze(x), z_even=freeze(z_even), z_odd=freeze(z_odd), c=float(c), h=float(h),
                          reduced_residual_inf=float(np.max(np.abs(reduced_residual(x, c, spec.a)))),
                          gradient_residual_inf=float(np.max(np.abs(gradient_residual(x, c, spec.a)))),
                          one_step_residual=one, two_step_residual=two, multipliers=freeze_complex(values),
                          monodromy=freeze(m), classification=cls, sign=sign_pattern(x),
                          support=support_class(x))
