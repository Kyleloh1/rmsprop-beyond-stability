"""Symmetric period-two orbits of the normalized RMSProp map G of model.maps (P = G o G).

The orbit has nodes z_even = (X, |A X|) and z_odd = (-X, |A X|), which G swaps, where X solves
A X = 2 c X / (1 - 2|X|) componentwise with c = eps/h and |X_i| < 1/2. Two residuals vanish on
the same set,
    reduced   r(X) = 2X - u/(|u| + c),  u = A X,     D_X r = 2I - diag(c/(|u| + c)^2) A,
    gradient  s(X) = A X - 2cX/(1 - 2|X|),           D_X s = A - 2c diag((1 - 2|X|)^-2),
and s is the gradient of Phi_c(X) = X^T A X/2 - c sum_i p(X_i), p(t) = -log(1 - 2|t|)/2 - |t|.
With L = lambda_max(A) and h_* = 2 eps/L the parameters are rho = h/h_*, kappa = 1/rho in (0, 1]
and c = kappa L/2 = eps/h.

A sign vector s is an admissible corner when s_i (A s)_i > 0 for every i; as c -> 0 the orbit near
it is X_s(c) = s/2 - c s/|A s| + O(c^2). In d = 3 there are four classes modulo X -> -X:
s1 = (+++), s2 = (++-), s3 = (+-+), s4 = (+--).

Floquet multipliers (per P return) are the eigenvalues of DG(z_odd) DG(z_even). They are NaN when
some new memory coordinate vanishes, where the square root in G is not differentiable.
State order (X1, X2, X3, W1, W2, W3). The figures use a_sym_spec(model, 'runtime'), with 1-beta
evaluated as 1.0-0.98 as in the saved runs. A X is formed with model.maps.matvec (left-to-right
sums); the saved runs used A @ x, which can differ in the last bit.
"""


from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np
from scipy.optimize import least_squares, root

from ..errors import require
from ..model.maps import matvec, rmsprop_jacobian, rmsprop_step
from ..model.spec import RMSPropMapSpec
from ..results import History, ResultBase, freeze, freeze_complex

# Acceptance gates and tolerances of the saved runs.
REDUCED_GATE = 2.0e-10      # sup-norm gate on the reduced residual r
FULL_GATE = 2.0e-10         # sup-norm gate on the one-step full-map residual
STRICT_TOL = 1.0e-6         # |mu| > 1 + STRICT_TOL counts as unstable (strict)
LOOSE_TOL = 1.0e-4          # |mu| > 1 + LOOSE_TOL counts as unstable (loose)
SUPPORT_TOL = 2.0e-7        # |X_i| <= SUPPORT_TOL is an inactive coordinate
ZERO_MEMORY_TOL = 1.0e-15   # min |W'| <= this: the one-step Jacobian is undefined
REAL_IMAG_TOL = 1.0e-8      # |Im mu| <= this: a multiplier is classified real

CORNER_LABELS = ("s1", "s2", "s3", "s4")
CORNER_SIGNS = ((1.0, 1.0, 1.0), (1.0, 1.0, -1.0), (1.0, -1.0, 1.0), (1.0, -1.0, -1.0))


def _positive(value):
    return isinstance(value, (int, float, np.floating, np.integer)) and np.isfinite(value) and value > 0


@dataclass(frozen=True)
class PeriodTwoProblem:
    """The symmetric period-two problem for one map specification (epsilon outside the root).

    lambda_max = None evaluates numpy.linalg.eigvalsh(A)[-1], as the saved runs did (1.18 up to about
    1e-16 for A_sym). The parameter maps follow the operation order of the saved runs:
    c(kappa) = (0.5 kappa) L, h(kappa) = eps/c(kappa), rho = 1/kappa.
    """

    spec: RMSPropMapSpec
    lambda_max: object = None  # L = largest eigenvalue of A; None evaluates it
    h_star: float = field(init=False)  # 2 eps / L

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
        """c = 0.5 kappa L (operation order of the saved runs)."""
        return 0.5 * kappa * self.lambda_max

    def h_from_kappa(self, kappa):
        """h = eps / c(kappa)."""
        return self.spec.epsilon / self.c_from_kappa(kappa)

    def rho_from_h(self, h):
        """rho = h / h_*."""
        return h / self.h_star

    def describe(self):
        """JSON-friendly record of the map spec, L and h_*, with hex bit patterns."""
        return dict(spec=self.spec.describe(), lambda_max=self.lambda_max,
                    lambda_max_hex=float(self.lambda_max).hex(), h_star=self.h_star,
                    h_star_hex=float(self.h_star).hex())


def canonicalize(x, tol=1.0e-12):
    """Return X or -X, whichever has its first coordinate with |X_i| > tol positive."""
    x = np.asarray(x, dtype=float).copy()
    nz = np.flatnonzero(np.abs(x) > tol)
    if nz.size and x[nz[0]] < 0:
        x *= -1.0
    return x


def sign_pattern(x, tol=SUPPORT_TOL):
    """Sign pattern of X as a string such as '+-0', with '0' where |X_i| <= tol."""
    return "".join("+" if v > tol else "-" if v < -tol else "0" for v in np.asarray(x, dtype=float))


def support_class(x, tol=SUPPORT_TOL):
    """Support class of X: 'full', 'partial' or 'origin', by how many |X_i| exceed tol."""
    support = np.abs(np.asarray(x, dtype=float)) > tol
    if support.all():
        return "full"
    return "partial" if support.any() else "origin"


def reduced_residual(x, c, a, jacobian=False, dc=None):
    """Reduced residual r(X) = 2X - u/(|u| + c), u = A X, and optionally its derivatives.

    With jacobian=True returns (r, D_X r, dr/dp), where dr/dp = dc u/(|u| + c)^2 for dc = dc/dp
    (dc = L/2 for p = kappa), or None when dc is None.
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
    """Gradient-form residual s(X) = A X - 2cX/(1 - 2|X|), and D_X s when jacobian=True.

    The division is evaluated as ((2c) X)/(1 - 2|X|), the order of the saved Figure 4 computation.
    """
    x = np.asarray(x, dtype=float)
    den = 1.0 - 2.0 * np.abs(x)
    s = matvec(a, x) - 2 * c * x / den
    if not jacobian:
        return s
    return s, a - np.diag(2.0 * c * den ** -2)


@dataclass(frozen=True)
class CornerClass:
    """One geometric corner class s (first sign +1) with margins s_i (A s)_i."""

    label: str  # 's1'..'s4'
    sign: np.ndarray
    margins: np.ndarray  # s_i (A s)_i
    status: str  # 'admissible', 'nonadmissible' or 'numerically_degenerate'

    def __post_init__(self):
        object.__setattr__(self, "sign", freeze(self.sign))
        object.__setattr__(self, "margins", freeze(self.margins))

    @property
    def sign_text(self):
        """The signs as a '+++' style string."""
        return "".join("+" if v > 0 else "-" for v in self.sign)


def corner_classes(a, tol=1.0e-12):
    """The four corner classes s1 = (+++), s2 = (++-), s3 = (+-+), s4 = (+--) of a 3 x 3 matrix.

    A class is admissible when every margin s_i (A s)_i exceeds tol, nonadmissible when some margin is
    below -tol, and numerically degenerate otherwise.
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
    """Asymptotic corner approximation X_s(c) = s/2 - c s/|A s|."""
    s = np.asarray(sign, dtype=float)
    return s / 2.0 - c * s / np.abs(matvec(a, s))


@dataclass(frozen=True)
class SeedOptions:
    """Bounded least-squares corrector settings; the defaults are those of the corner seeds of the saved runs."""

    bound: float = 0.499999999  # box |X_i| <= bound
    xtol: float = 1.0e-14
    ftol: float = 1.0e-14
    gtol: float = 1.0e-14
    max_nfev: int = 1000
    max_cost: float = 1.0e-18  # acceptance threshold on the cost 0.5 ||r||_2^2
    # True accepts cost <= max_cost (corner seeds), False cost < max_cost (kappa_min landing)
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
        """True when a least-squares cost passes the acceptance rule set by accept_equal."""
        return bool(cost <= self.max_cost) if self.accept_equal else bool(cost < self.max_cost)


@dataclass(frozen=True)
class FixedParameterSolution(ResultBase):
    """Solution of the period-two equation at one fixed parameter.

    residual is the sup norm of the equation solved (gradient form for hybr, reduced form otherwise).
    """

    x: np.ndarray = None  # (d,) solution, canonicalized when requested
    x0: np.ndarray = None
    c: float = float("nan")
    h: float = float("nan")  # NaN when not supplied
    method: str = ""  # 'least_squares', 'hybr' or 'newton'
    least_squares_cost: float = float("nan")  # 0.5 ||r||_2^2 from least_squares, NaN otherwise
    reduced_residual_inf: float = float("nan")
    gradient_residual_inf: float = float("nan")
    evaluations: int = 0  # residual evaluations, or Newton iterations


def _solution(x, x0, c, h, a, method, converged, residual_form, history, cost=float("nan"), evaluations=0):
    red = float(np.max(np.abs(reduced_residual(x, c, a))))
    grad = float(np.max(np.abs(gradient_residual(x, c, a))))
    return FixedParameterSolution(schema="rmsprop-period-two-fixed-solution-v1", converged=bool(converged),
                                  residual=red if residual_form == "reduced" else grad, history=history,
                                  x=freeze(x), x0=freeze(x0), c=float(c), h=float(h), method=method,
                                  least_squares_cost=float(cost), reduced_residual_inf=red,
                                  gradient_residual_inf=grad, evaluations=int(evaluations))


def solve_reduced_least_squares(x0, c, a, options=SeedOptions(), canonical=True, h=float("nan")):
    """Solve r(X) = 0 at fixed c by bounded least squares (scipy trust-region reflective, 2-point Jacobian)."""
    x0 = np.asarray(x0, dtype=float)
    sol = least_squares(lambda x: reduced_residual(x, c, a), x0, bounds=(-options.bound, options.bound),
                        xtol=options.xtol, ftol=options.ftol, gtol=options.gtol, max_nfev=options.max_nfev)
    x = canonicalize(sol.x) if canonical else np.array(sol.x)
    history = History().append(int(sol.nfev), "least_squares_cost", sol.cost, f"status={sol.status}")
    return _solution(x, x0, c, h, a, "least_squares", options.accepts(sol.cost), "reduced", history,
                     cost=sol.cost, evaluations=sol.nfev)


def solve_gradient_hybr(x0, c, a, tol=1.0e-12, h=float("nan")):
    """Solve s(X) = 0 with scipy.optimize.root (MINPACK hybr, finite-difference Jacobian), as in Figure 4.

    X is not canonicalized, and converged is scipy's success flag.
    """
    x0 = np.asarray(x0, dtype=float)
    sol = root(lambda v: gradient_residual(v, c, a), x0, tol=tol)
    x = np.array(sol.x)
    history = History().append(int(sol.nfev), "hybr_success", float(sol.success), str(sol.message))
    return _solution(x, x0, c, h, a, "hybr", sol.success, "gradient", history, evaluations=sol.nfev)


def solve_reduced_newton(x0, c, a, tol=1.0e-14, max_iter=30):
    """Newton iteration on r(X) = 0 with the analytic Jacobian, stopped when ||r||_inf <= tol."""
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
    """Corrected corner seeds of one corner class; converged means every seed was accepted."""

    corner: CornerClass = None
    kappas: np.ndarray = None  # (m,) seed parameters
    x: np.ndarray = None  # (m, d) corrected seeds, NaN rows where a correction failed
    asymptotic: np.ndarray = None  # (m, d) X_s(c)
    asymptotic_error: np.ndarray = None  # (m,) ||x - asymptotic||_2, of order c^2
    accepted: tuple = ()


def corner_seeds(problem, corner, kappas=(4.0e-4, 2.0e-4, 1.0e-4), options=SeedOptions()):
    """Correct the asymptotic corner approximation by least squares at several large-h parameters kappa.

    The seed is s/2 - c s/|A s| with c = (0.5 kappa) L, and the correction should be O(c^2). The last
    default kappa = 1e-4 (rho = 1e4) seeds the continuation.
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


@dataclass(frozen=True)
class StabilityOptions:
    """Thresholds of the stability classification (defaults are the module constants)."""

    strict_tol: float = STRICT_TOL  # |mu| > 1 + strict_tol is unstable in the strict count
    loose_tol: float = LOOSE_TOL  # |mu| > 1 + loose_tol is unstable in the loose count
    real_imag_tol: float = REAL_IMAG_TOL  # |Im mu| <= real_imag_tol is a real multiplier
    zero_memory_tol: float = ZERO_MEMORY_TOL  # min |W'_i| <= this makes the Jacobian undefined

    def __post_init__(self):
        require(_positive(self.strict_tol) and _positive(self.loose_tol) and self.strict_tol <= self.loose_tol,
                "rmsprop_dynamics:period_two:BadTolerances", "need 0 < strict_tol <= loose_tol")
        require(_positive(self.real_imag_tol), "rmsprop_dynamics:period_two:BadTolerances",
                f"real_imag_tol={self.real_imag_tol}")
        require(np.isfinite(self.zero_memory_tol) and self.zero_memory_tol >= 0,
                "rmsprop_dynamics:period_two:BadTolerances", f"zero_memory_tol={self.zero_memory_tol}")


def period_two_nodes(x, a, w=None):
    """The two nodes (X, W) and (-X, W) of the symmetric orbit through X, each of shape (2d,).

    W defaults to |A X| formed with model.maps.matvec; passing w replicates saved tables whose W was
    formed with another matrix product.
    """
    x = np.asarray(x, dtype=float)
    w = np.abs(matvec(a, x)) if w is None else np.asarray(w, dtype=float)
    require(w.shape == x.shape, "rmsprop_dynamics:period_two:BadW", "w must have the shape of x")
    return np.concatenate((x, w)), np.concatenate((-x, w))


def period_two_multipliers(x, h, spec, options=StabilityOptions(), w=None):
    """Floquet multipliers eig(DG(z_odd) DG(z_even)), unordered, per P return, and the matrix product.

    Both are NaN when some new memory coordinate |W'_i| at either node is <= zero_memory_tol.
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
    """Stability counts and type of a multiplier set, as a dict.

    unstable_strict and unstable_loose count |mu| > 1 + tol for the two tolerances; when they differ the
    type is 'undefined'. Otherwise unstable_type is 'none', 'real', 'complex_pair' or 'mixed' from the
    strictly unstable multipliers (real when |Im mu| <= real_imag_tol). status ('undefined',
    'attracting' or 'unstable') is the line style of the published figure.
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
    """Full-map evaluation of one symmetric period-two orbit; residual is the two-step residual."""

    x: np.ndarray = None  # (d,) canonical representative unless canonical=False
    z_even: np.ndarray = None
    z_odd: np.ndarray = None
    c: float = float("nan")
    h: float = float("nan")
    reduced_residual_inf: float = float("nan")
    gradient_residual_inf: float = float("nan")
    one_step_residual: float = float("nan")  # max of ||G(z_even) - z_odd||_inf and ||G(z_odd) - z_even||_inf
    two_step_residual: float = float("nan")  # max of ||G^2(z) - z||_inf over both nodes
    multipliers: np.ndarray = None  # (2d,) complex, unordered, NaN when undefined
    monodromy: np.ndarray = None  # (2d, 2d) DG(z_odd) DG(z_even)
    classification: object = None  # read-only mapping from classify_multipliers
    sign: str = ""  # sign pattern of x
    support: str = ""  # support class of x


def evaluate_orbit(x, h, spec, c=None, options=StabilityOptions(), canonical=True):
    """Residuals, Floquet multipliers and classification of the orbit through X.

    c is used in the reduced residual; None takes spec.epsilon/h, and the continuation passes
    c = 0.5 kappa L.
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
