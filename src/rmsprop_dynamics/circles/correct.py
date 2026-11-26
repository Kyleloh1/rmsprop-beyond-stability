"""Newton correction of an invariant-circle pair (K1, K2) exchanged by G.

Equations
---------
Unknowns: the grid values K1, K2 (each (M, 6) on theta_j = 2 pi j / M) and
the rotation omega. With S_omega the spectral shift (S_omega K)(theta) =
K(theta + omega), the 12 M + 1 equations are

    R1 = G(K1) - S_omega K2 = 0                      (6 M equations)
    R2 = G(K2) - S_omega K1 = 0                      (6 M equations)
    phi = < K1(theta_0) - v0 , eta > = 0             (phase condition)

where v0 and eta (a unit vector) fix the phase of the parametrization. By
default (legacy ``AF.correct``) v0 = K1_seed(theta_0) and
eta = dK1_seed/dtheta(theta_0) / |dK1_seed/dtheta(theta_0)|.

Newton's method with the dense Jacobian

    [ DG(K1)       -S_omega      -dS_omega K2/domega ]
    [ -S_omega      DG(K2)       -dS_omega K1/domega ]
    [ eta^T e_0     0             0                  ]

(S_omega acts on each state column; rows ordered theta-major, state-minor)
and a damped update: the step length starts at 1 and is halved (at most
``max_halvings`` times) until every memory coordinate W of the trial pair is
positive AND the max-norm residual of the trial pair (including the phase
equation) is strictly lower than the current one. The iteration stops with
success when the max-norm residual of all 12 M + 1 equations is below
``tolerance`` (legacy: 2e-11, 18 iterations).

The omega column is -S_omega applied to the real grid derivative dK/dtheta.
For even M this drops the imaginary Nyquist term, so the column is inexact
there. The legacy code has the same column; it affects the Newton
convergence rate only, never the equations that are solved.

Linear algebra
--------------
The dense system is solved by an in-place LU of J^T
(``scipy.linalg.lu_factor(J.T, overwrite_a=True)`` followed by
``lu_solve(..., trans=1)``), as in the legacy
``factual_disputes_2026-09-26/doubling/code/dbl_common.correct``. J^T is a
Fortran-ordered view of the C-ordered J, so LAPACK factors it without a copy
and the peak memory is one (12M+1)^2 float64 matrix (about 4.8 GB at
M = 2048). ``linear_solver='numpy'`` uses ``numpy.linalg.solve`` (a copy) as
in the legacy ``high_h_src/circle.correct`` for M < 1536.

Conventions
-----------
* State order X1, X2, X3, W1, W2, W3; code name F == paper name G; P = G o G.
* The pair satisfies G(K1(t)) = K2(t + omega), G(K2(t)) = K1(t + omega);
  rho_P = omega / pi per P return.
* Grid coefficients in NumPy FFT order (see circles.fourier).

Arithmetic
----------
binary64. G and DG are ``model.maps.rmsprop_step`` / ``rmsprop_jacobian``
(explicit left-to-right sums for A X). The legacy code evaluated A X through
BLAS (``X @ A.T``), so corrected circles agree with legacy checkpoints to
rounding level, not bit for bit. Dense LU through the platform LAPACK.

Not claimed
-----------
Floating-point Newton iteration only. A small residual is not an interval
enclosure of an invariant circle; no existence, uniqueness or normal
hyperbolicity statement is made.

Legacy source
-------------
RMSProp-Dynamics/investigations/learning_rate_bifurcation_timeline_2026-08-14/
code/common/high_h_src/circle.py (residual, jacobian_full, correct),
empirical_stages_A_F_2026-09-05/code/common.py (correct: phase anchor, tol,
iterations, optional resample) and
factual_disputes_2026-09-26/doubling/code/dbl_common.py (in-place LU).
"""

from dataclasses import dataclass

import numpy as np
import scipy.linalg as sl

from ..errors import require
from ..io.checkpoints import CirclePair
from ..model.maps import rmsprop_jacobian, rmsprop_step
from ..model.spec import RMSPropMapSpec
from ..results import History, ResultBase, freeze
from . import fourier


@dataclass(frozen=True)
class CircleCorrectionOptions:
    """Options of ``correct_circle_pair`` (defaults = legacy AF.correct).

    Fields
    ------
    tolerance         success when the max-norm residual of all 12M+1
                      equations is below this value (2e-11)
    max_iterations    Newton iterations (18)
    max_halvings      step halvings in the damped line search (25)
    nodes             None keeps the seed grid; an integer first resamples
                      the seed to this many nodes with scipy.signal.resample
                      (legacy ``AF.correct(..., n=...)``)
    linear_solver     'lu_inplace' (in-place LU of J^T, default) or 'numpy'
    raise_on_failure  raise rmsprop_dynamics:circles:CorrectorFailed when Newton
                      does not converge (legacy AF.correct raises); False
                      returns the unconverged result with converged=False
    """

    tolerance: float = 2e-11
    max_iterations: int = 18
    max_halvings: int = 25
    nodes: object = None
    linear_solver: str = "lu_inplace"
    raise_on_failure: bool = True

    def __post_init__(self):
        require(self.tolerance > 0, "rmsprop_dynamics:circles:BadTolerance", f"tolerance={self.tolerance}")
        require(int(self.max_iterations) >= 1, "rmsprop_dynamics:circles:BadIterations",
                f"max_iterations={self.max_iterations}")
        require(int(self.max_halvings) >= 1, "rmsprop_dynamics:circles:BadHalvings",
                f"max_halvings={self.max_halvings}")
        require(self.nodes is None or int(self.nodes) >= 3, "rmsprop_dynamics:circles:BadGrid",
                f"nodes={self.nodes}")
        require(self.linear_solver in ("lu_inplace", "numpy"), "rmsprop_dynamics:circles:BadSolver",
                f"linear_solver={self.linear_solver!r}")


@dataclass(frozen=True)
class CircleCorrectionResult(ResultBase):
    """Output of ``correct_circle_pair`` (schema 'rmsprop-circle-correction-v1').

    Fields (besides ResultBase)
    ------
    k1, k2            (M,6) corrected grid values (read-only)
    omega             corrected rotation (radians; rho_P = omega/pi)
    h                 learning rate of the equations
    nodes             M
    iterations        Newton steps taken (0 = the seed already met the tolerance)
    initial_residual  max-norm residual of the seed (all 12M+1 equations)
    residual          final max-norm residual of all 12M+1 equations
                      (ResultBase field; on the iteration-cap path the legacy
                      code omitted the phase row, here it is included)
    converged         True when residual < tolerance
    phase_anchor      v0 (6,)
    phase_direction   eta (6,), unit vector
    linear_solver     solver actually used
    failure           '' or the reason Newton stopped early
    history           per-iteration 'residual' and 'step_length' entries
    """

    k1: np.ndarray = None
    k2: np.ndarray = None
    omega: float = None
    h: float = None
    nodes: int = None
    iterations: int = None
    initial_residual: float = None
    phase_anchor: np.ndarray = None
    phase_direction: np.ndarray = None
    linear_solver: str = ""
    failure: str = ""

    def pair(self, label=""):
        """The corrected pair as a ``CirclePair``."""
        return CirclePair(self.k1, self.k2, self.omega, self.h, label)

    def summary(self):
        """JSON-friendly summary (no arrays)."""
        return dict(schema=self.schema, nodes=self.nodes, h=self.h, h_hex=float(self.h).hex(),
                    omega=self.omega, rho_P=self.omega / np.pi, iterations=self.iterations,
                    initial_residual=self.initial_residual, residual=self.residual,
                    converged=self.converged, linear_solver=self.linear_solver, failure=self.failure,
                    history=self.history.as_list())


def circle_pair_residual(k1, k2, omega, h, spec):
    """Invariance residuals of a circle pair.

    Equations
    ---------
    R1 = G(K1) - S_omega K2,  R2 = G(K2) - S_omega K1   (spectral shift)

    Inputs
    ------
    k1, k2 : (M,6) grid values on theta_j = 2 pi j / M
    omega  : rotation (radians)
    h      : learning rate
    spec   : RMSPropMapSpec

    Outputs
    -------
    (R1, R2), each (M,6).

    Legacy source: high_h_src/circle.py:residual.
    """
    r1 = rmsprop_step(k1, h, spec) - fourier.spectral_shift(k2, omega)
    r2 = rmsprop_step(k2, h, spec) - fourier.spectral_shift(k1, omega)
    return r1, r2


def _phase_value(k1, anchor, direction):
    return float(np.dot(k1[0] - anchor, direction))


def circle_pair_jacobian(k1, k2, omega, h, spec, direction):
    """Dense Jacobian of (R1, R2, phi) with respect to (K1, K2, omega).

    Inputs
    ------
    k1, k2, omega, h, spec : as in ``circle_pair_residual``
    direction : (6,) phase direction eta

    Outputs
    -------
    (12M+1, 12M+1) C-ordered float64 array. Row/column index of state
    coordinate a at node j of K1 is 6 j + a, of K2 is 6M + 6 j + a; the last
    column is d/domega and the last row the phase condition.

    Legacy source: high_h_src/circle.py:jacobian_full (same layout).
    """
    m = k1.shape[0]
    n = 12 * m
    jac = np.zeros((n + 1, n + 1))
    shift = fourier.shift_matrix(m, omega)
    d1 = rmsprop_jacobian(k1, h, spec)
    d2 = rmsprop_jacobian(k2, h, spec)
    nodes = np.arange(m) * 6
    for a in range(6):
        for b in range(6):
            jac[nodes + a, nodes + b] = d1[:, a, b]
            jac[6 * m + nodes + a, 6 * m + nodes + b] = d2[:, a, b]
    for a in range(6):
        rows = nodes + a
        jac[np.ix_(rows, 6 * m + nodes + a)] -= shift
        rows2 = 6 * m + nodes + a
        jac[np.ix_(rows2, nodes + a)] -= shift
    jac[:6 * m, n] = -fourier.spectral_shift(fourier.spectral_derivative(k2), omega).ravel()
    jac[6 * m:n, n] = -fourier.spectral_shift(fourier.spectral_derivative(k1), omega).ravel()
    jac[n, np.arange(6)] = direction
    return jac


def _solve(jac, rhs, solver):
    if solver == "numpy":
        return np.linalg.solve(jac, rhs)
    lu = sl.lu_factor(jac.T, overwrite_a=True, check_finite=False)
    return sl.lu_solve(lu, rhs, trans=1, check_finite=False)


def default_phase_condition(k1):
    """Legacy phase anchor of the corrector.

    Inputs
    ------
    k1 : (M,6) grid values of the seed component K1

    Outputs
    -------
    (v0, eta): v0 = K1(theta_0) (6,) and eta = K1'(theta_0)/|K1'(theta_0)| (6,),
    with the spectral derivative of ``fourier.spectral_derivative``.
    """
    eta = fourier.spectral_derivative(k1)[0]
    return np.array(k1[0], dtype=float), eta / np.linalg.norm(eta)


def correct_circle_pair(k1, k2, omega, h, spec, options=CircleCorrectionOptions(), anchor=None,
                        direction=None):
    """Damped Newton correction of a circle pair at fixed h (module docstring).

    Inputs
    ------
    k1, k2    : (M,6) seed grid values on theta_j = 2 pi j / M
    omega     : seed rotation (radians)
    h         : learning rate (fixed)
    spec      : RMSPropMapSpec (placement 'outside')
    options   : CircleCorrectionOptions
    anchor    : (6,) phase anchor v0, or None for the legacy K1(theta_0)
    direction : (6,) phase direction eta, or None for the legacy unit tangent
                of the (resampled) seed at theta_0

    Outputs
    -------
    CircleCorrectionResult. Raises rmsprop_dynamics:circles:CorrectorFailed when
    Newton fails and options.raise_on_failure is True.

    Conventions, arithmetic, not claimed: see module docstring.
    Legacy source: empirical_stages_A_F_2026-09-05/code/common.py:correct ->
    high_h_src/circle.py:correct (with dbl_common in-place LU).
    """
    require(isinstance(spec, RMSPropMapSpec) and spec.placement == "outside",
            "rmsprop_dynamics:circles:BadSpec", "spec must be an epsilon-outside RMSPropMapSpec")
    k1 = np.array(k1, dtype=float, copy=True)
    k2 = np.array(k2, dtype=float, copy=True)
    require(k1.ndim == 2 and k1.shape[1] == 6 and k1.shape == k2.shape, "rmsprop_dynamics:circles:WrongShape",
            f"K1 {k1.shape} and K2 {k2.shape} must both be (M,6)")
    require(h > 0 and np.isfinite(omega), "rmsprop_dynamics:circles:BadParameters", f"h={h}, omega={omega}")
    if options.nodes is not None and int(options.nodes) != k1.shape[0]:
        k1 = fourier.resample(k1, int(options.nodes))
        k2 = fourier.resample(k2, int(options.nodes))
    default_anchor, default_direction = default_phase_condition(k1)
    anchor = default_anchor if anchor is None else np.asarray(anchor, dtype=float)
    direction = default_direction if direction is None else np.asarray(direction, dtype=float)
    require(anchor.shape == (6,) and direction.shape == (6,), "rmsprop_dynamics:circles:BadPhaseCondition",
            "anchor and direction must have shape (6,)")
    m = k1.shape[0]
    omega = float(omega)
    history = History()
    initial = None
    failure = ""
    converged = False
    iterations = int(options.max_iterations)
    residual = None
    for it in range(int(options.max_iterations)):
        r1, r2 = circle_pair_residual(k1, k2, omega, h, spec)
        phase = _phase_value(k1, anchor, direction)
        rhs = np.concatenate((r1.ravel(), r2.ravel(), [phase]))
        rn = float(np.max(np.abs(rhs)))
        if initial is None:
            initial = rn
        history = history.append(it, "residual", rn)
        if rn < options.tolerance:
            converged, iterations, residual = True, it, rn
            break
        jac = circle_pair_jacobian(k1, k2, omega, h, spec, direction)
        try:
            du = _solve(jac, -rhs, options.linear_solver)
        except (np.linalg.LinAlgError, ValueError) as error:
            failure, iterations, residual = f"linear solve failed: {error}", it, rn
            break
        finally:
            del jac
        if not np.all(np.isfinite(du)):
            failure, iterations, residual = "non-finite Newton step", it, rn
            break
        u = np.concatenate((k1.ravel(), k2.ravel(), [omega]))
        lam = 1.0
        accepted = False
        for _ in range(int(options.max_halvings)):
            trial = u + lam * du
            t1 = trial[:6 * m].reshape(m, 6)
            t2 = trial[6 * m:12 * m].reshape(m, 6)
            tw = float(trial[-1])
            if np.all(t1[:, 3:] > 0) and np.all(t2[:, 3:] > 0):
                s1, s2 = circle_pair_residual(t1, t2, tw, h, spec)
                ts = _phase_value(t1, anchor, direction)
                nt = max(np.max(np.abs(s1)), np.max(np.abs(s2)), abs(ts))
                if nt < rn:
                    accepted = True
                    break
            lam *= 0.5
        if not accepted:
            failure, iterations, residual = "line search found no decrease", it, rn
            break
        history = history.append(it, "step_length", lam)
        k1, k2, omega = t1.copy(), t2.copy(), tw
    else:
        # Iteration cap: judge the full system (invariance and phase rows), as in
        # the converged case. The legacy corrector omitted the phase row here.
        r1, r2 = circle_pair_residual(k1, k2, omega, h, spec)
        phase = _phase_value(k1, anchor, direction)
        residual = float(np.max([np.max(np.abs(r1)), np.max(np.abs(r2)), abs(phase)]))
        converged = residual < options.tolerance
        history = history.append(iterations, "residual", residual, "final (all 12M+1 equations)")
        if not converged:
            failure = "iteration cap reached"
    if not converged and options.raise_on_failure:
        require(False, "rmsprop_dynamics:circles:CorrectorFailed",
                f"corrector failed h={h} nodes={m} residual={residual} iterations={iterations}: {failure}")
    return CircleCorrectionResult(
        schema="rmsprop-circle-correction-v1", converged=bool(converged), residual=float(residual),
        history=history, k1=freeze(k1), k2=freeze(k2), omega=float(omega), h=float(h), nodes=m,
        iterations=int(iterations), initial_residual=float(initial), phase_anchor=freeze(anchor),
        phase_direction=freeze(direction), linear_solver=options.linear_solver, failure=failure)
