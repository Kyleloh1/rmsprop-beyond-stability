"""Newton correction of an invariant-circle pair (K1, K2) exchanged by G, at fixed h.

The unknowns are the (M, 6) grids K1, K2 and the rotation omega; the 12 M + 1 equations are
    G(K1) - S_omega K2 = 0,   G(K2) - S_omega K1 = 0,   <K1(theta_0) - v0, eta> = 0,
with S_omega the spectral shift K(theta) -> K(theta + omega). Each component is then invariant under
P = G o G with rotation number rho_P = omega / pi per P return. By default v0 = K1_seed(theta_0) and eta is
the unit seed tangent there. Jacobian rows and columns are ordered node-major, state-minor.

The Newton step is damped: its length starts at 1 and is halved until every memory coordinate W of the
trial pair is positive and the max-norm residual of all 12 M + 1 equations decreases strictly. The omega
column uses the real grid derivative, which drops the Nyquist term for even M; this slows convergence but
does not change the equations solved. The default linear solver factors J^T in place
(``lu_factor(J.T, overwrite_a=True)``, then ``lu_solve(..., trans=1)``), so the peak memory is one
(12M+1)^2 float64 matrix (about 4.8 GB at M = 2048); ``'numpy'`` copies, as the saved runs did for M < 1536.
G and DG are those of model.maps with explicit sums for A X; the saved checkpoints used BLAS for A X, so
corrected circles agree with them to rounding level, not bit for bit.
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
    """Settings of the Newton iteration in ``correct_circle_pair``."""

    tolerance: float = 2e-11  # success when the max-norm residual of all 12M+1 equations is below this
    max_iterations: int = 18  # Newton iterations
    max_halvings: int = 25  # step halvings in the line search
    nodes: object = None  # None keeps the seed grid; an integer first resamples the seed
    linear_solver: str = "lu_inplace"  # 'lu_inplace' (in-place LU of J^T) or 'numpy'
    raise_on_failure: bool = True  # False returns an unconverged result instead

    def __post_init__(self):
        """Check that the settings are in range and the solver name is known."""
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
    """A corrected circle pair and the record of its Newton iteration, from ``correct_circle_pair``.

    ``residual`` is the max-norm of all 12M+1 equations, including the phase equation also when the
    iteration limit is reached (the saved runs omitted it there); ``history`` holds the 'residual' and
    'step_length' of each iteration.
    """

    k1: np.ndarray = None  # (M, 6) corrected grids (read-only)
    k2: np.ndarray = None
    omega: float = None  # corrected rotation (radians); rho_P = omega / pi
    h: float = None  # learning rate of the equations
    nodes: int = None  # M
    iterations: int = None  # Newton steps taken (0 = the seed already met the tolerance)
    initial_residual: float = None  # max-norm residual of the seed
    phase_anchor: np.ndarray = None  # v0 (6,)
    phase_direction: np.ndarray = None  # eta (6,), unit vector
    linear_solver: str = ""  # solver actually used
    failure: str = ""  # '' or the reason Newton stopped early

    def pair(self, label=""):
        """Return the corrected grids, omega and h as a ``CirclePair``, for saving and for other solvers."""
        return CirclePair(self.k1, self.k2, self.omega, self.h, label)

    def summary(self):
        """Return a dict of the scalar results and the history, without the grids, for JSON."""
        return dict(schema=self.schema, nodes=self.nodes, h=self.h, h_hex=float(self.h).hex(),
                    omega=self.omega, rho_P=self.omega / np.pi, iterations=self.iterations,
                    initial_residual=self.initial_residual, residual=self.residual,
                    converged=self.converged, linear_solver=self.linear_solver, failure=self.failure,
                    history=self.history.as_list())


def circle_pair_residual(k1, k2, omega, h, spec):
    """Return the invariance residuals (G(K1) - S_omega K2, G(K2) - S_omega K1) on the grid.

    K1, K2 and the two results have shape (M, 6); omega is the rotation in radians per step of G.
    """
    r1 = rmsprop_step(k1, h, spec) - fourier.spectral_shift(k2, omega)
    r2 = rmsprop_step(k2, h, spec) - fourier.spectral_shift(k1, omega)
    return r1, r2


def _phase_value(k1, anchor, direction):
    """Return the left side of the phase equation, <K1(theta_0) - anchor, direction>."""
    return float(np.dot(k1[0] - anchor, direction))


def circle_pair_jacobian(k1, k2, omega, h, spec, direction):
    """Return the dense (12M+1, 12M+1) Jacobian of the pair and phase equations in (K1, K2, omega).

    State coordinate a at node j has index 6 j + a in K1 and 6 M + 6 j + a in K2; the last column is
    d/domega and the last row the phase equation with direction ``direction`` (6,).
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
    """Solve jac x = rhs and return x; ``solver`` chooses the method.

    'numpy' calls ``np.linalg.solve``, which copies jac. Otherwise jac is overwritten by its LU factors.
    """
    if solver == "numpy":
        return np.linalg.solve(jac, rhs)
    lu = sl.lu_factor(jac.T, overwrite_a=True, check_finite=False)
    return sl.lu_solve(lu, rhs, trans=1, check_finite=False)


def default_phase_condition(k1):
    """Return the default phase equation (v0, eta) of an (M, 6) grid K1.

    v0 = K1(theta_0) is the anchor and eta = K1'(theta_0)/|K1'(theta_0)| the unit tangent there, computed
    by spectral differentiation; both have shape (6,).
    """
    eta = fourier.spectral_derivative(k1)[0]
    return np.array(k1[0], dtype=float), eta / np.linalg.norm(eta)


def correct_circle_pair(k1, k2, omega, h, spec, options=CircleCorrectionOptions(), anchor=None,
                        direction=None):
    """Correct a starting guess to an invariant circle pair (K1, K2, omega) at fixed h by damped Newton steps.

    ``k1`` and ``k2`` are (M, 6) grids and ``omega`` the rotation in radians per step of G; the equations and
    the step rule are at the top of this module. The phase equation uses ``anchor`` and ``direction`` (6,), by
    default those of ``default_phase_condition`` for the (resampled) starting guess. Returns a
    ``CircleCorrectionResult``. If Newton fails and options.raise_on_failure is True, raises
    rmsprop_dynamics:circles:CorrectorFailed.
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
        # the converged case. The saved runs omitted the phase row here.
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
