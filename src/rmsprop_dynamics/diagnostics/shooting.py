"""Multiple-shooting refinement of higher-period orbits (supplement Section SM3.7, Table SM6).

For a proposed period p, all consecutive states z_0, ..., z_{p-1} of a periodic
orbit of the one-step map G (RMSProp) or G_{beta1} (autonomous Adam) are refined
together by Newton's method on the cyclic multiple-shooting equations.

Equations
---------
Residual (supplement label eq:multiple-shooting-residual):

    R_p(z_0, ..., z_{p-1}) = ( G(z_j) - z_{j+1} )_{j=0}^{p-1},   z_p = z_0,
    ||R_p||_inf = max_j max_i | (G(z_j) - z_{j+1})_i |.

Newton step: solve J dz = -R_p, z <- z + dz, where J is the sparse cyclic block
matrix with diagonal blocks DG(z_j) and the blocks -I in block column j+1 (mod p)
of block row j. J is invertible exactly when 1 is not an eigenvalue of the
monodromy matrix DG(z_{p-1}) ... DG(z_0); for an attracting orbit, as here, all
of its eigenvalues lie inside the unit circle.

Proper divisors: for each divisor d < p of p the lag-d separation
S_d = max_j || z_{(j+d) mod p} - z_j ||_inf of the refined cycle is reported;
a cycle of exact period d would have S_d = 0.

Seeds (``forward_seed``): the p consecutive states after ``burn`` steps of G
from the survey start state, computed with the compiled FMA-free kernels
(``kernels.atlases.state_tail``, ``kernels.survey_adam.adam_state_tail``).
Consecutive forward-iterated states satisfy G(z_j) = z_{j+1} exactly, so the
seed residual is the closure error |G(z_{p-1}) - z_0|.

Conventions
-----------
State order (X1,X2,X3,W1,W2,W3) for RMSProp and (X1,X2,X3,M1,M2,M3,W1,W2,W3)
for Adam; the period counts G steps (G_{beta1} steps for Adam); 1-beta and
1-beta2 are evaluated at run time (``model.maps``, ``model.adam``).

Arithmetic
----------
binary64. G and DG are ``model.maps.rmsprop_step``/``rmsprop_jacobian`` and
``model.adam.adam_step``/``adam_jacobian`` (explicit left-to-right A X, no
BLAS); the linear solve is SciPy's SuperLU (``scipy.sparse.linalg.spsolve``),
whose rounding does not enter the reported residual. The residual is evaluated
in the same binary64 arithmetic, so its last digits depend on the operation
order; values near the rounding level (a few 1e-16 for states of size one) are
the expected outcome, not exact digits.

Not claimed
-----------
Floating-point only, no interval enclosure: a small residual and large divisor
separations are numerical evidence of a periodic orbit of the stated period,
not a proof of its existence, period or stability.

Legacy source
-------------
a_current_draft_paper/reports/atlas_sync_2026-10-13_1858_EDT/check_multiple_shooting.py
(the producing script of Table SM6; its seeds were decimal cycles from
investigations that are no longer in the project tree, so seeds are recomputed
here by forward iteration from the survey start).

References
----------
J. Stoer and R. Bulirsch (2002), Introduction to Numerical Analysis, 3rd ed.,
Texts in Applied Mathematics 12, Springer, Chapter 7 (the multiple shooting method),
doi:10.1007/978-0-387-21738-3.
"""

from dataclasses import dataclass

import numpy as np

from ..errors import require
from ..kernels.atlases import state_tail
from ..kernels.survey_adam import adam_state_tail
from ..model.adam import AdamMapSpec, adam_jacobian, adam_step
from ..model.maps import rmsprop_jacobian, rmsprop_step
from ..model.spec import RMSPropMapSpec


@dataclass(frozen=True)
class ShootingOptions:
    """Options of ``refine_cycle``.

    Fields
    ------
    min_iterations   Newton corrections always applied (1: the cycle is always refined)
    max_iterations   bound on the Newton corrections (6)
    tolerance        stop once ||R_p||_inf <= tolerance after min_iterations (2e-15)
    """

    min_iterations: int = 1
    max_iterations: int = 6
    tolerance: float = 2e-15

    def __post_init__(self):
        require(0 <= self.min_iterations <= self.max_iterations and self.max_iterations >= 1,
                "rmsprop_dynamics:shooting:BadIterations", "need 0 <= min_iterations <= max_iterations, max >= 1")
        require(self.tolerance > 0, "rmsprop_dynamics:shooting:BadTolerance", f"tolerance={self.tolerance}")


@dataclass(frozen=True)
class CycleResult:
    """Output of ``refine_cycle``.

    Fields
    ------
    states            (p, n) refined consecutive states z_0..z_{p-1}
    period            p (G steps)
    residual          ||R_p||_inf of the refined cycle
    history           ||R_p||_inf before the first and after every Newton correction
    max_correction    largest |entry| of the total correction (refined - seed)
    divisors          proper divisors d of p
    separations       S_d for each divisor (module docstring)
    """

    states: np.ndarray
    period: int
    residual: float
    history: tuple
    max_correction: float
    divisors: tuple
    separations: tuple


def _map_and_jacobian(states, h, parameter, spec):
    if isinstance(spec, RMSPropMapSpec):
        return rmsprop_step(states, h, spec), rmsprop_jacobian(states, h, spec)
    image = adam_step(states, h, parameter, spec)
    jac, _ = adam_jacobian(states, h, parameter, spec)
    return image, jac


def cycle_residual(states, h, spec, parameter=None):
    """Residual R_p of eq:multiple-shooting-residual for consecutive states.

    Inputs
    ------
    states    : (p, n) float64, z_0..z_{p-1} (n = 6 RMSProp, 9 Adam)
    h         : learning rate
    spec      : RMSPropMapSpec (beta inside) or AdamMapSpec (then ``parameter`` = beta1)
    parameter : beta1 for Adam; ignored for RMSProp

    Outputs
    -------
    (p, n) array with row j equal to G(z_j) - z_{(j+1) mod p}.
    """
    states = np.asarray(states, dtype=np.float64)
    require(states.ndim == 2 and states.shape[0] >= 1, "rmsprop_dynamics:shooting:WrongShape", "states must be (p, n)")
    image = rmsprop_step(states, h, spec) if isinstance(spec, RMSPropMapSpec) else adam_step(states, h, parameter,
                                                                                             spec)
    return image - np.roll(states, -1, axis=0)


def proper_divisors(p):
    """Divisors d of p with 1 <= d < p.

    Inputs
    ------
    p : int >= 1

    Outputs
    -------
    tuple of ints in increasing order.
    """
    p = int(p)
    require(p >= 1, "rmsprop_dynamics:shooting:BadPeriod", f"p={p}")
    return tuple(d for d in range(1, p) if p % d == 0)


def divisor_separations(states):
    """Lag-d separations S_d of a cycle for every proper divisor d of its length.

    Inputs
    ------
    states : (p, n) consecutive cycle states

    Outputs
    -------
    (divisors, separations) as tuples; S_d = max_j || z_{(j+d) mod p} - z_j ||_inf.
    """
    states = np.asarray(states, dtype=np.float64)
    divisors = proper_divisors(states.shape[0])
    return divisors, tuple(float(np.max(np.abs(np.roll(states, -d, axis=0) - states))) for d in divisors)


def forward_seed(a, h, parameter, period, burn, model="rmsprop", epsilon=1e-7, start=None, beta2=0.98):
    """Seed states of a period-``period`` cycle: consecutive states after ``burn`` G steps from the survey start.

    Inputs
    ------
    a         : (3,3) float64 Hessian (A_sym)
    h         : learning rate
    parameter : beta (RMSProp) or beta1 (Adam)
    period    : number of states returned (p)
    burn      : discarded G steps
    model     : 'rmsprop' or 'adam'
    epsilon   : regularizer (1e-7)
    start     : start state (default: X = (0.3,0.4,-0.3), W = (0.2,0.2,0.2), and M = 0 for Adam)
    beta2     : Adam second-moment decay (0.98; 1-beta2 evaluated at run time)

    Outputs
    -------
    (p, n) float64 array: the states after G steps burn+1 .. burn+p.
    """
    require(model in ("rmsprop", "adam"), "rmsprop_dynamics:shooting:BadModel", f"model={model!r}")
    require(int(period) >= 1 and int(burn) >= 0, "rmsprop_dynamics:shooting:BadWindow", "period >= 1, burn >= 0")
    a = np.ascontiguousarray(a, dtype=np.float64)
    if model == "rmsprop":
        z0 = np.array(start if start is not None else (0.3, 0.4, -0.3, 0.2, 0.2, 0.2), dtype=np.float64)
        out = np.empty((int(period), 6))
        status = state_tail(a, float(h), float(parameter), float(epsilon), z0, int(burn) + int(period), out)
        require(status == 0, "rmsprop_dynamics:shooting:NonFiniteSeed", "the seed orbit is not finite")
        return out
    z0 = np.array(start if start is not None else (0.3, 0.4, -0.3, 0.0, 0.0, 0.0, 0.2, 0.2, 0.2), dtype=np.float64)
    out = np.empty((int(period), 9))
    adam_state_tail(z0, float(parameter), float(h), a, float(beta2), 1.0 - float(beta2), float(epsilon), 1e-300,
                    int(burn) + int(period), out)
    require(np.isfinite(out).all(), "rmsprop_dynamics:shooting:NonFiniteSeed", "the seed orbit is not finite")
    return out


def refine_cycle(seed, h, spec, parameter=None, options=ShootingOptions()):
    """Refine a period-p cycle by Newton's method on the multiple-shooting equations.

    Inputs
    ------
    seed      : (p, n) float64 approximate consecutive cycle states
    h         : learning rate
    spec      : RMSPropMapSpec (beta inside) or AdamMapSpec
    parameter : beta1 for Adam; ignored for RMSProp
    options   : ShootingOptions

    Outputs
    -------
    CycleResult. Raises rmsprop_dynamics:shooting:SingularJacobian when the linear
    solve does not return a finite correction.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    require(isinstance(spec, (RMSPropMapSpec, AdamMapSpec)), "rmsprop_dynamics:shooting:BadSpec",
            "spec must be RMSPropMapSpec or AdamMapSpec")
    require(isinstance(spec, RMSPropMapSpec) or parameter is not None, "rmsprop_dynamics:shooting:NoBeta1",
            "Adam needs beta1 as parameter")
    seed = np.array(seed, dtype=np.float64, copy=True)
    p, n = seed.shape
    states = seed.copy()
    nxt = (np.arange(p) + 1) % p
    block = np.arange(n)
    rows_d = (np.arange(p)[:, None, None] * n + block[None, :, None]).repeat(n, axis=2).ravel()
    cols_d = (np.arange(p)[:, None, None] * n + block[None, None, :]).repeat(n, axis=1).ravel()
    rows_i = (np.arange(p)[:, None] * n + block[None, :]).ravel()
    cols_i = (nxt[:, None] * n + block[None, :]).ravel()
    image, jac = _map_and_jacobian(states, h, parameter, spec)
    residual = image - states[nxt]
    history = [float(np.max(np.abs(residual)))]
    for iteration in range(options.max_iterations):
        if iteration >= options.min_iterations and history[-1] <= options.tolerance:
            break
        matrix = coo_matrix((np.r_[jac.ravel(), -np.ones(p * n)], (np.r_[rows_d, rows_i], np.r_[cols_d, cols_i])),
                            shape=(p * n, p * n)).tocsc()
        correction = spsolve(matrix, -residual.ravel())
        require(np.all(np.isfinite(correction)), "rmsprop_dynamics:shooting:SingularJacobian",
                "the multiple-shooting Jacobian solve failed")
        states = states + correction.reshape(p, n)
        image, jac = _map_and_jacobian(states, h, parameter, spec)
        residual = image - states[nxt]
        history.append(float(np.max(np.abs(residual))))
    divisors, separations = divisor_separations(states)
    return CycleResult(states=states, period=p, residual=history[-1], history=tuple(history),
                       max_correction=float(np.max(np.abs(states - seed))), divisors=divisors,
                       separations=separations)
