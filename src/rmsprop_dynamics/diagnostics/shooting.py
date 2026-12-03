"""Multiple-shooting refinement of higher-period orbits (Section SM3.7, Table SM6).

For a proposed period p, the consecutive states z_0, ..., z_{p-1} of a cycle of G (RMSProp) or
G_beta1 (autonomous Adam) are refined together by Newton's method on the cyclic residual
R_p = (G(z_j) - z_{j+1})_{j=0}^{p-1}, z_p = z_0. The Jacobian is the sparse cyclic block matrix
with blocks DG(z_j) on the diagonal and -I in block column j+1 (mod p) of block row j; it is
invertible exactly when 1 is not an eigenvalue of the monodromy DG(z_{p-1}) ... DG(z_0). For each
proper divisor d of p the separation S_d = max_j ||z_{(j+d) mod p} - z_j||_inf is reported, which
vanishes for a cycle of exact period d.

Seeds are p consecutive forward states of the compiled FMA-free kernels, so the interior terms of the residual
are at rounding level and its main term is the closure error |G(z_{p-1}) - z_0|. State order (X, W) for
RMSProp and (X, M, W) for Adam; the period counts G steps. The residual is evaluated in binary64 with
model.maps and model.adam, so values of a few 1e-16 are the expected outcome rather than exact digits.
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
    """Settings of the Newton iteration of ``refine_cycle``."""

    min_iterations: int = 1  # Newton corrections always applied
    max_iterations: int = 6
    tolerance: float = 2e-15  # stop once ||R_p||_inf <= tolerance after min_iterations

    def __post_init__(self):
        """Check the iteration counts and the tolerance."""
        require(0 <= self.min_iterations <= self.max_iterations and self.max_iterations >= 1,
                "rmsprop_dynamics:shooting:BadIterations", "need 0 <= min_iterations <= max_iterations, max >= 1")
        require(self.tolerance > 0, "rmsprop_dynamics:shooting:BadTolerance", f"tolerance={self.tolerance}")


@dataclass(frozen=True)
class CycleResult:
    """A periodic orbit refined by ``refine_cycle``, with its residual and the test of its exact period."""


    states: np.ndarray  # (p, n) refined consecutive states
    period: int  # p, in G steps
    residual: float  # ||R_p||_inf of the refined cycle
    history: tuple  # ||R_p||_inf before the first and after every Newton correction
    max_correction: float  # largest |entry| of refined - seed
    divisors: tuple  # proper divisors d of p
    separations: tuple  # S_d for each divisor


def _map_and_jacobian(states, h, parameter, spec):
    """Return the images (p, n) and Jacobians (p, n, n) of one map step at p states.

    The type of ``spec`` selects G or G_beta1; ``parameter`` is beta1 and is not used for RMSProp.
    """
    if isinstance(spec, RMSPropMapSpec):
        return rmsprop_step(states, h, spec), rmsprop_jacobian(states, h, spec)
    image = adam_step(states, h, parameter, spec)
    jac, _ = adam_jacobian(states, h, parameter, spec)
    return image, jac


def proper_divisors(p):
    """Return the divisors d of p with 1 <= d < p, in increasing order."""
    p = int(p)
    require(p >= 1, "rmsprop_dynamics:shooting:BadPeriod", f"p={p}")
    return tuple(d for d in range(1, p) if p % d == 0)


def divisor_separations(states):
    """Return the proper divisors d of p and S_d = max_j ||z_{(j+d) mod p} - z_j||_inf of a (p, n) cycle.

    S_d = 0 would mean that the cycle has period d.
    """
    states = np.asarray(states, dtype=np.float64)
    divisors = proper_divisors(states.shape[0])
    return divisors, tuple(float(np.max(np.abs(np.roll(states, -d, axis=0) - states))) for d in divisors)


def forward_seed(a, h, parameter, period, burn, model="rmsprop", epsilon=1e-7, start=None, beta2=0.98):
    """Return ``period`` consecutive states of an orbit, after steps burn+1 .. burn+period, as a (period, n) array.

    The steps are of G for model 'rmsprop' (n = 6) and of G_beta1 for 'adam' (n = 9). The default start is
    X = (0.3, 0.4, -0.3), W = (0.2, 0.2, 0.2), and M = 0 for Adam; parameter is beta (RMSProp) or beta1
    (Adam), and 1-beta2 is evaluated at run time.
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
    """Refine a (p, n) array of approximate cycle states by Newton's method on the multiple-shooting equations.

    Returns a ``CycleResult``. parameter is beta1 for Adam and ignored for RMSProp. Each correction solves
    the sparse linear system of the module docstring. Raises ``RmspropError`` with the id SingularJacobian
    when the solve does not return a finite correction.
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
