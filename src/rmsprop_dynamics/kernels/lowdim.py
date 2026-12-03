"""Low-dimensional (d = 1, 2) RMSProp kernels of Figure 11: rho sweeps, the portrait and the period-two orbit.

State (X_1..X_d, W_1..W_d); FTLEs are per G step. The step with tangent is
``kernels.orientation.tangent_step`` with c = eps/h passed directly and q = 1.0 - beta evaluated at
run time; its state part equals ``model.maps.rmsprop_step``. Arithmetic is FMA-free binary64 and keeps
subnormals (the sweep of Figure 11 has subnormal X_1 near rho = 0.2).

The sweep uses h = rho h_* with the literal h_* = 2.5e-7 and rho_k = 0.2 + (29.8 k)/(n-1), n = 2259.
The d = 2 portrait uses c = 1e-7/3.75e-6 = C_D2_PORTRAIT and the period-two orbit c = 1/37.5 =
C_PERIOD2; these two binary64 values differ by one ulp. Start states, with b = (0.3, 0.4) and w_0 = 0.2:

    d = 1:  X_0 = (c b_0)/A_00,  W_0 = c w_0
    d = 2:  det = A_00 A_11 - A_01 A_10,  X_0 = (c ((A_11 b_0) - (A_01 b_1)))/det,
            X_1 = (c (((-A_10) b_0) + (A_00 b_1)))/det,  W_i = c w_0

These kernels reproduce the sweeps behind Figure 11 bit for bit. The period-two orbit behind the
figure was computed with fused multiply-adds, so it is checked to a tolerance on its converged nodes.
"""

import math
from dataclasses import dataclass

import numpy as np

from ..constants import EPSILON
from ..errors import require
from ..model.maps import rmsprop_return_jacobian
from ..model.spec import RMSPropMapSpec
from ..numerics import fp_flags_silenced, require_finite
from ..results import ResultBase, freeze
from ._jit import jit, jit_parallel, numba_threads, prange
from .orientation import MEMORY_FLOOR, STATUS_FINITE, STATUS_NONFINITE, tangent_step


def _state_order(d):
    """Return the coordinate names ('X1', ..., 'Xd', 'W1', ..., 'Wd') for dimension d."""
    return tuple(f"X{i + 1}" for i in range(d)) + tuple(f"W{i + 1}" for i in range(d))


def _one_minus_beta(beta, one_minus_beta):
    """Return the double-precision value used for 1-beta: ``one_minus_beta``, or 1.0 - beta if that is None.

    A value further than 1e-12 from 1 - beta raises ``RmspropError``.
    """
    q = 1.0 - float(beta) if one_minus_beta is None else float(one_minus_beta)
    require(abs(q - (1.0 - float(beta))) <= 1e-12, "rmsprop_dynamics:lowdim:BadOneMinusBeta",
            f"one_minus_beta={q!r} is not a binary64 value of 1-beta")
    return q


def lowdim_initial(a, h, epsilon=EPSILON, x_rhs=(0.3, 0.4), w_start=0.2):
    """Return the start state (2d,) = (c A^{-1} b, c w_0) of Figure 11.

    ``a`` is the 1x1 or 2x2 Hessian, c = epsilon/h, b = x_rhs and w_0 = w_start. The operation order is
    that of the module docstring.
    """
    a = np.asarray(a, dtype=np.float64)
    n = a.shape[0]
    require(n in (1, 2) and a.shape == (n, n), "rmsprop_dynamics:lowdim:WrongShape", "a must be 1x1 or 2x2")
    require(h > 0 and epsilon > 0, "rmsprop_dynamics:lowdim:BadRate", f"h={h}, epsilon={epsilon}")
    c = epsilon / h
    z = np.zeros(2 * n)
    if n == 1:
        z[0] = c * x_rhs[0] / a[0, 0]
    else:
        det = a[0, 0] * a[1, 1] - a[0, 1] * a[1, 0]
        z[0] = c * (a[1, 1] * x_rhs[0] - a[0, 1] * x_rhs[1]) / det
        z[1] = c * (-a[1, 0] * x_rhs[0] + a[0, 0] * x_rhs[1]) / det
    for i in range(n):
        z[i + n] = c * w_start
    return z


@jit
def lowdim_sample(a, z0, t0, beta, q, c, floor, steps, measure, cloud_length, cloud):
    """Run one sample of the sweep and return its leading exponent per G step.

    The state and the tangent start at ``z0`` and ``t0`` (2d,), and c = eps/h. The exponent is the mean log
    growth over the final ``measure`` of ``steps`` steps; ``cloud`` (cloud_length,) receives X_1 after
    each of the final steps.
    """
    dim = z0.shape[0]
    z = z0.copy()
    t = t0.copy()
    zn = np.empty(dim)
    tn = np.empty(dim)
    s = 0.0
    first_measure = steps - measure
    first_cloud = steps - cloud_length
    for j in range(steps):
        growth = tangent_step(z, t, a, beta, q, c, floor, zn, tn)
        if j >= first_measure:
            s += growth
        if j >= first_cloud:
            cloud[j - first_cloud] = z[0]
    return s / float(measure)


@jit_parallel
def _sweep_all(a, starts, t0, beta, q, cs, floor, steps, measure, cloud_length, lle, clouds):
    """Run ``lowdim_sample`` for n values of c = eps/h in parallel; lle[k] and clouds[k] hold sample k.

    ``starts`` is (n, 2d), ``cs`` and ``lle`` are (n,), and ``clouds`` is (n, cloud_length).
    """
    for k in prange(starts.shape[0]):
        lle[k] = lowdim_sample(a, starts[k], t0, beta, q, cs[k], floor, steps, measure, cloud_length, clouds[k])


@jit
def lowdim_orbit(a, z0, t0, beta, q, c, floor, steps, record_from, states, growth):
    """Run ``steps`` G steps with a normalized tangent and record the states and the logs of the tangent growth.

    Row r of ``states`` (steps - record_from, 2d) and entry r of ``growth`` (steps - record_from,) are the
    state and the log growth factor of step record_from + r + 1.
    """
    dim = z0.shape[0]
    z = z0.copy()
    t = t0.copy()
    zn = np.empty(dim)
    tn = np.empty(dim)
    for k in range(steps):
        lg = tangent_step(z, t, a, beta, q, c, floor, zn, tn)
        if k >= record_from:
            for j in range(dim):
                states[k - record_from, j] = z[j]
            growth[k - record_from] = lg


@dataclass(frozen=True)
class RhoSweepOptions:
    """Grid, run lengths and start data of ``rho_sweep``.

    The grid is that of Figure 11. The run lengths are short settings for tests; Figure 11 uses 10,505,000
    G steps per sample with the FTLE over the last 10^7 (Section SM3.4), passed by fig11_d2_coexistence.
    """

    count: int = 2259  # number of rho values n
    rho_start: float = 0.2
    rho_span: float = 29.8  # rho_k = rho_start + (rho_span k)/(n-1)
    h_star: float = 2.5e-7  # h = rho h_star; the literal 2.5e-7 is 2 eps/0.8
    epsilon: float = EPSILON
    steps: int = 525_000  # G steps per sample
    measure: int = 20_000  # final steps averaged for the FTLE
    cloud: int = 160  # final X_1 values kept
    x_rhs: tuple = (0.3, 0.4)  # b in the start X = (eps/h) A^{-1} b
    w_start: float = 0.2  # memory start w_0, scaled by eps/h
    one_minus_beta: object = None  # binary64 1-beta; None means 1.0 - beta at run time
    memory_floor: float = MEMORY_FLOOR  # lower bound of W' in the tangent division

    def __post_init__(self):
        """Check that the sample count, the run lengths and the constants are valid."""
        require(self.count >= 2, "rmsprop_dynamics:lowdim:BadCount", f"count={self.count}")
        require(1 <= self.measure <= self.steps and 1 <= self.cloud <= self.steps, "rmsprop_dynamics:lowdim:BadLengths",
                "measure and cloud must lie in [1, steps]")
        require(self.h_star > 0 and self.epsilon > 0 and self.memory_floor > 0, "rmsprop_dynamics:lowdim:BadParameters",
                "h_star, epsilon and memory_floor must be positive")

    def rho(self):
        """Return the (count,) values rho_start + (rho_span k)/(count-1), in this operation order."""
        return np.array([self.rho_start + self.rho_span * k / (self.count - 1) for k in range(self.count)])


@dataclass(frozen=True)
class RhoSweepResult(ResultBase):
    """The result of ``rho_sweep``: the leading exponent and the final X_1 values at each rho = h/h_*."""

    rho: np.ndarray = None
    h: np.ndarray = None  # (n,) learning rates; rho holds h/h_star
    lle: np.ndarray = None  # (n,) leading FTLE per G step over the final ``measure`` steps
    cloud: np.ndarray = None  # (n, cloud) final X_1 values
    status: np.ndarray = None  # (n,) 0 finite, 2 non-finite (memory reaching exact zero gives a NaN FTLE)
    time_unit: str = "G step"


def rho_sweep(a, beta, options=RhoSweepOptions(), threads=0):
    """Compute the leading exponent and the final X_1 values of G for a range of rho = h/h_*, d = 1 or 2.

    Figure 11(a) uses d = 2. ``a`` is A_2 of ``model.matrices.a2_matrix`` or [[0.8]]; beta is 0.5 for
    d = 2 and 0.98 for d = 1. Each rho gets an independent run from ``lowdim_initial``; returns a
    ``RhoSweepResult``. With the lengths passed by fig11_d2_coexistence the arrays equal those behind
    Figure 11 bit for bit; an FTLE is NaN where memory underflow prevents an estimate.
    """
    a = np.ascontiguousarray(a, dtype=np.float64)
    n = a.shape[0]
    require(n in (1, 2) and a.shape == (n, n), "rmsprop_dynamics:lowdim:WrongShape", "a must be 1x1 or 2x2")
    q = _one_minus_beta(beta, options.one_minus_beta)
    rho = options.rho()
    h = rho * options.h_star
    starts = np.array([lowdim_initial(a, hk, options.epsilon, options.x_rhs, options.w_start) for hk in h])
    cs = options.epsilon / h
    t0 = np.full(2 * n, 1.0 / math.sqrt(2.0 * n))
    lle = np.zeros(options.count)
    clouds = np.zeros((options.count, options.cloud))
    with numba_threads(threads):
        _sweep_all(a, starts, t0, float(beta), q, cs, options.memory_floor, options.steps, options.measure,
                   options.cloud, lle, clouds)
    finite = np.isfinite(lle) & np.all(np.isfinite(clouds), axis=1)
    status = np.where(finite, STATUS_FINITE, STATUS_NONFINITE).astype(np.int64)
    return RhoSweepResult(schema="rmsprop-rho-sweep-v1", state_order=_state_order(n), rho=freeze(rho), h=freeze(h),
                          lle=freeze(lle), cloud=freeze(clouds), status=freeze(status, dtype=None))


@dataclass(frozen=True)
class OrbitRecord(ResultBase):
    """A segment of an orbit of G with its tangent growth, as recorded by ``record_orbit``."""

    step: np.ndarray = None  # (r,) one-based G-step numbers of the recorded states
    states: np.ndarray = None  # (r, 2d) states after those steps
    log_growth: np.ndarray = None  # (r,) tangent log growth of those steps
    time_unit: str = "G step"


def record_orbit(a, z0, beta, c, steps, record_from, tangent_value=0.5, one_minus_beta=None,
                 floor=MEMORY_FLOOR):
    """Run an orbit of G with a tangent and return its steps record_from+1..steps as an ``OrbitRecord``.

    The orbit starts at ``z0`` (2d,). ``c`` is the eps/h of the denominator (C_D2_PORTRAIT or C_PERIOD2 in
    Figure 11) and every tangent entry starts at ``tangent_value``. Raises
    rmsprop_dynamics:lowdim:NonFinite on a non-finite state or growth.
    """
    a = np.ascontiguousarray(a, dtype=np.float64)
    require(a.ndim == 2 and a.shape[0] == a.shape[1], "rmsprop_dynamics:lowdim:WrongShape", "a must be square")
    z0 = np.ascontiguousarray(z0, dtype=np.float64)
    d = a.shape[0]
    require(z0.shape == (2 * d,), "rmsprop_dynamics:lowdim:WrongShape", "z0 must have 2d entries")
    require(0 <= record_from < steps, "rmsprop_dynamics:lowdim:BadLengths", "need 0 <= record_from < steps")
    q = _one_minus_beta(beta, one_minus_beta)
    states = np.zeros((steps - record_from, 2 * d))
    growth = np.zeros(steps - record_from)
    lowdim_orbit(a, z0, np.full(2 * d, float(tangent_value)), float(beta), q, float(c), float(floor), int(steps),
                 int(record_from), states, growth)
    require_finite(states, "rmsprop_dynamics:lowdim:NonFinite", "non-finite state in the recorded orbit")
    require_finite(growth, "rmsprop_dynamics:lowdim:NonFinite", "non-finite tangent growth in the recorded orbit")
    return OrbitRecord(schema="rmsprop-orbit-record-v1", state_order=_state_order(d),
                       step=freeze(np.arange(record_from + 1, steps + 1, dtype=np.int64), dtype=None),
                       states=freeze(states), log_growth=freeze(growth))


def period_two_multipliers(p1, a, beta, c, one_minus_beta=None):
    """Return the Floquet multipliers of a period-two orbit of G through ``p1``, sorted by decreasing modulus.

    They are the 2d eigenvalues of DP(p1) = DG(G(p1)) DG(p1). DP comes from
    ``model.maps.rmsprop_return_jacobian`` with epsilon = c and h = 1, so that eps/h is c exactly. The
    saved spectral radius was computed with A = Q diag Q^T formed by NumPy and agrees with this one only
    to rounding.
    """
    q = _one_minus_beta(beta, one_minus_beta)
    spec = RMSPropMapSpec(a=a, beta=float(beta), one_minus_beta=q, epsilon=float(c), label="A_2 period two")
    jac = rmsprop_return_jacobian(np.asarray(p1, dtype=np.float64), 1.0, spec)
    with fp_flags_silenced():
        values = np.linalg.eigvals(jac)
    require_finite(values, "rmsprop_dynamics:lowdim:NonFinite", "non-finite Floquet multipliers")
    return values[np.argsort(-np.abs(values))]
