"""Low-dimensional (d = 1, 2) RMSProp kernels of Figure 11: rho sweeps, portrait and period-two orbit.

numba ports of

* ``low_dimensional_xw.cpp`` in RMSProp-Dynamics/a_current_draft_paper/reports/advisor_revision_2026-09-05
  (``sweep<N>``, ``initial<N>`` and the d = 2 portrait in ``main``; built with
  ``clang++ -O3 -std=c++17 -ffp-contract=off``, so bitwise agreement is
  expected and verified), and
* ``period2.cpp`` in RMSProp-Dynamics/a_current_draft_paper/reports/figure14_coexistence_2026-09-12
  (the orange period-two orbit of panel (b)). Its build flags were not
  recorded and the legacy binary contains 11 fused multiply-add
  instructions, so that build contracted some products; bitwise agreement
  with this FMA-free port is not expected and a tolerance check on the
  converged period-two nodes decides.

Equations
---------
The one-step map with tangent is ``kernels.orientation.tangent_step`` (the
same template ``step<N>`` as the Euler kernel), with c = eps/h passed
directly and 1-beta = ``1.0 - beta`` evaluated at run time (the C++ ``1-beta``).
The state part equals ``model.maps.rmsprop_step`` (tested).

Constants (see ``constants.py``):

* sweep: c = eps/h with h = rho h_*, h_* = 2.5e-7 (the legacy literal; equal to
  2 eps / lambda_max(A_2) to rounding), rho_k = 0.2 + (29.8 k)/(n-1),
  k = 0..n-1, n = 2259;
* d = 2 portrait (purple, panel (b)): c = 1e-7/3.75e-6 = C_D2_PORTRAIT;
* period-two orbit (orange, panel (b)): c = 1/37.5 = C_PERIOD2.
These two binary64 values differ by one ulp.

Initial data (``initial<N>``), with c = eps/h, right-hand side b = (0.3, 0.4)
and memory start w_0 = 0.2:

    d = 1:  X_0 = (c b_0)/A_00,  W_0 = c w_0
    d = 2:  det = A_00 A_11 - A_01 A_10
            X_0 = ( c ((A_11 b_0) - (A_01 b_1)) )/det
            X_1 = ( c (((-A_10) b_0) + (A_00 b_1)) )/det,   W_i = c w_0

Tangent: every entry 1/sqrt(2d) (sweep) or 0.5 (portrait, period two).

Period-two multipliers: eigenvalues of DP(P_1) = DG(P_2) DG(P_1) from
``model.maps.rmsprop_return_jacobian`` with a map specification whose eps/h
equals c exactly (epsilon = c, h = 1).

Conventions
-----------
One-step map G; FTLE per G step; state (X_1..X_d, W_1..W_d).

Arithmetic
----------
binary64, no FMA; subnormal numbers are kept (the legacy CSV contains
subnormal X_1 values near rho = 0.2).

Not claimed
-----------
Floating-point orbits and finite-time exponents; the coexistence of a
period-two orbit and a chaotic-looking set is a numerical observation.

Legacy source
-------------
advisor_revision_2026-09-05/low_dimensional_xw.cpp:initial, sweep, step, main;
figure14_coexistence_2026-09-12/period2.cpp:main and figure.py (Floquet radius).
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
    return tuple(f"X{i + 1}" for i in range(d)) + tuple(f"W{i + 1}" for i in range(d))


def _one_minus_beta(beta, one_minus_beta):
    q = 1.0 - float(beta) if one_minus_beta is None else float(one_minus_beta)
    require(abs(q - (1.0 - float(beta))) <= 1e-12, "rmsprop_dynamics:lowdim:BadOneMinusBeta",
            f"one_minus_beta={q!r} is not a binary64 value of 1-beta")
    return q


def lowdim_initial(a, h, epsilon=EPSILON, x_rhs=(0.3, 0.4), w_start=0.2):
    """Initial state of ``initial<N>`` for d = 1 or 2.

    Inputs
    ------
    a       : (1,1) or (2,2) float64 Hessian
    h       : learning rate > 0
    epsilon : regularizer (1e-7); c = epsilon/h
    x_rhs   : right-hand side b = (0.3, 0.4) (only b_0 is used for d = 1)
    w_start : memory start w_0 = 0.2 (scaled by c)

    Outputs
    -------
    (2d,) float64 state (X_1..X_d, W_1..W_d) = (c A^{-1} b, c w_0) in the
    operation order of the module docstring.

    Legacy source
    -------------
    advisor_revision_2026-09-05/low_dimensional_xw.cpp:initial.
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
    """One sweep sample of ``sweep<N>``.

    Inputs
    ------
    a                 : (d,d) float64 Hessian, d = 1 or 2
    z0, t0            : (2d,) start state and tangent
    beta, q, c, floor : map constants (see ``orientation.tangent_step``)
    steps             : total G steps (525,000)
    measure           : final steps averaged for the FTLE (20,000)
    cloud_length      : final X_1 values kept (160)
    cloud             : (cloud_length,) float64, overwritten

    Outputs
    -------
    float FTLE per G step; ``cloud`` holds X_1 after the final steps.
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
    for k in prange(starts.shape[0]):
        lle[k] = lowdim_sample(a, starts[k], t0, beta, q, cs[k], floor, steps, measure, cloud_length, clouds[k])


@jit
def lowdim_orbit(a, z0, t0, beta, q, c, floor, steps, record_from, states, growth):
    """Iterate G with the tangent and record the states and log growths.

    Inputs
    ------
    a                 : (d,d) float64 Hessian
    z0, t0            : (2d,) start state and tangent
    beta, q, c, floor : map constants (see ``orientation.tangent_step``)
    steps             : total G steps
    record_from       : number of unrecorded steps
    states            : (steps - record_from, 2d) float64, overwritten
    growth            : (steps - record_from,) float64, overwritten

    Outputs
    -------
    None; row r of ``states``/``growth`` is the state and log growth after
    step record_from + r + 1.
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
    """Options of ``rho_sweep`` (defaults = low_dimensional_xw.cpp:sweep).

    Fields
    ------
    count           number of rho values n (2,259)
    rho_start       first rho (0.2)
    rho_span        rho range (29.8); rho_k = rho_start + (rho_span k)/(n-1)
    h_star          h = rho h_star with the legacy literal h_star = 2.5e-7 (= 2 eps / 0.8)
    epsilon         1e-7; c = epsilon/h
    steps           G steps per sample (525,000)
    measure         final steps averaged for the FTLE (20,000)
    cloud           final X_1 values kept (160)
    x_rhs           right-hand side b = (0.3, 0.4) of the start X = (eps/h) A^{-1} b
    w_start         memory start w_0 = 0.2 (scaled by eps/h)
    one_minus_beta  binary64 1-beta; None = ``1.0 - beta`` at run time (the legacy choice)
    memory_floor    lower bound of W' in the tangent division (MEMORY_FLOOR = 1e-300)
    """

    count: int = 2259
    rho_start: float = 0.2
    rho_span: float = 29.8
    h_star: float = 2.5e-7
    epsilon: float = EPSILON
    steps: int = 525_000
    measure: int = 20_000
    cloud: int = 160
    x_rhs: tuple = (0.3, 0.4)
    w_start: float = 0.2
    one_minus_beta: object = None
    memory_floor: float = MEMORY_FLOOR

    def __post_init__(self):
        require(self.count >= 2, "rmsprop_dynamics:lowdim:BadCount", f"count={self.count}")
        require(1 <= self.measure <= self.steps and 1 <= self.cloud <= self.steps, "rmsprop_dynamics:lowdim:BadLengths",
                "measure and cloud must lie in [1, steps]")
        require(self.h_star > 0 and self.epsilon > 0 and self.memory_floor > 0, "rmsprop_dynamics:lowdim:BadParameters",
                "h_star, epsilon and memory_floor must be positive")

    def rho(self):
        """(count,) rho values in the legacy operation order (rho_start + (rho_span k)/(count-1))."""
        return np.array([self.rho_start + self.rho_span * k / (self.count - 1) for k in range(self.count)])


@dataclass(frozen=True)
class RhoSweepResult(ResultBase):
    """Output of ``rho_sweep``.

    Fields (besides ResultBase)
    ------
    rho, h     (n,) normalized and actual learning rates
    lle        (n,) leading FTLE per G step over the final ``measure`` steps
    cloud      (n, cloud) final X_1 values
    status     (n,) int64: 0 finite FTLE and cloud, 2 non-finite (an orbit whose
               memory underflows to exact zero inside the measured window gives a
               NaN FTLE; callers check the count)
    time_unit  'G step'
    """

    rho: np.ndarray = None
    h: np.ndarray = None
    lle: np.ndarray = None
    cloud: np.ndarray = None
    status: np.ndarray = None
    time_unit: str = "G step"


def rho_sweep(a, beta, options=RhoSweepOptions(), threads=0):
    """Bifurcation sweep in rho = h/h_* for d = 1 or 2 (Figure 11(a) for d = 2).

    Inputs
    ------
    a      : (1,1) or (2,2) float64 Hessian (A_2 of ``model.matrices.a2_matrix`` or [[0.8]])
    beta   : memory decay (0.5 for d = 2, 0.98 for d = 1)
    options: RhoSweepOptions
    threads: numba threads (0 = numba default)

    Outputs
    -------
    RhoSweepResult (schema 'rmsprop-rho-sweep-v1', state_order X1..Xd, W1..Wd)
    with a status column (0 finite, 2 non-finite). With the legacy lengths
    every sample is finite and the arrays equal the legacy d2_xw.csv /
    d1_xw.csv columns bit for bit.

    Legacy source
    -------------
    advisor_revision_2026-09-05/low_dimensional_xw.cpp:sweep.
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
    """Recorded orbit segment of ``record_orbit``.

    Fields (besides ResultBase)
    ------
    step        (r,) int64 one-based G-step numbers of the recorded states
    states      (r, 2d) states after those steps (state_order X1..Xd, W1..Wd)
    log_growth  (r,) tangent log growth of those steps
    time_unit   'G step'
    """

    step: np.ndarray = None
    states: np.ndarray = None
    log_growth: np.ndarray = None
    time_unit: str = "G step"


def record_orbit(a, z0, beta, c, steps, record_from, tangent_value=0.5, one_minus_beta=None,
                 floor=MEMORY_FLOOR):
    """Iterate G with the tangent and record the states after steps record_from+1..steps.

    Inputs
    ------
    a              : (d,d) float64 square Hessian
    z0             : (2d,) start state
    beta           : memory decay
    c              : eps/h used in the denominator (C_D2_PORTRAIT or C_PERIOD2 for Figure 11)
    steps          : total G steps
    record_from    : number of unrecorded steps
    tangent_value  : every tangent entry at the start (0.5 in both legacy programs)
    one_minus_beta : binary64 1-beta; None = ``1.0 - beta`` at run time (legacy)
    floor          : lower bound of W' in the tangent division (MEMORY_FLOOR)

    Outputs
    -------
    OrbitRecord (schema 'rmsprop-orbit-record-v1'); raises
    rmsprop_dynamics:lowdim:NonFinite on a non-finite state or growth.

    Legacy source
    -------------
    low_dimensional_xw.cpp:main (portrait) and period2.cpp:main.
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
    """Floquet multipliers of a period-two orbit, eigenvalues of DP(P_1) = DG(G(P_1)) DG(P_1).

    Inputs
    ------
    p1             : (2d,) float64 point P_1 of the orbit
    a              : (d,d) float64 Hessian
    beta           : memory decay
    c              : eps/h of the orbit's map (C_PERIOD2 for the orange orbit)
    one_minus_beta : binary64 1-beta; None = ``1.0 - beta`` (legacy)

    Outputs
    -------
    (2d,) complex128 eigenvalues sorted by decreasing modulus.

    Arithmetic
    ----------
    DP from ``model.maps.rmsprop_return_jacobian`` with epsilon = c and h = 1,
    so eps/h equals c exactly (the Jacobian depends on eps and h only through
    eps/h); eigenvalues from ``numpy.linalg.eigvals`` (LAPACK). The legacy
    audit (figure.py) used A = Q diag Q^T formed by NumPy, so its radius agrees
    to rounding level only.
    """
    q = _one_minus_beta(beta, one_minus_beta)
    spec = RMSPropMapSpec(a=a, beta=float(beta), one_minus_beta=q, epsilon=float(c), label="A_2 period two")
    jac = rmsprop_return_jacobian(np.asarray(p1, dtype=np.float64), 1.0, spec)
    with fp_flags_silenced():
        values = np.linalg.eigvals(jac)
    require_finite(values, "rmsprop_dynamics:lowdim:NonFinite", "non-finite Floquet multipliers")
    return values[np.argsort(-np.abs(values))]
