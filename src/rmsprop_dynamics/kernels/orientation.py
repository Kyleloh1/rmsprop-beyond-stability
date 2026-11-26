"""Hessian-orientation survey kernels (Figure 9): one-vector FTLE, tail recurrence, long-window check.

numba ports of

* ``euler_sweep.cpp`` in RMSProp-Dynamics/a_current_draft_paper/reports/euler_norm_2026-09-11
  (the max-norm version; built there with ``clang++ -O3 -std=c++17
  -ffp-contract=off``; its binary contains no fused multiply-add), and
* ``atlas_long.cpp`` in RMSProp-Dynamics/investigations/atlas_transients_2026-09-26/code
  (the long-window transient check of Figure 9; built with ``-O3
  -fno-fast-math -ffp-contract=off``).

Both legacy builds are FMA-free, so the ports below are expected to agree
with the legacy outputs bit for bit; the Figure 9 workflow verifies this
against content hashes of the legacy CSV and JSON arrays.

Equations (``tangent_step``: one G step with one normalized tangent vector)
--------------------------------------------------------------------------
For i = 0..d-1 (state z = (X, W), tangent t = (tX, tW), q = 1-beta, c = eps/h,
floor = MEMORY_FLOOR):

    g   = sum_j A_ij X_j,          dg = sum_j A_ij tX_j      (sums from 0, j ascending)
    W'  = sqrt( (beta W_i) W_i + (q g) g )
    den = W' + c
    dW  = ( (beta W_i) tW_i + (q g) dg ) / max(W', floor)
    X'  = X_i - g/den
    tX' = (tX_i - dg/den) + (g dW)/(den den)
    tW' = dW
    n   = sqrt( sum_i ((tX'_i tX'_i) + (dW dW)) )
    t  <- (tX', tW') / n,  return log(n)

The state part is ``model.maps.rmsprop_step`` (same operation order; a test
checks equality). The kernel keeps the legacy scalar form because its
tangent formula and guard differ from ``model.maps.rmsprop_jacobian``.

Recurrence errors (main.tex label eq:recurrence-error, max-norm version)
-----------------------------------------------------------------------
Over the final m states Z_k of the whole run (m = 1024):

    e_p = median_k |Z_k - Z_{k-p}|_2 / max(1, max_k |Z_k|_2),   p = 1, 2

(p = 1 uses m-1 differences, p = 2 uses m-2). The legacy ``tail_spread``
(sample standard deviation of the tail, scaled by max(1, median |Z_k|)) is
kept for comparison only.

Kernel classification codes (legacy, kept only for comparison)
-------------------------------------------------------------
2 fixed (e1 < delta), 3 period-2 (e2 < delta), 4 chaos (FTLE > tau),
5 invariant-circle (|FTLE| <= tau and spread > spread_min), 6 other-convergent
(FTLE < -tau), 7 not-classified; legacy thresholds tau = 2e-4, delta = 1e-7,
spread_min = 1e-5 (``EulerSweepOptions``). The v1 figure uses the 2026-09-30
rule eq:euler-classification instead (``diagnostics.survey.classify_euler``).

Status codes (``STATUS_LABELS``)
--------------------------------
0 finite; 1 tangent underflow (tangent norm exactly 0; used by the atlas
kernel); 2 non-finite state, tangent norm or FTLE.

Difference from the 2026-09-05 kernel
-------------------------------------
reports/advisor_revision_2026-09-05/euler_sweep.cpp divided e1, e2 *and*
the spread by max(1, median_k |Z_k|_2). The 2026-09-11 version (ported
here) divides e1 and e2 by max(1, max_k |Z_k|_2), as eq:recurrence-error
states, and keeps the median scale only for the spread. Orbit, tangent and
FTLE are identical in both; 48,745 denominators changed and no class of
the 2026-09-30 rule eq:euler-classification changed (legacy audit.json). Option
``recurrence_scale`` selects 'max' (default) or 'median' (the 2026-09-05
errors; reproduced bit for bit, see tests/test_survey.py).

Conventions
-----------
One-step map G (code name F); rates are per G step. State order X1..Xd, W1..Wd.

Arithmetic
----------
binary64, no FMA (numba fastmath=False); libm sqrt/log. ``pow(x,2)`` in the
C++ is evaluated as x*x (LLVM rewrites it; the legacy binaries import no pow).
Medians sort the values and average the two central ones for even counts,
``(a + b)/2``. ``std::max(w, floor)`` is ``floor if w < floor else w``.

Not claimed
-----------
Finite-time Lyapunov estimates and recurrence errors from floating-point
orbits (REPRODUCIBLE_FLOATING_POINT); the classes are finite-window labels,
not proofs of periodicity, invariant circles or chaos.

Legacy source
-------------
euler_norm_2026-09-11/euler_sweep.cpp:step, run, matrix;
atlas_transients_2026-09-26/code/atlas_long.cpp:step_rms, run.
"""

import math
from dataclasses import dataclass

import numpy as np

from ..constants import BETA, EPSILON, ONE_MINUS_BETA_RUNTIME, START_Z0
from ..errors import require
from ..results import ResultBase, freeze
from ._jit import jit, jit_parallel, numba_threads, prange

MEMORY_FLOOR = 1e-300
"""Lower bound of W' in the tangent division: ``std::max(w, 1e-300)`` in
euler_sweep.cpp and low_dimensional_xw.cpp, ``std::fmax`` in asym_h_beta_atlas.cpp."""

DBL_MIN = 2.2250738585072014e-308
"""``std::numeric_limits<double>::min()``: the atlas_long.cpp guard for W' in
the Jacobian and for the tangent norm."""

STATUS_LABELS = ("finite", "tangent underflow", "non-finite")
STATUS_FINITE, STATUS_UNDERFLOW, STATUS_NONFINITE = 0, 1, 2
KERNEL_CLASS_NAMES = ("", "diverged", "fixed", "period-2", "chaos", "invariant-circle", "other-convergent",
                      "not-classified")


@jit
def tangent_step(z, t, a, beta, q, c, floor, zn, tn):
    """One G step with a normalized tangent, in place on ``z`` and ``t``.

    Inputs
    ------
    z, t   : (2d,) float64 state (X, W) and unit tangent, overwritten
    a      : (d,d) float64 Hessian
    beta, q: memory decay and the binary64 value used for 1-beta
    c      : eps/h
    floor  : lower bound of W' in the tangent division (MEMORY_FLOOR)
    zn, tn : (2d,) float64 scratch

    Outputs
    -------
    float, the log of the tangent growth n (see module docstring).

    Legacy source
    -------------
    euler_sweep.cpp:step and low_dimensional_xw.cpp:step<N>.
    """
    n = a.shape[0]
    nt = 0.0
    for i in range(n):
        g = 0.0
        dg = 0.0
        for j in range(n):
            g += a[i, j] * z[j]
            dg += a[i, j] * t[j]
        wi = z[i + n]
        w = np.sqrt(beta * wi * wi + q * g * g)
        den = w + c
        wd = floor if w < floor else w
        dw = (beta * wi * t[i + n] + q * g * dg) / wd
        zn[i] = z[i] - g / den
        zn[i + n] = w
        tn[i] = t[i] - dg / den + g * dw / (den * den)
        tn[i + n] = dw
        nt += tn[i] * tn[i] + dw * dw
    nt = np.sqrt(nt)
    for i in range(2 * n):
        z[i] = zn[i]
        t[i] = tn[i] / nt
    return np.log(nt)


@jit
def median_of(values):
    """Median as in the legacy C++.

    Inputs
    ------
    values : (n,) float64, n >= 1 (not modified)

    Outputs
    -------
    float: after sorting, the middle value (n odd) or (a + b)/2 of the two
    middle values (n even).
    """
    a = np.sort(values)
    n = a.shape[0]
    if n % 2 == 1:
        return a[n // 2]
    return (a[n // 2 - 1] + a[n // 2]) / 2.0


@jit
def euler_sample(a, z0, t0, beta, q, c, floor, burn, measure, m, recurrence_scale_max, tau, delta, spread_min,
                 out):
    """Run one Euler-sweep sample (euler_sweep.cpp:run) and fill ``out``.

    Inputs
    ------
    a                    : (3,3) float64 Hessian
    z0, t0               : (6,) start state and tangent
    beta, q, c, floor    : map constants (see ``tangent_step``)
    burn, measure        : discarded and measured G steps
    m                    : number of final states used for recurrence
    recurrence_scale_max : True = max-norm scale (2026-09-11), False = median scale (2026-09-05)
    tau, delta, spread_min : thresholds of the legacy kernel class codes
    out                  : (10,) float64, overwritten

    Outputs
    -------
    ``out`` = (lle, e1, e2, spread, scale_max, scale_median, median_d1,
    median_d2, kernel_code, status); status 0 finite, 2 non-finite.
    """
    n = a.shape[0]
    dim = 2 * n
    z = z0.copy()
    t = t0.copy()
    zn = np.empty(dim)
    tn = np.empty(dim)
    tail = np.empty((m, dim))
    total = burn + measure
    first_tail = total - m
    s = 0.0
    for k in range(total):
        growth = tangent_step(z, t, a, beta, q, c, floor, zn, tn)
        if k >= burn:
            s += growth
        if k >= first_tail:
            for j in range(dim):
                tail[k - first_tail, j] = z[j]
    finite = np.isfinite(s)
    norms = np.empty(m)
    d1 = np.empty(m - 1)
    d2 = np.empty(m - 2)
    mean = np.zeros(dim)
    size = float(m)
    for k in range(m):
        nn = 0.0
        n1 = 0.0
        n2 = 0.0
        for j in range(dim):
            v = tail[k, j]
            if not np.isfinite(v):
                finite = False
            nn += v * v
            mean[j] += v / size
            if k >= 1:
                diff = v - tail[k - 1, j]
                n1 += diff * diff
            if k >= 2:
                diff = v - tail[k - 2, j]
                n2 += diff * diff
        norms[k] = np.sqrt(nn)
        if k >= 1:
            d1[k - 1] = np.sqrt(n1)
        if k >= 2:
            d2[k - 2] = np.sqrt(n2)
    med_norm = median_of(norms)
    old_scale = med_norm if 1.0 < med_norm else 1.0
    max_norm = norms[0]
    for k in range(1, m):
        if norms[k] > max_norm:
            max_norm = norms[k]
    scale = max_norm if 1.0 < max_norm else 1.0
    var = 0.0
    denominator = float(m - 1)
    for k in range(m):
        for j in range(dim):
            diff = tail[k, j] - mean[j]
            var += diff * diff / denominator
    md1 = median_of(d1)
    md2 = median_of(d2)
    recurrence = scale if recurrence_scale_max else old_scale
    lle = s / float(measure)
    p1 = md1 / recurrence
    p2 = md2 / recurrence
    spread = np.sqrt(var) / old_scale
    code = 7
    if p1 < delta:
        code = 2
    elif p2 < delta:
        code = 3
    elif lle > tau:
        code = 4
    elif abs(lle) <= tau and spread > spread_min:
        code = 5
    elif lle < -tau:
        code = 6
    out[0] = lle
    out[1] = p1
    out[2] = p2
    out[3] = spread
    out[4] = scale
    out[5] = old_scale
    out[6] = md1
    out[7] = md2
    out[8] = code
    out[9] = STATUS_FINITE if finite else STATUS_NONFINITE


@jit_parallel
def _euler_all(matrices, z0, t0, beta, q, c, floor, burn, measure, m, recurrence_scale_max, tau, delta, spread_min,
               results):
    for k in prange(matrices.shape[0]):
        euler_sample(matrices[k], z0, t0, beta, q, c, floor, burn, measure, m, recurrence_scale_max, tau, delta,
                     spread_min, results[k])


@dataclass(frozen=True)
class EulerSweepOptions:
    """Options of ``euler_sweep`` (defaults = euler_norm_2026-09-11/euler_sweep.cpp).

    Fields
    ------
    h                 learning rate (3e-6)
    beta              memory decay (0.98)
    one_minus_beta    1-beta as evaluated at run time by the C++ (1-.98 = ONE_MINUS_BETA_RUNTIME)
    epsilon           regularizer (1e-7); the kernel uses c = epsilon/h
    burn              discarded G steps (50,000)
    measure           G steps averaged for the FTLE (50,000)
    tail              final states used for recurrence, m (1,024)
    z0                start (X, W) = START_Z0 = (0.3, 0.4, -0.3, 0.2, 0.2, 0.2)
    tangent0          initial tangent entries (1/sqrt(6) each)
    recurrence_scale  'max' (eq:recurrence-error, 2026-09-11) or 'median' (the 2026-09-05 kernel)
    memory_floor      lower bound of W' in the tangent division (MEMORY_FLOOR = 1e-300)
    kernel_tau, kernel_delta, kernel_spread
                      thresholds of the legacy kernel class codes (2e-4, 1e-7, 1e-5);
                      they do not affect lle, e1, e2 or the figure classes
    """

    h: float = 3e-6
    beta: float = BETA
    one_minus_beta: float = ONE_MINUS_BETA_RUNTIME
    epsilon: float = EPSILON
    burn: int = 50_000
    measure: int = 50_000
    tail: int = 1024
    z0: tuple = START_Z0
    tangent0: tuple = (1.0 / math.sqrt(6.0),) * 6
    recurrence_scale: str = "max"
    memory_floor: float = MEMORY_FLOOR
    kernel_tau: float = 2e-4
    kernel_delta: float = 1e-7
    kernel_spread: float = 1e-5

    def __post_init__(self):
        require(self.h > 0 and self.epsilon > 0, "rmsprop_dynamics:orientation:BadParameters", "h, epsilon > 0")
        require(self.burn >= 0 and self.measure >= 1, "rmsprop_dynamics:orientation:BadLengths",
                f"burn={self.burn}, measure={self.measure}")
        require(3 <= self.tail <= self.burn + self.measure, "rmsprop_dynamics:orientation:BadTail",
                f"tail={self.tail} must lie in [3, burn+measure]")
        require(len(self.z0) == 6 and len(self.tangent0) == 6, "rmsprop_dynamics:orientation:WrongShape",
                "z0 and tangent0 must have 6 entries")
        require(self.recurrence_scale in ("max", "median"), "rmsprop_dynamics:orientation:BadScale",
                f"recurrence_scale={self.recurrence_scale!r}")
        require(abs(self.one_minus_beta - (1.0 - self.beta)) <= 1e-12, "rmsprop_dynamics:orientation:BadOneMinusBeta",
                "one_minus_beta must be a binary64 value of 1-beta")
        require(self.memory_floor > 0, "rmsprop_dynamics:orientation:BadFloor", "memory_floor must be positive")


@dataclass(frozen=True)
class EulerSweepResult(ResultBase):
    """Output of ``euler_sweep`` (one row per matrix).

    Fields (besides ResultBase)
    ------
    lle           (n,) leading FTLE per G step over the measured window
    e1, e2        (n,) recurrence errors (scale per ``recurrence_scale``)
    spread        (n,) legacy tail spread (median scale)
    scale_max     (n,) max(1, max_k |Z_k|_2)
    scale_median  (n,) max(1, median_k |Z_k|_2)
    median_d1, median_d2  (n,) raw median lag distances
    kernel_code   (n,) int64 legacy kernel class (KERNEL_CLASS_NAMES)
    status        (n,) int64: 0 finite, 2 non-finite (STATUS_LABELS)
    time_unit     'G step'
    """

    lle: np.ndarray = None
    e1: np.ndarray = None
    e2: np.ndarray = None
    spread: np.ndarray = None
    scale_max: np.ndarray = None
    scale_median: np.ndarray = None
    median_d1: np.ndarray = None
    median_d2: np.ndarray = None
    kernel_code: np.ndarray = None
    status: np.ndarray = None
    time_unit: str = "G step"


def euler_sweep(matrices, options=EulerSweepOptions(), threads=0):
    """FTLE and tail recurrence for a stack of 3x3 Hessians (Figure 9 sweep).

    Inputs
    ------
    matrices : (n,3,3) float64 (``model.matrices.euler_grid_matrices``)
    options  : EulerSweepOptions
    threads  : numba threads (0 = numba default)

    Outputs
    -------
    EulerSweepResult (schema 'rmsprop-euler-sweep-v1'). Samples whose orbit or
    FTLE is not finite have status 2 (callers check the count).

    Legacy source
    -------------
    a_current_draft_paper/reports/euler_norm_2026-09-11/euler_sweep.cpp:run.
    """
    matrices = np.ascontiguousarray(matrices, dtype=np.float64)
    require(matrices.ndim == 3 and matrices.shape[1:] == (3, 3), "rmsprop_dynamics:orientation:WrongShape",
            "matrices must be (n,3,3)")
    results = np.zeros((matrices.shape[0], 10))
    z0 = np.array(options.z0, dtype=np.float64)
    t0 = np.array(options.tangent0, dtype=np.float64)
    c = options.epsilon / options.h
    with numba_threads(threads):
        _euler_all(matrices, z0, t0, options.beta, options.one_minus_beta, c, options.memory_floor, options.burn,
                   options.measure, options.tail, options.recurrence_scale == "max", options.kernel_tau,
                   options.kernel_delta, options.kernel_spread, results)
    cols = [freeze(results[:, j]) for j in range(8)]
    return EulerSweepResult(schema="rmsprop-euler-sweep-v1", lle=cols[0], e1=cols[1], e2=cols[2], spread=cols[3],
                            scale_max=cols[4], scale_median=cols[5], median_d1=cols[6], median_d2=cols[7],
                            kernel_code=freeze(results[:, 8].astype(np.int64), dtype=None),
                            status=freeze(results[:, 9].astype(np.int64), dtype=None))


# ---------------------------------------------------------------------------
# Long-window check (atlas_long.cpp; the '15 of 231' transient statement of Figure 9)
# ---------------------------------------------------------------------------

@jit
def guarded_jacobian_step(z, h, beta, q, eps, a, guard, jac, want_jacobian):
    """One G step (d = 3) in place, with the analytic Jacobian (atlas_long.cpp:step_rms).

    Inputs
    ------
    z             : (6,) float64 state, overwritten by G(z)
    h, beta, eps  : learning rate, memory decay, regularizer
    q             : binary64 value of 1-beta (the C++ evaluated ``1. - beta``)
    a             : (3,3) float64 Hessian
    guard         : lower bound of W' in the Jacobian divisions (DBL_MIN)
    jac           : (6,6) float64, overwritten with DG at the input state when asked
    want_jacobian : bool

    Outputs
    -------
    None (``z`` and ``jac`` are updated in place).

    Equations
    ---------
    State as ``model.maps.rmsprop_step``; Jacobian as ``model.maps.rmsprop_jacobian``
    except that W' in b = (q g)/W' and c = (beta W)/W' is replaced by max(W', guard).
    """
    g0 = a[0, 0] * z[0] + a[0, 1] * z[1] + a[0, 2] * z[2]
    g1 = a[1, 0] * z[0] + a[1, 1] * z[1] + a[1, 2] * z[2]
    g2 = a[2, 0] * z[0] + a[2, 1] * z[1] + a[2, 2] * z[2]
    g = (g0, g1, g2)
    if want_jacobian:
        for r in range(6):
            for s in range(6):
                jac[r, s] = 0.0
    xn = np.empty(3)
    wn = np.empty(3)
    for i in range(3):
        gi = g[i]
        wi = z[i + 3]
        w = np.sqrt(beta * wi * wi + q * gi * gi)
        den = w + eps / h
        xn[i] = z[i] - gi / den
        wn[i] = w
        if want_jacobian:
            ws = guard if w < guard else w
            b = q * gi / ws
            cc = beta * wi / ws
            for j in range(3):
                delta = 1.0 if i == j else 0.0
                jac[i, j] = delta - (1.0 / den - gi * b / (den * den)) * a[i, j]
                jac[i + 3, j] = b * a[i, j]
            jac[i, i + 3] = gi * cc / (den * den)
            jac[i + 3, i + 3] = cc
    for i in range(3):
        z[i] = xn[i]
        z[i + 3] = wn[i]


@jit
def _propagate(jac, t, tn, guard):
    nt = 0.0
    for i in range(6):
        v = 0.0
        for l in range(6):
            v += jac[i, l] * t[l]
        tn[i] = v
        nt += v * v
    nt = np.sqrt(nt)
    if nt < guard:
        nt = guard
    for i in range(6):
        t[i] = tn[i] / nt
    return nt


@jit
def long_window_sample(a, z0, t0, h, beta, q, eps, guard, burn, measure, m, nb, tangent_through_burn, out):
    """One job of atlas_long.cpp:run (RMSProp, d = 3); fills ``out``.

    Inputs
    ------
    a                     : (3,3) float64 Hessian
    z0, t0                : (6,) start state and tangent direction (normalized here)
    h, beta, q, eps       : map constants (q = binary64 1-beta)
    guard                 : DBL_MIN guard for W' and the tangent norm
    burn, measure, m, nb  : discarded steps, measured steps, recurrence length, FTLE blocks
    tangent_through_burn  : propagate the tangent through the burn-in
    out                   : (4 + nb + 6 + 1,) float64, overwritten

    Outputs
    -------
    ``out`` = (lle, e1, e2, scale, block_0..block_{nb-1}, z_end(6), status);
    status 0 finite, 2 non-finite (then all other entries are NaN).
    """
    dim = 6
    z = z0.copy()
    t = t0.copy()
    tn = np.empty(dim)
    jac = np.zeros((dim, dim))
    nt0 = 0.0
    for j in range(dim):
        nt0 += t[j] * t[j]
    nt0 = np.sqrt(nt0)
    for j in range(dim):
        t[j] /= nt0
    ok = True
    k = 0
    while k < burn and ok:
        if tangent_through_burn:
            guarded_jacobian_step(z, h, beta, q, eps, a, guard, jac, True)
            _propagate(jac, t, tn, guard)
        else:
            guarded_jacobian_step(z, h, beta, q, eps, a, guard, jac, False)
        if (k & 1023) == 0:
            for j in range(dim):
                if not np.isfinite(z[j]):
                    ok = False
        k += 1
    tail = np.empty((m, dim))
    s = 0.0
    bs = 0.0
    bl = measure // nb
    bi = 0
    k = 0
    while k < measure and ok:
        guarded_jacobian_step(z, h, beta, q, eps, a, guard, jac, True)
        nt = _propagate(jac, t, tn, guard)
        lg = np.log(nt)
        s += lg
        bs += lg
        if (k + 1) % bl == 0 and bi < nb:
            out[4 + bi] = bs / bl
            bi += 1
            bs = 0.0
        if k >= measure - m:
            for j in range(dim):
                tail[k - (measure - m), j] = z[j]
        if not np.isfinite(lg):
            ok = False
        k += 1
    size = out.shape[0]
    if not ok:
        for i in range(size - 1):
            out[i] = np.nan
        out[size - 1] = STATUS_NONFINITE
        return
    d1 = np.empty(m - 1)
    d2 = np.empty(m - 2)
    scale = 1.0
    for k in range(m):
        nn = 0.0
        v1 = 0.0
        v2 = 0.0
        for j in range(dim):
            v = tail[k, j]
            nn += v * v
            if k > 0:
                diff = v - tail[k - 1, j]
                v1 += diff * diff
            if k > 1:
                diff = v - tail[k - 2, j]
                v2 += diff * diff
        root = np.sqrt(nn)
        if scale < root:
            scale = root
        if k > 0:
            d1[k - 1] = np.sqrt(v1)
        if k > 1:
            d2[k - 2] = np.sqrt(v2)
    out[0] = s / measure
    out[1] = median_of(d1) / scale
    out[2] = median_of(d2) / scale
    out[3] = scale
    for j in range(dim):
        out[4 + nb + j] = z[j]
    out[size - 1] = STATUS_FINITE


@jit_parallel
def _long_all(matrices, z0, t0, h, beta, q, eps, guard, burn, measure, m, nb, tangent_through_burn, results):
    for k in prange(matrices.shape[0]):
        long_window_sample(matrices[k], z0, t0, h, beta, q, eps, guard, burn, measure, m, nb, tangent_through_burn,
                           results[k])


@dataclass(frozen=True)
class LongWindowOptions:
    """Options of ``long_window_check`` (defaults = the Figure 9 transient check of atlas_check.py).

    Fields
    ------
    h, beta, epsilon      map parameters (3e-6, 0.98, 1e-7)
    one_minus_beta        binary64 1-beta (ONE_MINUS_BETA_RUNTIME, the C++ ``1. - beta``)
    burn                  discarded G steps (100 x 50,000 = 5,000,000)
    measure               measured G steps (2^20)
    tail                  recurrence length m (1,024)
    blocks                number of equal FTLE blocks of the measured window (8; must divide measure)
    tangent_through_burn  propagate the tangent through the burn-in (True, as the Euler kernel)
    z0, tangent0          start state (START_Z0) and tangent direction (1/sqrt(6) each;
                          normalized again by the kernel, as atlas_long.cpp)
    guard                 DBL_MIN guard of atlas_long.cpp
    """

    h: float = 3e-6
    beta: float = BETA
    epsilon: float = EPSILON
    one_minus_beta: float = ONE_MINUS_BETA_RUNTIME
    burn: int = 5_000_000
    measure: int = 2 ** 20
    tail: int = 1024
    blocks: int = 8
    tangent_through_burn: bool = True
    z0: tuple = START_Z0
    tangent0: tuple = (1.0 / math.sqrt(6.0),) * 6
    guard: float = DBL_MIN

    def __post_init__(self):
        require(self.measure >= self.tail >= 3, "rmsprop_dynamics:orientation:BadTail", "need measure >= tail >= 3")
        require(self.blocks >= 1 and self.measure % self.blocks == 0, "rmsprop_dynamics:orientation:BadBlocks",
                f"blocks={self.blocks} must divide measure={self.measure}")
        require(self.burn >= 0, "rmsprop_dynamics:orientation:BadLengths", f"burn={self.burn}")
        require(abs(self.one_minus_beta - (1.0 - self.beta)) <= 1e-12, "rmsprop_dynamics:orientation:BadOneMinusBeta",
                "one_minus_beta must be a binary64 value of 1-beta")
        require(len(self.z0) == 6 and len(self.tangent0) == 6, "rmsprop_dynamics:orientation:WrongShape",
                "z0 and tangent0 must have 6 entries")


@dataclass(frozen=True)
class LongWindowResult(ResultBase):
    """Output of ``long_window_check``.

    Fields (besides ResultBase)
    ------
    lle, e1, e2, scale  (n,) FTLE per G step, recurrence errors, max(1, max |Z_k|)
    block_ftle          (n, blocks) block-mean FTLEs
    end_state           (n, 6) final state
    status              (n,) int64: 0 finite, 2 non-finite
    time_unit           'G step'
    """

    lle: np.ndarray = None
    e1: np.ndarray = None
    e2: np.ndarray = None
    scale: np.ndarray = None
    block_ftle: np.ndarray = None
    end_state: np.ndarray = None
    status: np.ndarray = None
    time_unit: str = "G step"


def long_window_check(matrices, options=LongWindowOptions(), threads=0):
    """Rerun Euler-sweep samples with a long burn-in and window (atlas_long.cpp:run, tburn=1).

    Inputs
    ------
    matrices : (n,3,3) float64 Hessians
    options  : LongWindowOptions
    threads  : numba threads (0 = numba default)

    Outputs
    -------
    LongWindowResult (schema 'rmsprop-long-window-v1').

    Legacy source
    -------------
    investigations/atlas_transients_2026-09-26/code/atlas_long.cpp:run and
    atlas_check.py (the branch for Figure 9, called 'fig12' there).
    """
    matrices = np.ascontiguousarray(matrices, dtype=np.float64)
    require(matrices.ndim == 3 and matrices.shape[1:] == (3, 3), "rmsprop_dynamics:orientation:WrongShape",
            "matrices must be (n,3,3)")
    nb = options.blocks
    results = np.zeros((matrices.shape[0], 4 + nb + 6 + 1))
    with numba_threads(threads):
        _long_all(matrices, np.array(options.z0, dtype=np.float64), np.array(options.tangent0, dtype=np.float64),
                  options.h, options.beta, options.one_minus_beta, options.epsilon, options.guard, options.burn,
                  options.measure, options.tail, nb, options.tangent_through_burn, results)
    return LongWindowResult(schema="rmsprop-long-window-v1", lle=freeze(results[:, 0]), e1=freeze(results[:, 1]),
                            e2=freeze(results[:, 2]), scale=freeze(results[:, 3]),
                            block_ftle=freeze(results[:, 4:4 + nb]), end_state=freeze(results[:, 4 + nb:10 + nb]),
                            status=freeze(results[:, -1].astype(np.int64), dtype=None))
