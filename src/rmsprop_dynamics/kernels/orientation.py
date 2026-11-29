"""Hessian-orientation survey kernels (Figure 9): one-vector FTLE and tail recurrence.

numba kernels for the Euler-angle sweep (the max-norm version). The C++
program behind the published sweep was built with
``clang++ -O3 -std=c++17 -ffp-contract=off``; its binary contains no fused
multiply-add, so the kernels below are expected to agree with the published
outputs bit for bit; the Figure 9 workflow verifies this against content
hashes of the published CSV arrays.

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
checks equality). The kernel keeps a scalar form because its
tangent formula and guard differ from ``model.maps.rmsprop_jacobian``.

Recurrence errors (the paper's recurrence error, max-norm version)
-------------------------------------------------------------------
Over the final m states Z_k of the whole run (m = 1024):

    e_p = median_k |Z_k - Z_{k-p}|_2 / max(1, max_k |Z_k|_2),   p = 1, 2

(p = 1 uses m-1 differences, p = 2 uses m-2). The ``tail_spread``
(sample standard deviation of the tail, scaled by max(1, median |Z_k|)) is
kept for comparison only.

Kernel classification codes (kept only for comparison)
------------------------------------------------------
2 fixed (e1 < delta), 3 period-2 (e2 < delta), 4 chaos (FTLE > tau),
5 invariant-circle (|FTLE| <= tau and spread > spread_min), 6 other-convergent
(FTLE < -tau), 7 not-classified; thresholds tau = 2e-4, delta = 1e-7,
spread_min = 1e-5 (``EulerSweepOptions``). The published figure uses the
survey classification instead (``diagnostics.survey.classify_survey``).

Status codes
------------
0 finite; 1 tangent underflow (tangent norm exactly 0; used by the atlas
kernel); 2 non-finite state, tangent norm or FTLE.

Median-scale variant
--------------------
An earlier version of the sweep divided e1, e2 *and* the spread by
max(1, median_k |Z_k|_2). The version used here divides e1 and e2 by
max(1, max_k |Z_k|_2), as the paper's recurrence error states, and keeps
the median scale only for the spread. Orbit, tangent and FTLE are identical
in both; 48,745 denominators changed and no class of the paper's Euler
classification rule changed. Option ``recurrence_scale`` selects 'max'
(default) or 'median' (the earlier errors; reproduced bit for bit, see
tests/test_survey.py).

Conventions
-----------
One-step map G (code name F); rates are per G step. State order X1..Xd, W1..Wd.

Arithmetic
----------
binary64, no FMA (numba fastmath=False); libm sqrt/log. ``pow(x,2)`` in the
C++ programs is evaluated as x*x (LLVM rewrites it; their binaries import no pow).
Medians sort the values and average the two central ones for even counts,
``(a + b)/2``. ``std::max(w, floor)`` is ``floor if w < floor else w``.

Not claimed
-----------
Finite-time Lyapunov estimates and recurrence errors from floating-point
orbits (REPRODUCIBLE_FLOATING_POINT); the classes are finite-window labels,
not proofs of periodicity, invariant circles or chaos.
"""

import math
from dataclasses import dataclass

import numpy as np

from ..constants import BETA, EPSILON, ONE_MINUS_BETA_RUNTIME, START_Z0
from ..errors import require
from ._jit import jit

MEMORY_FLOOR = 1e-300
"""Lower bound of W' in the tangent division: ``std::max(w, 1e-300)`` in
euler_sweep.cpp and low_dimensional_xw.cpp, ``std::fmax`` in asym_h_beta_atlas.cpp."""


STATUS_FINITE, STATUS_UNDERFLOW, STATUS_NONFINITE = 0, 1, 2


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
    """Median, with the rounding of the published arrays.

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
    """Run one Euler-sweep sample and fill ``out``.

    Inputs
    ------
    a                    : (3,3) float64 Hessian
    z0, t0               : (6,) start state and tangent
    beta, q, c, floor    : map constants (see ``tangent_step``)
    burn, measure        : discarded and measured G steps
    m                    : number of final states used for recurrence
    recurrence_scale_max : True = max-norm scale, False = median scale (earlier version)
    tau, delta, spread_min : thresholds of the kernel class codes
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


@dataclass(frozen=True)
class EulerSweepOptions:
    """Options of the Euler-angle sweep (``euler_sample``; defaults = the published Euler sweep).

    Fields
    ------
    h                 learning rate (3e-6)
    beta              memory decay (0.98)
    one_minus_beta    1-beta as evaluated at run time (1-.98 = ONE_MINUS_BETA_RUNTIME)
    epsilon           regularizer (1e-7); the kernel uses c = epsilon/h
    burn              discarded G steps (50,000)
    measure           G steps averaged for the FTLE (50,000)
    tail              final states used for recurrence, m (1,024)
    z0                start (X, W) = START_Z0 = (0.3, 0.4, -0.3, 0.2, 0.2, 0.2)
    tangent0          initial tangent entries (1/sqrt(6) each)
    recurrence_scale  'max' (the paper's recurrence error) or 'median' (the earlier version)
    memory_floor      lower bound of W' in the tangent division (MEMORY_FLOOR = 1e-300)
    kernel_tau, kernel_delta, kernel_spread
                      thresholds of the kernel class codes (2e-4, 1e-7, 1e-5);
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

