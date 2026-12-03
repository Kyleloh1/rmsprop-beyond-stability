"""Hessian-orientation survey kernels of Figure 9: one-vector FTLE and tail recurrence errors.

State (X1..Xd, W1..Wd); rates are per G step. ``tangent_step`` is one G step with a normalized
tangent t = (tX, tW), with q = 1-beta, c = eps/h, sums from 0 in index order and, for each i,

    g = (A X)_i,  dg = (A tX)_i,  W' = sqrt((beta W_i) W_i + (q g) g),  den = W' + c,
    dW = ((beta W_i) tW_i + (q g) dg) / max(W', floor),  X' = X_i - g/den,
    tX' = (tX_i - dg/den) + (g dW)/(den den),  tW' = dW,
    n = sqrt(sum_i ((tX'_i tX'_i) + (dW dW))),  t <- (tX', tW')/n,  return log n.

Its state part is ``model.maps.rmsprop_step``; the scalar form stays because the tangent formula
and guard differ from ``model.maps.rmsprop_jacobian``. Over the final m = 1024 states,
e_p = median_k |Z_k - Z_{k-p}| / max(1, max_k |Z_k|) for p = 1, 2 (m-1 and m-2 differences).
``recurrence_scale`` = 'median' divides by max(1, median_k |Z_k|) instead; this changes 48,745
denominators and no class.

Status codes are 0 finite, 1 tangent underflow (norm exactly 0, used by the atlas kernel) and
2 non-finite. The kernel class codes 2 fixed, 3 period two, 4 chaos, 5 invariant circle, 6 other
convergent and 7 not classified, with the ``tail_spread``, are kept only for comparison; the figure
uses ``diagnostics.survey.classify_survey``.

These FMA-free kernels reproduce the arrays behind Figure 9 bit for bit. A square is x*x and the
floor is ``floor if w < floor else w``.
"""

import math
from dataclasses import dataclass

import numpy as np

from ..constants import BETA, EPSILON, ONE_MINUS_BETA_RUNTIME, START_Z0
from ..errors import require
from ._jit import jit

MEMORY_FLOOR = 1e-300
"""Lower bound of W' in the division of the tangent formula, so that W' = 0 does not divide by zero."""


STATUS_FINITE, STATUS_UNDERFLOW, STATUS_NONFINITE = 0, 1, 2


@jit
def tangent_step(z, t, a, beta, q, c, floor, zn, tn):
    """Apply one G step to the state ``z`` and the tangent ``t`` (2d,) in place; return the log of t's growth.

    ``t`` is normalized after the step. The formulas are in the module docstring. q is the binary64
    value used for 1-beta and c = eps/h; ``zn`` and ``tn`` are (2d,) work arrays.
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
    """Return the median of a 1-D array, with the rounding of the saved arrays.

    It is the middle value, or (a + b)/2 of the middle pair.
    """
    a = np.sort(values)
    n = a.shape[0]
    if n % 2 == 1:
        return a[n // 2]
    return (a[n // 2 - 1] + a[n // 2]) / 2.0


@jit
def euler_sample(a, z0, t0, beta, q, c, floor, burn, measure, m, recurrence_scale_max, tau, delta, spread_min,
                 out):
    """Run one sample of the orientation survey, for one Hessian ``a`` (3, 3), and fill ``out`` (10,).

    The orbit of G and its tangent start at ``z0`` and ``t0`` and make ``burn`` discarded and ``measure``
    measured steps; the last ``m`` states give the recurrence errors. ``out`` is (lle per G step, e1, e2,
    spread, scale_max, scale_median, median_d1, median_d2, kernel_code, status), with status 0 finite
    and 2 non-finite: e1, e2 are the median distances median_d1, median_d2 of states one and two steps
    apart, divided by scale_max, or by scale_median if ``recurrence_scale_max`` is False; spread is the
    root of the total variance of the states, divided by scale_median. ``tau``, ``delta`` and
    ``spread_min`` enter kernel_code only.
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
    median_scale = med_norm if 1.0 < med_norm else 1.0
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
    recurrence = scale if recurrence_scale_max else median_scale
    lle = s / float(measure)
    p1 = md1 / recurrence
    p2 = md2 / recurrence
    spread = np.sqrt(var) / median_scale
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
    out[5] = median_scale
    out[6] = md1
    out[7] = md2
    out[8] = code
    out[9] = STATUS_FINITE if finite else STATUS_NONFINITE


@dataclass(frozen=True)
class EulerSweepOptions:
    """Map constants, run lengths and initial data of ``euler_sample``.

    The defaults are short settings for tests. Figure 9 uses W_0 = 0, 100,000 discarded and 10^7 measured
    G steps, passed by ``diagnostics.paper_survey`` (fig09_hessian_orientation_atlas).
    """

    h: float = 3e-6
    beta: float = BETA
    one_minus_beta: float = ONE_MINUS_BETA_RUNTIME  # 1 - .98 evaluated at run time
    epsilon: float = EPSILON  # the kernel uses c = epsilon/h
    burn: int = 50_000  # discarded G steps
    measure: int = 50_000  # G steps averaged for the FTLE
    tail: int = 1024  # final states m used for recurrence
    z0: tuple = START_Z0
    tangent0: tuple = (1.0 / math.sqrt(6.0),) * 6
    recurrence_scale: str = "max"  # 'max' (the paper's recurrence error) or 'median' (module docstring)
    memory_floor: float = MEMORY_FLOOR  # lower bound of W' in the tangent division
    kernel_tau: float = 2e-4  # thresholds of the kernel class codes only; they do not affect lle, e1, e2
    kernel_delta: float = 1e-7
    kernel_spread: float = 1e-5

    def __post_init__(self):
        """Check that the parameters, the run lengths and the initial data are valid."""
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

