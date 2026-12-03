"""(h, beta) atlas kernel of Figure 10: one-vector FTLE and recurrence of the final 128 states per cell.

State (X1, X2, X3, W1, W2, W3); the FTLE is per G step. The state update is that of
``model.maps.rmsprop_step``; with q = 1.0 - beta evaluated per cell, the tangent (tX, tW) is

    dW_i = ((q g_i)/s_i) dg_i + ((beta W_i)/s_i) tW_i,   s_i = max(W'_i, floor),
    tX'_i = tX_i - dg_i/den_i + (g_i/(den_i den_i)) dW_i,   den_i = W'_i + eps/h,

with dg = A tX, and FTLE = (1/measure) sum of log |(tX', dW)| over the measured steps. The kernel is
FMA-free and reproduces the arrays behind Figure 10 bit for bit.

A cell stops when the tangent norm n is not finite or n <= 0, or when
X' is not finite, and then has ftle = e1 = e2 = 0 and kind 4. Its status is 0 for a finished cell,
1 for n == 0 exactly (every tangent component underflowed, as when an origin orbit reaches exact
zero memory) and 2 for a non-finite norm or state.

With the final m = 128 states Z_k, e_p = median_k |Z_k - Z_{k-p}| / max(1, max_k |Z_k|). Lag 2
uses k = 2..m-1, and so does lag 1 by default (``recurrence_first_index`` = 2, which omits the pair
(Z_1, Z_0)). Kinds 0..4 follow the two-parameter rule of ``diagnostics.survey``. The paper's survey
classifies a stopped cell from the states of a second run of the same orbit without the tangent
(``state_tail``, ``tail_recurrence``, ``rerun_recurrence``).
"""

import math
from dataclasses import dataclass

import numpy as np

from ..constants import EPSILON, START_Z0
from ..errors import require
from ..model.maps import rmsprop_step
from ..model.spec import RMSPropMapSpec
from ..numerics import require_finite
from ._jit import jit
from .orientation import MEMORY_FLOOR, STATUS_FINITE, STATUS_NONFINITE, STATUS_UNDERFLOW, median_of


@jit
def atlas_cell(a, h, beta, eps, z0, t0, floor, burn, measure, m, first_index, tau, delta, out):
    """Compute one (h, beta) cell of the atlas and write (ftle, e1, e2, kind, status) into ``out`` (5,).

    The orbit and its tangent start at ``z0`` and ``t0`` (6,) and make ``burn`` discarded and
    ``measure`` measured G steps; ftle is per G step, and e1, e2 are the recurrence errors of the last
    ``m`` states. ``a`` is the (3, 3) Hessian; ``floor`` bounds W' below in the tangent division;
    ``first_index`` is the first k of the lag-1 differences; ``tau`` and ``delta`` are the thresholds
    of ftle and of e1, e2. The formulas and the status codes are in the docstring of kernels/atlases.py.
    """
    x = np.empty(3)
    w = np.empty(3)
    t = np.empty(6)
    for j in range(3):
        x[j] = z0[j]
        w[j] = z0[j + 3]
    for j in range(6):
        t[j] = t0[j]
    tail = np.zeros((m, 6))
    g = np.empty(3)
    dg = np.empty(3)
    wn = np.empty(3)
    dw = np.empty(3)
    xn = np.empty(3)
    tn = np.empty(3)
    logs = 0.0
    status = STATUS_FINITE
    eps_over_h = eps / h
    q = 1.0 - beta
    total = burn + measure
    for k in range(total):
        for j in range(3):
            g[j] = a[j, 0] * x[0] + a[j, 1] * x[1] + a[j, 2] * x[2]
            dg[j] = a[j, 0] * t[0] + a[j, 1] * t[1] + a[j, 2] * t[2]
            wn[j] = np.sqrt(beta * w[j] * w[j] + q * g[j] * g[j])
            safe = wn[j] if wn[j] > floor else floor
            dw[j] = q * g[j] / safe * dg[j] + beta * w[j] / safe * t[j + 3]
            den = wn[j] + eps_over_h
            xn[j] = x[j] - g[j] / den
            tn[j] = t[j] - dg[j] / den + g[j] / (den * den) * dw[j]
        norm2 = 0.0
        for j in range(3):
            norm2 += tn[j] * tn[j] + dw[j] * dw[j]
        norm = np.sqrt(norm2)
        if not np.isfinite(norm):
            status = STATUS_NONFINITE
            break
        if norm <= 0.0:
            status = STATUS_UNDERFLOW
            break
        if k >= burn:
            logs += np.log(norm)
        for j in range(3):
            x[j] = xn[j]
            w[j] = wn[j]
            t[j] = tn[j] / norm
            t[j + 3] = dw[j] / norm
        if k >= total - m:
            row = k - (total - m)
            for j in range(3):
                tail[row, j] = x[j]
                tail[row, j + 3] = w[j]
        if not (np.isfinite(x[0]) and np.isfinite(x[1]) and np.isfinite(x[2])):
            status = STATUS_NONFINITE
            break
    out[4] = status
    if status != STATUS_FINITE:
        out[0] = 0.0
        out[1] = 0.0
        out[2] = 0.0
        out[3] = 4
        return
    maxnorm = 1.0
    for k in range(m):
        s = 0.0
        for j in range(6):
            s += tail[k, j] * tail[k, j]
        r = np.sqrt(s)
        if r > maxnorm:
            maxnorm = r
    count1 = m - first_index
    count2 = m - 2
    d1 = np.empty(count1)
    d2 = np.empty(count2)
    for k in range(first_index, m):
        s1 = 0.0
        for j in range(6):
            diff = tail[k, j] - tail[k - 1, j]
            s1 += diff * diff
        d1[k - first_index] = np.sqrt(s1)
    for k in range(2, m):
        s2 = 0.0
        for j in range(6):
            diff = tail[k, j] - tail[k - 2, j]
            s2 += diff * diff
        d2[k - 2] = np.sqrt(s2)
    ftle = logs / float(measure)
    e1 = median_of(d1) / maxnorm
    e2 = median_of(d2) / maxnorm
    kind = 4
    if ftle < -tau and e1 <= delta:
        kind = 0
    elif ftle < -tau and e1 > delta and e2 <= delta:
        kind = 1
    elif abs(ftle) <= tau and e1 > delta and e2 > delta:
        kind = 2
    elif ftle > tau and e1 > delta and e2 > delta:
        kind = 3
    out[0] = ftle
    out[1] = e1
    out[2] = e2
    out[3] = kind


@dataclass(frozen=True)
class HBetaAtlasOptions:
    """Run lengths, thresholds and initial data of the (h, beta) atlas cells.

    The defaults are short settings for tests. Figure 10 uses W_0 = 0, 100,000 discarded and 10^7 measured
    G steps and tau = 2e-4 (equation (47)), passed by ``diagnostics.paper_survey`` (fig10_h_beta_atlas).
    """

    epsilon: float = EPSILON
    burn: int = 12_000  # discarded G steps
    measure: int = 8_000  # measured G steps
    tail: int = 128  # stored final states m
    recurrence_first_index: int = 2  # first k of the lag-1 differences
    tau: float = 1e-3  # FTLE threshold of the classification
    delta: float = 1e-6  # recurrence threshold of the classification
    z0: tuple = START_Z0
    tangent0: tuple = (1.0 / math.sqrt(6.0),) * 6
    memory_floor: float = MEMORY_FLOOR  # lower bound of W' in the tangent division

    def __post_init__(self):
        """Check that the run lengths, the stored tail, the initial data and the thresholds are valid."""
        require(self.measure >= 1 and self.burn >= 0, "rmsprop_dynamics:atlases:BadLengths",
                f"burn={self.burn}, measure={self.measure}")
        require(3 <= self.tail <= self.burn + self.measure, "rmsprop_dynamics:atlases:BadTail", f"tail={self.tail}")
        require(self.recurrence_first_index in (1, 2), "rmsprop_dynamics:atlases:BadFirstIndex",
                "recurrence_first_index must be 1 or 2")
        require(len(self.z0) == 6 and len(self.tangent0) == 6, "rmsprop_dynamics:atlases:WrongShape",
                "z0 and tangent0 must have 6 entries")
        require(self.tau > 0 and self.delta > 0 and self.memory_floor > 0, "rmsprop_dynamics:atlases:BadThreshold",
                "tau, delta and memory_floor must be positive")


def h_beta_grid(h_linspace=(0.1e-6, 3e-6, 193), h_extra=(1e-6, 1.06e-6, 1.92e-6), beta_linspace=(0.0, 0.999, 161)):
    """Return the grid of Figure 10 as (h, beta, cells), with beta as the slow index as in the saved grid.

    h = unique([linspace(*h_linspace), *h_extra]) (196 values) and beta = linspace(*beta_linspace).
    The shapes are (nh,), (nb,) and (nb*nh, 2); ``cells`` has columns (h, beta), and the cell of indices
    (i_beta, i_h) is row i_beta nh + i_h.
    """
    h = np.unique(np.r_[np.linspace(*h_linspace[:2], int(h_linspace[2])), list(h_extra)])
    beta = np.linspace(beta_linspace[0], beta_linspace[1], int(beta_linspace[2]))
    bb, hh = np.meshgrid(beta, h, indexing="ij")
    return h, beta, np.ascontiguousarray(np.column_stack([hh.ravel(), bb.ravel()]))


def portrait_orbit(a, h, beta, epsilon=EPSILON, z0=START_Z0, burn=12_000, keep=20_000):
    """Return the (X1, X2) orbit of one atlas panel A-F of Figure 10, a (keep, 2) array.

    The orbit of G starts at ``z0`` (6,), and the states after steps burn+1..burn+keep are kept. The
    defaults are short; for the panels fig10_h_beta_atlas passes W_0 = 0 and burn = 50,000. The
    panels of the paper used NumPy ``A @ x``; ``model.maps.rmsprop_step`` gives the same bits on the
    pinned platform. A non-finite state raises ``RmspropError``.
    """
    spec = RMSPropMapSpec(a=a, beta=beta, one_minus_beta=None, epsilon=epsilon, label="A (atlas panel)")
    z = np.array(z0, dtype=np.float64)
    require(z.shape == (6,) and int(burn) >= 0 and int(keep) >= 1, "rmsprop_dynamics:atlases:BadPortrait",
            "z0 must have 6 entries, burn >= 0 and keep >= 1")
    out = np.empty((keep, 2))
    for k in range(burn + keep):
        z = rmsprop_step(z, h, spec)
        if k >= burn:
            out[k - burn] = z[:2]
    return require_finite(out, "rmsprop_dynamics:atlases:NonFinitePortrait", "non-finite panel orbit")


@jit
def state_tail(a, h, beta, eps, z0, steps, out):
    """Run ``steps`` G steps from ``z0`` (6,) without a tangent and write the last m states into ``out`` (m, 6).

    The state update is that of ``atlas_cell``, so the orbit is the same bit for bit; this is the
    second run of a cell that stopped there. Returns 0 if every stored state is finite and 2
    (``STATUS_NONFINITE``) otherwise.
    """
    x = np.empty(3)
    w = np.empty(3)
    g = np.empty(3)
    for j in range(3):
        x[j] = z0[j]
        w[j] = z0[j + 3]
    m = out.shape[0]
    eps_over_h = eps / h
    q = 1.0 - beta
    for k in range(steps):
        for j in range(3):
            g[j] = a[j, 0] * x[0] + a[j, 1] * x[1] + a[j, 2] * x[2]
        for j in range(3):
            wn = np.sqrt(beta * w[j] * w[j] + q * g[j] * g[j])
            den = wn + eps_over_h
            x[j] = x[j] - g[j] / den
            w[j] = wn
        if k >= steps - m:
            row = k - (steps - m)
            for j in range(3):
                out[row, j] = x[j]
                out[row, j + 3] = w[j]
    for k in range(m):
        for j in range(6):
            if not np.isfinite(out[k, j]):
                return STATUS_NONFINITE
    return STATUS_FINITE


@jit
def tail_recurrence(tail, first_index, out):
    """Write the recurrence errors (e1, e2) of the stored states ``tail`` (m, 6) into ``out`` (2,).

    They are the median distances between states one and two G steps apart, divided by max(1, largest
    norm), in the arithmetic of ``atlas_cell``. Lag 1 uses k = first_index..m-1 and lag 2 k = 2..m-1.
    """
    m = tail.shape[0]
    maxnorm = 1.0
    for k in range(m):
        s = 0.0
        for j in range(6):
            s += tail[k, j] * tail[k, j]
        r = np.sqrt(s)
        if r > maxnorm:
            maxnorm = r
    d1 = np.empty(m - first_index)
    d2 = np.empty(m - 2)
    for k in range(first_index, m):
        s1 = 0.0
        for j in range(6):
            diff = tail[k, j] - tail[k - 1, j]
            s1 += diff * diff
        d1[k - first_index] = np.sqrt(s1)
    for k in range(2, m):
        s2 = 0.0
        for j in range(6):
            diff = tail[k, j] - tail[k - 2, j]
            s2 += diff * diff
        d2[k - 2] = np.sqrt(s2)
    out[0] = median_of(d1) / maxnorm
    out[1] = median_of(d2) / maxnorm


def rerun_recurrence(a, hs, betas, options=HBetaAtlasOptions()):
    """Run selected atlas cells again without the tangent and return their recurrence errors, as in the paper's survey.

    ``hs`` and ``betas`` are the (n,) parameters of the cells. Each cell makes burn + measure steps of
    G, and the last m states are used. Returns (e1, e2, status, tail_maxnorm), each of shape (n,), where
    tail_maxnorm is the largest norm of the m states; if a stored state is not finite, the status is
    2 and the other three are nan.
    """
    a = np.ascontiguousarray(a, dtype=np.float64)
    hs = np.atleast_1d(np.asarray(hs, dtype=np.float64))
    betas = np.atleast_1d(np.asarray(betas, dtype=np.float64))
    require(a.shape == (3, 3) and hs.shape == betas.shape and hs.ndim == 1, "rmsprop_dynamics:atlases:WrongShape",
            "a must be 3x3 and hs, betas 1-D of equal length")
    n = hs.shape[0]
    e1 = np.full(n, np.nan)
    e2 = np.full(n, np.nan)
    status = np.zeros(n, dtype=np.int64)
    maxnorm = np.full(n, np.nan)
    z0 = np.array(options.z0, dtype=np.float64)
    tail = np.empty((options.tail, 6))
    errors = np.empty(2)
    for i in range(n):
        status[i] = state_tail(a, hs[i], betas[i], options.epsilon, z0, options.burn + options.measure, tail)
        if status[i] == STATUS_FINITE:
            tail_recurrence(tail, options.recurrence_first_index, errors)
            e1[i], e2[i] = errors
            maxnorm[i] = float(np.max(np.sqrt(np.sum(tail * tail, axis=1))))
    return e1, e2, status, maxnorm
