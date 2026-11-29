"""Lyapunov spectrum and Kaplan-Yorke dimension along one RMSProp orbit, d = 1..5 (explore_orbit.py).

Not used by the scripts that reproduce the paper. Normalized map G on z = (X_1..X_d, W_1..W_d), with
c = eps/h and q = the binary64 value used for 1 - beta:

    g_i = sum_j A_ij X_j (left to right),  W'_i = sqrt(beta W_i W_i + q g_i g_i),  X'_i = X_i - g_i/(W'_i + c).

Jacobian, with den_i = W'_i + c, w_i = max(W'_i, floor), b_i = q g_i/w_i, e_i = beta W_i/w_i,
kappa_i = 1/den_i - g_i b_i/den_i^2 and mu_i = g_i e_i/den_i^2:

    dX'_i/dX_j = delta_ij - kappa_i A_ij,  dX'_i/dW_i = mu_i,  dW'_i/dX_j = b_i A_ij,  dW'_i/dW_i = e_i,

all other entries zero; the floor (1e-300) matters only once the orbit has reached the origin. A frame of
2d columns starts at the identity and at every G step of the window is multiplied by DG and orthonormalized
by the two-pass modified Gram-Schmidt of kernels.trajectories.mgs_qr; the j-th exponent is the mean of
log r_jj per G step, and the spread of the block means is reported. The sum of the exponents is checked
against the mean of log|det DG| from Gaussian elimination. D_KY = k + S_k/|lambda_{k+1}|, with S_j the
partial sums of the exponents in decreasing order and k the largest j with S_j >= 0 (0 if lambda_1 < 0,
2d if S_2d >= 0). Iterates count from the initial state (iterate 0); the window is start..end-1.
Binary64 without FMA, g_i summed left to right as in kernels.trajectories.step3, so a d = 3 orbit equals the
one the paper's kernels compute from the same start.
"""

import numpy as np

from rmsprop_dynamics.kernels._jit import jit
from rmsprop_dynamics.kernels.trajectories import mgs_qr

MEMORY_FLOOR = 1e-300


@jit
def g_step(z, a, beta, q, c, znew):
    """One G step of the (2d,) state z with Hessian a, written to znew; q is the value used for 1 - beta, c = eps/h."""
    n = a.shape[0]
    for i in range(n):
        g = 0.0
        for j in range(n):
            g += a[i, j] * z[j]
        wi = z[n + i]
        w = np.sqrt(beta * wi * wi + q * g * g)
        znew[i] = z[i] - g / (w + c)
        znew[n + i] = w


@jit
def g_jacobian(z, a, beta, q, c, floor, jac, znew):
    """DG(z) into jac (2d, 2d) and G(z) into znew, equal to g_step's; floor bounds W' below in the divisions."""
    n = a.shape[0]
    for i in range(2 * n):
        for j in range(2 * n):
            jac[i, j] = 0.0
    for i in range(n):
        g = 0.0
        for j in range(n):
            g += a[i, j] * z[j]
        wi = z[n + i]
        w = np.sqrt(beta * wi * wi + q * g * g)
        den = w + c
        wd = floor if w < floor else w
        b = q * g / wd
        e = beta * wi / wd
        kappa = 1.0 / den - g * b / (den * den)
        mu = g * e / (den * den)
        for j in range(n):
            jac[i, j] = -kappa * a[i, j]
            jac[n + i, j] = b * a[i, j]
        jac[i, i] += 1.0
        jac[i, n + i] = mu
        jac[n + i, n + i] = e
        znew[i] = z[i] - g / den
        znew[n + i] = w


@jit
def log_abs_det(jac, lu):
    """log|det jac| (sum of log|pivot|, -inf at a zero pivot) by Gaussian elimination with partial pivoting.

    jac is not modified; lu is an (m, m) work array.
    """
    m = jac.shape[0]
    for i in range(m):
        for j in range(m):
            lu[i, j] = jac[i, j]
    total = 0.0
    for k in range(m):
        p = k
        best = abs(lu[k, k])
        for i in range(k + 1, m):
            if abs(lu[i, k]) > best:
                best = abs(lu[i, k])
                p = i
        if best == 0.0:
            return -np.inf
        if p != k:
            for j in range(m):
                tmp = lu[k, j]
                lu[k, j] = lu[p, j]
                lu[p, j] = tmp
        total += np.log(best)
        for i in range(k + 1, m):
            f = lu[i, k] / lu[k, k]
            for j in range(k, m):
                lu[i, j] -= f * lu[k, j]
    return total


@jit
def measure_step(jac, lu, work, v, logs, b, block_sums, logdet_sums):
    """One QR step v <- QR(jac v) of the (m, m) frame, adding log r_jj and log|det jac| to block b.

    logs receives the log r_jj of this step; b past the last block goes to the last block. Returns True if
    log|det jac| or some log r_jj is not finite.
    """
    m = jac.shape[0]
    nblocks = block_sums.shape[0]
    ld = log_abs_det(jac, lu)
    for i in range(m):
        for j in range(m):
            acc = 0.0
            for l in range(m):
                acc += jac[i, l] * v[l, j]
            work[i, j] = acc
    for i in range(m):
        for j in range(m):
            v[i, j] = work[i, j]
    mgs_qr(v, logs)
    if b >= nblocks:
        b = nblocks - 1
    bad = not np.isfinite(ld)
    for j in range(m):
        block_sums[b, j] += logs[j]
        if not np.isfinite(logs[j]):
            bad = True
    logdet_sums[b] += ld
    return bad


@jit
def spectrum_core(z, a, beta, q, c, floor, start, stop, v, block_sums, logdet_sums, orbit, keep_every):
    """Advance z to iterate stop, measuring the spectrum over iterates start..stop-1.

    z (2d,) is overwritten with iterate stop and v, the (2d, 2d) identity frame, is propagated in place. The logs
    of iterate t go to block (t - start) // ((stop - start) // nblocks) of block_sums (nblocks, 2d) and
    logdet_sums (nblocks,), the last block absorbing the remainder; iterates start, start + keep_every, ... are
    stored in orbit. Returns (kept, first_bad): the number of stored iterates and the first iterate whose step
    gave a non-finite value (-1 if none).
    """
    m = z.shape[0]
    block = (stop - start) // block_sums.shape[0]
    jac = np.empty((m, m))
    lu = np.empty((m, m))
    work = np.empty((m, m))
    znew = np.empty(m)
    logs = np.empty(m)
    kept = 0
    for t in range(start):
        g_step(z, a, beta, q, c, znew)
        for i in range(m):
            z[i] = znew[i]
    for t in range(start, stop):
        s = t - start
        if s % keep_every == 0 and kept < orbit.shape[0]:
            for i in range(m):
                orbit[kept, i] = z[i]
            kept += 1
        g_jacobian(z, a, beta, q, c, floor, jac, znew)
        bad = measure_step(jac, lu, work, v, logs, s // block, block_sums, logdet_sums)
        for i in range(m):
            z[i] = znew[i]
            if not np.isfinite(z[i]):
                bad = True
        if bad:
            return kept, t
    return kept, -1


@jit
def spectrum_d1(z, a, beta, q, c, floor, start, stop, v, block_sums, logdet_sums, orbit, keep_every):
    """d = 1: state (X_1, W_1), a 2 x 2 Jacobian, two exponents. Arguments as ``spectrum_core``."""
    if z.shape[0] != 2 or a.shape[0] != 1:
        raise ValueError("spectrum_d1 needs a 1x1 matrix and a state of length 2")
    return spectrum_core(z, a, beta, q, c, floor, start, stop, v, block_sums, logdet_sums, orbit, keep_every)


@jit
def spectrum_d2(z, a, beta, q, c, floor, start, stop, v, block_sums, logdet_sums, orbit, keep_every):
    """d = 2: state (X_1, X_2, W_1, W_2), a 4 x 4 Jacobian, four exponents. Arguments as ``spectrum_core``."""
    if z.shape[0] != 4 or a.shape[0] != 2:
        raise ValueError("spectrum_d2 needs a 2x2 matrix and a state of length 4")
    return spectrum_core(z, a, beta, q, c, floor, start, stop, v, block_sums, logdet_sums, orbit, keep_every)


@jit
def spectrum_d3(z, a, beta, q, c, floor, start, stop, v, block_sums, logdet_sums, orbit, keep_every):
    """d = 3: state (X_1..X_3, W_1..W_3), a 6 x 6 Jacobian, six exponents. Arguments as ``spectrum_core``."""
    if z.shape[0] != 6 or a.shape[0] != 3:
        raise ValueError("spectrum_d3 needs a 3x3 matrix and a state of length 6")
    return spectrum_core(z, a, beta, q, c, floor, start, stop, v, block_sums, logdet_sums, orbit, keep_every)


@jit
def spectrum_d4(z, a, beta, q, c, floor, start, stop, v, block_sums, logdet_sums, orbit, keep_every):
    """d = 4: state (X_1..X_4, W_1..W_4), an 8 x 8 Jacobian, eight exponents. Arguments as ``spectrum_core``."""
    if z.shape[0] != 8 or a.shape[0] != 4:
        raise ValueError("spectrum_d4 needs a 4x4 matrix and a state of length 8")
    return spectrum_core(z, a, beta, q, c, floor, start, stop, v, block_sums, logdet_sums, orbit, keep_every)


@jit
def spectrum_d5(z, a, beta, q, c, floor, start, stop, v, block_sums, logdet_sums, orbit, keep_every):
    """d = 5: state (X_1..X_5, W_1..W_5), a 10 x 10 Jacobian, ten exponents. Arguments as ``spectrum_core``."""
    if z.shape[0] != 10 or a.shape[0] != 5:
        raise ValueError("spectrum_d5 needs a 5x5 matrix and a state of length 10")
    return spectrum_core(z, a, beta, q, c, floor, start, stop, v, block_sums, logdet_sums, orbit, keep_every)


def spectrum_kernel(d):
    """The QR kernel spectrum_d1 ... spectrum_d5 for dimension d."""
    if d == 1:
        return spectrum_d1
    elif d == 2:
        return spectrum_d2
    elif d == 3:
        return spectrum_d3
    elif d == 4:
        return spectrum_d4
    elif d == 5:
        return spectrum_d5
    raise ValueError(f"d = {d}; the explorer supports d = 1, 2, 3, 4, 5")


def kaplan_yorke(exponents):
    """Kaplan-Yorke dimension of a Lyapunov spectrum given in any order, between 0 and its length."""
    lam = np.sort(np.asarray(exponents, dtype=np.float64))[::-1]
    partial = np.cumsum(lam)
    if lam[0] < 0:
        return 0.0
    k = int(np.max(np.nonzero(partial >= 0)[0])) + 1
    if k == lam.size:
        return float(lam.size)
    return k + float(partial[k - 1]) / abs(float(lam[k]))


def lyapunov_spectrum(z0, a, h, start, end, beta=0.98, one_minus_beta=None, epsilon=1e-7,
                      blocks=10, keep=100_000, floor=MEMORY_FLOOR):
    """Orbit of G from z0 with its full Lyapunov spectrum over the window start..end-1.

    z0 is the (2d,) normalized state and a the (d, d) symmetric positive definite Hessian; one_minus_beta None
    means 1.0 - beta at run time; blocks (at most end - start) sets the spread of the estimates, keep the largest
    number of stored iterates and floor the lower bound of W' in the Jacobian divisions. Returns a dict with
    exponents (2d,) per G step, block_exponents (blocks, 2d), sum_check (sum of the exponents, mean log|det DG|),
    kaplan_yorke, orbit (k, 2d) of iterates start, start + stride, ..., stride, final_state (iterate end or the
    last finite one) and first_bad (-1 if none).
    """
    a = np.ascontiguousarray(a, dtype=np.float64)
    d = a.shape[0]
    z = np.array(z0, dtype=np.float64)
    if a.shape != (d, d) or z.shape != (2 * d,):
        raise ValueError(f"a must be d x d and z0 of length 2d (got {a.shape}, {z.shape})")
    check_window(h, start, end, blocks, keep)
    q = 1.0 - beta if one_minus_beta is None else float(one_minus_beta)
    c = epsilon / h
    v, block_sums, logdet_sums, orbit, stride = window_arrays(2 * d, start, end, blocks, keep)
    kept, first_bad = spectrum_kernel(d)(z, a, float(beta), q, c, float(floor), int(start), int(end), v,
                                         block_sums, logdet_sums, orbit, int(stride))
    return spectrum_result(d, h, start, end, block_sums, logdet_sums, orbit[:kept], stride, z, first_bad)


def check_window(h, start, end, blocks, keep):
    """Raise ValueError unless h > 0, 0 <= start < end, 1 <= blocks <= end - start and keep >= 1."""
    if not (h > 0 and 0 <= start < end and 1 <= blocks <= end - start and keep >= 1):
        raise ValueError("need h > 0, 0 <= start < end, 1 <= blocks <= end - start, keep >= 1")


def window_arrays(m, start, end, blocks, keep):
    """Identity frame, zero block sums and an orbit buffer of at most keep rows, for m exponents.

    Returns (v, block_sums, logdet_sums, orbit, stride).
    """
    stride = max(1, -(-(end - start) // keep))
    orbit = np.empty((min(keep, -(-(end - start) // stride)), m))
    return np.eye(m), np.zeros((blocks, m)), np.zeros(blocks), orbit, stride


def spectrum_result(d, h, start, end, block_sums, logdet_sums, orbit, stride, final_state, first_bad):
    """Exponents, block exponents, sum check and D_KY from the sums of a kernel, as lyapunov_spectrum returns them.

    After an early stop at iterate first_bad the sums hold the steps start..first_bad, and every mean divides by
    the steps actually summed (``measured_steps``); a block with no summed step is NaN.
    """
    blocks = block_sums.shape[0]
    length = (end - start) // blocks
    first = start + length * np.arange(blocks)  # first iterate of each block
    sizes = np.full(blocks, float(length))
    sizes[-1] = (end - start) - length * (blocks - 1)
    measured = end - start if first_bad < 0 else first_bad - start + 1
    sizes = np.clip(np.minimum(sizes, start + measured - first), 0, None)
    with np.errstate(invalid="ignore", divide="ignore"):
        block_exponents = np.where(sizes[:, None] > 0, block_sums / sizes[:, None], np.nan)
    exponents = block_sums.sum(axis=0) / measured
    return dict(d=d, h=h, start=start, end=end, measured_steps=int(measured), exponents=exponents,
                block_exponents=block_exponents,
                sum_check=(float(exponents.sum()), float(logdet_sums.sum() / measured)),
                kaplan_yorke=kaplan_yorke(exponents) if first_bad < 0 else float("nan"),
                orbit=orbit, stride=stride, final_state=final_state, first_bad=int(first_bad))
