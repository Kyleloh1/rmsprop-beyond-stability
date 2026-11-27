"""Full Lyapunov spectrum and Kaplan-Yorke dimension along one RMSProp orbit, for d = 1, ..., 5.

This module is not used by the scripts that reproduce the paper. It belongs
to the orbit explorer (``explore/explore_orbit.py``), which lets a reader
choose the dimension, the matrix, the learning rate, the initial state and
the window of iterates.

Equations
---------
Normalized RMSProp map G on the state z = (X_1..X_d, W_1..W_d), with
c = eps/h and q = the binary64 value used for 1 - beta:

    g_i  = sum_j A_ij X_j                       (summed left to right)
    W'_i = sqrt( beta W_i W_i + q g_i g_i )
    X'_i = X_i - g_i / (W'_i + c)

Jacobian DG at z (den_i = W'_i + c, w_i = max(W'_i, floor)):

    b_i = q g_i / w_i,   e_i = beta W_i / w_i
    kappa_i = 1/den_i - g_i b_i / den_i^2,   mu_i = g_i e_i / den_i^2
    dX'_i/dX_j = delta_ij - kappa_i A_ij,    dX'_i/dW_i = mu_i
    dW'_i/dX_j = b_i A_ij,                   dW'_i/dW_i = e_i

All other entries are zero. The floor (1e-300) only matters when W'_i = 0,
which happens when the orbit has reached the origin.

Spectrum: a frame of 2d columns starts at the identity. At every G step of
the measured window it is multiplied by DG and orthonormalized by the
two-pass modified Gram-Schmidt of ``kernels.trajectories.mgs_qr``. The j-th
exponent is the mean of log r_jj over the window, per G step. The window is
split into blocks, and the spread of the block means is reported.

Check: the sum of the exponents equals the mean of log|det DG|, which is
computed separately by Gaussian elimination with partial pivoting.

Kaplan-Yorke dimension: with the exponents in decreasing order and partial
sums S_j = lambda_1 + ... + lambda_j, let k be the largest j with S_j >= 0.
Then D_KY = k + S_k / |lambda_{k+1}| (D_KY = 0 if lambda_1 < 0, and 2d if
S_{2d} >= 0).

Conventions
-----------
* State order (X_1..X_d, W_1..W_d); the state map is the normalized G of the
  paper. One QR step per G step; exponents per G step.
* Iterates are counted from the initial state (iterate 0). Iterates
  0..start-1 are discarded; the window is start..end-1.

Arithmetic
----------
binary64, no FMA. The sums g_i are formed left to right, as in
``kernels.trajectories.step3`` for d = 3, so a d = 3 orbit equals the one the
paper's kernels compute from the same start.

Not claimed
-----------
Finite-time estimates in floating point. A positive leading exponent over a
finite window is numerical evidence, not a proof of chaos, and D_KY from one
window depends on its length.
"""

import numpy as np

from rmsprop_dynamics.kernels._jit import jit
from rmsprop_dynamics.kernels.trajectories import mgs_qr

MEMORY_FLOOR = 1e-300


@jit
def g_step(z, a, beta, q, c, znew):
    """One G step of the state (no tangent), written to ``znew``.

    Inputs
    ------
    z     (2d,) float64 state
    a     (d,d) float64 Hessian
    beta, q, c  memory decay, the value used for 1-beta, eps/h
    znew  (2d,) float64 output

    Outputs
    -------
    None (``znew`` holds G(z)).
    """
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
    """DG at ``z`` (module docstring) and the step G(z).

    Inputs
    ------
    z, a, beta, q, c  as ``g_step``
    floor             lower bound of W' in the divisions (MEMORY_FLOOR)
    jac               (2d,2d) float64 output, DG(z)
    znew              (2d,) float64 output, G(z), equal to ``g_step``

    Outputs
    -------
    None.
    """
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
    """log|det jac| by Gaussian elimination with partial pivoting on a copy.

    Inputs
    ------
    jac  (m,m) float64 matrix (not modified)
    lu   (m,m) float64 work array

    Outputs
    -------
    float, sum of log|pivot| (-inf if a pivot is zero).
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
    """One QR step of the frame: v <- QR(jac v), with the logs added to block ``b``.

    Inputs
    ------
    jac          (m,m) float64 Jacobian at the current iterate
    lu, work     (m,m) float64 work arrays
    v            (m,m) float64 orthonormal frame, overwritten by the next one
    logs         (m,) float64 output, log r_jj of this step
    b            block index (values past the last block go to the last block)
    block_sums   (nblocks, m) float64, log r_jj added to row b
    logdet_sums  (nblocks,) float64, log|det jac| added to entry b

    Outputs
    -------
    True if log|det jac| or some log r_jj is not finite.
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
    """Advance ``z`` to iterate ``stop``, measuring the spectrum over iterates start..stop-1.

    Inputs
    ------
    z            (2d,) float64 initial state, overwritten with iterate ``stop``
    a, beta, q, c, floor  as ``g_jacobian``
    start, stop  first measured iterate and end of the window (0 <= start < stop)
    v            (2d,2d) float64 orthonormal frame (identity), propagated in place
    block_sums   (nblocks, 2d) float64 zeros; log r_jj of iterate t is added to
                 block (t - start) // ((stop - start) // nblocks), the last
                 block absorbing the remainder
    logdet_sums  (nblocks,) float64 zeros; log|det DG| per block, the same way
    orbit        (kmax, 2d) float64; iterates start, start + keep_every, ... are stored
    keep_every   stride of the stored iterates (>= 1)

    Outputs
    -------
    (kept, first_bad): the number of stored iterates, and the first iterate
    whose step gave a non-finite state or log r_jj (-1 if none).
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
    """The QR kernel for dimension ``d``.

    Inputs
    ------
    d : int, 1 to 5

    Outputs
    -------
    one of ``spectrum_d1`` ... ``spectrum_d5``.
    """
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
    """Kaplan-Yorke dimension of a Lyapunov spectrum (module docstring).

    Inputs
    ------
    exponents : sequence of floats (any order)

    Outputs
    -------
    float D_KY, between 0 and len(exponents).
    """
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
    """Orbit of G from ``z0`` with its full Lyapunov spectrum over the window start..end-1.

    Inputs
    ------
    z0     (2d,) initial state (X_1..X_d, W_1..W_d), normalized variables
    a      (d,d) symmetric positive definite Hessian, d = 1..5
    h      learning rate (> 0); c = epsilon/h
    start  first measured iterate (>= 0); end  end of the window (> start)
    beta   memory decay (0.98); one_minus_beta  the value used for 1 - beta
           (None: 1.0 - beta evaluated at run time)
    epsilon  regularizer (1e-7)
    blocks   number of blocks for the spread of the estimates (10; at most end - start)
    keep     largest number of stored iterates of the window (100,000)
    floor    lower bound of W' in the Jacobian divisions (1e-300)

    Outputs
    -------
    dict with
      exponents      (2d,) mean of log r_jj per G step over the window
      block_exponents (blocks, 2d) the same per block
      sum_check      (sum of the exponents, mean log|det DG|)
      kaplan_yorke   D_KY of ``exponents``
      orbit          (k, 2d) iterates start, start + stride, ...; stride
      final_state    iterate ``end`` (or the last finite one)
      first_bad      first iterate with a non-finite value (-1 if none)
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
    """Frame, block sums and orbit buffer for a window of iterates start..end-1 and m exponents.

    Outputs
    -------
    (v, block_sums, logdet_sums, orbit, stride): the identity frame, zero sums,
    an orbit buffer of at most ``keep`` rows and the stride of the stored iterates.
    """
    stride = max(1, -(-(end - start) // keep))
    orbit = np.empty((min(keep, -(-(end - start) // stride)), m))
    return np.eye(m), np.zeros((blocks, m)), np.zeros(blocks), orbit, stride


def spectrum_result(d, h, start, end, block_sums, logdet_sums, orbit, stride, final_state, first_bad):
    """Exponents, block exponents, sum check and D_KY from the sums of a kernel (``lyapunov_spectrum`` output)."""
    blocks = block_sums.shape[0]
    length = (end - start) // blocks
    sizes = np.full(blocks, float(length))
    sizes[-1] = (end - start) - length * (blocks - 1)
    block_exponents = block_sums / sizes[:, None]
    exponents = block_sums.sum(axis=0) / (end - start)
    return dict(d=d, h=h, start=start, end=end, exponents=exponents, block_exponents=block_exponents,
                sum_check=(float(exponents.sum()), float(logdet_sums.sum() / (end - start))),
                kaplan_yorke=kaplan_yorke(exponents) if first_bad < 0 else float("nan"),
                orbit=orbit, stride=stride, final_state=final_state, first_bad=int(first_bad))
