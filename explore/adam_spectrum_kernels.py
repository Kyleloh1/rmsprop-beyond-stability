"""Full Lyapunov spectrum and Kaplan-Yorke dimension along one autonomous-Adam orbit, for d = 1, ..., 5.

This module is not used by the scripts that reproduce the paper. It belongs
to the Adam orbit explorer (``explore/explore_adam_orbit.py``), the Adam
counterpart of ``spectrum_kernels.py``.

Equations
---------
Autonomous Adam map G_beta1 of the paper (Section 9) on the state
z = (X_1..X_d, M_1..M_d, W_1..W_d), X = x/h, M = m/h, W = sqrt(v)/h, with
c = eps/h, p = 1 - beta1 (evaluated at run time) and q = the binary64 value
used for 1 - beta2:

    g_i  = sum_j A_ij X_j                       (summed left to right)
    M'_i = beta1 M_i + p g_i
    W'_i = sqrt( beta2 W_i W_i + q g_i g_i )
    X'_i = X_i - M'_i / (W'_i + c)

Jacobian DG_beta1 at z (den_i = W'_i + c, w_i = max(W'_i, floor)):

    b_i = q g_i / w_i,   e_i = beta2 W_i / w_i,   r_i = M'_i / den_i^2
    dX'_i/dX_j = delta_ij - p A_ij / den_i + r_i b_i A_ij
    dX'_i/dM_i = -beta1 / den_i,     dX'_i/dW_i = r_i e_i
    dM'_i/dX_j = p A_ij,             dM'_i/dM_i = beta1
    dW'_i/dX_j = b_i A_ij,           dW'_i/dW_i = e_i

All other entries are zero. These are the formulas of
``rmsprop_dynamics.model.adam`` for any d. At beta1 = 0 the M block of the
Jacobian is zero, so DG_beta1 is singular and d exponents are -infinity; the
map then reduces to RMSProp with beta = beta2, which ``spectrum_kernels``
handles. The explorer therefore requires 0 < beta1 < 1.

Spectrum, check and Kaplan-Yorke dimension: as in ``spectrum_kernels``, with
a frame of 3d columns. The QR step and the bookkeeping are
``spectrum_kernels.measure_step``.

Conventions
-----------
* State order (X_1..X_d, M_1..M_d, W_1..W_d), as ``rmsprop_dynamics.model.adam``.
* One QR step per G_beta1 step; exponents per G_beta1 step.
* Iterates are counted from the initial state (iterate 0). Iterates
  0..start-1 are discarded; the window is start..end-1.

Arithmetic
----------
binary64, no FMA, with the operation order of ``kernels.adam.adam_step9``, so
a d = 3 orbit equals the one the paper's FMA-free Adam kernels compute from
the same start. The Adam values printed in the paper (Table SM3, the Adam
survey) were computed with the fused multiply-adds of the legacy clang build
(``fp_contract='legacy_clang'``), so chaotic orbits here separate from those
after some iterations; the exponents agree statistically, not bit for bit.

Not claimed
-----------
Finite-time estimates in floating point. A positive leading exponent over a
finite window is numerical evidence, not a proof of chaos, and D_KY from one
window depends on its length.
"""

import numpy as np

from rmsprop_dynamics.kernels._jit import jit
from spectrum_kernels import MEMORY_FLOOR, check_window, measure_step, spectrum_result, window_arrays


@jit
def adam_step(z, a, beta1, beta2, q, c, znew):
    """One G_beta1 step of the state (no tangent), written to ``znew``.

    Inputs
    ------
    z     (3d,) float64 state (X, M, W)
    a     (d,d) float64 Hessian
    beta1, beta2, q, c  momentum, second-moment decay, the value used for 1-beta2, eps/h
    znew  (3d,) float64 output

    Outputs
    -------
    None (``znew`` holds G_beta1(z)).
    """
    n = a.shape[0]
    p = 1.0 - beta1
    for i in range(n):
        g = 0.0
        for j in range(n):
            g += a[i, j] * z[j]
        mp = beta1 * z[n + i] + p * g
        wi = z[2 * n + i]
        wp = np.sqrt(beta2 * wi * wi + q * g * g)
        znew[i] = z[i] - mp / (wp + c)
        znew[n + i] = mp
        znew[2 * n + i] = wp


@jit
def adam_jacobian(z, a, beta1, beta2, q, c, floor, jac, znew):
    """DG_beta1 at ``z`` (module docstring) and the step G_beta1(z).

    Inputs
    ------
    z, a, beta1, beta2, q, c  as ``adam_step``
    floor             lower bound of W' in the divisions (MEMORY_FLOOR)
    jac               (3d,3d) float64 output, DG_beta1(z)
    znew              (3d,) float64 output, G_beta1(z), equal to ``adam_step``

    Outputs
    -------
    None.
    """
    n = a.shape[0]
    p = 1.0 - beta1
    for i in range(3 * n):
        for j in range(3 * n):
            jac[i, j] = 0.0
    for i in range(n):
        g = 0.0
        for j in range(n):
            g += a[i, j] * z[j]
        mp = beta1 * z[n + i] + p * g
        wi = z[2 * n + i]
        wp = np.sqrt(beta2 * wi * wi + q * g * g)
        den = wp + c
        wd = floor if wp < floor else wp
        b = q * g / wd
        e = beta2 * wi / wd
        r = mp / (den * den)
        for j in range(n):
            jac[i, j] = -(p * a[i, j]) / den + r * (b * a[i, j])
            jac[n + i, j] = p * a[i, j]
            jac[2 * n + i, j] = b * a[i, j]
        jac[i, i] += 1.0
        jac[i, n + i] = -beta1 / den
        jac[i, 2 * n + i] = r * e
        jac[n + i, n + i] = beta1
        jac[2 * n + i, 2 * n + i] = e
        znew[i] = z[i] - mp / den
        znew[n + i] = mp
        znew[2 * n + i] = wp


@jit
def adam_spectrum_core(z, a, beta1, beta2, q, c, floor, start, stop, v, block_sums, logdet_sums, orbit,
                       keep_every):
    """Advance ``z`` to iterate ``stop``, measuring the spectrum over iterates start..stop-1.

    Inputs
    ------
    z            (3d,) float64 initial state, overwritten with iterate ``stop``
    a, beta1, beta2, q, c, floor  as ``adam_jacobian``
    start, stop, v, block_sums, logdet_sums, orbit, keep_every
                 as ``spectrum_kernels.spectrum_core``, with 3d columns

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
        adam_step(z, a, beta1, beta2, q, c, znew)
        for i in range(m):
            z[i] = znew[i]
    for t in range(start, stop):
        s = t - start
        if s % keep_every == 0 and kept < orbit.shape[0]:
            for i in range(m):
                orbit[kept, i] = z[i]
            kept += 1
        adam_jacobian(z, a, beta1, beta2, q, c, floor, jac, znew)
        bad = measure_step(jac, lu, work, v, logs, s // block, block_sums, logdet_sums)
        for i in range(m):
            z[i] = znew[i]
            if not np.isfinite(z[i]):
                bad = True
        if bad:
            return kept, t
    return kept, -1


@jit
def adam_spectrum_d1(z, a, beta1, beta2, q, c, floor, start, stop, v, block_sums, logdet_sums, orbit, keep_every):
    """d = 1: state (X_1, M_1, W_1), a 3 x 3 Jacobian, three exponents. Arguments as ``adam_spectrum_core``."""
    if z.shape[0] != 3 or a.shape[0] != 1:
        raise ValueError("adam_spectrum_d1 needs a 1x1 matrix and a state of length 3")
    return adam_spectrum_core(z, a, beta1, beta2, q, c, floor, start, stop, v, block_sums, logdet_sums, orbit,
                              keep_every)


@jit
def adam_spectrum_d2(z, a, beta1, beta2, q, c, floor, start, stop, v, block_sums, logdet_sums, orbit, keep_every):
    """d = 2: state (X_1, X_2, M_1, M_2, W_1, W_2), a 6 x 6 Jacobian. Arguments as ``adam_spectrum_core``."""
    if z.shape[0] != 6 or a.shape[0] != 2:
        raise ValueError("adam_spectrum_d2 needs a 2x2 matrix and a state of length 6")
    return adam_spectrum_core(z, a, beta1, beta2, q, c, floor, start, stop, v, block_sums, logdet_sums, orbit,
                              keep_every)


@jit
def adam_spectrum_d3(z, a, beta1, beta2, q, c, floor, start, stop, v, block_sums, logdet_sums, orbit, keep_every):
    """d = 3: state (X_1..X_3, M_1..M_3, W_1..W_3), a 9 x 9 Jacobian. Arguments as ``adam_spectrum_core``."""
    if z.shape[0] != 9 or a.shape[0] != 3:
        raise ValueError("adam_spectrum_d3 needs a 3x3 matrix and a state of length 9")
    return adam_spectrum_core(z, a, beta1, beta2, q, c, floor, start, stop, v, block_sums, logdet_sums, orbit,
                              keep_every)


@jit
def adam_spectrum_d4(z, a, beta1, beta2, q, c, floor, start, stop, v, block_sums, logdet_sums, orbit, keep_every):
    """d = 4: state (X_1..X_4, M_1..M_4, W_1..W_4), a 12 x 12 Jacobian. Arguments as ``adam_spectrum_core``."""
    if z.shape[0] != 12 or a.shape[0] != 4:
        raise ValueError("adam_spectrum_d4 needs a 4x4 matrix and a state of length 12")
    return adam_spectrum_core(z, a, beta1, beta2, q, c, floor, start, stop, v, block_sums, logdet_sums, orbit,
                              keep_every)


@jit
def adam_spectrum_d5(z, a, beta1, beta2, q, c, floor, start, stop, v, block_sums, logdet_sums, orbit, keep_every):
    """d = 5: state (X_1..X_5, M_1..M_5, W_1..W_5), a 15 x 15 Jacobian. Arguments as ``adam_spectrum_core``."""
    if z.shape[0] != 15 or a.shape[0] != 5:
        raise ValueError("adam_spectrum_d5 needs a 5x5 matrix and a state of length 15")
    return adam_spectrum_core(z, a, beta1, beta2, q, c, floor, start, stop, v, block_sums, logdet_sums, orbit,
                              keep_every)


def adam_spectrum_kernel(d):
    """The Adam QR kernel for dimension ``d``.

    Inputs
    ------
    d : int, 1 to 5

    Outputs
    -------
    one of ``adam_spectrum_d1`` ... ``adam_spectrum_d5``.
    """
    if d == 1:
        return adam_spectrum_d1
    elif d == 2:
        return adam_spectrum_d2
    elif d == 3:
        return adam_spectrum_d3
    elif d == 4:
        return adam_spectrum_d4
    elif d == 5:
        return adam_spectrum_d5
    raise ValueError(f"d = {d}; the explorer supports d = 1, 2, 3, 4, 5")


def adam_lyapunov_spectrum(z0, a, h, beta1, start, end, beta2=0.98, one_minus_beta2=None, epsilon=1e-7,
                           blocks=10, keep=100_000, floor=MEMORY_FLOOR):
    """Orbit of G_beta1 from ``z0`` with its full Lyapunov spectrum over the window start..end-1.

    Inputs
    ------
    z0     (3d,) initial state (X_1..X_d, M_1..M_d, W_1..W_d), normalized variables
    a      (d,d) symmetric positive definite Hessian, d = 1..5
    h      learning rate (> 0); c = epsilon/h
    beta1  momentum, 0 < beta1 < 1
    start  first measured iterate (>= 0); end  end of the window (> start)
    beta2  second-moment decay (0.98); one_minus_beta2  the value used for
           1 - beta2 (None: 1.0 - beta2 evaluated at run time)
    epsilon, blocks, keep, floor  as ``spectrum_kernels.lyapunov_spectrum``

    Outputs
    -------
    dict as ``spectrum_kernels.lyapunov_spectrum``, with 3d exponents per G_beta1 step.
    """
    a = np.ascontiguousarray(a, dtype=np.float64)
    d = a.shape[0]
    z = np.array(z0, dtype=np.float64)
    if a.shape != (d, d) or z.shape != (3 * d,):
        raise ValueError(f"a must be d x d and z0 of length 3d (got {a.shape}, {z.shape})")
    if not 0.0 < beta1 < 1.0:
        raise ValueError(f"beta1 = {beta1}; need 0 < beta1 < 1 (at beta1 = 0 use the RMSProp explorer)")
    check_window(h, start, end, blocks, keep)
    q = 1.0 - beta2 if one_minus_beta2 is None else float(one_minus_beta2)
    c = epsilon / h
    v, block_sums, logdet_sums, orbit, stride = window_arrays(3 * d, start, end, blocks, keep)
    kept, first_bad = adam_spectrum_kernel(d)(z, a, float(beta1), float(beta2), q, c, float(floor), int(start),
                                              int(end), v, block_sums, logdet_sums, orbit, int(stride))
    result = spectrum_result(d, h, start, end, block_sums, logdet_sums, orbit[:kept], stride, z, first_bad)
    result["beta1"] = beta1
    return result
