"""Long QR Lyapunov runs of P = G o G, with exact power-of-two rescaling near the origin.

numba kernels for the leading Lyapunov exponents of single orbits over
10^6 to 10^8 returns of P: the long-protocol strip of Figure 3(b) and
supplement Figure SM1, and the h = 1.06e-6 estimate of supplement Tables SM3
and SM7. They are ports of ``g_step``, ``g_step_tangent``, ``p_advance_rs``,
``p_qr_rs``, ``generic_frame``, ``fig3b_lanes`` and ``spectrum_runs`` of the
private investigation script ``lyap_kernels.py`` (see Legacy source), with
the same operation order.

Equations
---------
One step G (d = 3, epsilon outside), i = 0, 1, 2, in the operation order of
``kernels.trajectories.step3``:

    g_i  = (A_i0 X_0 + A_i1 X_1) + A_i2 X_2
    W'_i = sqrt( ((beta W_i) W_i) + ((q g_i) g_i) )          q = binary64 value of 1 - beta
    den  = W'_i + eps/h
    X'_i = X_i - g_i/den

Tangent step for each column v = (v_X, v_W) of a frame, with the Jacobian at
the pre-step state applied without forming DG:

    b_i = (q g_i)/W'_i,   c_i = (beta W_i)/W'_i
    kappa_i = 1/den - (g_i b_i)/(den den),   mu_i = (g_i c_i)/(den den)
    u_i   = (A_i0 v_0 + A_i1 v_1) + A_i2 v_2
    v_X'_i = (v_i - kappa_i u_i) + mu_i v_{W,i}
    v_W'_i = b_i u_i + c_i v_{W,i}

QR: after every P return the frame is orthonormalized by the two-pass
modified Gram-Schmidt ``kernels.trajectories.mgs_qr``; log r_jj is added to
the current block. Block rates are block sums divided by the block length
(per P return); dividing by 2 gives rates per G step.

Rescaling (``tiny`` > 0): after every P return, if 0 < max_k |z_k| < tiny,
the state is multiplied by ``factor``. The defaults of the callers are
tiny = 2^-332 and factor = 2^200. On such states W' < 1e-100, so
W' + eps/h rounds to eps/h; the computed map is then
G(X, W) = (X - AX/c, sqrt(beta W^2 + q (AX)^2)) with c = eps/h, which is
positively homogeneous of degree one and commutes exactly with the scaling
(squares, square roots and the scaling only shift binary exponents). After
the scaling max|z| < 2^-132, still in that regime. The tangent coefficients
are homogeneous of degree zero up to the terms (g b)/(den den) and
(g c)/(den den), which are below 1e-40 relative there. The rescaling removes
the underflow of W*W below h_* (W < 1e-154 after about 17,000 P returns at
h = 1e-7), which otherwise freezes W at 0 and reports log beta instead of
(1/2) log beta. tiny = 0 disables it.

Frames: 'identity' starts the k columns at e_1, ..., e_k. 'generic' (k <= 2)
starts them at (1,1,1,1,1,1)/sqrt(6) and (1,-1,1,-1,1,-1)/sqrt(6). Near the
origin the W subspace is invariant and, once X has underflowed relative to W,
the X subspace is too (b = q g/W' is exactly 0), so a frame that starts in
the X subspace would never see the W exponents.

Conventions
-----------
* State order (X1, X2, X3, W1, W2, W3); frames are (6, k) arrays, columns
  in exponent order.
* Time is counted in P returns; kernel rates are per P return. The Python
  API (``ensemble.lyapunov_protocols``) converts to per G step.
* Burn, warm-up and measurement lengths are numbers of P returns.

Arithmetic
----------
binary64, no FMA (numba fastmath=False, checked on the assembly by the
tests); libm sqrt and log; sums from 0 in index order. The state update is
bit for bit that of ``kernels.trajectories.step3`` (tested). The tangent
update rounds differently from ``step3``'s explicit Jacobian product, so the
exponents agree with the ``trajectories`` kernel to rounding only.

Not claimed
-----------
Finite-time Lyapunov estimates of floating-point orbits; floating-point
only, no interval enclosure; no proof of chaos, attraction or of the sign of
any exponent.

Legacy source
-------------
investigations/section7_lyapunov_2026-11-18/scripts/lyap_kernels.py
(g_step, g_step_tangent, _rescale, p_advance_rs, p_qr_rs, reset_frame,
generic_frame, fig3b_lanes, spectrum_runs; SHA-256 35b523fe...a4ad).

References
----------
G. Benettin, L. Galgani, A. Giorgilli, J.-M. Strelcyn (1980). Lyapunov
characteristic exponents for smooth dynamical systems and for Hamiltonian
systems; a method for computing all of them. Part 1: Theory. Meccanica 15,
9-20. doi:10.1007/BF02128236.
G. Benettin, L. Galgani, A. Giorgilli, J.-M. Strelcyn (1980). Part 2:
Numerical application. Meccanica 15, 21-30. doi:10.1007/BF02128237.
"""

import numpy as np

from ._jit import jit, jit_parallel, prange
from .trajectories import mgs_qr

FRAME_IDENTITY = 0
FRAME_GENERIC = 1


@jit
def g_step(z, h, a, beta, q, eps):
    """One G step of the state in place (operation order of ``trajectories.step3``).

    Inputs
    ------
    z             (6,) float64 state, overwritten with G(z)
    h             learning rate
    a             (3,3) float64 Hessian
    beta, q, eps  map constants (q = binary64 value of 1 - beta)

    Outputs
    -------
    None (``z`` is modified in place).
    """
    x0 = z[0]
    x1 = z[1]
    x2 = z[2]
    g0 = a[0, 0] * x0 + a[0, 1] * x1 + a[0, 2] * x2
    g1 = a[1, 0] * x0 + a[1, 1] * x1 + a[1, 2] * x2
    g2 = a[2, 0] * x0 + a[2, 1] * x1 + a[2, 2] * x2
    ch = eps / h
    w0 = np.sqrt(beta * z[3] * z[3] + q * g0 * g0)
    w1 = np.sqrt(beta * z[4] * z[4] + q * g1 * g1)
    w2 = np.sqrt(beta * z[5] * z[5] + q * g2 * g2)
    z[0] = x0 - g0 / (w0 + ch)
    z[1] = x1 - g1 / (w1 + ch)
    z[2] = x2 - g2 / (w2 + ch)
    z[3] = w0
    z[4] = w1
    z[5] = w2


@jit
def g_step_tangent(z, h, a, beta, q, eps, v, tmp):
    """One G step of the state and of every frame column, in place.

    Inputs
    ------
    z             (6,) float64 state, overwritten with G(z)
    h, a, beta, q, eps  as ``g_step``
    v             (6, k) float64 frame, overwritten with DG(z) v (z before the step)
    tmp           (24,) float64 work array

    Outputs
    -------
    None. Formulas: module docstring (kappa_i, mu_i, b_i, c_i).
    """
    k = v.shape[1]
    x0 = z[0]
    x1 = z[1]
    x2 = z[2]
    g0 = a[0, 0] * x0 + a[0, 1] * x1 + a[0, 2] * x2
    g1 = a[1, 0] * x0 + a[1, 1] * x1 + a[1, 2] * x2
    g2 = a[2, 0] * x0 + a[2, 1] * x1 + a[2, 2] * x2
    ch = eps / h
    for i in range(3):
        gi = g0 if i == 0 else (g1 if i == 1 else g2)
        wi = z[3 + i]
        w = np.sqrt(beta * wi * wi + q * gi * gi)
        den = w + ch
        b = q * gi / w
        c = beta * wi / w
        tmp[i] = 1.0 / den - gi * b / (den * den)
        tmp[3 + i] = gi * c / (den * den)
        tmp[6 + i] = b
        tmp[9 + i] = c
        tmp[12 + i] = w
        tmp[15 + i] = gi / den
    for j in range(k):
        v0 = v[0, j]
        v1 = v[1, j]
        v2 = v[2, j]
        for i in range(3):
            av = a[i, 0] * v0 + a[i, 1] * v1 + a[i, 2] * v2
            vw = v[3 + i, j]
            tmp[18 + i] = v[i, j] - tmp[i] * av + tmp[3 + i] * vw
            tmp[21 + i] = tmp[6 + i] * av + tmp[9 + i] * vw
        for i in range(3):
            v[i, j] = tmp[18 + i]
            v[3 + i, j] = tmp[21 + i]
    z[0] = x0 - tmp[15]
    z[1] = x1 - tmp[16]
    z[2] = x2 - tmp[17]
    z[3] = tmp[12]
    z[4] = tmp[13]
    z[5] = tmp[14]


@jit
def rescale_state(z, tiny, factor):
    """Multiply ``z`` by ``factor`` when 0 < max|z_k| < tiny (module docstring).

    Inputs
    ------
    z       (6,) float64 state, modified in place
    tiny    threshold (2^-332; 0 disables the rescaling)
    factor  power of two (2^200)

    Outputs
    -------
    1 if the state was rescaled, else 0.
    """
    m = 0.0
    for i in range(6):
        value = abs(z[i])
        if value > m:
            m = value
    if m > 0.0 and m < tiny:
        for i in range(6):
            z[i] *= factor
        return 1
    return 0


@jit
def p_advance(z, h, a, beta, q, eps, n, tiny, factor):
    """``n`` P returns of the state in place, rescaling after each return.

    Inputs
    ------
    z, h, a, beta, q, eps  as ``g_step``
    n                      number of P returns
    tiny, factor           rescaling (``rescale_state``)

    Outputs
    -------
    Number of rescalings.
    """
    count = 0
    for _t in range(n):
        g_step(z, h, a, beta, q, eps)
        g_step(z, h, a, beta, q, eps)
        count += rescale_state(z, tiny, factor)
    return count


@jit
def p_qr(z, h, a, beta, q, eps, n, nblocks, v, block_sums, record, tiny, factor):
    """``n`` P returns with the frame propagated and orthonormalized after each return.

    Inputs
    ------
    z, h, a, beta, q, eps  as ``g_step``
    n                      number of P returns
    nblocks                number of equal blocks (the last absorbs a remainder)
    v                      (6, k) orthonormal frame, propagated in place
    block_sums             (nblocks, k) float64; when ``record``, log r_jj of
                           return t is added to block_sums[t // (n // nblocks), j]
    record                 bool; False discards the rates (QR warm-up)
    tiny, factor           rescaling, applied after the QR of each return

    Outputs
    -------
    Number of rescalings.
    """
    k = v.shape[1]
    tmp = np.empty(24)
    logs = np.empty(k)
    blen = n // nblocks if nblocks > 0 else n
    count = 0
    for t in range(n):
        g_step_tangent(z, h, a, beta, q, eps, v, tmp)
        g_step_tangent(z, h, a, beta, q, eps, v, tmp)
        mgs_qr(v, logs)
        count += rescale_state(z, tiny, factor)
        if record:
            block = t // blen
            if block >= nblocks:
                block = nblocks - 1
            for j in range(k):
                block_sums[block, j] += logs[j]
    return count


@jit
def identity_frame(v):
    """Set the columns of ``v`` to e_1, ..., e_k.

    Inputs
    ------
    v (6, k) float64, overwritten

    Outputs
    -------
    None.
    """
    for r in range(v.shape[0]):
        for s in range(v.shape[1]):
            v[r, s] = 0.0
    for s in range(v.shape[1]):
        v[s, s] = 1.0


@jit
def generic_frame(v):
    """Set the (at most two) columns of ``v`` to (1,...,1)/sqrt(6) and (1,-1,...)/sqrt(6).

    Inputs
    ------
    v (6, k) float64 with k <= 2, overwritten

    Outputs
    -------
    None. The scale is s = 1/sqrt(6) in binary64.
    """
    s = 1.0 / np.sqrt(6.0)
    for i in range(6):
        v[i, 0] = s
        if v.shape[1] > 1:
            v[i, 1] = s if i % 2 == 0 else -s


@jit
def _set_frame(v, kind):
    if kind == FRAME_GENERIC:
        generic_frame(v)
    else:
        identity_frame(v)


@jit_parallel
def two_window_lanes(z0s, hs, a, beta, q, eps, burn_check, burn, warm, measure, nblocks, tiny, factor,
                     blocks_check, blocks, rescales, ends, max_abs_end):
    """Two measurement windows per lane, lanes in parallel (``fig3b_lanes``).

    Inputs
    ------
    z0s            (n, 6) initial states
    hs             (n,) learning rates
    a, beta, q, eps  map
    burn_check     P returns before the first (check) window
    burn           P returns before the main window, >= burn_check + warm + measure
    warm           P returns of QR warm-up before each window (frame set to 'generic')
    measure        P returns of each window, divisible by nblocks
    nblocks        blocks per window
    tiny, factor   rescaling
    blocks_check, blocks  (n, nblocks, k) float64 zeros; filled with per-P block
                   means of log r_jj (k = frame columns, 1 or 2)
    rescales       (n,) int64 output, number of rescalings
    ends           (n, 6) output, final state (rescaled units)
    max_abs_end    (n,) output, max|z| of the final state

    Outputs
    -------
    None (arrays filled). Check window: returns burn_check + warm + 1 ..
    burn_check + warm + measure; main window: burn + warm + 1 .. burn + warm + measure.
    """
    n = z0s.shape[0]
    k = blocks.shape[2]
    for r in prange(n):
        h = hs[r]
        z = z0s[r].copy()
        v = np.zeros((6, k))
        count = p_advance(z, h, a, beta, q, eps, burn_check, tiny, factor)
        generic_frame(v)
        count += p_qr(z, h, a, beta, q, eps, warm, 1, v, blocks_check[r], False, tiny, factor)
        count += p_qr(z, h, a, beta, q, eps, measure, nblocks, v, blocks_check[r], True, tiny, factor)
        count += p_advance(z, h, a, beta, q, eps, burn - burn_check - warm - measure, tiny, factor)
        generic_frame(v)
        count += p_qr(z, h, a, beta, q, eps, warm, 1, v, blocks[r], False, tiny, factor)
        count += p_qr(z, h, a, beta, q, eps, measure, nblocks, v, blocks[r], True, tiny, factor)
        blen = measure // nblocks
        for b in range(nblocks):
            for j in range(k):
                blocks_check[r, b, j] /= blen
                blocks[r, b, j] /= blen
        rescales[r] = count
        m = 0.0
        for i in range(6):
            ends[r, i] = z[i]
            if abs(z[i]) > m:
                m = abs(z[i])
        max_abs_end[r] = m


@jit_parallel
def qr_runs(z0s, hs, a, beta, q, eps, burn, warm, measure, nblocks, frame_kind, tiny, factor,
            block_rates, ends, rescales):
    """Independent long QR runs, one per row, rows in parallel (``spectrum_runs`` without log det).

    Inputs
    ------
    z0s          (n, 6) initial states
    hs           (n,) learning rates
    a, beta, q, eps  map
    burn         P returns discarded (state only)
    warm         P returns of QR warm-up (rates discarded)
    measure      measured P returns, divisible by nblocks
    nblocks      number of blocks
    frame_kind   FRAME_IDENTITY (0) or FRAME_GENERIC (1), set after the burn
    tiny, factor rescaling (tiny = 0 disables it)
    block_rates  (n, nblocks, k) float64 zeros; filled with per-P block means of log r_jj
    ends         (n, 6) output, final state
    rescales     (n,) int64 output, number of rescalings

    Outputs
    -------
    None (arrays filled).
    """
    n = z0s.shape[0]
    k = block_rates.shape[2]
    for r in prange(n):
        h = hs[r]
        z = z0s[r].copy()
        v = np.zeros((6, k))
        count = p_advance(z, h, a, beta, q, eps, burn, tiny, factor)
        _set_frame(v, frame_kind)
        count += p_qr(z, h, a, beta, q, eps, warm, 1, v, block_rates[r], False, tiny, factor)
        count += p_qr(z, h, a, beta, q, eps, measure, nblocks, v, block_rates[r], True, tiny, factor)
        blen = measure // nblocks
        for b in range(nblocks):
            for j in range(k):
                block_rates[r, b, j] /= blen
        for i in range(6):
            ends[r, i] = z[i]
        rescales[r] = count
