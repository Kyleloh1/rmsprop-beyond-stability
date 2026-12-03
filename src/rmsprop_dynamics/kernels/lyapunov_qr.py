"""Long QR Lyapunov runs of P = G o G, with exact power-of-two rescaling near the origin.

Used for the long-protocol strip of Figure 3(b), Figure SM1 and the h = 1.06e-6 estimate of Tables
SM3 and SM7. State (X1, X2, X3, W1, W2, W3); frames are (6, k) arrays with columns in exponent order.
Burn, warm-up and measurement lengths count P returns and kernel rates are per P return (half of
that per G step). The state step is that of ``kernels.trajectories.step3`` bit for bit. Each frame
column v = (v_X, v_W) is mapped by the Jacobian at the pre-step state without forming DG:

    b_i = (q g_i)/W'_i,  c_i = (beta W_i)/W'_i,  den_i = W'_i + eps/h,  u = A v_X,
    kappa_i = 1/den_i - (g_i b_i)/(den_i den_i),  mu_i = (g_i c_i)/(den_i den_i),
    v_X'_i = (v_X,i - kappa_i u_i) + mu_i v_W,i,  v_W'_i = b_i u_i + c_i v_W,i.

This rounds differently from the explicit Jacobian of ``step3``, so exponents agree with the
``trajectories`` kernel only to rounding. After every P return the frame is orthonormalized by
``kernels.trajectories.mgs_qr`` (Benettin et al., 1980) and log r_jj is added to the current block.

Rescaling: if 0 < max_k |z_k| < tiny after a P return (callers use tiny = 2^-332), z is multiplied
by factor (2^200). There W' + eps/h rounds to eps/h, so the computed map is positively homogeneous
of degree one and commutes exactly with the scaling; the tangent coefficients are homogeneous of
degree zero up to terms below 1e-40 relative. Without it W*W underflows (W < 1e-154 after about
17,000 P returns at h = 1e-7), W freezes at 0 and the run reports log beta instead of (1/2) log beta per G step.
tiny = 0 disables it.

Frame 'identity' starts at e_1..e_k and 'generic' (k <= 2) at (1,...,1)/sqrt(6) and
(1,-1,...)/sqrt(6). Near the origin the W subspace is invariant, and so is the X subspace once X has
underflowed relative to W, so a frame started in the X subspace would never see the W exponents.
FMA-free binary64; sums from 0 in index order.
"""

import numpy as np

from ._jit import jit, jit_parallel, prange
from .trajectories import mgs_qr

FRAME_IDENTITY = 0
FRAME_GENERIC = 1


@jit
def g_step(z, h, a, beta, q, eps):
    """Apply one step of G to the (6,) state ``z`` in place, in the operation order of ``trajectories.step3``.

    ``a`` is the (3, 3) Hessian and q the value of 1-beta.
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
    """Apply one step of G to ``z`` (6,) and multiply each column of the frame ``v`` (6, k) by DG(z), in place.

    The formulas are in the module docstring; ``tmp`` is a (24,) work array.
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
    """Multiply ``z`` (6,) by ``factor`` in place if 0 < max|z_k| < tiny; return 1 if it did and 0 otherwise."""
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
    """Advance the state ``z`` by ``n`` returns of P in place, calling ``rescale_state`` after each.

    Returns the number of returns at which the state was rescaled.
    """
    count = 0
    for _t in range(n):
        g_step(z, h, a, beta, q, eps)
        g_step(z, h, a, beta, q, eps)
        count += rescale_state(z, tiny, factor)
    return count


@jit
def p_qr(z, h, a, beta, q, eps, n, nblocks, v, block_sums, record, tiny, factor):
    """Advance ``z`` and the frame ``v`` (6, k) by ``n`` returns of P in place; return the number of rescalings.

    The frame is orthonormalized after each return. If ``record`` is true, log r_jj of return t is added
    to block_sums[t // (n // nblocks), j], the last block absorbing a remainder; with ``record`` = False
    nothing is stored, which is used to let the frame settle before a measurement.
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
    """Set the columns of the (6, k) frame ``v`` to e_1, ..., e_k."""
    for r in range(v.shape[0]):
        for s in range(v.shape[1]):
            v[r, s] = 0.0
    for s in range(v.shape[1]):
        v[s, s] = 1.0


@jit
def generic_frame(v):
    """Set the (at most two) columns of ``v`` to (1,...,1)/sqrt(6) and (1,-1,...)/sqrt(6)."""
    s = 1.0 / np.sqrt(6.0)
    for i in range(6):
        v[i, 0] = s
        if v.shape[1] > 1:
            v[i, 1] = s if i % 2 == 0 else -s


@jit
def _set_frame(v, kind):
    """Set the frame ``v`` with ``generic_frame`` if ``kind`` is FRAME_GENERIC and with ``identity_frame`` otherwise."""
    if kind == FRAME_GENERIC:
        generic_frame(v)
    else:
        identity_frame(v)


@jit_parallel
def two_window_lanes(z0s, hs, a, beta, q, eps, burn_check, burn, warm, measure, nblocks, tiny, factor,
                     blocks_check, blocks, rescales, ends, max_abs_end):
    """Measure the exponents of n independent orbits over two windows each, orbits in parallel (Figure 3(b)).

    ``z0s`` is (n, 6) and ``hs`` (n,). The check window covers returns burn_check + warm + 1 ..
    burn_check + warm + measure and the main window burn + warm + 1 .. burn + warm + measure, each after
    ``warm`` unrecorded returns from the 'generic' frame; burn >= burn_check + warm + measure.
    ``blocks_check`` and ``blocks`` (n, nblocks, k) receive block means of log r_jj per return of P;
    ``rescales`` (n,) counts the rescalings, ``ends`` (n, 6) is the final state as rescaled, and
    ``max_abs_end`` (n,) its largest absolute entry.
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
    """Measure the exponents of n independent orbits over one long window each, orbits in parallel.

    ``z0s`` is (n, 6) and ``hs`` (n,). After ``burn`` returns of the state alone the frame is set
    (FRAME_IDENTITY or FRAME_GENERIC), ``warm`` returns with the frame are not recorded, and
    ``block_rates`` (n, nblocks, k) receives block means of log r_jj per return of P over ``measure``
    returns. ``ends`` (n, 6) are the final states and ``rescales`` (n,) the numbers of rescalings.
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
