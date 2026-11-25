"""Pure-Python twins of the Lyapunov kernels (``kernels.lyapunov_qr`` and ``kernels.lyapunov_adam``).

Each function repeats the arithmetic of a compiled kernel with plain Python
floats (``math.sqrt``, ``math.log``) and no NumPy vector operations. They
are slow and exist only so the tests can confirm, on short runs, that the
compiled kernels compute exactly what their source says (bit for bit).

Equations and legacy sources: see the twinned modules.

Conventions
-----------
States are lists of floats in the twinned kernel's state order; frames are
lists of 6 rows of k floats; time in P returns (``lyapunov_qr``) or
G_{beta1} steps (``lyapunov_adam``), as in the kernels.

Arithmetic
----------
Python floats (binary64), math.sqrt and math.log from the platform libm, the
same operation order as the kernels. The Adam twin takes ``fused`` and then
evaluates each fused multiply-add exactly in rational arithmetic, rounded
once (``reference_adam``).

Not claimed
-----------
Test oracles only; floating-point evaluation, no interval enclosure.
"""

import math

from . import reference, reference_adam


def g_step(z, h, a, beta, q, eps):
    """Twin of ``lyapunov_qr.g_step``; returns the new state (list).

    Inputs
    ------
    z (6 floats), h, a (3x3 nested list), beta, q, eps

    Outputs
    -------
    list of 6 floats G(z).
    """
    g = [a[i][0] * z[0] + a[i][1] * z[1] + a[i][2] * z[2] for i in range(3)]
    ch = eps / h
    w = [math.sqrt(beta * z[3 + i] * z[3 + i] + q * g[i] * g[i]) for i in range(3)]
    return [z[i] - g[i] / (w[i] + ch) for i in range(3)] + w


def g_step_tangent(z, h, a, beta, q, eps, v):
    """Twin of ``lyapunov_qr.g_step_tangent``; returns (new state, new frame).

    Inputs
    ------
    z (6 floats), h, a, beta, q, eps as ``g_step``; v frame (6 rows of k floats)

    Outputs
    -------
    (list of 6 floats, list of 6 rows) = (G(z), DG(z) v).
    """
    k = len(v[0])
    g = [a[i][0] * z[0] + a[i][1] * z[1] + a[i][2] * z[2] for i in range(3)]
    ch = eps / h
    kappa, mu, bs, cs, ws, steps = [], [], [], [], [], []
    for i in range(3):
        gi, wi = g[i], z[3 + i]
        w = math.sqrt(beta * wi * wi + q * gi * gi)
        den = w + ch
        b = q * gi / w
        c = beta * wi / w
        kappa.append(1.0 / den - gi * b / (den * den))
        mu.append(gi * c / (den * den))
        bs.append(b)
        cs.append(c)
        ws.append(w)
        steps.append(gi / den)
    out = [[0.0] * k for _ in range(6)]
    for j in range(k):
        for i in range(3):
            av = a[i][0] * v[0][j] + a[i][1] * v[1][j] + a[i][2] * v[2][j]
            vw = v[3 + i][j]
            out[i][j] = v[i][j] - kappa[i] * av + mu[i] * vw
            out[3 + i][j] = bs[i] * av + cs[i] * vw
    return [z[i] - steps[i] for i in range(3)] + ws, out


def rescale_state(z, tiny, factor):
    """Twin of ``lyapunov_qr.rescale_state``; returns (new state, 1 or 0).

    Inputs
    ------
    z (6 floats), tiny, factor

    Outputs
    -------
    (list of 6 floats, int).
    """
    m = 0.0
    for value in z:
        if abs(value) > m:
            m = abs(value)
    if m > 0.0 and m < tiny:
        return [value * factor for value in z], 1
    return list(z), 0


def p_qr(z, h, a, beta, q, eps, n, nblocks, v, record, tiny, factor):
    """Twin of ``lyapunov_qr.p_qr``; returns (state, frame, block sums, rescalings).

    Inputs
    ------
    z, h, a, beta, q, eps as ``g_step``; n P returns; nblocks; v frame;
    record (bool); tiny, factor rescaling

    Outputs
    -------
    (list, list of rows, nblocks x k nested list of log sums, int).
    """
    k = len(v[0])
    sums = [[0.0] * k for _ in range(max(nblocks, 1))]
    blen = n // nblocks if nblocks > 0 else n
    count = 0
    for t in range(n):
        z, v = g_step_tangent(z, h, a, beta, q, eps, v)
        z, v = g_step_tangent(z, h, a, beta, q, eps, v)
        logs = reference.mgs_qr(v)
        z, flag = rescale_state(z, tiny, factor)
        count += flag
        if record:
            block = min(t // blen, nblocks - 1)
            for j in range(k):
                sums[block][j] += logs[j]
    return z, v, sums, count


def p_advance(z, h, a, beta, q, eps, n, tiny, factor):
    """Twin of ``lyapunov_qr.p_advance``; returns (state, rescalings).

    Inputs
    ------
    z, h, a, beta, q, eps as ``g_step``; n P returns; tiny, factor

    Outputs
    -------
    (list of 6 floats, int).
    """
    count = 0
    for _ in range(n):
        z = g_step(g_step(z, h, a, beta, q, eps), h, a, beta, q, eps)
        z, flag = rescale_state(z, tiny, factor)
        count += flag
    return z, count


def frame(kind, k):
    """Twin of ``lyapunov_qr.identity_frame`` (kind 0) and ``generic_frame`` (kind 1).

    Inputs
    ------
    kind : 0 identity, 1 generic;  k : number of columns

    Outputs
    -------
    6 rows of k floats.
    """
    if kind == 1:
        s = 1.0 / math.sqrt(6.0)
        return [[s if (j == 0 or i % 2 == 0) else -s for j in range(k)] for i in range(6)]
    return [[1.0 if i == j else 0.0 for j in range(k)] for i in range(6)]


def _divide(sums, blen):
    return [[value / blen for value in row] for row in sums]


def two_window_lane(z0, h, a, beta, q, eps, burn_check, burn, warm, measure, nblocks, k, tiny, factor):
    """Twin of one lane of ``lyapunov_qr.two_window_lanes``.

    Inputs
    ------
    As the kernel, for one lane, with k frame columns.

    Outputs
    -------
    (blocks_check, blocks, rescalings, final state, max|final state|), block
    rates per P return as nblocks x k nested lists.
    """
    z, count = p_advance(list(z0), h, a, beta, q, eps, burn_check, tiny, factor)
    v = frame(1, k)
    z, v, _, c = p_qr(z, h, a, beta, q, eps, warm, 1, v, False, tiny, factor)
    count += c
    z, v, check, c = p_qr(z, h, a, beta, q, eps, measure, nblocks, v, True, tiny, factor)
    count += c
    z, c = p_advance(z, h, a, beta, q, eps, burn - burn_check - warm - measure, tiny, factor)
    count += c
    v = frame(1, k)
    z, v, _, c = p_qr(z, h, a, beta, q, eps, warm, 1, v, False, tiny, factor)
    count += c
    z, v, main, c = p_qr(z, h, a, beta, q, eps, measure, nblocks, v, True, tiny, factor)
    count += c
    blen = measure // nblocks
    return _divide(check, blen), _divide(main, blen), count, z, max(abs(x) for x in z)


def qr_run(z0, h, a, beta, q, eps, burn, warm, measure, nblocks, k, frame_kind, tiny, factor):
    """Twin of one row of ``lyapunov_qr.qr_runs``.

    Inputs
    ------
    As the kernel, for one row, with k frame columns.

    Outputs
    -------
    (block rates per P return (nblocks x k), final state, rescalings).
    """
    z, count = p_advance(list(z0), h, a, beta, q, eps, burn, tiny, factor)
    v = frame(frame_kind, k)
    z, v, _, c = p_qr(z, h, a, beta, q, eps, warm, 1, v, False, tiny, factor)
    count += c
    z, v, sums, c = p_qr(z, h, a, beta, q, eps, measure, nblocks, v, True, tiny, factor)
    count += c
    return _divide(sums, measure // nblocks), z, count


def adam_warmed_ftle(start, beta1, h, a, beta2, q2, eps, w_floor, norm_floor, burn, measure, fused=False):
    """Twin of ``lyapunov_adam.adam_warmed_ftle`` (``adam_warmed_ftle_clang`` when fused).

    Inputs
    ------
    As the kernel (lists instead of arrays); fused selects the legacy clang contraction.

    Outputs
    -------
    (lambda per step, number of guard resets, 1.0 if the final state is finite else 0.0).
    """
    z = list(start)
    t = [1.0] + [0.0] * 8
    acc = 0.0
    resets = 0
    for k in range(burn + measure):
        z, t = reference_adam.adam_step9(z, t, beta1, h, a, beta2, q2, eps, w_floor, True, fused)
        norm, t, reset = reference_adam.renormalize_atlas(t, norm_floor, fused)
        resets += reset
        if k >= burn:
            acc += math.log(norm)
    finite = 1.0 if all(math.isfinite(x) for x in z) else 0.0
    return acc / measure, float(resets), finite
