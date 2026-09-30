"""Pure-Python twins of the parameter-survey kernels (orientation, atlases, lowdim, block extension).

Each function repeats the arithmetic of a compiled kernel with plain Python
floats (``math.sqrt``, ``math.log``), lists and no NumPy vector operations.
They are slow and exist only so that tests/test_survey.py can confirm on
short runs that the numba kernels compute exactly what their source says
(bit for bit), independently of numba.

Conventions
-----------
Same argument order, state order (X_1..X_d, W_1..W_d) and time unit (G step)
as the kernel each twin mirrors; results are returned instead of written
into output arrays.

Arithmetic
----------
binary64 Python floats, no FMA, except ``einsum_lane_matvec`` which evaluates
each fused multiply-add exactly with ``fractions.Fraction`` and rounds once.

Not claimed
-----------
Test oracles only; floating-point evaluation, no interval enclosure.

Legacy source
-------------
Those of the mirrored kernels (euler_sweep.cpp, atlas_long.cpp,
asym_h_beta_atlas.cpp, low_dimensional_xw.cpp, plot_asym_d4_d5.py).
"""

import math
from fractions import Fraction

from .orientation import DBL_MIN, MEMORY_FLOOR


def _median(values):
    a = sorted(values)
    n = len(a)
    return a[n // 2] if n % 2 else (a[n // 2 - 1] + a[n // 2]) / 2.0


def tangent_step(z, t, a, beta, q, c, floor=MEMORY_FLOOR):
    """Twin of ``orientation.tangent_step``; returns (z_new, t_new, log growth) as new lists."""
    n = len(a)
    zn = [0.0] * (2 * n)
    tn = [0.0] * (2 * n)
    nt = 0.0
    for i in range(n):
        g = 0.0
        dg = 0.0
        for j in range(n):
            g += a[i][j] * z[j]
            dg += a[i][j] * t[j]
        wi = z[i + n]
        w = math.sqrt(beta * wi * wi + q * g * g)
        den = w + c
        wd = floor if w < floor else w
        dw = (beta * wi * t[i + n] + q * g * dg) / wd
        zn[i] = z[i] - g / den
        zn[i + n] = w
        tn[i] = t[i] - dg / den + g * dw / (den * den)
        tn[i + n] = dw
        nt += tn[i] * tn[i] + dw * dw
    nt = math.sqrt(nt)
    return zn, [v / nt for v in tn], math.log(nt)


def euler_sample(a, z0, t0, beta, q, c, burn, measure, m, recurrence_scale_max=True, floor=MEMORY_FLOOR, tau=2e-4,
                 delta=1e-7, spread_min=1e-5):
    """Twin of ``orientation.euler_sample``; returns the 10-tuple of its ``out`` (finite orbits)."""
    dim = len(z0)
    z, t = list(z0), list(t0)
    total = burn + measure
    s = 0.0
    tail = []
    for k in range(total):
        z, t, growth = tangent_step(z, t, a, beta, q, c, floor)
        if k >= burn:
            s += growth
        if k >= total - m:
            tail.append(list(z))
    norms, d1, d2 = [], [], []
    mean = [0.0] * dim
    for k in range(m):
        nn = n1 = n2 = 0.0
        for j in range(dim):
            v = tail[k][j]
            nn += v * v
            mean[j] += v / float(m)
            if k >= 1:
                n1 += (v - tail[k - 1][j]) * (v - tail[k - 1][j])
            if k >= 2:
                n2 += (v - tail[k - 2][j]) * (v - tail[k - 2][j])
        norms.append(math.sqrt(nn))
        if k >= 1:
            d1.append(math.sqrt(n1))
        if k >= 2:
            d2.append(math.sqrt(n2))
    med = _median(norms)
    old_scale = med if 1.0 < med else 1.0
    mx = max(norms)
    scale = mx if 1.0 < mx else 1.0
    var = 0.0
    for k in range(m):
        for j in range(dim):
            diff = tail[k][j] - mean[j]
            var += diff * diff / float(m - 1)
    md1, md2 = _median(d1), _median(d2)
    rec = scale if recurrence_scale_max else old_scale
    lle = s / float(measure)
    p1, p2, spread = md1 / rec, md2 / rec, math.sqrt(var) / old_scale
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
    else:
        code = 7
    return (lle, p1, p2, spread, scale, old_scale, md1, md2, float(code), 0.0)


def guarded_jacobian_step(z, h, beta, q, eps, a, guard=DBL_MIN):
    """Twin of ``orientation.guarded_jacobian_step``; returns (z_new, jac)."""
    g = [a[i][0] * z[0] + a[i][1] * z[1] + a[i][2] * z[2] for i in range(3)]
    jac = [[0.0] * 6 for _ in range(6)]
    xn, wn = [0.0] * 3, [0.0] * 3
    for i in range(3):
        gi, wi = g[i], z[i + 3]
        w = math.sqrt(beta * wi * wi + q * gi * gi)
        den = w + eps / h
        xn[i] = z[i] - gi / den
        wn[i] = w
        ws = guard if w < guard else w
        b = q * gi / ws
        cc = beta * wi / ws
        for j in range(3):
            jac[i][j] = (1.0 if i == j else 0.0) - (1.0 / den - gi * b / (den * den)) * a[i][j]
            jac[i + 3][j] = b * a[i][j]
        jac[i][i + 3] = gi * cc / (den * den)
        jac[i + 3][i + 3] = cc
    return xn + wn, jac


def long_window_sample(a, z0, t0, h, beta, q, eps, burn, measure, m, nb, tangent_through_burn=True, guard=DBL_MIN):
    """Twin of ``orientation.long_window_sample`` (finite orbits only); returns its ``out`` list."""
    z = list(z0)
    t = list(t0)
    nt0 = 0.0
    for v in t:
        nt0 += v * v
    nt0 = math.sqrt(nt0)
    t = [v / nt0 for v in t]

    def propagate(jac, t):
        tn = []
        nt = 0.0
        for i in range(6):
            v = 0.0
            for l in range(6):
                v += jac[i][l] * t[l]
            tn.append(v)
            nt += v * v
        nt = math.sqrt(nt)
        nt = guard if nt < guard else nt
        return [v / nt for v in tn], nt

    for k in range(burn):
        if tangent_through_burn:
            z, jac = guarded_jacobian_step(z, h, beta, q, eps, a, guard)
            t, _ = propagate(jac, t)
        else:
            z, _ = guarded_jacobian_step(z, h, beta, q, eps, a, guard)
    out = [0.0] * (4 + nb + 6 + 1)
    s = bs = 0.0
    bl = measure // nb
    bi = 0
    tail = []
    for k in range(measure):
        z, jac = guarded_jacobian_step(z, h, beta, q, eps, a, guard)
        t, nt = propagate(jac, t)
        lg = math.log(nt)
        s += lg
        bs += lg
        if (k + 1) % bl == 0 and bi < nb:
            out[4 + bi] = bs / bl
            bi += 1
            bs = 0.0
        if k >= measure - m:
            tail.append(list(z))
    d1, d2 = [], []
    scale = 1.0
    for k in range(m):
        nn = v1 = v2 = 0.0
        for j in range(6):
            v = tail[k][j]
            nn += v * v
            if k > 0:
                v1 += (v - tail[k - 1][j]) * (v - tail[k - 1][j])
            if k > 1:
                v2 += (v - tail[k - 2][j]) * (v - tail[k - 2][j])
        root = math.sqrt(nn)
        scale = root if scale < root else scale
        if k > 0:
            d1.append(math.sqrt(v1))
        if k > 1:
            d2.append(math.sqrt(v2))
    out[0] = s / measure
    out[1] = _median(d1) / scale
    out[2] = _median(d2) / scale
    out[3] = scale
    out[4 + nb:10 + nb] = z
    out[-1] = 0.0
    return out


def atlas_cell(a, h, beta, eps, z0, t0, burn, measure, m, first_index=2, tau=1e-3, delta=1e-6, floor=MEMORY_FLOOR):
    """Twin of ``atlases.atlas_cell``; returns (ftle, e1, e2, kind, status)."""
    x = list(z0[:3])
    w = list(z0[3:])
    t = list(t0)
    eps_over_h = eps / h
    q = 1.0 - beta
    total = burn + measure
    logs = 0.0
    tail = [[0.0] * 6 for _ in range(m)]
    for k in range(total):
        g, dg, wn, dw, xn, tn = [0.0] * 3, [0.0] * 3, [0.0] * 3, [0.0] * 3, [0.0] * 3, [0.0] * 3
        for j in range(3):
            g[j] = a[j][0] * x[0] + a[j][1] * x[1] + a[j][2] * x[2]
            dg[j] = a[j][0] * t[0] + a[j][1] * t[1] + a[j][2] * t[2]
            wn[j] = math.sqrt(beta * w[j] * w[j] + q * g[j] * g[j])
            safe = wn[j] if wn[j] > floor else floor
            dw[j] = q * g[j] / safe * dg[j] + beta * w[j] / safe * t[j + 3]
            den = wn[j] + eps_over_h
            xn[j] = x[j] - g[j] / den
            tn[j] = t[j] - dg[j] / den + g[j] / (den * den) * dw[j]
        norm2 = 0.0
        for j in range(3):
            norm2 += tn[j] * tn[j] + dw[j] * dw[j]
        norm = math.sqrt(norm2)
        if not math.isfinite(norm):
            return (0.0, 0.0, 0.0, 4, 2)
        if norm <= 0.0:
            return (0.0, 0.0, 0.0, 4, 1)
        if k >= burn:
            logs += math.log(norm)
        x, w = xn, wn
        t = [v / norm for v in tn] + [v / norm for v in dw]
        if k >= total - m:
            tail[k - (total - m)] = x + w
        if not all(math.isfinite(v) for v in x):
            return (0.0, 0.0, 0.0, 4, 2)
    maxnorm = 1.0
    for row in tail:
        s = 0.0
        for v in row:
            s += v * v
        r = math.sqrt(s)
        maxnorm = r if r > maxnorm else maxnorm
    d1 = []
    for k in range(first_index, m):
        s1 = 0.0
        for j in range(6):
            s1 += (tail[k][j] - tail[k - 1][j]) * (tail[k][j] - tail[k - 1][j])
        d1.append(math.sqrt(s1))
    d2 = []
    for k in range(2, m):
        s2 = 0.0
        for j in range(6):
            s2 += (tail[k][j] - tail[k - 2][j]) * (tail[k][j] - tail[k - 2][j])
        d2.append(math.sqrt(s2))
    ftle = logs / float(measure)
    e1, e2 = _median(d1) / maxnorm, _median(d2) / maxnorm
    if ftle < -tau and e1 <= delta:
        kind = 0
    elif ftle < -tau and e1 > delta and e2 <= delta:
        kind = 1
    elif abs(ftle) <= tau and e1 > delta and e2 > delta:
        kind = 2
    elif ftle > tau and e1 > delta and e2 > delta:
        kind = 3
    else:
        kind = 4
    return (ftle, e1, e2, kind, 0)


def lowdim_sample(a, z0, t0, beta, q, c, steps, measure, cloud_length, floor=MEMORY_FLOOR):
    """Twin of ``lowdim.lowdim_sample``; returns (ftle, cloud list)."""
    z, t = list(z0), list(t0)
    s = 0.0
    cloud = []
    for j in range(steps):
        z, t, growth = tangent_step(z, t, a, beta, q, c, floor)
        if j >= steps - measure:
            s += growth
        if j >= steps - cloud_length:
            cloud.append(z[0])
    return s / float(measure), cloud


def lowdim_orbit(a, z0, t0, beta, q, c, steps, record_from, floor=MEMORY_FLOOR):
    """Twin of ``lowdim.lowdim_orbit``; returns (states, growth) lists."""
    z, t = list(z0), list(t0)
    states, growth = [], []
    for k in range(steps):
        z, t, lg = tangent_step(z, t, a, beta, q, c, floor)
        if k >= record_from:
            states.append(list(z))
            growth.append(lg)
    return states, growth


def block_step(x, w, tx, tw, a, beta, q, c, floor=MEMORY_FLOOR):
    """Twin of one step of ``ensemble.block_extension_sweep`` (explicit matvec) for a single row.

    Returns (x, w, tx, tw, norm) as new lists / float.
    """
    d = len(a)
    g = [0.0] * d
    dg = [0.0] * d
    for i in range(d):
        gi = a[i][0] * x[0]
        dgi = a[i][0] * tx[0]
        for j in range(1, d):
            gi = gi + a[i][j] * x[j]
            dgi = dgi + a[i][j] * tx[j]
        g[i], dg[i] = gi, dgi
    wn = [math.sqrt(beta * w[i] * w[i] + q * g[i] * g[i]) for i in range(d)]
    safe = [max(v, floor) for v in wn]
    dw = [q * g[i] / safe[i] * dg[i] + beta * w[i] / safe[i] * tw[i] for i in range(d)]
    den = [wn[i] + c for i in range(d)]
    txn = [tx[i] - dg[i] / den[i] + g[i] / (den[i] * den[i]) * dw[i] for i in range(d)]
    terms = [txn[i] * txn[i] + dw[i] * dw[i] for i in range(d)]
    total = terms[0]
    for v in terms[1:]:
        total = total + v
    norm = max(math.sqrt(total), floor)
    x_new = [x[i] - g[i] / den[i] for i in range(d)]
    return x_new, wn, [v / norm for v in txn], [v / norm for v in dw], norm


def fma_exact(a, b, c):
    """Twin of ``kernels._jit.llvm_fma``: a*b + c evaluated exactly (Fraction), rounded once."""
    return float(Fraction(a) * Fraction(b) + Fraction(c))


def einsum_lane_matvec(a, x):
    """Twin of ``ensemble.block_extension.einsum_lane_matvec``; returns the (n,d) list of rows."""
    d = len(a)
    out = []
    for row in x:
        values = []
        for i in range(d):
            lanes = [0.0, 0.0]
            for j in range(d):
                lanes[j % 2] = fma_exact(a[i][j], row[j], lanes[j % 2])
            values.append(lanes[0] + lanes[1])
        out.append(values)
    return out
