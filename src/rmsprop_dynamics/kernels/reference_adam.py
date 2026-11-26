"""Pure-Python twins of the autonomous-Adam numba kernels (``kernels.adam``).

Each function repeats the arithmetic of a compiled kernel with plain Python
floats (``math.sqrt``, ``math.log``) and no NumPy vector operations. They are
slow and exist only so the tests can confirm, on short runs, that the compiled
kernels compute exactly what their source says (bit for bit).

Equations and legacy sources: see ``rmsprop_dynamics.kernels.adam``.

Conventions
-----------
Lists of floats in the Adam state order (X1..X3, M1..M3, W1..W3); time per G step.

Arithmetic
----------
Every function takes ``fused``: False twins the default FMA-free kernels,
True twins the ``_clang`` kernels (fp_contract='legacy_clang'), with each fused
multiply-add evaluated exactly in rational arithmetic and rounded once
(``reference_sweeps.fma_exact``). Plain binary64 otherwise.

Not claimed
-----------
Test fixtures only; floating-point evaluation, no interval enclosure.
"""

import math

from .reference_sweeps import fma_exact


def _madd(a, b, c, fused):
    """a*b + c: one rounding when ``fused`` (legacy clang contraction), two otherwise."""
    return fma_exact(a, b, c) if fused else a * b + c


def _gradient(a, x, fused):
    """(A_i0 x_0 + A_i1 x_1) + A_i2 x_2, or fma(A_i2, x_2, fma(A_i0, x_0, A_i1 x_1)) when fused."""
    if fused:
        return [fma_exact(a[i][2], x[2], fma_exact(a[i][0], x[0], a[i][1] * x[1])) for i in range(3)]
    return [a[i][0] * x[0] + a[i][1] * x[1] + a[i][2] * x[2] for i in range(3)]


def _sum_squares(values, fused):
    total = 0.0
    for v in values:
        total = _madd(v, v, total, fused)
    return total


def adam_step9(z, t, beta1, h, a, beta2, q2, eps, w_floor, tangent, fused=False):
    """Twin of ``kernels.adam.adam_step9`` (``adam_step9_clang`` when fused); returns (new z, new t)."""
    g = _gradient(a, z, fused)
    dg = _gradient(a, t, fused) if tangent else [0.0] * 3
    zn = list(z)
    tn = list(t)
    for i in range(3):
        mp = _madd(beta1, z[i + 3], (1.0 - beta1) * g[i], fused)
        wp = math.sqrt(_madd(beta2 * z[i + 6], z[i + 6], q2 * g[i] * g[i], fused))
        den = wp + eps / h
        zn[i] = z[i] - mp / den
        zn[i + 3] = mp
        zn[i + 6] = wp
        if tangent:
            dmp = _madd(beta1, t[i + 3], (1.0 - beta1) * dg[i], fused)
            dwp = _madd(beta2 * z[i + 6], t[i + 6], q2 * g[i] * dg[i], fused) / wp if wp > w_floor else 0.0
            tn[i] = t[i] - dmp / den + mp * dwp / (den * den)
            tn[i + 3] = dmp
            tn[i + 6] = dwp
    return zn, tn


def _e1():
    return [1.0] + [0.0] * 8


def renormalize_atlas(t, norm_floor, fused=False):
    """Twin of ``kernels.adam._guard_atlas`` applied to the tangent norm; returns (norm, new t, reset)."""
    norm = math.sqrt(_sum_squares(t, fused))
    reset = 0
    if not (norm > 0) and math.isfinite(norm):
        norm = norm_floor
    if not math.isfinite(norm):
        norm = 1.0
        reset = 1
        t = _e1()
    return norm, [v / norm for v in t], reset


def renormalize_gallery(t, fused=False):
    """Twin of ``kernels.adam._guard_gallery`` applied to the tangent norm; returns (norm, new t)."""
    norm = math.sqrt(_sum_squares(t, fused))
    if not (norm > 0) or not math.isfinite(norm):
        norm = 1.0
        t = _e1()
    return norm, [v / norm for v in t]


def median(values):
    """Twin of ``kernels.orientation.median_of`` (asym_adam_atlas.cpp median)."""
    s = sorted(values)
    n = len(s)
    hi = s[n // 2]
    return hi if n % 2 else (s[n // 2 - 1] + hi) / 2.0


def atlas_cell(start, beta1, h, a, beta2, q2, eps, w_floor, norm_floor, burn, measure, tail_length, lam_thr,
               rec_thr, fused=False):
    """Twin of ``atlas_cell`` (``atlas_cell_clang`` when fused); returns (ftle, e1, e2, kind, status)."""
    z = list(start)
    t = _e1()
    for _ in range(burn):
        z, t = adam_step9(z, t, beta1, h, a, beta2, q2, eps, w_floor, False, fused)
    acc = 0.0
    tail = []
    resets = 0
    for k in range(measure):
        z, t = adam_step9(z, t, beta1, h, a, beta2, q2, eps, w_floor, True, fused)
        norm, t, reset = renormalize_atlas(t, norm_floor, fused)
        resets += reset
        acc += math.log(norm)
        if k >= measure - tail_length:
            tail.append(list(z))
    maxnorm = 1.0
    for q in tail:
        r = math.sqrt(_sum_squares(q, fused))
        if maxnorm < r:
            maxnorm = r
    first, second = [], []
    for k in range(2, tail_length):
        s1 = s2 = 0.0
        for j in range(9):
            u = tail[k][j] - tail[k - 1][j]
            v = tail[k][j] - tail[k - 2][j]
            s1 += u * u
            s2 += v * v
        first.append(math.sqrt(s1))
        second.append(math.sqrt(s2))
    e1 = median(first) / maxnorm
    e2 = median(second) / maxnorm
    ftle = acc / measure
    if ftle < -lam_thr and e1 <= rec_thr:
        kind = 0
    elif ftle < -lam_thr and e1 > rec_thr and e2 <= rec_thr:
        kind = 1
    elif abs(ftle) <= lam_thr and e1 > rec_thr and e2 > rec_thr:
        kind = 2
    elif ftle > lam_thr and e1 > rec_thr and e2 > rec_thr:
        kind = 3
    else:
        kind = 4
    finite = all(math.isfinite(v) for v in z) and all(math.isfinite(v) for q in tail for v in q)
    status = (0 if finite else 1) + (2 if resets else 0)
    return ftle, e1, e2, kind, status


def gallery_orbit(start, beta1, h, a, beta2, q2, eps, w_floor, burn, measure, kept, fused=False):
    """Twin of ``gallery_orbit`` (``gallery_orbit_clang`` when fused); [X1, X2] of the final ``kept`` states."""
    z = list(start)
    t = [0.0] * 9
    for _ in range(burn):
        z, t = adam_step9(z, t, beta1, h, a, beta2, q2, eps, w_floor, False, fused)
    out = []
    for k in range(measure):
        z, t = adam_step9(z, t, beta1, h, a, beta2, q2, eps, w_floor, False, fused)
        if k >= measure - kept:
            out.append([z[0], z[1]])
    return out


def ftle_gallery_guard(start, beta1, h, a, beta2, q2, eps, w_floor, burn, measure, fused=False):
    """Twin of ``ftle_gallery_guard`` (``ftle_gallery_guard_clang`` when fused)."""
    z = list(start)
    t = _e1()
    for _ in range(burn):
        z, t = adam_step9(z, t, beta1, h, a, beta2, q2, eps, w_floor, False, fused)
    acc = 0.0
    for _ in range(measure):
        z, t = adam_step9(z, t, beta1, h, a, beta2, q2, eps, w_floor, True, fused)
        norm, t = renormalize_gallery(t, fused)
        acc += math.log(norm)
    return acc / measure


def ftle_windows(start, beta1, h, a, beta2, q2, eps, w_floor, norm_floor, burn, window, count):
    """Twin of ``ftle_windows``; returns a list of ``count`` window exponents."""
    z = list(start)
    t = _e1()
    for _ in range(burn):
        z, t = adam_step9(z, t, beta1, h, a, beta2, q2, eps, w_floor, False)
    out = []
    for _w in range(count):
        acc = 0.0
        for _ in range(window):
            z, t = adam_step9(z, t, beta1, h, a, beta2, q2, eps, w_floor, True)
            norm, t, _reset = renormalize_atlas(t, norm_floor)
            acc += math.log(norm)
        out.append(acc / window)
    return out
