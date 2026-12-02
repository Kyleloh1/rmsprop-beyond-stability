"""Pure-Python twins of the kernels in ``kernels.sweeps``, used as test oracles.

Each twin repeats its kernel's operation order with Python floats and nested lists. Fused multiply-adds
of the fused kernels are computed exactly and rounded once (``fma_exact``), the IEEE
definition of fma, independent of hardware or LLVM.
"""

import math
from fractions import Fraction


def fma_exact(a, b, c):
    """Return a*b + c computed exactly with Fractions and rounded once to nearest even, the IEEE fused multiply-add."""
    return float(Fraction(a) * Fraction(b) + Fraction(c))


def matvec_row(a, x, order):
    """Twin of ``sweeps._matvec_plain`` and ``sweeps._matvec_fused`` for one vector: returns A x as a list.

    ``x`` has length 3 and ``order`` is one of ``sweeps.MATVEC_ORDERS``.
    """
    out = [0.0] * 3
    for i in range(3):
        if order == "left_to_right":
            out[i] = a[i][0] * x[0] + a[i][1] * x[1] + a[i][2] * x[2]
        elif order == "einsum_neon":
            out[i] = fma_exact(a[i][2], x[2], a[i][0] * x[0]) + a[i][1] * x[1]
        elif order == "blas_fma_chain":
            out[i] = fma_exact(a[i][2], x[2], fma_exact(a[i][1], x[1], a[i][0] * x[0]))
        else:
            raise ValueError(order)
    return out


def master_sweep(table, a, burn, record, start_x, start_w, beta, q, eps, w_floor):
    """Twin of ``sweeps._master_sweep``: returns (out, final_state).

    out[i] is the list of the ``record`` X_1 values of row i.
    """
    x = list(start_x)
    w = list(start_w)
    out = []
    for row in table:
        for j in range(3):
            x[j] += row[1 + j]
            if not (w[j] >= w_floor):
                w[j] = w_floor
        e = eps / row[0]
        values = []
        for k in range(burn + record):
            g0 = a[0][0] * x[0] + a[0][1] * x[1] + a[0][2] * x[2]
            g1 = a[1][0] * x[0] + a[1][1] * x[1] + a[1][2] * x[2]
            g2 = a[2][0] * x[0] + a[2][1] * x[1] + a[2][2] * x[2]
            w[0] = math.sqrt(beta * w[0] * w[0] + q * g0 * g0)
            w[1] = math.sqrt(beta * w[1] * w[1] + q * g1 * g1)
            w[2] = math.sqrt(beta * w[2] * w[2] + q * g2 * g2)
            x[0] -= g0 / (w[0] + e)
            x[1] -= g1 / (w[1] + e)
            x[2] -= g2 / (w[2] + e)
            if k >= burn:
                values.append(x[0])
        out.append(values)
    return out, x + w


def inside_sweep(a, stop, count, h_max, jitter_amplitude, burn, record, beta, q, eps, start_x, start_w,
                 fp_contract="off"):
    """Twin of ``sweeps._inside_sweep`` and ``sweeps._inside_sweep_fused`` for rows 0..stop-1.

    Returns (list of h, list of X_1 values per row, final state).
    """
    fused = fp_contract == "fma"
    x = list(start_x)
    w = list(start_w)
    divisor = float(count - 1)
    hs, out = [], []
    for i in range(stop):
        h = h_max * float(i) / divisor
        for j in range(3):
            s = math.sin(float(i + 1) * float(j + 1))
            x[j] = fma_exact(jitter_amplitude, s, x[j]) if fused else x[j] + jitter_amplitude * s
        hs.append(h)
        values = []
        for k in range(burn + record):
            if fused:
                g = [fma_exact(a[j][2], x[2], fma_exact(a[j][0], x[0], a[j][1] * x[1])) for j in range(3)]
            else:
                g = [a[j][0] * x[0] + a[j][1] * x[1] + a[j][2] * x[2] for j in range(3)]
            xn, wn = [0.0] * 3, [0.0] * 3
            for j in range(3):
                if fused:
                    wn[j] = math.sqrt(fma_exact(beta * w[j], w[j], q * g[j] * g[j]))
                else:
                    wn[j] = math.sqrt(beta * w[j] * w[j] + q * g[j] * g[j])
                if h == 0.0:
                    den = math.inf
                elif fused:
                    den = math.sqrt(fma_exact(wn[j], wn[j], eps / (h * h)))
                else:
                    den = math.sqrt(wn[j] * wn[j] + eps / (h * h))
                xn[j] = x[j] - g[j] / den
            x, w = xn, wn
            if k >= burn:
                values.append(x[0])
        out.append(values)
    return hs, out, x + w


def odd_parity(states, h, a, beta, q, eps, order):
    """Twin of ``sweeps._odd_parity_plain`` and ``sweeps._odd_parity_fused``: returns G of each 6-list of ``states``."""
    c = eps / h
    out = []
    for z in states:
        g = matvec_row(a, z[:3], order)
        row = [0.0] * 6
        for i in range(3):
            wi = z[3 + i]
            wn = math.sqrt(beta * wi * wi + q * g[i] * g[i])
            row[i] = z[i] - g[i] / (wn + c)
            row[3 + i] = wn
        out.append(row)
    return out
