"""Pure-Python twins of the kernels in ``kernels.sweeps``.

Each function repeats the arithmetic of a compiled kernel with plain Python
floats (``math.sqrt``, ``math.sin``) and no NumPy vector operations. They are
slow and exist only so that the tests can confirm, on short runs, that the
compiled kernels compute exactly what their source says (bit for bit).

Conventions
-----------
Same inputs, state order (X1, X2, X3, W1, W2, W3), time unit (one G step)
and constants as the kernel each twin mirrors; nested lists replace arrays.

Arithmetic
----------
binary64 Python floats, the kernel's operation order. Fused multiply-adds
(legacy-arithmetic kernels only) are evaluated exactly in rational
arithmetic and rounded once (``fma_exact``), which is the IEEE definition of
fma, independent of any hardware or LLVM intrinsic.

Not claimed
-----------
Floating-point evaluation only (the twins check the kernels, not the dynamics).
"""

import math
from fractions import Fraction


def fma_exact(a, b, c):
    """IEEE fused multiply-add: a*b + c computed exactly, then rounded once to binary64.

    Inputs
    ------
    a, b, c : float (binary64)

    Outputs
    -------
    float(Fraction(a) * Fraction(b) + Fraction(c)), i.e. the exact value
    rounded once to nearest (ties to even).
    """
    return float(Fraction(a) * Fraction(b) + Fraction(c))


def matvec_row(a, x, order):
    """Twin of ``sweeps._matvec_plain`` / ``_matvec_fused`` for one row ``x`` (length 3)."""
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
    """Twin of ``sweeps._master_sweep``.

    Inputs: table as a list of rows (h, j1, j2, j3); a as nested lists.
    Outputs: (out, final_state) with out[i] the ``record`` X_1 values of row i.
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
    """Twin of ``sweeps._inside_sweep`` (fp_contract 'off') and
    ``sweeps._inside_sweep_clang_contract`` (fp_contract 'legacy_clang').

    Outputs: (h list, out, final_state) with out[i] the ``record`` X_1 values of row i.
    """
    fused = fp_contract == "legacy_clang"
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
    """Twin of ``sweeps._odd_parity_plain`` / ``_odd_parity_fused``; states is a list of 6-lists."""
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
