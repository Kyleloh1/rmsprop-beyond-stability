"""Pure-Python twins of the numba kernels.

Each function here repeats the arithmetic of a compiled kernel with plain
Python floats (``math.sqrt``, ``math.log``) and no NumPy vector operations.
They are slow and exist only so the tests can confirm, on short runs, that
the compiled kernels compute exactly what their source says (bit for bit).
Topic modules ``reference_<topic>.py`` hold the twins of other kernels.

Conventions
-----------
Same inputs and state order as the twinned kernels; lists of floats instead
of arrays.

Arithmetic
----------
Python floats (binary64), math.sqrt and math.log from the platform libm,
the same operation order as the kernels.

Not claimed
-----------
Test oracles only.
"""

import math


def step3(z, h, a, beta, q, eps, want_jacobian):
    """Twin of ``kernels.trajectories.step3``; returns (new z list, jac or None)."""
    g = [a[i][0] * z[0] + a[i][1] * z[1] + a[i][2] * z[2] for i in range(3)]
    jac = [[0.0] * 6 for _ in range(6)] if want_jacobian else None
    x_new, w_new = [0.0] * 3, [0.0] * 3
    for i in range(3):
        gi, wi = g[i], z[i + 3]
        w = math.sqrt(beta * wi * wi + q * gi * gi)
        den = w + eps / h
        x_new[i] = z[i] - gi / den
        w_new[i] = w
        if want_jacobian:
            b = q * gi / w
            c = beta * wi / w
            coefficient = 1.0 / den - gi * b / (den * den)
            for j in range(3):
                jac[i][j] = (1.0 if i == j else 0.0) - coefficient * a[i][j]
                jac[i + 3][j] = b * a[i][j]
            jac[i][i + 3] = gi * c / (den * den)
            jac[i + 3][i + 3] = c
    return x_new + w_new, jac


def mgs_qr(v):
    """Twin of ``kernels.trajectories.mgs_qr``; ``v`` is a list of rows, modified in place."""
    d, rank = len(v), len(v[0])
    logs = [0.0] * rank
    for j in range(rank):
        for _pass in range(2):
            for k in range(j):
                dot = 0.0
                for i in range(d):
                    dot += v[i][k] * v[i][j]
                for i in range(d):
                    v[i][j] -= dot * v[i][k]
        norm = 0.0
        for i in range(d):
            norm += v[i][j] * v[i][j]
        norm = math.sqrt(norm)
        logs[j] = math.log(norm)
        for i in range(d):
            v[i][j] /= norm
    return logs


def left_multiply(jac, frame):
    """Twin of ``kernels.trajectories._left_multiply``: returns J Q with sums from 0 over l."""
    d, rank = len(frame), len(frame[0])
    out = [[0.0] * rank for _ in range(d)]
    for i in range(d):
        for j in range(rank):
            s = 0.0
            for l in range(d):
                s += jac[i][l] * frame[l][j]
            out[i][j] = s
    return out


def trajectory_job(z, h, a, beta, q, eps, checkpoints, window, stride, qr_warm, qr_measure, qr_blocks):
    """Twin of ``kernels.trajectories._one_job`` for one start; returns (samples, ends, exps) as nested lists."""
    z = list(z)
    nc = len(checkpoints)
    samples = [[] for _ in range(nc)]
    ends = [None] * nc
    exps = [[[0.0] * 6 for _ in range(qr_blocks)] for _ in range(nc)]
    frame = None
    tangent_length = qr_warm + qr_measure
    block_length = qr_measure // qr_blocks
    ci = 0
    for t in range(1, checkpoints[-1] + 1):
        end = checkpoints[ci]
        tangent = t > end - tangent_length
        if t == end - tangent_length + 1:
            frame = [[1.0 if r == s else 0.0 for s in range(6)] for r in range(6)]
        for _s in range(2):
            z, jac = step3(z, h, a, beta, q, eps, tangent)
            if tangent:
                frame = left_multiply(jac, frame)
        if tangent:
            logs = mgs_qr(frame)
            if t > end - qr_measure:
                block = (t - (end - qr_measure) - 1) // block_length
                for j in range(6):
                    exps[ci][block][j] += logs[j] / float(block_length)
        if t > end - window and (t - (end - window)) % stride == 0:
            samples[ci].append(list(z))
        if t == end:
            ends[ci] = list(z)
            ci += 1
            if ci == nc:
                break
    return samples, ends, exps


def qr_chain(matrices, frame):
    """Twin of ``kernels.trajectories.qr_chain``; returns (frame, logs) as nested lists."""
    frame = [list(row) for row in frame]
    logs = []
    for matrix in matrices:
        frame = left_multiply([list(row) for row in matrix], frame)
        logs.append(mgs_qr(frame))
    return frame, logs
