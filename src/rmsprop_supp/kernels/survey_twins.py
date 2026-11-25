"""Pure-Python twins of the kernels added for the submitted survey protocol.

Each function repeats the arithmetic of one compiled kernel with plain Python
floats (``math.sqrt``, ``math.log``), lists and no NumPy vector operations,
so that tests/test_survey_protocol.py can confirm on short runs that the
compiled kernels compute exactly what their source says, bit for bit. The
mirrored kernels are ``kernels.atlases.state_tail``, ``tail_recurrence``,
``kernels.survey_adam.survey_kind``, ``survey_adam_cell`` (and its ``_clang``
variant) and ``adam_state_tail``.

Equations
---------
Those of the mirrored kernels (``kernels.atlases``, ``kernels.survey_adam``).

Conventions
-----------
Same argument order, state order and time unit (G step) as each mirrored
kernel; results are returned instead of written into output arrays.

Arithmetic
----------
binary64 Python floats; with ``fused=True`` each fused multiply-add of the
legacy clang build is evaluated exactly in rational arithmetic and rounded
once (``reference_sweeps.fma_exact``, through ``reference_adam``).

Not claimed
-----------
Test oracles only; floating-point evaluation, no interval enclosure.

Legacy source
-------------
Those of the mirrored kernels.
"""

import math

from .reference_adam import _sum_squares, adam_step9, median, renormalize_atlas


def state_tail(a, h, beta, eps, z0, steps, m):
    """Twin of ``atlases.state_tail``.

    Inputs
    ------
    a : 3x3 nested list; h, beta, eps : floats; z0 : 6 floats; steps, m : ints

    Outputs
    -------
    (status, tail) with tail the list of the final m states (lists of 6 floats).
    """
    x = list(z0[:3])
    w = list(z0[3:])
    eps_over_h = eps / h
    q = 1.0 - beta
    tail = []
    for k in range(steps):
        g = [a[j][0] * x[0] + a[j][1] * x[1] + a[j][2] * x[2] for j in range(3)]
        for j in range(3):
            wn = math.sqrt(beta * w[j] * w[j] + q * g[j] * g[j])
            x[j] = x[j] - g[j] / (wn + eps_over_h)
            w[j] = wn
        if k >= steps - m:
            tail.append(x + w)
    finite = all(math.isfinite(v) for row in tail for v in row)
    return (0 if finite else 2), tail


def tail_recurrence(tail, first_index):
    """Twin of ``atlases.tail_recurrence``.

    Inputs
    ------
    tail : list of m states (lists of 6 floats); first_index : int

    Outputs
    -------
    (e1, e2).
    """
    m = len(tail)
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
            diff = tail[k][j] - tail[k - 1][j]
            s1 += diff * diff
        d1.append(math.sqrt(s1))
    d2 = []
    for k in range(2, m):
        s2 = 0.0
        for j in range(6):
            diff = tail[k][j] - tail[k - 2][j]
            s2 += diff * diff
        d2.append(math.sqrt(s2))
    return median(d1) / maxnorm, median(d2) / maxnorm


def survey_kind(ftle, e1, e2, status, tau=2e-4, delta=1e-6):
    """Twin of ``survey_adam.survey_kind``.

    Inputs
    ------
    ftle, e1, e2 : floats; status : int; tau, delta : thresholds

    Outputs
    -------
    int class code 0..4.
    """
    if status != 0 or not (math.isfinite(e1) and math.isfinite(e2)):
        return 4
    if e1 <= delta:
        return 0
    if e2 <= delta:
        return 1
    if not math.isfinite(ftle):
        return 4
    if abs(ftle) <= tau:
        return 2
    return 3 if ftle > tau else 4


def survey_adam_cell(start, beta1, h, a, beta2, q2, eps, w_floor, norm_floor, burn, measure, tail_length,
                     tau=2e-4, delta=1e-6, fused=False):
    """Twin of ``survey_adam.survey_adam_cell`` (``survey_adam_cell_clang`` when fused).

    Inputs
    ------
    As the kernel, with Python floats and lists; ``fused`` selects the legacy clang arithmetic.

    Outputs
    -------
    (ftle, e1, e2, kind, status).
    """
    z = list(start)
    t = [1.0] + [0.0] * 8
    total = burn + measure
    acc = 0.0
    resets = 0
    tail = []
    for k in range(total):
        z, t = adam_step9(z, t, beta1, h, a, beta2, q2, eps, w_floor, True, fused)
        norm, t, reset = renormalize_atlas(t, norm_floor, fused)
        resets += reset
        if k >= burn:
            acc += math.log(norm)
        if k >= total - tail_length:
            tail.append(list(z))
    maxnorm = 1.0
    for row in tail:
        r = math.sqrt(_sum_squares(row, fused))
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
    finite = all(math.isfinite(v) for v in z) and all(math.isfinite(v) for row in tail for v in row)
    status = (0 if finite else 1) + (2 if resets else 0)
    return ftle, e1, e2, survey_kind(ftle, e1, e2, status, tau, delta), status


def adam_state_tail(start, beta1, h, a, beta2, q2, eps, w_floor, steps, m):
    """Twin of ``survey_adam.adam_state_tail``.

    Inputs
    ------
    As the kernel, with Python floats and lists; m : number of stored states.

    Outputs
    -------
    List of the final m states (lists of 9 floats).
    """
    z = list(start)
    t = [0.0] * 9
    out = []
    for k in range(steps):
        z, t = adam_step9(z, t, beta1, h, a, beta2, q2, eps, w_floor, False)
        if k >= steps - m:
            out.append(list(z))
    return out
