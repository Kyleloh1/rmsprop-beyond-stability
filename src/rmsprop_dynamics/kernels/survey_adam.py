"""Autonomous-Adam (h, beta1) survey cells on the grid of Table SM2.

The grid is that of ``kernels.adam.AdamAtlasOptions``, with a different protocol. The tangent starts
at e_1 at the initial state and is propagated and renormalized at every step, the discarded ones
included; ``burn`` and ``measure`` are arguments (the paper: 100,000 and 10^7 G steps, Section 6.3.2);
and the cell is classified by the survey rule with the thresholds passed by ``diagnostics.paper_survey``,
tau = 2e-4 and delta = 1e-6. The map, the treatment of zero and non-finite tangent
norms (``_guard_atlas``), the recurrence errors of the final 128 states and the cell status are those
of ``kernels.adam``.

FTLE = (1/measure) sum_{k >= burn} log n_k, n_k the tangent norm after step k. ``survey_kind`` gives
class 4 when status != 0, else 0 if e1 <= delta, 1 if e2 <= delta, 2 if |FTLE| <= tau, 3 if
FTLE > tau, and 4 otherwise; it equals ``diagnostics.survey.classify_survey``. The cell kernel uses
the fma arithmetic of ``kernels.adam``, which produced the printed counts.
"""

import numpy as np

from ._jit import jit
from .adam import _finish_cell, _guard_atlas, _max_state_norm_fused, _sum_squares_fused, adam_step9, adam_step9_fused


@jit
def survey_kind(ftle, e1, e2, status, tau, delta):
    """Return the survey class 0..4 of one cell, an index into ``diagnostics.survey.SURVEY_LABELS``.

    ``ftle`` is per G step, e1 and e2 are the recurrence errors, and ``tau`` and ``delta`` their
    thresholds. The rule is in the module docstring; a non-finite e1, e2 or ftle can also give class 4.
    """
    if status != 0 or not (np.isfinite(e1) and np.isfinite(e2)):
        return 4
    if e1 <= delta:
        return 0
    if e2 <= delta:
        return 1
    if not np.isfinite(ftle):
        return 4
    if abs(ftle) <= tau:
        return 2
    if ftle > tau:
        return 3
    return 4


@jit
def survey_adam_cell_fused(start, beta1, h, a, beta2, q2, eps, w_floor, norm_floor, burn, measure, tail_length,
                           tau, delta, out):
    """Compute one Adam survey cell with fused multiply-adds and write its five results into ``out`` (5,).

    The orbit of G_beta1 starts at ``start`` (9,) and makes ``burn`` discarded and ``measure`` measured
    steps, with a tangent propagated throughout. ``out`` receives the leading exponent per G step, the
    recurrence errors e1 and e2 of the last ``tail_length`` states, the class of ``survey_kind`` and the
    status bits of ``kernels.adam``. ``a`` is the (3, 3) Hessian and q2 the value of 1-beta2.
    """
    z = start.copy()
    t = np.zeros(9)
    t[0] = 1.0
    total = burn + measure
    tail = np.zeros((tail_length, 9))
    acc = 0.0
    resets = 0
    for k in range(total):
        adam_step9_fused(z, t, beta1, h, a, beta2, q2, eps, w_floor, True)
        norm, reset = _guard_atlas(np.sqrt(_sum_squares_fused(t)), t, norm_floor)
        resets += reset
        if k >= burn:
            acc += np.log(norm)
        if k >= total - tail_length:
            for j in range(9):
                tail[k - (total - tail_length), j] = z[j]
    _finish_cell(acc, measure, z, tail, _max_state_norm_fused(tail), resets, tau, delta, out)
    out[3] = survey_kind(out[0], out[1], out[2], out[4], tau, delta)


@jit
def adam_state_tail(start, beta1, h, a, beta2, q2, eps, w_floor, steps, out):
    """Run ``steps`` steps of G_beta1 from ``start`` (9,) and write the last m states into ``out`` (m, 9).

    Row r is the state after step steps-m+1+r. Computed without fused multiply-adds and without a
    tangent. These states give the starting guesses of Newton's method for the higher-period orbits
    of Table SM6 (``diagnostics.shooting``).
    """
    z = start.copy()
    t = np.zeros(9)
    m = out.shape[0]
    for k in range(steps):
        adam_step9(z, t, beta1, h, a, beta2, q2, eps, w_floor, False)
        if k >= steps - m:
            for j in range(9):
                out[k - (steps - m), j] = z[j]
