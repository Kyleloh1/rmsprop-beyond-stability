"""Autonomous-Adam (h, beta1) survey cells under the protocol of the submitted manuscript (Table SM2).

The grid is that of ``kernels.adam.AdamAtlasOptions``, but the protocol differs from the published
atlas. The tangent starts at e_1 at the initial state and is propagated and renormalized at every
step, the discarded ones included; there are 50,000 discarded and 50,000 measured G steps; and the
cell is classified by the survey rule with tau = 2e-4 and delta = 1e-6. The map, the atlas norm
guard, the recurrence errors of the final 128 states and the cell status are those of ``kernels.adam``.

FTLE = (1/measure) sum_{k >= burn} log n_k, n_k the tangent norm after step k. ``survey_kind`` gives
class 4 when status != 0, else 0 if e1 <= delta, 1 if e2 <= delta, 2 if |FTLE| <= tau, 3 if
FTLE > tau, and 4 otherwise; it equals ``diagnostics.survey.classify_survey``. The cell kernel uses
the legacy_clang arithmetic of ``kernels.adam``, which produced the printed counts.
"""

import numpy as np

from ._jit import jit
from .adam import _finish_cell, _guard_atlas, _max_state_norm_clang, _sum_squares_clang, adam_step9, adam_step9_clang


@jit
def survey_kind(ftle, e1, e2, status, tau, delta):
    """Class 0..4 of the survey classification rule for one cell, an index into ``diagnostics.survey.SURVEY_LABELS``."""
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
def survey_adam_cell_clang(start, beta1, h, a, beta2, q2, eps, w_floor, norm_floor, burn, measure, tail_length,
                           tau, delta, out):
    """One Adam survey cell with the tangent propagated through the burn-in, in legacy_clang arithmetic.

    ``start`` is the (9,) initial state and ``a`` the (3, 3) Hessian. Writes into ``out`` (5,) the FTLE
    per G step, e1, e2, the class of ``survey_kind`` and the status bits of ``kernels.adam``.
    """
    z = start.copy()
    t = np.zeros(9)
    t[0] = 1.0
    total = burn + measure
    tail = np.zeros((tail_length, 9))
    acc = 0.0
    resets = 0
    for k in range(total):
        adam_step9_clang(z, t, beta1, h, a, beta2, q2, eps, w_floor, True)
        norm, reset = _guard_atlas(np.sqrt(_sum_squares_clang(t)), t, norm_floor)
        resets += reset
        if k >= burn:
            acc += np.log(norm)
        if k >= total - tail_length:
            for j in range(9):
                tail[k - (total - tail_length), j] = z[j]
    _finish_cell(acc, measure, z, tail, _max_state_norm_clang(tail), resets, tau, delta, out)
    out[3] = survey_kind(out[0], out[1], out[2], out[4], tau, delta)


@jit
def adam_state_tail(start, beta1, h, a, beta2, q2, eps, w_floor, steps, out):
    """Write into ``out`` (m, 9) the Adam states after steps steps-m+1..steps, FMA-free and without tangent.

    Used for the forward-iteration seeds of the higher-period orbits of Table SM6 (``diagnostics.shooting``).
    """
    z = start.copy()
    t = np.zeros(9)
    m = out.shape[0]
    for k in range(steps):
        adam_step9(z, t, beta1, h, a, beta2, q2, eps, w_floor, False)
        if k >= steps - m:
            for j in range(9):
                out[k - (steps - m), j] = z[j]
