"""Autonomous-Adam (h, beta1) survey under the protocol of the submitted manuscript.

The submitted manuscript (its survey rule and supplement Table SM2)
classifies the Adam grid of ``kernels.adam.AdamAtlasOptions`` with a different
measurement protocol and rule than the published atlas arrays:

* the tangent vector starts at e_1 = (1, 0, ..., 0) at the initial state and is
  propagated and renormalized at every step, including the discarded ones
  (the published atlas started it after the burn-in);
* 50,000 discarded and 50,000 measured G steps (was 12,000 and 8,000);
* the recurrence-first survey rule with tau = 2e-4 and
  delta = 1e-6 (``diagnostics.survey.classify_survey``; tested equal to the
  compiled ``survey_kind`` below).

The map, the norm guard, the final-128-state recurrence errors and the cell
status are those of ``kernels.adam`` (``adam_step9``, ``_guard_atlas``,
``_finish_cell``), reused unchanged.

Equations
---------
For k = 0 .. burn+measure-1:  (z, t) <- (G(z), DG(z) t);  n_k = |t|_2 (atlas guard);
t <- t / n_k.  FTLE = (1/measure) sum_{k >= burn} log n_k.  Tail: the final
m = 128 states; e_1, e_2 as in ``kernels.adam`` (both lags over k = 2..m-1).
Class (``survey_kind``): status != 0 -> 4; e1 <= delta -> 0; e2 <= delta -> 1;
|FTLE| <= tau -> 2; FTLE > tau -> 3; otherwise 4.

Conventions
-----------
State order (X1, X2, X3, M1, M2, M3, W1, W2, W3); time and exponents per G step
(per Adam step); grid rows in the order of ``AdamAtlasOptions``
(row = i_beta1 n_h + i_h).

Arithmetic
----------
binary64. ``fp_contract='off'`` uses the FMA-free kernels (reference
arithmetic); ``fp_contract='legacy_clang'`` uses ``adam_step9_clang`` and the
fused sums of squares, the arithmetic of the computation that produced
the printed counts (built on the same rmsprop_dynamics kernels). See ``kernels.adam`` for both modes.

Not claimed
-----------
Finite-window classification of floating-point orbits; floating-point only, no
interval enclosure; no statement about attractors, basins or chaos.

References
----------
G. Benettin, L. Galgani, A. Giorgilli and J.-M. Strelcyn (1980), Lyapunov
characteristic exponents for smooth dynamical systems and for Hamiltonian
systems; a method for computing all of them. Part 2: Numerical application,
Meccanica 15, 21-30, doi:10.1007/BF02128237.
"""

import numpy as np

from ._jit import jit
from .adam import _finish_cell, _guard_atlas, _max_state_norm_clang, _sum_squares_clang, adam_step9, adam_step9_clang


@jit
def survey_kind(ftle, e1, e2, status, tau, delta):
    """Class 0..4 of eq:survey-classification for one cell (module docstring).

    Inputs
    ------
    ftle, e1, e2 : floats (FTLE per G step, recurrence errors)
    status       : float or int cell status (0 = finite orbit, no tangent reset)
    tau, delta   : thresholds (2e-4, 1e-6)

    Outputs
    -------
    int class code (index into diagnostics.survey.SURVEY_LABELS).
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
def survey_adam_cell_clang(start, beta1, h, a, beta2, q2, eps, w_floor, norm_floor, burn, measure, tail_length,
                           tau, delta, out):
    """One Adam survey cell, tangent propagated through the burn-in, fp_contract='legacy_clang'.

    Inputs
    ------
    start, beta1, h, a : (9,) initial state, momentum, learning rate, (3,3) Hessian
    beta2, q2, eps, w_floor, norm_floor : map constants and guards (``kernels.adam.AdamAtlasOptions``)
    burn, measure, tail_length : discarded and measured G steps (50,000 each), stored final states (128)
    tau, delta, out : survey thresholds (2e-4, 1e-6) and the (5,) float64 output, overwritten

    Outputs
    -------
    out = (ftle per G step, e1, e2, class 0..4 of ``survey_kind``, status bits of
    ``kernels.adam``: 1 non-finite state or tail, 2 a tangent reset at any step).
    The step and the sums of squares are fused as in ``kernels.adam.adam_step9_clang``.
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
    """Full Adam states of the final ``out.shape[0]`` of ``steps`` G steps (FMA-free, no tangent).

    Inputs
    ------
    start            : (9,) initial state
    beta1, h, a      : momentum, learning rate, (3,3) Hessian
    beta2, q2, eps, w_floor : map constants (as ``kernels.adam.adam_step9``)
    steps            : number of G steps, at least ``out.shape[0]``
    out              : (m, 9) float64, overwritten with the states after steps steps-m+1 .. steps

    Outputs
    -------
    None (in place). Used for the forward-iteration seeds of the higher-period
    orbits of supplement Table SM6 (``diagnostics.shooting``).
    """
    z = start.copy()
    t = np.zeros(9)
    m = out.shape[0]
    for k in range(steps):
        adam_step9(z, t, beta1, h, a, beta2, q2, eps, w_floor, False)
        if k >= steps - m:
            for j in range(9):
                out[k - (steps - m), j] = z[j]
