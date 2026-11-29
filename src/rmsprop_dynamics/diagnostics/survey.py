"""Classification rules and recurrence errors of the parameter surveys (Sections 6.3.2 and 8).

The submitted manuscript classifies the survey cells by one recurrence-first
rule (label eq:survey-classification, Section 6.3.2), ``classify_survey``
below. The module also keeps the class names of the earlier two-parameter
rule (``TWO_PARAMETER_LABELS``), which the atlas kernels still compute.

Equations
---------
Submitted manuscript, label eq:survey-classification, tau = 2e-4, delta = 1e-6,
used by all three surveys (``classify_survey``; recurrence is tested first):
    0 fixed point / origin   e1 <= delta
    1 period two             e1 > delta,  e2 <= delta
    2 torus                  |FTLE| <= tau, e1 > delta, e2 > delta
    3 chaotic                FTLE > tau,   e1 > delta, e2 > delta
    4 other                  none of the above: FTLE < -tau with e1, e2 > delta, a
                             non-finite e1 or e2 or failed state replay, or an
                             unavailable exponent with e1, e2 > delta
A cell whose tangent computation stopped (the RMSProp atlas kernel's
tangent underflow) has no exponent; its recurrence errors come from a
completed state-only replay and only rows 0 and 1 can apply.

Two-parameter atlases, earlier rule, tau = 1e-3, delta = 1e-6:
    0 origin             FTLE < -tau,  e1 <= delta
    1 period two         FTLE < -tau,  e1 > delta, e2 <= delta
    2 circle / torus     |FTLE| <= tau, e1 > delta, e2 > delta
    3 chaotic            FTLE > tau,   e1 > delta, e2 > delta
    4 other samples      none of the above (or a non-finite input)

Recurrence error, label eq:recurrence-error:
    e_p = median_{k} |Z_k - Z_{k-p}|_2 / max(1, max_k |Z_k|_2)

``recurrence_errors`` is an independent NumPy evaluation used to cross-check
the compiled kernels on saved tails.

Conventions
-----------
FTLEs are per G step (one-step map, code name F = paper G). Tails are arrays
of consecutive G-step states in the state order of the producing kernel.
Code arrays index the label tuples ``TWO_PARAMETER_LABELS`` and ``SURVEY_LABELS``.

Arithmetic
----------
Comparisons only, except ``recurrence_errors`` (NumPy norms and median; not
bitwise equal to the kernels because NumPy may sum in another order).

Not claimed
-----------
Finite-window labels of REPRODUCIBLE_FLOATING_POINT orbits; no class is a
proof of periodicity, an invariant circle, a torus or chaos.

References
----------
G. Benettin, L. Galgani, A. Giorgilli and J.-M. Strelcyn (1980), Lyapunov
characteristic exponents for smooth dynamical systems and for Hamiltonian
systems; a method for computing all of them. Part 2: Numerical application,
Meccanica 15, 21-30, doi:10.1007/BF02128237.
J. A. C. Gallas (1993), Structure of the parameter space of the Henon map,
Physical Review Letters 70, 2714-2717, doi:10.1103/PhysRevLett.70.2714.
"""


import numpy as np

from ..errors import require

TWO_PARAMETER_LABELS = ("origin", "period two", "invariant circles / tori", "chaotic dynamics", "other samples")
SURVEY_LABELS = ("fixed point", "period two", "torus", "chaotic", "other")
"""Class names of eq:survey-classification in code order (``classify_survey``)."""
SURVEY_TAU = 2e-4
SURVEY_DELTA = 1e-6


def classify_survey(ftle, e1, e2, state_ok=None, ftle_ok=None, tau=SURVEY_TAU, delta=SURVEY_DELTA):
    """Class codes 0..4 of the submitted rule eq:survey-classification (recurrence first).

    Inputs
    ------
    ftle, e1, e2 : array-like of equal shape; FTLE per G step and the recurrence errors
    state_ok     : bool array, the orbit (or its state-only replay) finished with
                   finite states (default: all True)
    ftle_ok      : bool array, the tangent computation finished, so ``ftle`` is an
                   exponent (default: all True); False cells can only be classes 0, 1 or 4
    tau, delta   : thresholds (2e-4, 1e-6)

    Outputs
    -------
    int64 array of codes (index into SURVEY_LABELS).

    Equations
    ---------
        valid = state_ok & finite(e1) & finite(e2)
        0: valid & e1 <= delta
        1: valid & e1 > delta & e2 <= delta
        n = valid & e1 > delta & e2 > delta & ftle_ok & finite(ftle)
        2: n & |ftle| <= tau;   3: n & ftle > tau;   4 otherwise
    """
    ftle, e1, e2 = (np.asarray(v, dtype=float) for v in (ftle, e1, e2))
    require(ftle.shape == e1.shape == e2.shape, "rmsprop_dynamics:survey:WrongShape",
            "ftle, e1 and e2 must have the same shape")
    state_ok = np.ones(ftle.shape, dtype=bool) if state_ok is None else np.asarray(state_ok, dtype=bool)
    ftle_ok = np.ones(ftle.shape, dtype=bool) if ftle_ok is None else np.asarray(ftle_ok, dtype=bool)
    require(state_ok.shape == ftle.shape and ftle_ok.shape == ftle.shape, "rmsprop_dynamics:survey:WrongShape",
            "state_ok and ftle_ok must have the shape of ftle")
    require(tau > 0 and delta > 0, "rmsprop_dynamics:survey:BadThreshold", f"tau={tau}, delta={delta}")
    kind = np.full(ftle.shape, 4, dtype=np.int64)
    valid = state_ok & np.isfinite(e1) & np.isfinite(e2)
    kind[valid & (e1 <= delta)] = 0
    kind[valid & (e1 > delta) & (e2 <= delta)] = 1
    rest = valid & (e1 > delta) & (e2 > delta) & ftle_ok & np.isfinite(ftle)
    kind[rest & (np.abs(ftle) <= tau)] = 2
    kind[rest & (ftle > tau)] = 3
    return kind


def recurrence_errors(tail, lags=(1, 2), first_index=None):
    """Independent NumPy evaluation of eq:recurrence-error on a saved tail.

    Inputs
    ------
    tail : (m, dim) array, the final m states Z_k (one per G step)
    lags : iterable of int p
    first_index : None (default: differences for k = p..m-1, as eq:recurrence-error)
                  or an int k0 used for every lag (k = k0..m-1). The Figure 10
                  kernel uses k0 = 2 for both lags, as the saved runs did.

    Outputs
    -------
    dict p -> e_p (float).
    """
    tail = np.asarray(tail, dtype=float)
    require(tail.ndim == 2 and tail.shape[0] >= 3, "rmsprop_dynamics:survey:WrongShape", "tail must be (m>=3, dim)")
    scale = max(1.0, float(np.linalg.norm(tail, axis=1).max()))
    out = {}
    for p in lags:
        k0 = p if first_index is None else int(first_index)
        require(k0 >= p, "rmsprop_dynamics:survey:BadLag", f"first_index {k0} < lag {p}")
        out[int(p)] = float(np.median(np.linalg.norm(tail[k0:] - tail[k0 - p:tail.shape[0] - p], axis=1)) / scale)
    return out
