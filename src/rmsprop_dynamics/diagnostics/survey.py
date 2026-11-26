"""Classification rules and recurrence errors of the parameter surveys (Sections 6.3.2 and 8).

Two rule sets are stated in the 2026-09-30 manuscript, Section 5.3
("Criteria used in the parameter surveys"). The submitted manuscript
replaces both by one recurrence-first rule (main.tex label
eq:survey-classification, Section 6.3.2), ``classify_survey`` below.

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

Two-parameter atlases, 2026-09-30 label eq:two-parameter-classification, tau = 1e-3, delta = 1e-6:
    0 origin             FTLE < -tau,  e1 <= delta
    1 period two         FTLE < -tau,  e1 > delta, e2 <= delta
    2 circle / torus     |FTLE| <= tau, e1 > delta, e2 > delta
    3 chaotic            FTLE > tau,   e1 > delta, e2 > delta
    4 other samples      none of the above (or a non-finite input)

Euler-angle atlas, 2026-09-30 label eq:euler-classification, tau = 2e-4, delta = 1e-7:
    'fixed point'        FTLE < -tau,  e1 < delta
    'period two'         FTLE < -tau,  e1 >= delta, e2 < delta
    'near-zero FTLE'     |FTLE| <= tau, e1 >= delta, e2 >= delta
    'positive FTLE'      FTLE > tau,   e1 >= delta, e2 >= delta
    'unresolved'         none of the above (or a non-finite input)

The strict/non-strict inequalities differ between the two rule sets,
exactly as in the 2026-09-30 paper and the legacy code.

Recurrence error, label eq:recurrence-error:
    e_p = median_{k} |Z_k - Z_{k-p}|_2 / max(1, max_k |Z_k|_2)

``recurrence_errors`` is an independent NumPy evaluation used to cross-check
the compiled kernels on saved tails.

Conventions
-----------
FTLEs are per G step (one-step map, code name F = paper G). Tails are arrays
of consecutive G-step states in the state order of the producing kernel.
Code arrays index the label tuples ``TWO_PARAMETER_LABELS`` and ``EULER_LABELS``.
Status codes (0 finished, 1 tangent underflow, 2 non-finite) are those of
``kernels.orientation.STATUS_LABELS``.

Arithmetic
----------
Comparisons only, except ``recurrence_errors`` (NumPy norms and median; not
bitwise equal to the kernels because NumPy may sum in another order).

Not claimed
-----------
Finite-window labels of REPRODUCIBLE_FLOATING_POINT orbits; no class is a
proof of periodicity, an invariant circle, a torus or chaos.

Legacy source
-------------
asym_h_beta_atlas.cpp:run and plot_asym_h_beta_atlas.py:main (two-parameter
rule and relabelling); euler_norm_2026-09-11/audit.py and
atlas_transients_2026-09-26/code/atlas_common.py, atlas_check.py (Euler rule, strata);
a_current_draft_paper/reports/survey_rule_optimization_2026-10-07/full_grids.py:selected_labels
(the submitted rule, frozen in final_selected_rule.json: recurrence first,
delta = 1e-6, tau = 2e-4).

References
----------
G. Benettin, L. Galgani, A. Giorgilli and J.-M. Strelcyn (1980), Lyapunov
characteristic exponents for smooth dynamical systems and for Hamiltonian
systems; a method for computing all of them. Part 2: Numerical application,
Meccanica 15, 21-30, doi:10.1007/BF02128237.
J. A. C. Gallas (1993), Structure of the parameter space of the Henon map,
Physical Review Letters 70, 2714-2717, doi:10.1103/PhysRevLett.70.2714.
"""

import math
from types import MappingProxyType

import numpy as np

from ..errors import require
from ..kernels.orientation import STATUS_FINITE, STATUS_UNDERFLOW

TWO_PARAMETER_LABELS = ("origin", "period two", "invariant circles / tori", "chaotic dynamics", "other samples")
EULER_LABELS = ("fixed point", "period two", "near-zero FTLE", "positive FTLE", "unresolved")
EULER_LEGACY_STRATUM_NAMES = MappingProxyType({
    "fixed point": "fixed point", "period two": "period two", "near-zero FTLE": "quasiperiodic",
    "positive FTLE": "chaotic", "unresolved": "unresolved"})
"""Names used by atlas_check.py for the Euler classes; their sorted order fixes the RNG stream."""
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

    Legacy source
    -------------
    a_current_draft_paper/reports/survey_rule_optimization_2026-10-07/full_grids.py:selected_labels.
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


def classify_two_parameter(ftle, e1, e2, tau=1e-3, delta=1e-6):
    """Kind codes 0..4 of the 2026-09-30 rule eq:two-parameter-classification (vectorized).

    Inputs
    ------
    ftle, e1, e2 : array-like of equal shape (FTLE per G step, recurrence errors)
    tau, delta   : thresholds (1e-3, 1e-6)

    Outputs
    -------
    int64 array of kind codes (index into TWO_PARAMETER_LABELS); non-finite
    inputs -> 4.

    Legacy source
    -------------
    symmetric_routes_to_chaos_2026-09-27/code/asym_h_beta_atlas.cpp:run.
    """
    ftle, e1, e2 = (np.asarray(v, dtype=float) for v in (ftle, e1, e2))
    kind = np.full(ftle.shape, 4, dtype=np.int64)
    # The four conditions are disjoint, so the order of assignment is immaterial.
    kind[(ftle < -tau) & (e1 <= delta)] = 0
    kind[(ftle < -tau) & (e1 > delta) & (e2 <= delta)] = 1
    kind[(np.abs(ftle) <= tau) & (e1 > delta) & (e2 > delta)] = 2
    kind[(ftle > tau) & (e1 > delta) & (e2 > delta)] = 3
    return kind


def legacy_relabel_other(kind, e2, status, delta=1e-6):
    """Relabel 'other' cells as plot_asym_h_beta_atlas.py did before printing the Figure 10 counts.

    Inputs
    ------
    kind   : int array of raw kernel kinds (0..4)
    e2     : float array of lag-2 recurrence errors (same shape)
    status : int array of kernel status codes (0 finished, 1 tangent underflow,
             2 non-finite; ``kernels.atlases.HBetaAtlasResult.status``)
    delta  : recurrence threshold (1e-6)

    Outputs
    -------
    New int64 array (the inputs are not modified).

    Equations
    ---------
    For cells with kind == 4:
        status == 1 (tangent underflow; the orbit reached exact zero memory)  -> 0 origin
        status == 0 and e2 <= delta                                           -> 1 period two
    Non-finite cells (status 2) and the remaining finished kind-4 cells stay
    4 ('other'): a contracting spectrum without period-one or period-two
    recurrence on the saved window.

    Legacy source
    -------------
    symmetric_routes_to_chaos_2026-09-27/code/plot_asym_h_beta_atlas.py:main,
    which tested ``ftle == 0`` instead of the status; on the legacy data the
    two tests select the same cells (every ftle == 0 cell stopped by underflow).
    """
    kind = np.array(kind, dtype=np.int64, copy=True)
    e2 = np.asarray(e2, dtype=float)
    status = np.asarray(status)
    require(kind.shape == e2.shape == status.shape, "rmsprop_dynamics:survey:WrongShape",
            "kind, e2 and status must have the same shape")
    other = kind == 4
    kind[other & (status == STATUS_UNDERFLOW)] = 0
    kind[other & (status == STATUS_FINITE) & (e2 <= delta)] = 1
    return kind


def classify_euler(lle, e1, e2, tau=2e-4, delta=1e-7):
    """Labels of the 2026-09-30 rule eq:euler-classification as an object array of EULER_LABELS strings.

    Inputs
    ------
    lle, e1, e2 : array-like FTLE per G step and recurrence errors
    tau, delta  : thresholds (2e-4, 1e-7)

    Outputs
    -------
    numpy array of str (dtype object).

    Legacy source
    -------------
    a_current_draft_paper/reports/euler_norm_2026-09-11/audit.py and
    investigations/atlas_transients_2026-09-26/code/atlas_common.py:classify_euler
    (whose names 'quasiperiodic'/'chaotic' are 'near-zero FTLE'/'positive FTLE' here).
    """
    codes = euler_codes(lle, e1, e2, tau, delta)
    return np.array([EULER_LABELS[c] for c in codes.ravel()], dtype=object).reshape(codes.shape)


def euler_codes(lle, e1, e2, tau=2e-4, delta=1e-7):
    """Integer codes of the 2026-09-30 rule eq:euler-classification.

    Inputs
    ------
    lle, e1, e2 : array-like FTLE per G step and recurrence errors (same shape)
    tau, delta  : thresholds (2e-4, 1e-7)

    Outputs
    -------
    int64 array of codes 0..4, the index into EULER_LABELS; a non-finite
    input gives 4 ('unresolved').
    """
    lle, e1, e2 = (np.asarray(v, dtype=float) for v in (lle, e1, e2))
    code = np.full(lle.shape, EULER_LABELS.index("unresolved"), dtype=np.int64)
    code[(lle > tau) & (e1 >= delta) & (e2 >= delta)] = EULER_LABELS.index("positive FTLE")
    code[(np.abs(lle) <= tau) & (e1 >= delta) & (e2 >= delta)] = EULER_LABELS.index("near-zero FTLE")
    code[(lle < -tau) & (e1 >= delta) & (e2 < delta)] = EULER_LABELS.index("period two")
    code[(lle < -tau) & (e1 < delta)] = EULER_LABELS.index("fixed point")
    return code


def recurrence_errors(tail, lags=(1, 2), first_index=None):
    """Independent NumPy evaluation of eq:recurrence-error on a saved tail.

    Inputs
    ------
    tail : (m, dim) array, the final m states Z_k (one per G step)
    lags : iterable of int p
    first_index : None (default: differences for k = p..m-1, as eq:recurrence-error)
                  or an int k0 used for every lag (k = k0..m-1). The Figure 10
                  kernel uses k0 = 2 for both lags (a legacy quirk).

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


def stratified_draw(labels, seed_sequence, fraction=0.10, minimum=100):
    """Seeded stratified sample of indices, as atlas_check.py:strata.

    Inputs
    ------
    labels        : sequence of class-name strings, one per sample, in index order
    seed_sequence : entropy for ``numpy.random.default_rng`` (e.g. [20260926, 12])
    fraction      : per-class sampling fraction (0.10)
    minimum       : per-class minimum sample (100, or the whole class if smaller)

    Outputs
    -------
    dict class name -> sorted list of int indices.

    Equations
    ---------
    For each class c (in sorted order of the class names), with indices I_c in
    ascending order, draw n_c = max(ceil(fraction |I_c|), min(|I_c|, minimum))
    indices without replacement with ``Generator.choice`` and sort them.

    Conventions
    -----------
    The draws are consumed in sorted class order, so the selection of a class
    depends on the sizes of all classes sorted before it. The legacy check
    used the names 'chaotic' < 'period two' < 'quasiperiodic'
    (EULER_LEGACY_STRATUM_NAMES).
    """
    labels = list(labels)
    rng = np.random.default_rng(seed_sequence)
    pick = {}
    for c in sorted(set(labels)):
        idx = [i for i, lab in enumerate(labels) if lab == c]
        n = max(math.ceil(fraction * len(idx)), min(len(idx), minimum))
        pick[c] = sorted(rng.choice(idx, size=n, replace=False).tolist())
    return pick


def counts(codes, labels):
    """Number of samples per class.

    Inputs
    ------
    codes  : int array of class codes (index into ``labels``)
    labels : tuple of class names

    Outputs
    -------
    dict label -> int count.
    """
    codes = np.asarray(codes)
    return {label: int(np.count_nonzero(codes == i)) for i, label in enumerate(labels)}
