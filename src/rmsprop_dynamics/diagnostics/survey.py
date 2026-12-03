"""Classification rule and recurrence errors of the parameter surveys (Sections 6.3.2 and 8).

All three surveys use the recurrence-first rule of Section 6.3.2 with tau = 2e-4, delta = 1e-6,
FTLE per G step and recurrence errors e_p = median_k |Z_k - Z_{k-p}|_2 / max(1, max_k |Z_k|_2):
    0 fixed point   e1 <= delta
    1 period two    e1 > delta, e2 <= delta
    2 torus         e1, e2 > delta and |FTLE| <= tau
    3 chaotic       e1, e2 > delta and FTLE > tau
    4 other         everything else: FTLE < -tau, a non-finite e1 or e2, a failed rerun of the states, or
                    no exponent with e1, e2 > delta
A cell whose tangent computation stopped (tangent underflow in the RMSProp atlas kernel) has no
exponent, and its recurrence errors come from a completed rerun without the tangent, so only classes 0, 1
and 4 can apply. H_BETA_LEGEND_LABELS are the legend labels of Figure 10, except that the figure
relabels the last entry "higher-period orbits". The atlas kernels also return kinds by a two-parameter
rule (with FTLE < -tau also required for classes 0 and 1, and tau = 1e-3 by default in
``kernels.atlases.HBetaAtlasOptions``); the classes of the paper are those of rule (47).
"""


import numpy as np

from ..errors import require

H_BETA_LEGEND_LABELS = ("origin", "period two", "invariant circles / tori", "chaotic dynamics", "other samples")
SURVEY_LABELS = ("fixed point", "period two", "torus", "chaotic", "other")
"""Class names of the classification rule (47) of the paper, in code order (``classify_survey``)."""
SURVEY_TAU = 2e-4
SURVEY_DELTA = 1e-6


def classify_survey(ftle, e1, e2, state_ok=None, ftle_ok=None, tau=SURVEY_TAU, delta=SURVEY_DELTA):
    """Return the class codes 0..4 (indices into SURVEY_LABELS) of the survey rule, as an int64 array.

    ftle (per step) and the recurrence errors e1, e2 have one common shape. state_ok marks samples whose
    orbit (or its rerun without the tangent) finished with finite states, and ftle_ok samples whose tangent
    computation finished, so that ftle is an exponent; both default to all True.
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
    """Return the recurrence errors {p: e_p} of a saved (m, dim) array of consecutive states, one per G step.

    This cross-checks the compiled kernels, which may sum in another order. The differences run over
    k = p..m-1, or over k = first_index..m-1 for every lag when first_index is given (the Figure 10
    kernel uses 2 for both lags, as the saved runs did).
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
