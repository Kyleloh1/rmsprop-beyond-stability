"""(h, beta) atlas kernel of Figure 10: one-vector FTLE and final-128 recurrence per grid cell.

numba port of ``asym_h_beta_atlas.cpp`` in
RMSProp-Dynamics/investigations/symmetric_routes_to_chaos_2026-09-27/code.
The legacy compiler flags were not recorded and no binary was kept. On this
platform the FMA-free port reproduces the legacy output array bit for bit
(checked by the Figure 10 workflow), which indicates an FMA-free legacy build;
because the flags are unknown the bitwise check is recorded as non-decisive
and the class counts decide.

Equations (one G step with tangent, i = 0,1,2; q = 1-beta evaluated per cell)
-----------------------------------------------------------------------------
    g_i  = (A_i0 X_0 + A_i1 X_1) + A_i2 X_2,   dg_i likewise with tX
    W'_i = sqrt( (beta W_i) W_i + (q g_i) g_i )
    s_i  = fmax(W'_i, floor)                         (floor = MEMORY_FLOOR = 1e-300)
    dW_i = ((q g_i)/s_i) dg_i + ((beta W_i)/s_i) tW_i
    den  = W'_i + eps/h
    X'_i = X_i - g_i/den
    tX'_i = (tX_i - dg_i/den) + (g_i/(den den)) dW_i
    n    = sqrt( sum_i ((tX'_i tX'_i) + (dW_i dW_i)) )

The state update is ``model.maps.rmsprop_step``; the tangent is its
directional derivative written in the legacy operation order.

FTLE = sum of log n over steps burn..burn+measure-1, divided by ``measure``.

Stopped cells (status)
----------------------
The legacy kernel stopped a cell ('bad') when n was not finite or n <= 0
(before the state update), or when X' was not finite, and wrote
FTLE = e1 = e2 = 0 and kind 4. The port writes the same values (so the
legacy output file is reproduced) and records why the cell stopped:

    status 0  finished normally
    status 1  tangent underflow: n == 0 exactly (every tangent component
              underflowed to zero; happens when an origin orbit reaches
              exact zero memory)
    status 2  non-finite tangent norm or state

Only status-1 cells are relabelled as origin by
``diagnostics.survey.legacy_relabel_other``.

Recurrence (legacy quirk kept)
------------------------------
The final m = 128 states Z_0..Z_127 are stored. The scale is
max(1, max_k |Z_k|_2). Both lag-1 and lag-2 distances are formed for
k = 2..127 only (126 values each), so lag 1 omits the pair (Z_1, Z_0) that
main.tex label eq:recurrence-error would include:

    e_p = median_{2 <= k <= 127} |Z_k - Z_{k-p}|_2 / max(1, max_k |Z_k|_2)

Option ``recurrence_first_index`` (default 2) reproduces this; 1 gives the
eq:recurrence-error set for lag 1 (lag 2 always starts at k = 2).

Classification: the 2026-09-30 rule eq:two-parameter-classification (the
current manuscript uses eq:survey-classification, see ``diagnostics.paper_survey``),
kinds 0..4, identical to ``diagnostics.survey.classify_two_parameter``
(tested).

State-only replay (submitted survey protocol)
---------------------------------------------
The submitted manuscript classifies a cell whose tangent computation
stopped from a completed state-only replay of the same orbit
(``state_tail``: the state update above without the tangent, run for
burn + measure steps, final m states kept) and the same recurrence errors
(``tail_recurrence``, k = first_index..m-1 for lag 1 and 2..m-1 for lag 2).
``replay_recurrence`` applies this to a list of cells.

Conventions
-----------
One-step map G; FTLE per G step; state (X1,X2,X3,W1,W2,W3).

Arithmetic
----------
binary64, no FMA; libm sqrt/log; medians by sorting.

Not claimed
-----------
REPRODUCIBLE_FLOATING_POINT finite-window classification of each cell; no
statement about attractors, their basins or long-time behaviour.

Legacy source
-------------
symmetric_routes_to_chaos_2026-09-27/code/asym_h_beta_atlas.cpp:run, main;
plot_asym_h_beta_atlas.py:orbit (panels);
a_current_draft_paper/reports/unified_survey_criteria_2026-10-07/compare.py:orbit_tail
and survey_rule_optimization_2026-10-07/full_grids.py (state-only replay).
"""

import math
from dataclasses import dataclass

import numpy as np

from ..constants import EPSILON, START_Z0
from ..errors import require
from ..model.maps import rmsprop_step
from ..model.spec import RMSPropMapSpec
from ..numerics import require_finite
from ..results import ResultBase, freeze
from ._jit import jit, jit_parallel, numba_threads, prange
from .orientation import MEMORY_FLOOR, STATUS_FINITE, STATUS_NONFINITE, STATUS_UNDERFLOW, median_of


@jit
def atlas_cell(a, h, beta, eps, z0, t0, floor, burn, measure, m, first_index, tau, delta, out):
    """One (h, beta) cell of asym_h_beta_atlas.cpp:run.

    Inputs
    ------
    a            : (3,3) float64 Hessian
    h, beta, eps : learning rate, memory decay, regularizer (1-beta is evaluated here)
    z0, t0       : (6,) start state and tangent
    floor        : lower bound of W' in the tangent division (MEMORY_FLOOR)
    burn, measure: discarded and measured G steps
    m            : stored final states (128)
    first_index  : first k of the lag-1 differences (2 = legacy quirk)
    tau, delta   : classification thresholds (1e-3, 1e-6)
    out          : (5,) float64, overwritten

    Outputs
    -------
    ``out`` = (ftle, e1, e2, kind, status); stopped cells (status 1 or 2) have
    ftle = e1 = e2 = 0 and kind 4, exactly as the legacy output.
    """
    x = np.empty(3)
    w = np.empty(3)
    t = np.empty(6)
    for j in range(3):
        x[j] = z0[j]
        w[j] = z0[j + 3]
    for j in range(6):
        t[j] = t0[j]
    tail = np.zeros((m, 6))
    g = np.empty(3)
    dg = np.empty(3)
    wn = np.empty(3)
    dw = np.empty(3)
    xn = np.empty(3)
    tn = np.empty(3)
    logs = 0.0
    status = STATUS_FINITE
    eps_over_h = eps / h
    q = 1.0 - beta
    total = burn + measure
    for k in range(total):
        for j in range(3):
            g[j] = a[j, 0] * x[0] + a[j, 1] * x[1] + a[j, 2] * x[2]
            dg[j] = a[j, 0] * t[0] + a[j, 1] * t[1] + a[j, 2] * t[2]
            wn[j] = np.sqrt(beta * w[j] * w[j] + q * g[j] * g[j])
            safe = wn[j] if wn[j] > floor else floor
            dw[j] = q * g[j] / safe * dg[j] + beta * w[j] / safe * t[j + 3]
            den = wn[j] + eps_over_h
            xn[j] = x[j] - g[j] / den
            tn[j] = t[j] - dg[j] / den + g[j] / (den * den) * dw[j]
        norm2 = 0.0
        for j in range(3):
            norm2 += tn[j] * tn[j] + dw[j] * dw[j]
        norm = np.sqrt(norm2)
        if not np.isfinite(norm):
            status = STATUS_NONFINITE
            break
        if norm <= 0.0:
            status = STATUS_UNDERFLOW
            break
        if k >= burn:
            logs += np.log(norm)
        for j in range(3):
            x[j] = xn[j]
            w[j] = wn[j]
            t[j] = tn[j] / norm
            t[j + 3] = dw[j] / norm
        if k >= total - m:
            row = k - (total - m)
            for j in range(3):
                tail[row, j] = x[j]
                tail[row, j + 3] = w[j]
        if not (np.isfinite(x[0]) and np.isfinite(x[1]) and np.isfinite(x[2])):
            status = STATUS_NONFINITE
            break
    out[4] = status
    if status != STATUS_FINITE:
        out[0] = 0.0
        out[1] = 0.0
        out[2] = 0.0
        out[3] = 4
        return
    maxnorm = 1.0
    for k in range(m):
        s = 0.0
        for j in range(6):
            s += tail[k, j] * tail[k, j]
        r = np.sqrt(s)
        if r > maxnorm:
            maxnorm = r
    count1 = m - first_index
    count2 = m - 2
    d1 = np.empty(count1)
    d2 = np.empty(count2)
    for k in range(first_index, m):
        s1 = 0.0
        for j in range(6):
            diff = tail[k, j] - tail[k - 1, j]
            s1 += diff * diff
        d1[k - first_index] = np.sqrt(s1)
    for k in range(2, m):
        s2 = 0.0
        for j in range(6):
            diff = tail[k, j] - tail[k - 2, j]
            s2 += diff * diff
        d2[k - 2] = np.sqrt(s2)
    ftle = logs / float(measure)
    e1 = median_of(d1) / maxnorm
    e2 = median_of(d2) / maxnorm
    kind = 4
    if ftle < -tau and e1 <= delta:
        kind = 0
    elif ftle < -tau and e1 > delta and e2 <= delta:
        kind = 1
    elif abs(ftle) <= tau and e1 > delta and e2 > delta:
        kind = 2
    elif ftle > tau and e1 > delta and e2 > delta:
        kind = 3
    out[0] = ftle
    out[1] = e1
    out[2] = e2
    out[3] = kind


@jit_parallel
def _atlas_all(a, hs, betas, eps, z0, t0, floor, burn, measure, m, first_index, tau, delta, results):
    for k in prange(hs.shape[0]):
        atlas_cell(a, hs[k], betas[k], eps, z0, t0, floor, burn, measure, m, first_index, tau, delta, results[k])


@dataclass(frozen=True)
class HBetaAtlasOptions:
    """Options of ``h_beta_atlas`` (defaults = asym_h_beta_atlas.cpp).

    Fields
    ------
    epsilon                 regularizer (1e-7); the kernel uses eps/h per cell
    burn                    discarded G steps (12,000)
    measure                 measured G steps (8,000)
    tail                    stored final states m (128)
    recurrence_first_index  first k of the lag-1 differences (2 = legacy quirk)
    tau, delta              thresholds of the 2026-09-30 eq:two-parameter-classification (1e-3, 1e-6)
    z0                      start START_Z0 = (0.3, 0.4, -0.3, 0.2, 0.2, 0.2)
    tangent0                initial tangent, each entry 1/sqrt(6)
    memory_floor            lower bound of W' in the tangent division (MEMORY_FLOOR = 1e-300)

    1-beta is evaluated per cell at run time, ``1.0 - beta`` (the legacy
    choice); beta varies continuously over the grid, so no literal value exists.
    """

    epsilon: float = EPSILON
    burn: int = 12_000
    measure: int = 8_000
    tail: int = 128
    recurrence_first_index: int = 2
    tau: float = 1e-3
    delta: float = 1e-6
    z0: tuple = START_Z0
    tangent0: tuple = (1.0 / math.sqrt(6.0),) * 6
    memory_floor: float = MEMORY_FLOOR

    def __post_init__(self):
        require(self.measure >= 1 and self.burn >= 0, "rmsprop_dynamics:atlases:BadLengths",
                f"burn={self.burn}, measure={self.measure}")
        require(3 <= self.tail <= self.burn + self.measure, "rmsprop_dynamics:atlases:BadTail", f"tail={self.tail}")
        require(self.recurrence_first_index in (1, 2), "rmsprop_dynamics:atlases:BadFirstIndex",
                "recurrence_first_index must be 1 or 2")
        require(len(self.z0) == 6 and len(self.tangent0) == 6, "rmsprop_dynamics:atlases:WrongShape",
                "z0 and tangent0 must have 6 entries")
        require(self.tau > 0 and self.delta > 0 and self.memory_floor > 0, "rmsprop_dynamics:atlases:BadThreshold",
                "tau, delta and memory_floor must be positive")


@dataclass(frozen=True)
class HBetaAtlasResult(ResultBase):
    """Output of ``h_beta_atlas`` (flat, one entry per input cell).

    Fields (besides ResultBase)
    ------
    h, beta     (n,) cell parameters
    ftle        (n,) leading FTLE per G step (0 for stopped cells)
    e1, e2      (n,) recurrence errors (0 for stopped cells)
    kind        (n,) int64 kernel kind 0..4 (before any relabelling)
    status      (n,) int64: 0 finished, 1 tangent underflow, 2 non-finite
    time_unit   'G step'
    """

    h: np.ndarray = None
    beta: np.ndarray = None
    ftle: np.ndarray = None
    e1: np.ndarray = None
    e2: np.ndarray = None
    kind: np.ndarray = None
    status: np.ndarray = None
    time_unit: str = "G step"


def h_beta_grid(h_linspace=(0.1e-6, 3e-6, 193), h_extra=(1e-6, 1.06e-6, 1.92e-6), beta_linspace=(0.0, 0.999, 161)):
    """The Figure 10 grid, beta-major, exactly as the legacy (unsaved) input builder.

    Inputs
    ------
    h_linspace    : (start, stop, count) of the uniform learning rates (0.1e-6, 3e-6, 193)
    h_extra       : extra learning rates merged with np.unique (1e-6, 1.06e-6, 1.92e-6)
    beta_linspace : (start, stop, count) of beta (0, 0.999, 161)

    Outputs
    -------
    (h (nh,), beta (nb,), cells (nb*nh, 2) with columns (h, beta)); cell
    k = i_beta nh + i_h. The bytes of ``cells`` equal the legacy
    A_sym_h_beta_atlas_input.bin (checked by the workflow).

    Equations
    ---------
        h    = unique( [linspace(0.1e-6, 3e-6, 193), 1e-6, 1.06e-6, 1.92e-6] )  (196 values)
        beta = linspace(0, 0.999, 161)
        (B, H) = meshgrid(beta, h, indexing='ij');  cells (H.ravel(), B.ravel())
    """
    h = np.unique(np.r_[np.linspace(*h_linspace[:2], int(h_linspace[2])), list(h_extra)])
    beta = np.linspace(beta_linspace[0], beta_linspace[1], int(beta_linspace[2]))
    bb, hh = np.meshgrid(beta, h, indexing="ij")
    return h, beta, np.ascontiguousarray(np.column_stack([hh.ravel(), bb.ravel()]))


def h_beta_atlas(a, hs, betas, options=HBetaAtlasOptions(), threads=0):
    """Classify every (h, beta) cell of the fixed-matrix RMSProp map (Figure 10).

    Inputs
    ------
    a      : (3,3) float64 Hessian (A_sym)
    hs     : (n,) learning rates; betas : (n,) memory decays (same length)
    options: HBetaAtlasOptions
    threads: numba threads (0 = numba default)

    Outputs
    -------
    HBetaAtlasResult (schema 'rmsprop-h-beta-atlas-v1').

    Legacy source
    -------------
    investigations/symmetric_routes_to_chaos_2026-09-27/code/asym_h_beta_atlas.cpp.
    """
    a = np.ascontiguousarray(a, dtype=np.float64)
    hs = np.ascontiguousarray(hs, dtype=np.float64)
    betas = np.ascontiguousarray(betas, dtype=np.float64)
    require(a.shape == (3, 3), "rmsprop_dynamics:atlases:WrongShape", "a must be 3x3")
    require(hs.shape == betas.shape and hs.ndim == 1, "rmsprop_dynamics:atlases:WrongShape",
            "hs and betas must be 1-D of equal length")
    require(np.all(hs > 0) and np.all((betas >= 0) & (betas < 1)), "rmsprop_dynamics:atlases:BadParameters",
            "need h > 0 and 0 <= beta < 1")
    results = np.zeros((hs.shape[0], 5))
    with numba_threads(threads):
        _atlas_all(a, hs, betas, options.epsilon, np.array(options.z0, dtype=np.float64),
                   np.array(options.tangent0, dtype=np.float64), options.memory_floor, options.burn, options.measure,
                   options.tail, options.recurrence_first_index, options.tau, options.delta, results)
    return HBetaAtlasResult(schema="rmsprop-h-beta-atlas-v1", h=freeze(hs), beta=freeze(betas),
                            ftle=freeze(results[:, 0]), e1=freeze(results[:, 1]), e2=freeze(results[:, 2]),
                            kind=freeze(results[:, 3].astype(np.int64), dtype=None),
                            status=freeze(results[:, 4].astype(np.int64), dtype=None))


def legacy_output_bytes(result):
    """Serialize an ``HBetaAtlasResult`` in the legacy binary layout.

    Inputs
    ------
    result : HBetaAtlasResult

    Outputs
    -------
    bytes: one 48-byte record per cell, the C struct
    ``{double h, beta, ftle, e1, e2; int kind;}`` with its 4 trailing padding
    bytes written as zeros (the legacy file also has zero padding), little
    endian. The status column is not part of the legacy layout.

    Legacy source
    -------------
    asym_h_beta_atlas.cpp:main (fwrite of std::vector<Output>).
    """
    dtype = np.dtype([("h", "<f8"), ("beta", "<f8"), ("ftle", "<f8"), ("e1", "<f8"), ("e2", "<f8"),
                      ("kind", "<i4"), ("_pad", "V4")])
    record = np.zeros(result.h.shape[0], dtype=dtype)
    for name in ("h", "beta", "ftle", "e1", "e2", "kind"):
        record[name] = getattr(result, name)
    return record.tobytes()


def portrait_orbit(a, h, beta, epsilon=EPSILON, z0=START_Z0, burn=12_000, keep=20_000):
    """Post-transient (X1, X2) orbit points of the atlas panels A-F (Figure 10).

    Inputs
    ------
    a       : (3,3) float64 Hessian (A_sym)
    h, beta : learning rate and memory decay; 1-beta is evaluated at run time
    epsilon : regularizer (1e-7)
    z0      : start state (START_Z0)
    burn    : discarded G steps (12,000)
    keep    : kept G steps (20,000)

    Outputs
    -------
    (keep, 2) float64: X_1, X_2 after steps burn+1 .. burn+keep.

    Arithmetic
    ----------
    ``model.maps.rmsprop_step`` (explicit left-to-right A X). The legacy script
    used NumPy ``A @ x`` (BLAS); on the pinned platform both give the same
    bits (checked against the legacy panels by the Figure 10 workflow).

    Legacy source
    -------------
    plot_asym_h_beta_atlas.py:orbit.
    """
    spec = RMSPropMapSpec(a=a, beta=beta, one_minus_beta=None, epsilon=epsilon, label="A_sym (atlas panel)")
    z = np.array(z0, dtype=np.float64)
    require(z.shape == (6,) and int(burn) >= 0 and int(keep) >= 1, "rmsprop_dynamics:atlases:BadPortrait",
            "z0 must have 6 entries, burn >= 0 and keep >= 1")
    out = np.empty((keep, 2))
    for k in range(burn + keep):
        z = rmsprop_step(z, h, spec)
        if k >= burn:
            out[k - burn] = z[:2]
    return require_finite(out, "rmsprop_dynamics:atlases:NonFinitePortrait", "non-finite panel orbit")


@jit
def state_tail(a, h, beta, eps, z0, steps, out):
    """State-only replay of an atlas orbit: the final ``out.shape[0]`` states of ``steps`` G steps.

    Inputs
    ------
    a        : (3,3) float64 Hessian
    h, beta  : learning rate and memory decay (1-beta evaluated here, as in ``atlas_cell``)
    eps      : regularizer (eps/h formed once, as in ``atlas_cell``)
    z0       : (6,) start state
    steps    : number of G steps (burn + measure of the atlas)
    out      : (m, 6) float64, overwritten with the states after steps steps-m+1 .. steps

    Outputs
    -------
    int: 0 if every stored state is finite, 2 (``STATUS_NONFINITE``) otherwise.
    The state update is that of ``atlas_cell`` without the tangent, so the
    orbit is the same bit for bit.
    """
    x = np.empty(3)
    w = np.empty(3)
    g = np.empty(3)
    for j in range(3):
        x[j] = z0[j]
        w[j] = z0[j + 3]
    m = out.shape[0]
    eps_over_h = eps / h
    q = 1.0 - beta
    for k in range(steps):
        for j in range(3):
            g[j] = a[j, 0] * x[0] + a[j, 1] * x[1] + a[j, 2] * x[2]
        for j in range(3):
            wn = np.sqrt(beta * w[j] * w[j] + q * g[j] * g[j])
            den = wn + eps_over_h
            x[j] = x[j] - g[j] / den
            w[j] = wn
        if k >= steps - m:
            row = k - (steps - m)
            for j in range(3):
                out[row, j] = x[j]
                out[row, j + 3] = w[j]
    for k in range(m):
        for j in range(6):
            if not np.isfinite(out[k, j]):
                return STATUS_NONFINITE
    return STATUS_FINITE


@jit
def tail_recurrence(tail, first_index, out):
    """Recurrence errors of a stored tail with the arithmetic of ``atlas_cell``.

    Inputs
    ------
    tail        : (m, 6) float64 consecutive G-step states
    first_index : first k of the lag-1 differences (2 = the atlas convention)
    out         : (2,) float64, overwritten with (e1, e2)

    Outputs
    -------
    None (``out`` holds e_1 over k = first_index..m-1 and e_2 over k = 2..m-1,
    both divided by max(1, max_k |Z_k|_2)).
    """
    m = tail.shape[0]
    maxnorm = 1.0
    for k in range(m):
        s = 0.0
        for j in range(6):
            s += tail[k, j] * tail[k, j]
        r = np.sqrt(s)
        if r > maxnorm:
            maxnorm = r
    d1 = np.empty(m - first_index)
    d2 = np.empty(m - 2)
    for k in range(first_index, m):
        s1 = 0.0
        for j in range(6):
            diff = tail[k, j] - tail[k - 1, j]
            s1 += diff * diff
        d1[k - first_index] = np.sqrt(s1)
    for k in range(2, m):
        s2 = 0.0
        for j in range(6):
            diff = tail[k, j] - tail[k - 2, j]
            s2 += diff * diff
        d2[k - 2] = np.sqrt(s2)
    out[0] = median_of(d1) / maxnorm
    out[1] = median_of(d2) / maxnorm


def replay_recurrence(a, hs, betas, options=HBetaAtlasOptions()):
    """State-only replay and recurrence errors of selected atlas cells (submitted survey protocol).

    Inputs
    ------
    a       : (3,3) float64 Hessian (A_sym)
    hs      : (n,) learning rates;  betas : (n,) memory decays
    options : HBetaAtlasOptions (epsilon, z0, burn + measure steps, tail m, recurrence_first_index)

    Outputs
    -------
    (e1 (n,), e2 (n,), status (n,) int64, tail_maxnorm (n,)): recurrence errors of the
    final m states of a burn + measure step state-only run; status 0 when every stored
    state is finite, 2 otherwise (then e1 = e2 = nan).

    Legacy source
    -------------
    survey_rule_optimization_2026-10-07/full_grids.py (fallback for cells whose
    tangent computation stopped) with unified_survey_criteria_2026-10-07/compare.py:orbit_tail.
    """
    a = np.ascontiguousarray(a, dtype=np.float64)
    hs = np.atleast_1d(np.asarray(hs, dtype=np.float64))
    betas = np.atleast_1d(np.asarray(betas, dtype=np.float64))
    require(a.shape == (3, 3) and hs.shape == betas.shape and hs.ndim == 1, "rmsprop_dynamics:atlases:WrongShape",
            "a must be 3x3 and hs, betas 1-D of equal length")
    n = hs.shape[0]
    e1 = np.full(n, np.nan)
    e2 = np.full(n, np.nan)
    status = np.zeros(n, dtype=np.int64)
    maxnorm = np.full(n, np.nan)
    z0 = np.array(options.z0, dtype=np.float64)
    tail = np.empty((options.tail, 6))
    errors = np.empty(2)
    for i in range(n):
        status[i] = state_tail(a, hs[i], betas[i], options.epsilon, z0, options.burn + options.measure, tail)
        if status[i] == STATUS_FINITE:
            tail_recurrence(tail, options.recurrence_first_index, errors)
            e1[i], e2[i] = errors
            maxnorm[i] = float(np.max(np.sqrt(np.sum(tail * tail, axis=1))))
    return e1, e2, status, maxnorm
