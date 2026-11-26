"""Batch finite-time Lyapunov exponents and orbit classification (NumPy).

NumPy port of ``run_batch`` in RMSProp-Dynamics/comparison-experiments/
run_comparison.py, which SR/code/asym_master_ftle.py called (with the module
matrix replaced by A_sym) to compute the FTLE strip of Figure 3(b). Every
array operation is kept in the legacy order except the matrix products
``x @ A.T`` and ``tx @ A.T``: the legacy code used BLAS (Apple Accelerate
dgemm here), whose rounding is machine dependent; this port sums explicitly
in a stated order (``kernels.sweeps.matvec_rows``). The default is the
repository convention 'left_to_right'; 'blas_fma_chain' reproduces the
Accelerate rounding identified on the pinned environment.

Equations (per lane r, one G step; q = one_minus_beta)
------------------------------------------------------
    g   = A X                      dg = A t_X          (t = (t_X, t_W) tangent)
    s2  = (beta W) W + (q g) g ;   s = sqrt(max(s2, 0)) ;  s~ = max(s, s_floor)
    dW  = ((q (g/s~)) dg) + ((beta (W/s~)) t_W)
    outside: den = s + eps/h,              c = g/(den den)
    inside : den = sqrt(s2 + eps/(h h)),   c = (g s)/((den den) den)
    X'  = X - g/den ;   t_X' = (t_X - dg/den) + c dW ;   W' = s
    t   <- (t_X', dW)/|(t_X', dW)|_2 ,  log |(t_X', dW)|_2 is accumulated

The initial tangent is (1,...,1)/sqrt(6). A lane is "divergent" once the
tangent norm is non-finite or zero, the state is non-finite, or
max|state| > divergence_bound; its tangent norm is then replaced by 1.

After ``burn`` steps, ``measure`` steps are split into ``blocks`` equal
blocks: block_le[b] = (sum of log norms in block b)/block_size (the last
block absorbs no remainder; measure must be divisible by blocks);
largest_le = mean over blocks. The last ``tail_length`` states (X, W) give

    scale  = max( median_k |z_k|_2 , machine eps )
    p1     = median_k |z_{k+1} - z_k|_2 / scale
    p2     = median_k |z_{k+2} - z_k|_2 / scale
    spread = sqrt( sum_c var_k z_kc ) / scale
    tail_max = max_{k,c} |z_kc|

Classification (later rules override earlier ones, legacy precedence):
    'regular-negative'                    default
    'near-neutral'              |largest_le| <= neutral_tol and spread > spread_tol
    'positive-block-sensitive'  largest_le > positive_tol and min block_le <= positive_tol
    'positive-block-robust'     min block_le > positive_tol
    'period-2'                  p2 < period_tol and p1 >= period_tol
    'origin'                    p1 < period_tol and tail_max < origin_tail_max
    'diverged'                  divergent

Relation to model.maps
----------------------
The state update is the map of ``model.maps.rmsprop_step``. For outside
lanes with matvec_order='left_to_right' one batch step equals
``rmsprop_step`` (spec with 1-beta = 1.0-0.98) bit for bit, because both sum
A X left to right and evaluate W', den and X' in the same order; inside
lanes use sqrt(s2 + eps/h^2) with s2 before the square root, where
``rmsprop_step`` uses sqrt(W'*W' + eps/h^2), so they agree to rounding.
Both statements are tested (tests/test_batch_ftle.py). The tangent update is
the Jacobian-vector product of that map (tested against central differences).

Conventions
-----------
* Exponents are per G step (one step of the map, not P = G o G).
* State order (X1, X2, X3, W1, W2, W3); ``tail[r, k]`` is the state after
  step burn + measure - tail_length + k + 1.
* 'inside' lanes use the epsilon-inside map (Fig. SM8 convention); Figure 3
  uses only 'outside' lanes.

Arithmetic
----------
binary64. Matrix products as stated by ``matvec_order``; every other
operation is the NumPy expression of the legacy code (elementwise ufuncs,
``np.linalg.norm`` / ``np.median`` / ``np.var`` / ``np.mean`` reductions).

Not claimed
-----------
Finite-time exponents of floating-point orbits and heuristic labels; no
proof of chaos, periodicity or attraction.

Legacy source
-------------
RMSProp-Dynamics/comparison-experiments/run_comparison.py: run_batch, as
called by investigations/symmetric_routes_to_chaos_2026-09-27/code/
asym_master_ftle.py with the module matrix replaced by A_sym.
"""

import math
from dataclasses import dataclass

import numpy as np

from ..constants import BETA, EPSILON, ONE_MINUS_BETA_RUNTIME
from ..errors import require
from ..kernels.sweeps import MATVEC_ORDERS, matvec_rows
from ..numerics import fp_flags_silenced, require_finite
from ..results import ResultBase, freeze

CLASS_LABELS = ("regular-negative", "near-neutral", "positive-block-sensitive", "positive-block-robust",
                "period-2", "origin", "diverged")


@dataclass(frozen=True)
class BatchFTLEOptions:
    """Options of ``batch_ftle`` (defaults = run_comparison.run_batch as called for Figure 3).

    Fields
    ------
    burn             discarded G steps (50,000)
    measure          measured G steps (20,000); divisible by ``blocks``
    tail_length      final states kept for the recurrence tests (256)
    blocks           number of measurement blocks (4)
    beta, one_minus_beta, epsilon
                     map constants; legacy used (1.0 - 0.98) at run time
    s_floor          lower bound of s in the tangent formula (1e-300)
    divergence_bound lane diverged when max|state| exceeds this (1e8)
    period_tol       PERIOD_TOL (1e-8)
    neutral_tol      NEUTRAL_TOL (3e-4)
    positive_tol     POSITIVE_TOL (1e-3)
    spread_tol       near-neutral needs spread > spread_tol (1e-6)
    origin_tail_max  origin needs tail_max < origin_tail_max (1e-7)
    matvec_order     summation order of A X and A t_X ('left_to_right';
                     'blas_fma_chain' = legacy Accelerate rounding)
    """

    burn: int = 50_000
    measure: int = 20_000
    tail_length: int = 256
    blocks: int = 4
    beta: float = BETA
    one_minus_beta: float = ONE_MINUS_BETA_RUNTIME
    epsilon: float = EPSILON
    s_floor: float = 1e-300
    divergence_bound: float = 1e8
    period_tol: float = 1e-8
    neutral_tol: float = 3e-4
    positive_tol: float = 1e-3
    spread_tol: float = 1e-6
    origin_tail_max: float = 1e-7
    matvec_order: str = "left_to_right"

    def __post_init__(self):
        require(self.measure % self.blocks == 0, "rmsprop_dynamics:batch_ftle:BadBlocks",
                "measure must be divisible by blocks")
        require(self.burn >= 0 and self.measure >= self.blocks >= 1, "rmsprop_dynamics:batch_ftle:BadSteps",
                f"burn={self.burn}, measure={self.measure}, blocks={self.blocks}")
        require(3 <= self.tail_length <= self.measure, "rmsprop_dynamics:batch_ftle:BadTail",
                f"tail_length={self.tail_length} must lie in [3, measure]")
        require(self.matvec_order in MATVEC_ORDERS, "rmsprop_dynamics:batch_ftle:BadMatvecOrder",
                f"matvec_order={self.matvec_order!r}")


@dataclass(frozen=True)
class BatchFTLEResult(ResultBase):
    """Output of ``batch_ftle``.

    Fields (besides ResultBase)
    ------
    h               (n,) learning rates
    inside          (n,) bool, epsilon-inside lanes
    largest_le      (n,) mean of the block exponents (per G step)
    block_le        (n, blocks) block exponents (per G step)
    block_min_le, block_max_le  (n,) extremes over blocks
    period1_error, period2_error, tail_spread, tail_max_abs  (n,) tail statistics
    classification  (n,) str labels (CLASS_LABELS)
    diverged        (n,) bool
    tail            (n, tail_length, 6) final states
    time_unit       'G step'
    """

    h: np.ndarray = None
    inside: np.ndarray = None
    largest_le: np.ndarray = None
    block_le: np.ndarray = None
    block_min_le: np.ndarray = None
    block_max_le: np.ndarray = None
    period1_error: np.ndarray = None
    period2_error: np.ndarray = None
    tail_spread: np.ndarray = None
    tail_max_abs: np.ndarray = None
    classification: np.ndarray = None
    diverged: np.ndarray = None
    tail: np.ndarray = None
    time_unit: str = "G step"


def batch_ftle(h, inside, initial_states, a, options=BatchFTLEOptions()):
    """Iterate independent lanes with one tangent vector each; classify their tails.

    Equations
    ---------
    Module docstring.

    Inputs
    ------
    h              : (n,) float64 learning rates, > 0
    inside         : (n,) bool, True for epsilon-inside lanes
    initial_states : (n,6) float64 (X1,X2,X3,W1,W2,W3)
    a              : (3,3) float64 Hessian (A_sym for Figure 3)
    options        : BatchFTLEOptions

    Outputs
    -------
    BatchFTLEResult (schema 'rmsprop-batch-ftle-v1').

    Legacy source
    -------------
    comparison-experiments/run_comparison.py: run_batch (thresholds PERIOD_TOL,
    NEUTRAL_TOL, POSITIVE_TOL and the classification precedence unchanged).
    """
    h = np.asarray(h, dtype=np.float64)
    inside = np.asarray(inside, dtype=bool)
    initial_states = np.asarray(initial_states, dtype=np.float64)
    a = np.ascontiguousarray(a, dtype=np.float64)
    n = h.size
    require(h.ndim == 1 and inside.shape == (n,) and initial_states.shape == (n, 6),
            "rmsprop_dynamics:batch_ftle:WrongShape", "h (n,), inside (n,), initial_states (n,6)")
    require(np.all(h > 0), "rmsprop_dynamics:batch_ftle:BadRate", "every h must be positive")
    require(a.shape == (3, 3), "rmsprop_dynamics:batch_ftle:WrongShape", "a must be 3x3")
    o = options
    beta, q, eps = o.beta, o.one_minus_beta, o.epsilon

    x = initial_states[:, :3].astype(np.float64, copy=True)
    w = initial_states[:, 3:].astype(np.float64, copy=True)
    tangent = np.ones((n, 6), dtype=np.float64) / math.sqrt(6.0)
    block_sums = np.zeros((n, o.blocks), dtype=np.float64)
    tail = np.empty((n, o.tail_length, 6), dtype=np.float64)
    hcol = h[:, None]
    incol = inside[:, None]
    total_steps = o.burn + o.measure
    block_size = o.measure // o.blocks
    divergent = np.zeros(n, dtype=bool)

    # Divergent lanes may overflow; their flags are silenced and they are
    # labelled 'diverged' (the legacy code let NumPy warn).
    with fp_flags_silenced():
        for step in range(total_steps):
            g = matvec_rows(a, x, o.matvec_order)
            s2 = beta * w * w + q * g * g
            s = np.sqrt(np.maximum(s2, 0.0))
            ssafe = np.maximum(s, o.s_floor)

            tx = tangent[:, :3]
            tw = tangent[:, 3:]
            dg = matvec_rows(a, tx, o.matvec_order)
            ds = q * (g / ssafe) * dg + beta * (w / ssafe) * tw

            outside_d = s + eps / hcol
            inside_d = np.sqrt(s2 + eps / (hcol * hcol))
            denom = np.where(incol, inside_d, outside_d)
            coeff_out = g / (outside_d * outside_d)
            coeff_in = g * s / (inside_d * inside_d * inside_d)
            coeff = np.where(incol, coeff_in, coeff_out)

            x_next = x - g / denom
            tx_next = tx - dg / denom + coeff * ds
            tangent_next = np.concatenate((tx_next, ds), axis=1)
            tangent_norm = np.linalg.norm(tangent_next, axis=1)
            bad = (~np.isfinite(tangent_norm)) | (tangent_norm <= 0.0)
            divergent |= bad
            tangent_norm = np.where(bad, 1.0, tangent_norm)
            log_norm = np.log(tangent_norm)
            tangent = tangent_next / tangent_norm[:, None]
            x, w = x_next, s

            state = np.concatenate((x, w), axis=1)
            nonfinite = ~np.isfinite(state).all(axis=1)
            divergent |= nonfinite | (np.max(np.abs(state), axis=1) > o.divergence_bound)

            if step >= o.burn:
                local = step - o.burn
                block = min(local // block_size, o.blocks - 1)
                block_sums[:, block] += log_norm
                if local >= o.measure - o.tail_length:
                    tail[:, local - (o.measure - o.tail_length), :3] = x
                    tail[:, local - (o.measure - o.tail_length), 3:] = w

        block_le = block_sums / block_size
        mean_le = block_le.mean(axis=1)
        scale = np.maximum(np.median(np.linalg.norm(tail, axis=2), axis=1), np.finfo(float).eps)
        p1 = np.median(np.linalg.norm(np.diff(tail, axis=1), axis=2), axis=1) / scale
        p2 = np.median(np.linalg.norm(tail[:, 2:, :] - tail[:, :-2, :], axis=2), axis=1) / scale
        spread = np.sqrt(np.var(tail, axis=1).sum(axis=1)) / scale
        tail_max = np.max(np.abs(tail), axis=(1, 2))

    labels = np.full(n, CLASS_LABELS[0], dtype="<U24")
    labels[(np.abs(mean_le) <= o.neutral_tol) & (spread > o.spread_tol)] = "near-neutral"
    labels[(mean_le > o.positive_tol) & (np.min(block_le, axis=1) <= o.positive_tol)] = "positive-block-sensitive"
    labels[np.min(block_le, axis=1) > o.positive_tol] = "positive-block-robust"
    labels[(p2 < o.period_tol) & (p1 >= o.period_tol)] = "period-2"
    labels[(p1 < o.period_tol) & (tail_max < o.origin_tail_max)] = "origin"
    labels[divergent] = "diverged"
    require_finite(block_le, "rmsprop_dynamics:batch_ftle:NonFiniteExponent",
                   "block exponents must be finite (non-finite tangents are replaced by 1)")

    convention = ("G(X,W): g=A X, W'=sqrt(beta W*W+(1-beta) g*g), X'=X-g/(W'+eps/h) "
                  "(inside lanes: X'=X-g/sqrt(W'*W'+eps/h^2)); one tangent vector per lane")
    return BatchFTLEResult(
        schema="rmsprop-batch-ftle-v1", map_convention=convention,
        h=freeze(h), inside=freeze(inside, dtype=bool), largest_le=freeze(mean_le), block_le=freeze(block_le),
        block_min_le=freeze(block_le.min(axis=1)), block_max_le=freeze(block_le.max(axis=1)),
        period1_error=freeze(p1), period2_error=freeze(p2), tail_spread=freeze(spread),
        tail_max_abs=freeze(tail_max), classification=freeze(labels, dtype=None),
        diverged=freeze(divergent, dtype=bool), tail=freeze(tail))
