"""Batch finite-time Lyapunov exponents and orbit labels, the short-protocol curve of Figure SM1.

Each lane r iterates the map of ``model.maps`` with one tangent t = (t_X, t_W), q = 1 - beta:
    g = A X,  dg = A t_X,  s2 = (beta W) W + (q g) g,  s = sqrt(max(s2, 0)),  s~ = max(s, s_floor),
    dW = ((q (g/s~)) dg) + ((beta (W/s~)) t_W),   X' = X - g/den,   W' = s,
    t_X' = (t_X - dg/den) + c dW,   with den = s + eps/h, c = g/(den den) (outside)
    or den = sqrt(s2 + eps/(h h)), c = (g s)/((den den) den) (inside, Figure SM8);
then t is normalized and log |(t_X', dW)|_2 accumulated. The first tangent is (1,...,1)/sqrt(6).
A lane diverges once the tangent norm is non-finite or zero (it is then replaced by 1), the
state is non-finite, or max|state| > divergence_bound. Exponents are per G step.

After ``burn`` steps the ``measure`` steps form ``blocks`` equal blocks; block_le[b] is the sum
of the log norms in block b over its length, and largest_le is their mean. Over the last
``tail_length`` states, scale = max(median |z_k|, machine eps), p1 and p2 are the medians of
|z_{k+1} - z_k| and |z_{k+2} - z_k| over scale, spread = sqrt(sum_c var z_c)/scale and
tail_max = max |z_kc|.
Labels, each rule overriding the ones before it: 'regular-negative' by default; 'inconclusive' if
neutral_tol < largest_le <= positive_tol; 'near-neutral' if
|largest_le| <= neutral_tol and spread > spread_tol; 'positive-block-sensitive' if largest_le >
positive_tol and min block_le <= positive_tol; 'positive-block-robust' if min block_le >
positive_tol; 'period-2' if p2 < period_tol <= p1; 'origin' if p1 < period_tol and tail_max <
origin_tail_max; 'diverged' if divergent.

The saved strip formed A X and A t_X with Accelerate dgemm; ``matvec_order`` gives the summation
order ('left_to_right' by default, 'blas_fma_chain' for the Accelerate rounding found on the
pinned platform). With 'left_to_right' an outside lane step equals ``rmsprop_step`` (1-beta =
1.0-0.98) bit for bit; inside lanes agree to rounding (tests/test_batch_ftle.py).
"""

import math
from dataclasses import dataclass

import numpy as np

from ..constants import BETA, EPSILON, ONE_MINUS_BETA_RUNTIME
from ..errors import require
from ..kernels.sweeps import MATVEC_ORDERS, matvec_rows
from ..numerics import fp_flags_silenced, require_finite
from ..results import ResultBase, freeze

CLASS_LABELS = ("regular-negative", "inconclusive", "near-neutral", "positive-block-sensitive",
                "positive-block-robust", "period-2", "origin", "diverged")


@dataclass(frozen=True)
class BatchFTLEOptions:
    """Options of ``batch_ftle``; the defaults are the short protocol of Figure SM1."""

    burn: int = 50_000  # discarded G steps
    measure: int = 20_000  # measured G steps, divisible by blocks
    tail_length: int = 256  # final states kept for the recurrence tests
    blocks: int = 4
    beta: float = BETA
    one_minus_beta: float = ONE_MINUS_BETA_RUNTIME  # 1.0 - 0.98 evaluated at run time
    epsilon: float = EPSILON
    s_floor: float = 1e-300  # lower bound of s in the tangent formula
    divergence_bound: float = 1e8  # a lane diverges once max|state| exceeds this
    # Thresholds of the labels (module docstring).
    period_tol: float = 1e-8
    neutral_tol: float = 3e-4
    positive_tol: float = 1e-3
    spread_tol: float = 1e-6
    origin_tail_max: float = 1e-7
    matvec_order: str = "left_to_right"  # summation order of A X and A t_X

    def __post_init__(self):
        """Check the numbers of steps, the blocks, the tail length and the summation order."""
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
    """Exponents, recurrence measures and labels of n orbits; one row per orbit, exponents per G step."""

    h: np.ndarray = None
    inside: np.ndarray = None  # True for epsilon-inside lanes
    largest_le: np.ndarray = None  # mean of the block exponents
    block_le: np.ndarray = None  # (n, blocks) block exponents
    block_min_le: np.ndarray = None
    block_max_le: np.ndarray = None
    period1_error: np.ndarray = None
    period2_error: np.ndarray = None
    tail_spread: np.ndarray = None
    tail_max_abs: np.ndarray = None
    classification: np.ndarray = None  # labels of CLASS_LABELS
    diverged: np.ndarray = None
    # (n, tail_length, 6) final states; tail[r, k] follows step burn + measure - tail_length + k + 1
    tail: np.ndarray = None
    time_unit: str = "G step"


def batch_ftle(h, inside, initial_states, a, options=BatchFTLEOptions()):
    """Iterate n orbits ("lanes") with one tangent vector each; returns their exponents and labels.

    h (learning rates) and inside (True for the regularizer inside the root) have shape (n,),
    initial_states (n, 6) in the order (X1, X2, X3, W1, W2, W3), and a is the (3, 3) Hessian. The formulas
    and the labels of the returned ``BatchFTLEResult`` are in the module docstring.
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
    # labelled 'diverged'.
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
    labels[(mean_le > o.neutral_tol) & (mean_le <= o.positive_tol)] = "inconclusive"  # small positive estimate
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
