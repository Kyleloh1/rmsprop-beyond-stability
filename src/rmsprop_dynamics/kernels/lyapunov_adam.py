"""Leading Lyapunov exponent of one autonomous-Adam orbit with a warmed tangent vector.

The (h, beta1) survey of the submitted manuscript (supplement Table SM2)
discards 50,000 steps of G_{beta1} and measures 50,000. Unlike the atlas cell
of ``kernels.adam`` (which starts the tangent vector at e_1 when the
measurement starts), the tangent vector here is propagated and renormalized
from the first step, and the log growth is summed only over the measured
steps. Supplement Table SM3 quotes this exponent for h = 1.92e-6 and
beta1 = 0, 0.01, 0.02.

Equations
---------
One step G_{beta1} and its tangent: ``kernels.adam`` (``adam_step9``).
With t_0 = e_1 and, for k = 0, ..., burn + measure - 1,

    (z, t) <- (G_{beta1}(z), DG_{beta1}(z) t)
    n_k = |t|_2 with the atlas guard of ``kernels.adam._guard_atlas``
    t <- t / n_k

the estimate per G_{beta1} step is lambda = (1/measure) sum_{k >= burn} log n_k.
A guard reset (non-finite norm; norm 1, t = e_1) is counted.

Conventions
-----------
* State order (X1, X2, X3, M1, M2, M3, W1, W2, W3); time per G_{beta1} step.
* The default start is ``kernels.adam.ADAM_START`` ((0.3, 0.4, -0.3), 0, 0.2).

Arithmetic
----------
binary64. ``fp_contract='off'`` (default) is the FMA-free reference
arithmetic (numba fastmath=False, checked on the assembly).
``fp_contract='legacy_clang'`` uses ``kernels.adam.adam_step9_clang`` and the
fused sums of squares of the legacy clang build (``kernels.adam`` module
docstring); it reproduces the survey values quoted in the manuscript, which
were computed with those kernels.

Not claimed
-----------
Finite-time exponents of floating-point orbits; floating-point only, no
interval enclosure; no proof of chaos.

Legacy source
-------------
a_current_draft_paper/reports/survey_rule_optimization_2026-10-07/optimize.py
(adam_warmed), called by standardize.py (standard_cell) and full_grids.py,
which wrote A_standard_grid.npz.

References
----------
G. Benettin, L. Galgani, A. Giorgilli, J.-M. Strelcyn (1980). Lyapunov
characteristic exponents for smooth dynamical systems and for Hamiltonian
systems; a method for computing all of them. Part 1: Theory. Meccanica 15,
9-20. doi:10.1007/BF02128236.
G. Benettin, L. Galgani, A. Giorgilli, J.-M. Strelcyn (1980). Part 2:
Numerical application. Meccanica 15, 21-30. doi:10.1007/BF02128237.
"""

from dataclasses import dataclass

import numpy as np

from ..constants import BETA, EPSILON, ONE_MINUS_BETA_RUNTIME
from ..errors import require
from ..results import ADAM_STATE_ORDER, ARITHMETIC_BINARY64, ResultBase, freeze
from ._jit import jit, jit_parallel, numba_threads, prange
from .adam import (ADAM_MAP_CONVENTION, ADAM_START, ARITHMETIC_LEGACY_CLANG, _guard_atlas, _sum_squares,
                   _sum_squares_clang, adam_step9, adam_step9_clang)


@jit
def adam_warmed_ftle(start, beta1, h, a, beta2, q2, eps, w_floor, norm_floor, burn, measure, out):
    """Warmed leading exponent of one Adam orbit (FMA-free).

    Inputs
    ------
    start          (9,) initial state
    beta1, h, a    momentum, learning rate and (3,3) Hessian
    beta2, q2, eps second-moment decay, binary64 1 - beta2, regularizer
    w_floor        W' below which dW' is set to 0 in the tangent step (1e-300)
    norm_floor     replacement of a zero tangent norm (1e-300)
    burn, measure  discarded and measured G_{beta1} steps
    out            (3,) float64 output

    Outputs
    -------
    out = (lambda per step, number of guard resets, 1.0 if the final state is finite else 0.0).
    """
    z = start.copy()
    t = np.zeros(9)
    t[0] = 1.0
    acc = 0.0
    resets = 0
    for k in range(burn + measure):
        adam_step9(z, t, beta1, h, a, beta2, q2, eps, w_floor, True)
        norm, reset = _guard_atlas(np.sqrt(_sum_squares(t)), t, norm_floor)
        resets += reset
        if k >= burn:
            acc += np.log(norm)
    finite = 1.0
    for j in range(9):
        if not np.isfinite(z[j]):
            finite = 0.0
    out[0] = acc / measure
    out[1] = resets
    out[2] = finite


@jit
def adam_warmed_ftle_clang(start, beta1, h, a, beta2, q2, eps, w_floor, norm_floor, burn, measure, out):
    """``adam_warmed_ftle`` with the legacy clang contraction (fp_contract='legacy_clang').

    Inputs
    ------
    As ``adam_warmed_ftle``.

    Outputs
    -------
    As ``adam_warmed_ftle``; the step is ``adam_step9_clang`` and the tangent
    norm uses the fused sum of squares.
    """
    z = start.copy()
    t = np.zeros(9)
    t[0] = 1.0
    acc = 0.0
    resets = 0
    for k in range(burn + measure):
        adam_step9_clang(z, t, beta1, h, a, beta2, q2, eps, w_floor, True)
        norm, reset = _guard_atlas(np.sqrt(_sum_squares_clang(t)), t, norm_floor)
        resets += reset
        if k >= burn:
            acc += np.log(norm)
    finite = 1.0
    for j in range(9):
        if not np.isfinite(z[j]):
            finite = 0.0
    out[0] = acc / measure
    out[1] = resets
    out[2] = finite


@jit_parallel
def _warmed_all(hs, beta1s, start, a, beta2, q2, eps, w_floor, norm_floor, burn, measure, out):
    for r in prange(hs.shape[0]):
        adam_warmed_ftle(start, beta1s[r], hs[r], a, beta2, q2, eps, w_floor, norm_floor, burn, measure, out[r])


@jit_parallel
def _warmed_all_clang(hs, beta1s, start, a, beta2, q2, eps, w_floor, norm_floor, burn, measure, out):
    for r in prange(hs.shape[0]):
        adam_warmed_ftle_clang(start, beta1s[r], hs[r], a, beta2, q2, eps, w_floor, norm_floor, burn, measure,
                               out[r])


@dataclass(frozen=True)
class AdamWarmedOptions:
    """Options of ``adam_warmed_exponents`` (defaults = the survey of supplement Table SM2).

    Fields
    ------
    burn             discarded G_{beta1} steps (50,000)
    measure          measured G_{beta1} steps (50,000)
    start            initial state (X, M, W) (ADAM_START)
    beta2            second-moment decay (0.98)
    one_minus_beta2  binary64 1 - beta2 (1.0 - 0.98 at run time, as the survey script)
    epsilon          regularizer (1e-7)
    w_floor          W' floor of the tangent step (1e-300)
    norm_floor       replacement of a zero tangent norm (1e-300)
    fp_contract      'off' (FMA-free reference) or 'legacy_clang' (the arithmetic of the survey)
    """

    burn: int = 50_000
    measure: int = 50_000
    start: tuple = ADAM_START
    beta2: float = BETA
    one_minus_beta2: float = ONE_MINUS_BETA_RUNTIME
    epsilon: float = EPSILON
    w_floor: float = 1e-300
    norm_floor: float = 1e-300
    fp_contract: str = "off"

    def __post_init__(self):
        require(self.burn >= 0 and self.measure >= 1, "rmsprop_dynamics:lyapunov_adam:BadWindow",
                f"burn={self.burn}, measure={self.measure}")
        require(len(self.start) == 9, "rmsprop_dynamics:lyapunov_adam:BadStart", "start must have 9 entries")
        require(self.fp_contract in ("off", "legacy_clang"), "rmsprop_dynamics:lyapunov_adam:BadContract",
                f"fp_contract={self.fp_contract!r}")
        require(0.0 < self.beta2 < 1.0 and self.one_minus_beta2 > 0 and self.epsilon > 0,
                "rmsprop_dynamics:lyapunov_adam:BadConstants", "need 0 < beta2 < 1, 1-beta2 > 0, epsilon > 0")


@dataclass(frozen=True)
class AdamWarmedResult(ResultBase):
    """Output of ``adam_warmed_exponents``.

    Fields (besides ResultBase)
    ------
    h, beta1     (n,) parameters of each orbit
    ftle         (n,) leading exponent per G_{beta1} step
    resets       (n,) int64 number of tangent guard resets
    finite       (n,) bool, final state finite
    burn, measure  the window (G_{beta1} steps)
    time_unit    'G step'
    """

    h: np.ndarray = None
    beta1: np.ndarray = None
    ftle: np.ndarray = None
    resets: np.ndarray = None
    finite: np.ndarray = None
    burn: int = 0
    measure: int = 0
    time_unit: str = "G step"


def adam_warmed_exponents(a, h, beta1, options=AdamWarmedOptions(), threads=0):
    """Warmed leading exponents of autonomous-Adam orbits, one per (h, beta1) pair.

    Inputs
    ------
    a       : (3,3) float64 Hessian (A_sym)
    h       : (n,) learning rates, > 0
    beta1   : (n,) momenta in [0, 1)
    options : AdamWarmedOptions
    threads : numba threads (0 = numba default)

    Outputs
    -------
    AdamWarmedResult (schema 'rmsprop-adam-warmed-ftle-v1').
    """
    a = np.ascontiguousarray(a, dtype=np.float64)
    h = np.atleast_1d(np.asarray(h, dtype=np.float64))
    beta1 = np.atleast_1d(np.asarray(beta1, dtype=np.float64))
    require(a.shape == (3, 3) and np.isfinite(a).all(), "rmsprop_dynamics:lyapunov_adam:BadHessian",
            "a must be a finite 3x3 matrix")
    require(h.shape == beta1.shape and h.ndim == 1 and np.all(h > 0), "rmsprop_dynamics:lyapunov_adam:BadGrid",
            "h and beta1 must be 1-D of equal length with h > 0")
    require(np.all((beta1 >= 0) & (beta1 < 1)), "rmsprop_dynamics:lyapunov_adam:BadBeta1", "beta1 must lie in [0, 1)")
    out = np.zeros((h.size, 3))
    kernel = _warmed_all if options.fp_contract == "off" else _warmed_all_clang
    with numba_threads(threads):
        kernel(h, beta1, np.array(options.start, dtype=np.float64), a, options.beta2, options.one_minus_beta2,
               options.epsilon, options.w_floor, options.norm_floor, options.burn, options.measure, out)
    return AdamWarmedResult(
        schema="rmsprop-adam-warmed-ftle-v1", map_convention=ADAM_MAP_CONVENTION, state_order=ADAM_STATE_ORDER,
        arithmetic=ARITHMETIC_BINARY64 if options.fp_contract == "off" else ARITHMETIC_LEGACY_CLANG,
        h=freeze(h), beta1=freeze(beta1), ftle=freeze(out[:, 0]),
        resets=freeze(out[:, 1].astype(np.int64), dtype=None), finite=freeze(out[:, 2] > 0, dtype=None),
        burn=int(options.burn), measure=int(options.measure))
