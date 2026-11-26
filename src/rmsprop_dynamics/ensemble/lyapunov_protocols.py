"""Long-protocol Lyapunov exponents: the Figure 3(b) strip and multi-start estimates.

Python front end of ``kernels.lyapunov_qr``. Two computations of the
submitted manuscript use it.

* ``long_protocol_strip``: one orbit per learning rate (Figure 3(b),
  supplement Figure SM1). Each lane discards ``burn`` P returns, sets a
  generic two-column frame, warms it up for ``warm`` returns and averages
  ``blocks`` blocks over ``measure`` returns. A check window after
  ``burn_check`` returns is measured on the way; lanes whose class (sign
  with threshold ``class_threshold``) differs between the two windows are run
  again with ``burn_retry`` returns discarded, and that window replaces the
  main one. States are rescaled by an exact power of two near the origin.
* ``qr_exponents``: independent long runs from given starts (the
  h = 1.06e-6 estimate of supplement Tables SM3 and SM7 and the 2e8-return
  persistence blocks).

Equations
---------
Kernel formulas: ``kernels.lyapunov_qr``. With per-P block rates r_b
(b = 0..B-1), the estimate per G step is

    lambda = (((r_0/2 + r_1/2) + ...) + r_{B-1}/2) / B

(blocks summed in order, then divided by B; the order of the legacy NumPy
reduction ``(blocks/2).mean(axis=0)``). At the origin, for h < h_*, the
tangent cocycle has exponents log rho(h) on the X block,
rho(h) = max_i |1 - lambda_i(A) h/eps|, and (1/2) log beta on the W block,
so the leading exponent per G step is max((1/2) log beta, log rho(h))
(``origin_exponent``).

Conventions
-----------
* State order (X1, X2, X3, W1, W2, W3); P = G o G.
* Window lengths are numbers of P returns; every exponent returned is per G step.
* Classes: 'positive' if lambda > threshold, 'negative' if lambda < -threshold,
  else 'neutral' (threshold 2e-4 per G step, the chaotic threshold of the
  submitted survey rule).

Arithmetic
----------
binary64, FMA-free kernels (``kernels.lyapunov_qr``); the means over blocks
and starts are evaluated in a stated order (Equations), so they are
reproducible bit for bit.

Not claimed
-----------
Finite-time Lyapunov estimates of floating-point orbits; floating-point
only, no interval enclosure; the classes are labels of finite-time numbers,
not statements about attractors.

Legacy source
-------------
investigations/section7_lyapunov_2026-11-18/scripts/fig3b_corrected.py
(lanes, classify, the window-c rule and the origin check) and
scripts/expB_spectra.py (four starts, 250,000 + 10,000 + 10^7 P returns);
investigations/r5_h106_persistence_2026-11-18/code/persistence.py
(2e8 P returns in 20 blocks from the Figure 7 terminal state).

References
----------
G. Benettin, L. Galgani, A. Giorgilli, J.-M. Strelcyn (1980). Lyapunov
characteristic exponents for smooth dynamical systems and for Hamiltonian
systems; a method for computing all of them. Part 1: Theory. Meccanica 15,
9-20. doi:10.1007/BF02128236.
G. Benettin, L. Galgani, A. Giorgilli, J.-M. Strelcyn (1980). Part 2:
Numerical application. Meccanica 15, 21-30. doi:10.1007/BF02128237.
"""

import math
from dataclasses import dataclass

import numpy as np

from ..constants import BETA, EPSILON, ONE_MINUS_BETA_RUNTIME
from ..errors import require
from ..kernels._jit import numba_threads
from ..kernels.lyapunov_qr import FRAME_GENERIC, FRAME_IDENTITY, qr_runs, two_window_lanes
from ..results import ResultBase, freeze

RESCALE_BELOW = 2.0 ** -332
RESCALE_FACTOR = 2.0 ** 200
CLASS_LABELS = ("negative", "neutral", "positive")
FRAMES = {"identity": FRAME_IDENTITY, "generic": FRAME_GENERIC}


def _validate_map(beta, one_minus_beta, epsilon, area):
    require(0.0 < beta < 1.0 and one_minus_beta > 0.0 and epsilon > 0.0, f"rmsprop_dynamics:{area}:BadConstants",
            f"need 0 < beta < 1, 1-beta > 0, epsilon > 0 (beta={beta}, 1-beta={one_minus_beta}, eps={epsilon})")


def _validate_rescaling(below, factor, area):
    require(below >= 0.0 and factor >= 1.0 and math.frexp(factor)[0] == 0.5, f"rmsprop_dynamics:{area}:BadRescaling",
            f"rescale_below={below} must be >= 0 and rescale_factor={factor} a power of two >= 1")


@dataclass(frozen=True)
class LongProtocolOptions:
    """Options of ``long_protocol_strip`` (defaults = the Figure 3(b) protocol of the submitted manuscript).

    Fields
    ------
    burn_check       P returns before the check window (4,000,000)
    burn             P returns before the main window (16,000,000, i.e. 3.2e7 G steps)
    burn_retry       P returns before the window of a lane whose class changes
                     between the two windows (64,000,000)
    retry_disagreements  retry when the two windows give different classes
    warm             QR warm-up before each window (10,000 P returns)
    measure          measured P returns per window (1,000,000, i.e. 2e6 G steps)
    blocks           blocks per window (10)
    columns          frame columns (2); the frame is the generic one
    rescale_below    rescale when 0 < max|z| < this (2^-332; 0 disables)
    rescale_factor   power-of-two scaling factor (2^200)
    class_threshold  class threshold per G step (2e-4)
    beta, one_minus_beta, epsilon
                     map constants (0.98, 1.0-0.98 at run time, 1e-7)
    """

    burn_check: int = 4_000_000
    burn: int = 16_000_000
    burn_retry: int = 64_000_000
    retry_disagreements: bool = True
    warm: int = 10_000
    measure: int = 1_000_000
    blocks: int = 10
    columns: int = 2
    rescale_below: float = RESCALE_BELOW
    rescale_factor: float = RESCALE_FACTOR
    class_threshold: float = 2e-4
    beta: float = BETA
    one_minus_beta: float = ONE_MINUS_BETA_RUNTIME
    epsilon: float = EPSILON

    def __post_init__(self):
        require(self.blocks >= 1 and self.measure >= self.blocks and self.measure % self.blocks == 0,
                "rmsprop_dynamics:lyapunov_protocols:BadBlocks", "measure must be a positive multiple of blocks")
        require(self.warm >= 0 and self.burn_check >= 0
                and self.burn >= self.burn_check + self.warm + self.measure
                and self.burn_retry >= self.burn + self.warm + self.measure,
                "rmsprop_dynamics:lyapunov_protocols:BadWindows",
                "need burn >= burn_check + warm + measure and burn_retry >= burn + warm + measure")
        require(self.columns in (1, 2), "rmsprop_dynamics:lyapunov_protocols:BadColumns", "columns must be 1 or 2")
        require(self.class_threshold > 0, "rmsprop_dynamics:lyapunov_protocols:BadThreshold",
                "class_threshold must be positive")
        _validate_rescaling(self.rescale_below, self.rescale_factor, "lyapunov_protocols")
        _validate_map(self.beta, self.one_minus_beta, self.epsilon, "lyapunov_protocols")


@dataclass(frozen=True)
class LongProtocolResult(ResultBase):
    """Output of ``long_protocol_strip``.

    Fields (besides ResultBase)
    ------
    h               (n,) learning rates
    exponents       (n, columns) estimates per G step from the reported window
    block_rates     (n, blocks, columns) block rates per G step of the reported window
    check_exponents (n, columns) estimates per G step from the check window
    check_block_rates (n, blocks, columns) per G step, check window
    window          (n,) str: 'main' or 'retry' (the reported window)
    classes         (n,) str class of exponents[:, 0] (CLASS_LABELS)
    rescalings      (n,) int64 number of power-of-two rescalings
    final_state     (n, 6) final state of the reported run (rescaled units)
    final_max_abs   (n,) max|final_state|
    time_unit       'G step'
    """

    h: np.ndarray = None
    exponents: np.ndarray = None
    block_rates: np.ndarray = None
    check_exponents: np.ndarray = None
    check_block_rates: np.ndarray = None
    window: np.ndarray = None
    classes: np.ndarray = None
    rescalings: np.ndarray = None
    final_state: np.ndarray = None
    final_max_abs: np.ndarray = None
    time_unit: str = "G step"


def block_mean(block_rates_per_g):
    """Mean over blocks, summed in block order (module docstring).

    Inputs
    ------
    block_rates_per_g : (..., blocks, k) array of block rates per G step

    Outputs
    -------
    (..., k) array: (((r_0 + r_1) + ...) + r_{B-1}) / B.
    """
    rates = np.asarray(block_rates_per_g, dtype=np.float64)
    total = np.zeros(rates.shape[:-2] + rates.shape[-1:])
    for b in range(rates.shape[-2]):
        total = total + rates[..., b, :]
    return total / rates.shape[-2]


def classify_exponents(values, threshold):
    """Sign classes of finite-time exponents.

    Inputs
    ------
    values    : array of exponents per G step
    threshold : positive class threshold per G step

    Outputs
    -------
    array of str: 'positive' (> threshold), 'negative' (< -threshold) or 'neutral'.
    """
    values = np.asarray(values, dtype=np.float64)
    return np.where(values > threshold, "positive", np.where(values < -threshold, "negative", "neutral"))


def origin_exponent(h, a, beta, epsilon):
    """Leading exponent per G step of the tangent cocycle at the origin.

    Inputs
    ------
    h        : array of learning rates
    a        : (3,3) symmetric Hessian
    beta     : second-moment decay
    epsilon  : regularizer

    Outputs
    -------
    array max((1/2) log beta, log rho(h)), rho(h) = max_i |1 - lambda_i(A) h/epsilon|
    (eigenvalues from ``np.linalg.eigvalsh``). Meaningful where the origin
    attracts the orbit, i.e. for h < h_*.
    """
    eig = np.sort(np.linalg.eigvalsh(np.asarray(a, dtype=np.float64)))
    h = np.asarray(h, dtype=np.float64)
    rho = np.array([np.max(np.abs(1.0 - eig * value / epsilon)) for value in np.atleast_1d(h)])
    return np.maximum(0.5 * math.log(beta), np.log(rho)).reshape(h.shape)


def _lanes(h, starts, a, o, burn_check, burn, threads):
    n = h.size
    check = np.zeros((n, o.blocks, o.columns))
    main = np.zeros((n, o.blocks, o.columns))
    rescalings = np.zeros(n, dtype=np.int64)
    ends = np.zeros((n, 6))
    max_abs = np.zeros(n)
    with numba_threads(threads):
        two_window_lanes(np.ascontiguousarray(starts), np.ascontiguousarray(h), a, o.beta, o.one_minus_beta,
                         o.epsilon, burn_check, burn, o.warm, o.measure, o.blocks, o.rescale_below,
                         o.rescale_factor, check, main, rescalings, ends, max_abs)
    return check / 2, main / 2, rescalings, ends, max_abs


def long_protocol_strip(h, starts, a, options=LongProtocolOptions(), threads=0):
    """Leading exponents of one orbit per learning rate with the long protocol.

    Inputs
    ------
    h       : (n,) float64 learning rates, > 0
    starts  : (n, 6) initial states
    a       : (3,3) float64 Hessian (A_sym)
    options : LongProtocolOptions
    threads : numba threads (0 = numba default)

    Outputs
    -------
    LongProtocolResult (schema 'rmsprop-lyapunov-long-strip-v1'). A lane whose
    class differs between the check and the main window is reported from the
    retry window (``window == 'retry'``).
    """
    o = options
    h = np.asarray(h, dtype=np.float64)
    starts = np.asarray(starts, dtype=np.float64)
    a = np.ascontiguousarray(a, dtype=np.float64)
    require(h.ndim == 1 and h.size >= 1 and starts.shape == (h.size, 6), "rmsprop_dynamics:lyapunov_protocols:WrongShape",
            "h (n,) and starts (n, 6)")
    require(np.all(h > 0) and np.isfinite(starts).all(), "rmsprop_dynamics:lyapunov_protocols:BadInput",
            "h must be positive and the starts finite")
    require(a.shape == (3, 3) and np.isfinite(a).all(), "rmsprop_dynamics:lyapunov_protocols:BadHessian",
            "a must be a finite 3x3 matrix")
    check, main, rescalings, ends, max_abs = _lanes(h, starts, a, o, o.burn_check, o.burn, threads)
    check_exp = block_mean(check)
    exponents = block_mean(main)
    flagged = np.flatnonzero(classify_exponents(check_exp[:, 0], o.class_threshold)
                             != classify_exponents(exponents[:, 0], o.class_threshold))
    window = np.full(h.size, "main", dtype="<U5")
    if o.retry_disagreements and flagged.size:
        _, retry, r_rescalings, r_ends, r_max = _lanes(h[flagged], starts[flagged], a, o, o.burn, o.burn_retry,
                                                       threads)
        main[flagged] = retry
        exponents[flagged] = block_mean(retry)
        rescalings[flagged] = r_rescalings
        ends[flagged] = r_ends
        max_abs[flagged] = r_max
        window[flagged] = "retry"
    require(np.isfinite(exponents).all(), "rmsprop_dynamics:lyapunov_protocols:NonFinite", "non-finite exponent")
    return LongProtocolResult(
        schema="rmsprop-lyapunov-long-strip-v1", h=freeze(h), exponents=freeze(exponents),
        block_rates=freeze(main), check_exponents=freeze(check_exp), check_block_rates=freeze(check),
        window=freeze(window, dtype=None), classes=freeze(classify_exponents(exponents[:, 0], o.class_threshold),
                                                           dtype=None),
        rescalings=freeze(rescalings, dtype=None), final_state=freeze(ends), final_max_abs=freeze(max_abs))


@dataclass(frozen=True)
class QRExponentOptions:
    """Options of ``qr_exponents`` (defaults = the four-start estimate at h = 1.06e-6, Table SM3).

    Fields
    ------
    burn            discarded P returns (250,000)
    warm            QR warm-up P returns (10,000)
    measure         measured P returns (10,000,000), divisible by ``blocks``
    blocks          number of blocks (10)
    columns         frame columns (1: leading exponent only; the first column of a
                    k-column QR does not depend on the others)
    frame           'identity' (e_1, ..., e_k) or 'generic' (columns <= 2)
    rescale_below   rescaling threshold (0: off; ``kernels.lyapunov_qr``)
    rescale_factor  power-of-two scaling factor (2^200)
    beta, one_minus_beta, epsilon   map constants (0.98, 1.0-0.98 at run time, 1e-7)
    """

    burn: int = 250_000
    warm: int = 10_000
    measure: int = 10_000_000
    blocks: int = 10
    columns: int = 1
    frame: str = "identity"
    rescale_below: float = 0.0
    rescale_factor: float = RESCALE_FACTOR
    beta: float = BETA
    one_minus_beta: float = ONE_MINUS_BETA_RUNTIME
    epsilon: float = EPSILON

    def __post_init__(self):
        require(self.blocks >= 1 and self.measure >= self.blocks and self.measure % self.blocks == 0,
                "rmsprop_dynamics:lyapunov_protocols:BadBlocks", "measure must be a positive multiple of blocks")
        require(self.burn >= 0 and self.warm >= 0, "rmsprop_dynamics:lyapunov_protocols:BadWindows",
                "burn and warm must be >= 0")
        require(self.frame in FRAMES and 1 <= self.columns <= 6 and (self.frame == "identity" or self.columns <= 2),
                "rmsprop_dynamics:lyapunov_protocols:BadFrame",
                f"frame={self.frame!r} with columns={self.columns} (generic frames have at most 2 columns)")
        _validate_rescaling(self.rescale_below, self.rescale_factor, "lyapunov_protocols")
        _validate_map(self.beta, self.one_minus_beta, self.epsilon, "lyapunov_protocols")


@dataclass(frozen=True)
class QRExponentResult(ResultBase):
    """Output of ``qr_exponents``.

    Fields (besides ResultBase)
    ------
    h            (n,) learning rates
    starts       (n, 6) initial states
    block_rates  (n, blocks, columns) block rates per G step
    exponents    (n, columns) estimates per G step (``block_mean``)
    final_state  (n, 6) final states
    rescalings   (n,) int64
    time_unit    'G step'
    """

    h: np.ndarray = None
    starts: np.ndarray = None
    block_rates: np.ndarray = None
    exponents: np.ndarray = None
    final_state: np.ndarray = None
    rescalings: np.ndarray = None
    time_unit: str = "G step"


def qr_exponents(starts, h, a, options=QRExponentOptions(), threads=0):
    """Independent long QR runs from given starts.

    Inputs
    ------
    starts  : (n, 6) initial states
    h       : float or (n,) learning rates, > 0
    a       : (3,3) float64 Hessian
    options : QRExponentOptions
    threads : numba threads (0 = numba default; runs are parallel over starts)

    Outputs
    -------
    QRExponentResult (schema 'rmsprop-lyapunov-qr-runs-v1').
    """
    o = options
    starts = np.ascontiguousarray(np.atleast_2d(np.asarray(starts, dtype=np.float64)))
    n = starts.shape[0]
    h = np.broadcast_to(np.asarray(h, dtype=np.float64), (n,)).copy()
    a = np.ascontiguousarray(a, dtype=np.float64)
    require(starts.shape == (n, 6) and np.isfinite(starts).all(), "rmsprop_dynamics:lyapunov_protocols:WrongShape",
            "starts must be finite with shape (n, 6)")
    require(np.all(h > 0) and a.shape == (3, 3), "rmsprop_dynamics:lyapunov_protocols:BadInput",
            "h must be positive and a 3x3")
    rates = np.zeros((n, o.blocks, o.columns))
    ends = np.zeros((n, 6))
    rescalings = np.zeros(n, dtype=np.int64)
    with numba_threads(threads):
        qr_runs(starts, h, a, o.beta, o.one_minus_beta, o.epsilon, o.burn, o.warm, o.measure, o.blocks,
                FRAMES[o.frame], o.rescale_below, o.rescale_factor, rates, ends, rescalings)
    per_g = rates / 2
    exponents = block_mean(per_g)
    require(np.isfinite(exponents).all(), "rmsprop_dynamics:lyapunov_protocols:NonFinite", "non-finite exponent")
    return QRExponentResult(schema="rmsprop-lyapunov-qr-runs-v1", h=freeze(h), starts=freeze(starts),
                            block_rates=freeze(per_g), exponents=freeze(exponents), final_state=freeze(ends),
                            rescalings=freeze(rescalings, dtype=None))
