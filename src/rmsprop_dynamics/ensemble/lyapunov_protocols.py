"""Long-protocol Lyapunov exponents: the Figure 3(b) strip and estimates from multiple starts.

Front end of ``kernels.lyapunov_qr`` (the QR method of Benettin, Galgani, Giorgilli and
Strelcyn, 1980). ``long_protocol_strip`` follows one orbit per learning rate (Figure 3(b),
Figure SM1): each lane discards ``burn`` P returns, warms a generic two-column frame for ``warm``
returns and averages ``blocks`` blocks over ``measure`` returns. A check window after
``burn_check`` returns is measured on the way, and a lane whose class differs between the two
windows is run again with ``burn_retry`` returns discarded; that window replaces the main one.
States are rescaled by an exact power of two near the origin. ``qr_exponents`` runs independent
long orbits from given starts (the h = 1.06e-6 estimate of Tables SM3 and SM7 and the
2e8-return persistence blocks).

The state order is (X1, X2, X3, W1, W2, W3) and P = G o G. Window lengths count P returns;
every exponent returned is per G step. With per-P block rates r_b the estimate is
(((r_0/2 + r_1/2) + ...) + r_{B-1}/2)/B, summed in block order, so means over blocks and
starts are reproducible bit for bit. Classes are 'positive' above the threshold, 'negative'
below minus the threshold and 'neutral' otherwise; the default threshold 2e-4 per G step is the
chaos threshold of the survey classification rule.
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
FRAMES = {"identity": FRAME_IDENTITY, "generic": FRAME_GENERIC}


def _validate_map(beta, one_minus_beta, epsilon, area):
    """Check that 0 < beta < 1, 1-beta > 0 and eps > 0; ``area`` is part of the error id."""
    require(0.0 < beta < 1.0 and one_minus_beta > 0.0 and epsilon > 0.0, f"rmsprop_dynamics:{area}:BadConstants",
            f"need 0 < beta < 1, 1-beta > 0, epsilon > 0 (beta={beta}, 1-beta={one_minus_beta}, eps={epsilon})")


def _validate_rescaling(below, factor, area):
    """Check that the rescaling threshold is >= 0 and the factor a power of two >= 1.

    ``area`` is part of the error id.
    """
    require(below >= 0.0 and factor >= 1.0 and math.frexp(factor)[0] == 0.5, f"rmsprop_dynamics:{area}:BadRescaling",
            f"rescale_below={below} must be >= 0 and rescale_factor={factor} a power of two >= 1")


@dataclass(frozen=True)
class LongProtocolOptions:
    """Settings of ``long_protocol_strip``.

    The discards, warm-up, blocks and frame are those of Figure 3(b). The defaults measure 10^6 returns and
    retry lanes whose windows disagree; Figures 3(b) and SM1 measure 10^7 returns with no retry, as passed
    by figSM01_lyapunov_protocols.
    """

    burn_check: int = 4_000_000  # P returns before the check window
    burn: int = 16_000_000  # P returns before the main window (3.2e7 G steps)
    burn_retry: int = 64_000_000  # P returns before the window of a lane whose class changed
    retry_disagreements: bool = True  # retry lanes whose two windows disagree
    warm: int = 10_000  # QR warm-up P returns before each window
    measure: int = 1_000_000  # measured P returns per window (2e6 G steps)
    blocks: int = 10
    columns: int = 2  # columns of the generic frame
    rescale_below: float = RESCALE_BELOW  # rescale when 0 < max|z| < this; 0 disables
    rescale_factor: float = RESCALE_FACTOR  # power-of-two scaling factor
    class_threshold: float = 2e-4  # per G step
    beta: float = BETA
    one_minus_beta: float = ONE_MINUS_BETA_RUNTIME  # 1.0 - 0.98 at run time
    epsilon: float = EPSILON

    def __post_init__(self):
        """Check the windows, the blocks, the frame, the threshold, the rescaling and the map constants."""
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
    """Output of ``long_protocol_strip``; arrays have one row per learning rate, exponents per G step."""

    h: np.ndarray = None
    exponents: np.ndarray = None  # (n, columns) estimates from the reported window
    block_rates: np.ndarray = None  # (n, blocks, columns) block rates of the reported window
    check_exponents: np.ndarray = None
    check_block_rates: np.ndarray = None  # (n, blocks, columns), check window
    window: np.ndarray = None  # 'main' or 'retry', the reported window
    classes: np.ndarray = None  # class of exponents[:, 0]
    rescalings: np.ndarray = None  # number of power-of-two rescalings
    final_state: np.ndarray = None  # (n, 6) final state of the reported run, in rescaled units
    final_max_abs: np.ndarray = None
    time_unit: str = "G step"


def block_mean(block_rates_per_g):
    """Return the mean over the blocks axis of a (..., blocks, k) array, (((r_0 + r_1) + ...) + r_{B-1})/B.

    The result has shape (..., k).
    """
    rates = np.asarray(block_rates_per_g, dtype=np.float64)
    total = np.zeros(rates.shape[:-2] + rates.shape[-1:])
    for b in range(rates.shape[-2]):
        total = total + rates[..., b, :]
    return total / rates.shape[-2]


def classify_exponents(values, threshold):
    """Return 'positive' (> threshold), 'negative' (< -threshold) or 'neutral' for each exponent per G step."""
    values = np.asarray(values, dtype=np.float64)
    return np.where(values > threshold, "positive", np.where(values < -threshold, "negative", "neutral"))


def origin_exponent(h, a, beta, epsilon):
    """Return the leading exponent per G step of the tangent cocycle at the origin, for h < h_*.

    It is max((1/2) log beta, log rho(h)) with rho(h) = max_i |1 - lambda_i(A) h/eps|, since the X
    block has exponent log rho(h) and the W block (1/2) log beta; eigenvalues come from
    ``np.linalg.eigvalsh``. ``h`` is a number or an array, and the result has its shape.
    """
    eig = np.sort(np.linalg.eigvalsh(np.asarray(a, dtype=np.float64)))
    h = np.asarray(h, dtype=np.float64)
    rho = np.array([np.max(np.abs(1.0 - eig * value / epsilon)) for value in np.atleast_1d(h)])
    return np.maximum(0.5 * math.log(beta), np.log(rho)).reshape(h.shape)


def _lanes(h, starts, a, o, burn_check, burn, threads):
    """Run ``two_window_lanes`` on n orbits and return their block rates per G step in two windows.

    The result is (check, main, rescalings, ends, max_abs): block rates (n, blocks, columns) of the two
    windows, which start o.warm returns of P after ``burn_check`` and ``burn`` discarded returns, the number
    of rescalings (n,), the final states (n, 6) and their largest absolute entries (n,).
    """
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
    """Compute the leading exponents of one orbit per learning rate with the long protocol of Figure 3(b).

    h has shape (n,), starts (n, 6) and a (3, 3); threads = 0 uses the numba default. Returns a
    ``LongProtocolResult`` with exponents per G step. An orbit whose class differs between the check and
    main windows is reported from the retry window (``window == 'retry'``).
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
    """Settings of ``qr_exponents``; the defaults give the four-start estimate at h = 1.06e-6 (Table SM3)."""

    burn: int = 250_000  # discarded P returns
    warm: int = 10_000  # QR warm-up P returns
    measure: int = 10_000_000  # measured P returns, divisible by blocks
    blocks: int = 10
    columns: int = 1  # 1 gives the leading exponent, which does not depend on further columns
    frame: str = "identity"  # 'identity' (e_1..e_k) or 'generic' (at most 2 columns)
    rescale_below: float = 0.0  # rescaling threshold, 0 for none
    rescale_factor: float = RESCALE_FACTOR
    beta: float = BETA
    one_minus_beta: float = ONE_MINUS_BETA_RUNTIME  # 1.0 - 0.98 at run time
    epsilon: float = EPSILON

    def __post_init__(self):
        """Check the windows, the blocks, the frame, the rescaling and the map constants."""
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
    """Output of ``qr_exponents``; exponents and block rates are per G step."""

    h: np.ndarray = None
    starts: np.ndarray = None
    block_rates: np.ndarray = None  # (n, blocks, columns)
    exponents: np.ndarray = None  # (n, columns), the block_mean of block_rates
    final_state: np.ndarray = None
    rescalings: np.ndarray = None
    time_unit: str = "G step"


def qr_exponents(starts, h, a, options=QRExponentOptions(), threads=0):
    """Compute Lyapunov exponents of long orbits from several starts by the QR method.

    starts has shape (n, 6), h is a number or an (n,) array and a is (3, 3). Returns a ``QRExponentResult``
    with exponents per G step. The runs are independent and run in parallel; threads = 0 uses the numba
    default.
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
