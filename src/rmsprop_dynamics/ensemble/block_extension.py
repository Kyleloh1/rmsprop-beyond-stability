"""Bifurcation sweeps of the four- and five-dimensional examples A_d(eta), d = 4, 5 (Figure 12).

All learning rates advance together as rows. One G step with one tangent (tX, tW), with q the
literal 0.02 (not 1 - 0.98, see constants.py), c = eps/h per row and floor = 1e-300, is
    g = A_d X,  dg = A_d tX,  W' = sqrt((0.98 W) W + (q g) g),  s = max(W', floor),
    dW = ((q g)/s) dg + ((0.98 W)/s) tW,  den = W' + c,  tX' = (tX - dg/den) + (g/(den den)) dW,
    n = max(sqrt(sum_i (tX'_i tX'_i + dW_i dW_i)), floor)   (sum left to right),
    X' = X - g/den,  W <- W',  (tX, tW) <- (tX', dW)/n.
The state part is ``model.maps.rmsprop_step`` (tests/test_survey.py checks one step bit for
bit); it is repeated here so that state and tangent share the same A X. The FTLE per G step is
the sum of log n over the ``measure`` steps after ``burn``, divided by ``measure``, and the
plotted cloud is X_1 after each of the last ``cloud`` steps.

The saved arrays formed g and dg with ``np.einsum('ij,kj->ki', A, x)``, which in NumPy 2.1 on
arm64 accumulates in two NEON lanes of fused multiply-adds, even j in one and odd j in the
other, and then adds the lanes (identified against exact rational fma for d = 4, 5). The default
``matvec='explicit'`` sums left to right without FMA (``model.maps.matvec``); in the chaotic
range its orbits differ macroscopically from the saved ones and Figure 12 is checked
statistically. ``matvec='einsum_fma'`` evaluates the lane formula with explicit fused
multiply-adds (``einsum_lane_matvec``, independent of the installed NumPy) and reproduces the
saved arrays bit for bit; it exists only to confirm the code and the printed values.
"""

from dataclasses import dataclass

import numpy as np

from ..constants import BETA, EPSILON, ONE_MINUS_BETA_LITERAL
from ..errors import require
from ..kernels._jit import jit, llvm_fma
from ..kernels.orientation import MEMORY_FLOOR
from ..model.maps import matvec
from ..numerics import require_finite
from ..results import ResultBase, freeze

MATVEC_MODES = ("explicit", "einsum_fma")


@jit
def einsum_lane_matvec(a, x, out):
    """Write A x for each row of x (n, d) into ``out`` (n, d), with the fused sums of NumPy 2.1 einsum on arm64.

    out[r, i] = lane_0 + lane_1, where lane_p is an fma chain over j = p, p+2, p+4, ...; the
    pattern was identified for d = 3, 4, 5 and holds for d < 8.
    """
    d = a.shape[0]
    for r in range(x.shape[0]):
        for i in range(d):
            lane0 = 0.0
            lane1 = 0.0
            for j in range(d):
                if j % 2 == 0:
                    lane0 = llvm_fma(a[i, j], x[r, j], lane0)
                else:
                    lane1 = llvm_fma(a[i, j], x[r, j], lane1)
            out[r, i] = lane0 + lane1


@dataclass(frozen=True)
class BlockSweepOptions:
    """Options of ``block_extension_sweep``.

    The learning rates and the initial X are those of Figure 12. The run lengths and the initial W are
    short settings for tests; Figure 12 uses W_0 = 0, 100,000 discarded and 10^7 measured G steps
    (Section SM7), passed by fig12_d4_d5.
    """

    h_linspace: tuple = (0.05e-6, 1.4e-6, 620)  # (start, stop, count) of the uniform learning rates
    h_extra: tuple = (1.06e-6,)  # extra rates merged with np.unique
    burn: int = 55_000  # discarded G steps (50,000 + 5,000)
    measure: int = 20_000  # measured G steps for the FTLE
    cloud: int = 150  # final X_1 values kept per learning rate
    beta: float = BETA
    one_minus_beta: float = ONE_MINUS_BETA_LITERAL
    epsilon: float = EPSILON
    x_head: tuple = (0.3, 0.4, -0.3)  # initial X_1..X_3
    w_head: tuple = (0.2, 0.2, 0.2)  # initial W_1..W_3
    x_tail_d4: tuple = (1e-5,)  # initial X_4 for d = 4
    x_tail_d5: tuple = (1e-5, -5e-6)  # initial (X_4, X_5) for d = 5
    w_tail: float = 1e-5  # initial W_4, W_5
    floor: float = MEMORY_FLOOR  # lower bound of W' in divisions and of the tangent norm
    matvec: str = "explicit"  # 'explicit' or 'einsum_fma' (module docstring)

    def __post_init__(self):
        """Check the grid, the numbers of steps, the summation mode and the constants."""
        require(len(self.h_linspace) == 3 and int(self.h_linspace[2]) >= 1, "rmsprop_dynamics:block:BadGrid",
                f"h_linspace={self.h_linspace}")
        require(self.burn >= 0 and self.measure >= 1 and 1 <= self.cloud <= self.burn + self.measure,
                "rmsprop_dynamics:block:BadLengths", "need measure >= 1 and 1 <= cloud <= burn+measure")
        require(self.matvec in MATVEC_MODES, "rmsprop_dynamics:block:BadMatvec", f"matvec={self.matvec!r}")
        require(abs(self.one_minus_beta - (1.0 - self.beta)) <= 1e-12, "rmsprop_dynamics:block:BadOneMinusBeta",
                "one_minus_beta must be a binary64 value of 1-beta")
        require(self.floor > 0, "rmsprop_dynamics:block:BadFloor", "floor must be positive")

    def learning_rates(self):
        """Return the sorted learning rates without duplicates, unique([linspace(*h_linspace), *h_extra])."""
        start, stop, count = self.h_linspace
        return np.unique(np.r_[np.linspace(start, stop, int(count)), list(self.h_extra)])


@dataclass(frozen=True)
class BlockSweepResult(ResultBase):
    """Output of ``block_extension_sweep``; the state order is X1..Xd, W1..Wd."""

    a: np.ndarray = None  # (d,d) the Hessian A_d(eta)
    h: np.ndarray = None
    cloud: np.ndarray = None  # (n, cloud) final X_1 values, key 'X1' of the saved files
    ftle: np.ndarray = None  # (n,) leading FTLE per G step, key 'leading_ftle_per_G' of the saved files
    matvec: str = "explicit"
    time_unit: str = "G step"


def _row_sum(values):
    """Return the sum of each row of ``values`` (n, k), left to right (equal to np.sum(axis=1) for small k)."""
    total = values[:, 0].copy()
    for j in range(1, values.shape[1]):
        total = total + values[:, j]
    return total


def block_extension_sweep(a, options=BlockSweepOptions(), h=None, x0=None):
    """Compute the final X_1 values and the FTLE at every learning rate for one extension A_d(eta), d = 4 or 5.

    One call gives one panel of Figure 12 as a ``BlockSweepResult``. ``h`` (n,) replaces
    ``options.learning_rates()``, for example to run several starts at one rate, and ``x0`` (n, d) replaces
    the initial X; W and the tangent start at the values given by ``options``. A non-finite cloud value or
    FTLE raises ``RmspropError`` with the id rmsprop_dynamics:block:NonFinite.
    """
    a = np.ascontiguousarray(a, dtype=np.float64)
    d = a.shape[0]
    require(d in (4, 5) and a.shape == (d, d), "rmsprop_dynamics:block:WrongShape", "a must be 4x4 or 5x5")
    h = options.learning_rates() if h is None else np.asarray(h, dtype=np.float64).ravel()
    require(np.all(h > 0), "rmsprop_dynamics:block:BadRate", "learning rates must be positive")
    n = h.shape[0]
    x = np.zeros((n, d))
    w = np.zeros((n, d))
    x[:, :3] = options.x_head
    w[:, :3] = options.w_head
    tail = options.x_tail_d4 if d == 4 else options.x_tail_d5
    require(len(tail) == d - 3, "rmsprop_dynamics:block:WrongShape", "transverse start has the wrong length")
    for j, value in enumerate(tail):
        x[:, 3 + j] = value
    w[:, 3:] = options.w_tail
    if x0 is not None:
        x0 = np.asarray(x0, dtype=np.float64)
        require(x0.shape == (n, d), "rmsprop_dynamics:block:WrongShape", f"x0 must be ({n},{d})")
        x = x0.copy()
    tx = np.ones((n, d)) / np.sqrt(2 * d)
    tw = np.ones((n, d)) / np.sqrt(2 * d)
    logs = np.zeros(n)
    cloud = np.empty((n, options.cloud))
    beta, q, floor = options.beta, options.one_minus_beta, options.floor
    c = (options.epsilon / h)[:, None]
    total = options.burn + options.measure
    first_cloud = total - options.cloud
    fused = options.matvec == "einsum_fma"
    g = np.empty((n, d))
    dg = np.empty((n, d))
    for k in range(total):
        if fused:
            einsum_lane_matvec(a, np.ascontiguousarray(x), g)
            einsum_lane_matvec(a, np.ascontiguousarray(tx), dg)
        else:
            g = matvec(a, x)
            dg = matvec(a, tx)
        wn = np.sqrt(beta * w * w + q * g * g)
        safe = np.maximum(wn, floor)
        dw = q * g / safe * dg + beta * w / safe * tw
        den = wn + c
        txn = tx - dg / den + g / (den * den) * dw
        norm = np.sqrt(_row_sum(txn * txn + dw * dw))
        norm = np.maximum(norm, floor)
        x = x - g / den
        w = wn
        tx = txn / norm[:, None]
        tw = dw / norm[:, None]
        if k >= options.burn:
            logs += np.log(norm)
        if k >= first_cloud:
            cloud[:, k - first_cloud] = x[:, 0]
    ftle = logs / options.measure
    require_finite(cloud, "rmsprop_dynamics:block:NonFinite", "non-finite X_1 cloud")
    require_finite(ftle, "rmsprop_dynamics:block:NonFinite", "non-finite FTLE")
    order = tuple(f"X{i + 1}" for i in range(d)) + tuple(f"W{i + 1}" for i in range(d))
    return BlockSweepResult(schema="rmsprop-block-extension-sweep-v1", state_order=order, a=freeze(a), h=freeze(h),
                            cloud=freeze(cloud), ftle=freeze(ftle), matvec=options.matvec)
