"""Bifurcation sweeps of the coupled d = 4, 5 extensions A_d(eta) (Figure 12).

Port of ``compute`` in
RMSProp-Dynamics/investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_asym_d4_d5.py.
All learning rates are advanced together as rows of NumPy arrays.

Equations (one G step with one tangent vector, all rows at once)
----------------------------------------------------------------
With q the binary64 literal 0.02 (not 1 - 0.98; see constants.py),
c = eps/h per row and floor = MEMORY_FLOOR = 1e-300:

    g    = A_d X,  dg = A_d tX                       (row-wise matrix-vector products)
    W'   = sqrt( (0.98 W) W + (q g) g )
    s    = max(W', floor)
    dW   = ((q g)/s) dg + ((0.98 W)/s) tW
    den  = W' + c
    tX'  = (tX - dg/den) + (g/(den den)) dW
    n    = max( sqrt( sum_i (tX'_i tX'_i + dW_i dW_i) ), floor )   (sum over i left to right)
    X'   = X - g/den,  W <- W',  (tX, tW) <- (tX', dW)/n

The state update (X', W') is ``model.maps.rmsprop_step`` with an
``RMSPropMapSpec`` of A_d, beta = 0.98, one_minus_beta = 0.02 (explicit
mode; tests/test_survey.py checks one step bit for bit). It is repeated here
in vectorized form because the tangent (the directional derivative of G, as
the legacy script wrote it) is advanced together with the state and the
state/tangent pair must use the same A X.

FTLE per G step = (sum of log n over steps burn..burn+measure-1)/measure.
The plotted cloud is X_1 after each of the final ``cloud`` steps.

Matrix-vector product: two arithmetics
--------------------------------------
The legacy script formed g and dg with ``np.einsum('ij,kj->ki', A, x)``.
NumPy 2.1's einsum on arm64 accumulates with two-lane NEON fused
multiply-adds and then adds the lanes:

    lane_0 = fma(A_i4, x_4, fma(A_i2, x_2, fma(A_i0, x_0, 0)))   (even j)
    lane_1 = fma(A_i3, x_3, fma(A_i1, x_1, 0))                   (odd j)
    g_i    = lane_0 + lane_1

(identified by testing against exact rational fma on this machine for
d = 4 and d = 5). The default ``matvec='explicit'`` is the repository's
left-to-right sum ((A_i0 x_0 + A_i1 x_1) + A_i2 x_2) + ... without FMA
(``model.maps.matvec``); in the chaotic range its trajectories differ from
the legacy arrays macroscopically and Figure 12 is checked statistically.
``matvec='einsum_legacy'`` evaluates the lane formula above with explicit
fused multiply-adds (``einsum_lane_matvec``, independent of the installed
NumPy); it reproduces the legacy arrays bit for bit and serves only to
confirm the port and the printed values.

Conventions
-----------
One-step map G (code name F); FTLE per G step; state (X_1..X_d, W_1..W_d);
learning rates h = unique([linspace(0.05e-6, 1.4e-6, 620), 1.06e-6]).

Arithmetic
----------
binary64 NumPy element-wise operations (no BLAS). Default: no FMA.
Opt-in 'einsum_legacy': the matrix-vector products use ``kernels._jit.llvm_fma``
(the only fused operations; ``einsum_lane_matvec`` has a positive-control test).

Not claimed
-----------
Floating-point orbits and finite-time exponents only (REPRODUCIBLE_FLOATING_POINT).

Legacy source
-------------
investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_asym_d4_d5.py:compute.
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

MATVEC_MODES = ("explicit", "einsum_legacy")


@jit
def einsum_lane_matvec(a, x, out):
    """Row-wise A x with the two-lane fused accumulation of NumPy 2.1 einsum on arm64.

    Inputs
    ------
    a   : (d,d) float64, d < 8 (the lane pattern was identified for d = 3, 4, 5)
    x   : (n,d) float64 rows
    out : (n,d) float64, overwritten

    Outputs
    -------
    None; out[r, i] = lane_0 + lane_1 with lane_p = fma chains over the
    indices j = p, p+2, p+4, ... (module docstring).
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
    """Options of ``block_extension_sweep`` (defaults = plot_asym_d4_d5.py:compute).

    Fields
    ------
    h_linspace      (start, stop, count) of the uniform learning rates (0.05e-6, 1.4e-6, 620)
    h_extra         extra learning rates merged with np.unique ((1.06e-6,))
    burn            discarded G steps (55,000 = 50,000 + 5,000)
    measure         measured G steps for the FTLE (20,000)
    cloud           final X_1 values kept per learning rate (150)
    beta            0.98
    one_minus_beta  the literal 0.02 used by the legacy script (ONE_MINUS_BETA_LITERAL)
    epsilon         1e-7
    x_head, w_head  initial (X_1..X_3) = (0.3, 0.4, -0.3), (W_1..W_3) = 0.2
    x_tail_d4       initial X_4 for d = 4 (1e-5)
    x_tail_d5       initial (X_4, X_5) for d = 5 (1e-5, -5e-6)
    w_tail          initial W_4.. (1e-5)
    floor           lower bound applied to W' in divisions and to n (MEMORY_FLOOR = 1e-300)
    matvec          'explicit' (default) or 'einsum_legacy' (see module docstring)
    """

    h_linspace: tuple = (0.05e-6, 1.4e-6, 620)
    h_extra: tuple = (1.06e-6,)
    burn: int = 55_000
    measure: int = 20_000
    cloud: int = 150
    beta: float = BETA
    one_minus_beta: float = ONE_MINUS_BETA_LITERAL
    epsilon: float = EPSILON
    x_head: tuple = (0.3, 0.4, -0.3)
    w_head: tuple = (0.2, 0.2, 0.2)
    x_tail_d4: tuple = (1e-5,)
    x_tail_d5: tuple = (1e-5, -5e-6)
    w_tail: float = 1e-5
    floor: float = MEMORY_FLOOR
    matvec: str = "explicit"

    def __post_init__(self):
        require(len(self.h_linspace) == 3 and int(self.h_linspace[2]) >= 1, "rmsprop_dynamics:block:BadGrid",
                f"h_linspace={self.h_linspace}")
        require(self.burn >= 0 and self.measure >= 1 and 1 <= self.cloud <= self.burn + self.measure,
                "rmsprop_dynamics:block:BadLengths", "need measure >= 1 and 1 <= cloud <= burn+measure")
        require(self.matvec in MATVEC_MODES, "rmsprop_dynamics:block:BadMatvec", f"matvec={self.matvec!r}")
        require(abs(self.one_minus_beta - (1.0 - self.beta)) <= 1e-12, "rmsprop_dynamics:block:BadOneMinusBeta",
                "one_minus_beta must be a binary64 value of 1-beta")
        require(self.floor > 0, "rmsprop_dynamics:block:BadFloor", "floor must be positive")

    def learning_rates(self):
        """h = unique([linspace(*h_linspace), *h_extra]) (sorted, duplicates removed)."""
        start, stop, count = self.h_linspace
        return np.unique(np.r_[np.linspace(start, stop, int(count)), list(self.h_extra)])


@dataclass(frozen=True)
class BlockSweepResult(ResultBase):
    """Output of ``block_extension_sweep``.

    Fields (besides ResultBase)
    ------
    a           (d,d) the Hessian A_d(eta)
    h           (n,) learning rates
    cloud       (n, cloud) final X_1 values (legacy key 'X1')
    ftle        (n,) leading FTLE per G step (legacy key 'leading_ftle_per_G')
    matvec      'explicit' or 'einsum_legacy'
    time_unit   'G step'
    (state_order is X1..Xd, W1..Wd)
    """

    a: np.ndarray = None
    h: np.ndarray = None
    cloud: np.ndarray = None
    ftle: np.ndarray = None
    matvec: str = "explicit"
    time_unit: str = "G step"


def _row_sum(values):
    """Sum over the last axis, left to right (equals np.sum(axis=1) for these small widths)."""
    total = values[:, 0].copy()
    for j in range(1, values.shape[1]):
        total = total + values[:, j]
    return total


def block_extension_sweep(a, options=BlockSweepOptions(), h=None, x0=None):
    """Run all learning rates of one extension A_d(eta) (Figure 12, one panel).

    Inputs
    ------
    a       : (d,d) float64, d = 4 or 5 (``model.matrices.block_extension_matrix``)
    options : BlockSweepOptions
    h       : optional (n,) learning rates replacing ``options.learning_rates()``
              (used for start ensembles at one learning rate)
    x0      : optional (n,d) initial X replacing the rows built from
              ``x_head`` and ``x_tail_d4``/``x_tail_d5`` (W and the tangent
              are always the legacy values)

    Outputs
    -------
    BlockSweepResult (schema 'rmsprop-block-extension-sweep-v1', state_order
    X1..Xd, W1..Wd); raises rmsprop_dynamics:block:NonFinite if a cloud value or
    FTLE is not finite.

    Legacy source
    -------------
    plot_asym_d4_d5.py:compute (A x rounding per ``options.matvec``).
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
    legacy = options.matvec == "einsum_legacy"
    g = np.empty((n, d))
    dg = np.empty((n, d))
    for k in range(total):
        if legacy:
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
