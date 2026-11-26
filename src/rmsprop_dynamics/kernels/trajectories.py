"""Long trajectories of P = G o G with windowed samples and QR Lyapunov rates.

numba port of ``trajectories``, ``qr_chain`` and ``step`` in
RMSProp-Dynamics/investigations/empirical_stages_A_F_2026-09-05/code/kernel.cpp
(built there with ``-O3 -fno-fast-math -ffp-contract=off``). The arithmetic
below follows the C++ statement by statement so that the results agree bit for
bit: the unit tests compare the kernel with its pure-Python twin, and the
fig08 and figS06 workflows compare its output with the legacy A_sym orbit
arrays by content hash (decisive bitwise checks).

Equations
---------
One step G (d = 3, epsilon outside), for i = 0, 1, 2:

    g_i  = (A_i0 X_0 + A_i1 X_1) + A_i2 X_2
    W'_i = sqrt( ((beta W_i) W_i) + ((q g_i) g_i) )
    den  = W'_i + eps/h
    X'_i = X_i - g_i/den

Tangent (Jacobian at the pre-step state, kernel.cpp formulas):

    b = (q g_i)/W'_i,  c = (beta W_i)/W'_i
    J[i,j]     = delta_ij - (1/den - (g_i b)/(den den)) A_ij
    J[i+3,j]   = b A_ij
    J[i,i+3]   = (g_i c)/(den den)
    J[i+3,i+3] = c

Lyapunov rates: Q <- J Q after each G step (sums from 0 over l = 0..5), then a
two-pass modified Gram-Schmidt QR after each P return; log|r_jj| is added,
divided by the block length, to one of ``qr_blocks`` blocks covering the final
``qr_measure`` P returns before each checkpoint. Q is reset to the identity
``qr_warm + qr_measure`` returns before the checkpoint.

Conventions
-----------
* Time is counted in P returns (two G steps); rates are per P return.
* State order X1, X2, X3, W1, W2, W3.
* ``samples[job, c, s]`` is the state after P return
  ``end_c - window + (s+1) stride`` for checkpoint ``end_c``.

Arithmetic
----------
binary64, no FMA (numba fastmath=False); libm sqrt/log.

Not claimed
-----------
Finite-time Lyapunov estimates from floating-point orbits; no proof of chaos.

Legacy source
-------------
empirical_stages_A_F_2026-09-05/code/kernel.cpp (step, qr, qr_chain,
trajectories) and common.py (trajectories wrapper, 'AF' in the legacy
figure scripts).
"""

from dataclasses import dataclass

import numpy as np

from ..constants import BETA, EPSILON, ONE_MINUS_BETA_RUNTIME
from ..errors import require
from ..results import ResultBase, freeze
from ._jit import jit, jit_parallel, prange


@jit
def step3(z, h, a, beta, q, eps, jac, want_jacobian):
    """One G step in place, optionally with its Jacobian.

    Inputs
    ------
    z             (6,) float64 state, overwritten with G(z)
    h             learning rate
    a             (3,3) float64 Hessian
    beta, q, eps  map constants (q = binary64 value of 1 - beta)
    jac           (6,6) float64 work array, filled with DG(z) when requested
    want_jacobian bool

    Outputs
    -------
    None (``z`` and ``jac`` are modified in place). Formulas: module docstring.
    """
    g0 = a[0, 0] * z[0] + a[0, 1] * z[1] + a[0, 2] * z[2]
    g1 = a[1, 0] * z[0] + a[1, 1] * z[1] + a[1, 2] * z[2]
    g2 = a[2, 0] * z[0] + a[2, 1] * z[1] + a[2, 2] * z[2]
    g = (g0, g1, g2)
    if want_jacobian:
        for r in range(6):
            for s in range(6):
                jac[r, s] = 0.0
    xn = np.empty(3)
    wn = np.empty(3)
    for i in range(3):
        gi = g[i]
        wi = z[i + 3]
        w = np.sqrt(beta * wi * wi + q * gi * gi)
        den = w + eps / h
        xn[i] = z[i] - gi / den
        wn[i] = w
        if want_jacobian:
            b = q * gi / w
            c = beta * wi / w
            coefficient = 1.0 / den - gi * b / (den * den)
            for j in range(3):
                delta = 1.0 if i == j else 0.0
                jac[i, j] = delta - coefficient * a[i, j]
                jac[i + 3, j] = b * a[i, j]
            jac[i, i + 3] = gi * c / (den * den)
            jac[i + 3, i + 3] = c
    for i in range(3):
        z[i] = xn[i]
        z[i + 3] = wn[i]


@jit
def mgs_qr(v, logs):
    """Two-pass modified Gram-Schmidt on the columns of ``v``, in place.

    Inputs
    ------
    v    (d, r) float64 matrix, overwritten by its orthonormalized columns
    logs (r,) float64 output

    Outputs
    -------
    None; ``logs[j] = log(norm_j)`` of the j-th column after orthogonalization.
    Zero growth is never floored (log(0) = -inf).
    """
    d, rank = v.shape
    for j in range(rank):
        for _pass in range(2):
            for k in range(j):
                dot = 0.0
                for i in range(d):
                    dot += v[i, k] * v[i, j]
                for i in range(d):
                    v[i, j] -= dot * v[i, k]
        norm = 0.0
        for i in range(d):
            norm += v[i, j] * v[i, j]
        norm = np.sqrt(norm)
        logs[j] = np.log(norm)
        for i in range(d):
            v[i, j] /= norm


@jit
def _left_multiply(jac, frame, work):
    d, rank = frame.shape
    for i in range(d):
        for j in range(rank):
            s = 0.0
            for l in range(d):
                s += jac[i, l] * frame[l, j]
            work[i, j] = s
    for i in range(d):
        for j in range(rank):
            frame[i, j] = work[i, j]


@jit
def qr_chain(matrices, frame, logs):
    """Propagate an orthonormal ``frame`` through ``matrices`` with QR after each.

    Inputs
    ------
    matrices (n, d, d) float64
    frame    (d, r) float64, modified in place
    logs     (n, r) float64 output

    Outputs
    -------
    None; ``logs[k, j]`` is the log of the j-th diagonal entry of R after
    step k, and ``frame`` holds the final orthonormal frame.
    """
    n = matrices.shape[0]
    work = np.empty(frame.shape)
    for k in range(n):
        _left_multiply(matrices[k], frame, work)
        mgs_qr(frame, logs[k])


@jit
def _one_job(z, h, a, beta, q, eps, checkpoints, window, stride, qr_warm, qr_measure, qr_blocks,
             samples, ends, exps):
    nc = checkpoints.shape[0]
    jac = np.zeros((6, 6))
    frame = np.zeros((6, 6))
    work = np.zeros((6, 6))
    logs = np.zeros(6)
    tangent_length = qr_warm + qr_measure
    block_length = qr_measure // qr_blocks
    divisor = float(block_length)
    ci = 0
    si = 0
    t = 1
    last = checkpoints[nc - 1]
    while t <= last:
        end = checkpoints[ci]
        tangent = t > end - tangent_length
        if t == end - tangent_length + 1:
            for r in range(6):
                for s in range(6):
                    frame[r, s] = 1.0 if r == s else 0.0
        for _s in range(2):
            step3(z, h, a, beta, q, eps, jac, tangent)
            if tangent:
                _left_multiply(jac, frame, work)
        if tangent:
            mgs_qr(frame, logs)
            if t > end - qr_measure:
                block = (t - (end - qr_measure) - 1) // block_length
                for j in range(6):
                    exps[ci, block, j] += logs[j] / divisor
        if t > end - window and (t - (end - window)) % stride == 0:
            for j in range(6):
                samples[ci, si, j] = z[j]
            si += 1
        if t == end:
            for j in range(6):
                ends[ci, j] = z[j]
            ci += 1
            si = 0
            if ci == nc:
                break
        t += 1


@jit_parallel
def _all_jobs(starts, hs, a, beta, q, eps, checkpoints, window, stride, qr_warm, qr_measure, qr_blocks,
              samples, ends, exps):
    for job in prange(starts.shape[0]):
        z = starts[job].copy()
        _one_job(z, hs[job], a, beta, q, eps, checkpoints, window, stride, qr_warm, qr_measure, qr_blocks,
                 samples[job], ends[job], exps[job])


@dataclass(frozen=True)
class TrajectoryWindowOptions:
    """Options of ``trajectory_windows`` (defaults = the legacy common.trajectories wrapper).

    Fields
    ------
    checkpoints  increasing P-return counts at which windows end
                 (default (50000, 150000, 300000, 1000000, 2000000))
    window       P returns per sampled window (16384)
    stride       keep every ``stride``-th P return of the window (128)
    qr_warm      QR warm-up returns before the measured part (2048)
    qr_measure   P returns over which rates are averaged (10000)
    qr_blocks    number of equal blocks of the measured part (5)
    beta, one_minus_beta, epsilon
                 map constants; defaults are the kernel.cpp values
                 (1 - beta evaluated at run time)
    """

    checkpoints: tuple = (50_000, 150_000, 300_000, 1_000_000, 2_000_000)
    window: int = 16384
    stride: int = 128
    qr_warm: int = 2048
    qr_measure: int = 10_000
    qr_blocks: int = 5
    beta: float = BETA
    one_minus_beta: float = ONE_MINUS_BETA_RUNTIME
    epsilon: float = EPSILON

    def __post_init__(self):
        require(self.stride >= 1 and self.window >= 1 and self.qr_blocks >= 1 and self.qr_measure >= 1
                and self.qr_warm >= 0, "rmsprop_dynamics:kernels:BadWindow",
                "window, stride, qr_measure and qr_blocks must be positive and qr_warm >= 0")
        c = self.checkpoints
        require(len(c) >= 1 and all(int(x) > 0 for x in c), "rmsprop_dynamics:kernels:BadCheckpoints",
                f"checkpoints={c}")
        gaps = np.diff((0,) + tuple(c))
        span = max(self.window, self.qr_warm + self.qr_measure)
        require(np.all(gaps >= span), "rmsprop_dynamics:kernels:CheckpointOverlap",
                f"checkpoints must be increasing with gaps >= {span}")
        require(self.window % self.stride == 0, "rmsprop_dynamics:kernels:BadStride",
                "window must be a multiple of stride")
        require(self.qr_measure % self.qr_blocks == 0, "rmsprop_dynamics:kernels:BadBlocks",
                "qr_measure must be a multiple of qr_blocks")


@dataclass(frozen=True)
class TrajectoryWindowResult(ResultBase):
    """Output of ``trajectory_windows``.

    Fields (besides ResultBase)
    ------
    starts       (n,6) initial states
    h            (n,) learning rates
    checkpoints  (nc,) P-return counts
    samples      (n, nc, window//stride, 6) sampled states
    ends         (n, nc, 6) state at each checkpoint
    ftle_blocks  (n, nc, qr_blocks, 6) block-mean log growth per P return
                 (column 0 = leading exponent)
    time_unit    'P return'
    """

    starts: np.ndarray = None
    h: np.ndarray = None
    checkpoints: np.ndarray = None
    samples: np.ndarray = None
    ends: np.ndarray = None
    ftle_blocks: np.ndarray = None
    time_unit: str = "P return"


def trajectory_windows(starts, h, a, options=TrajectoryWindowOptions(), threads=0):
    """Run independent P-orbits and return windows, end states and QR rates.

    Inputs
    ------
    starts : (n,6) float64 initial states (X1,X2,X3,W1,W2,W3)
    h      : (n,) float64 learning rates (one per start) or a scalar
    a      : (3,3) float64 Hessian (A_sym for the paper figures)
    options: TrajectoryWindowOptions
    threads: numba threads (0 = numba default)

    Outputs
    -------
    TrajectoryWindowResult (schema 'rmsprop-trajectory-window-v1');
    raises rmsprop_dynamics:kernels:NonFiniteTrajectory if any sample, end state or
    rate is not finite.
    """
    starts = np.ascontiguousarray(np.atleast_2d(starts), dtype=np.float64)
    require(starts.ndim == 2 and starts.shape[1] == 6, "rmsprop_dynamics:kernels:WrongShape", "starts must be (n,6)")
    hs = np.ascontiguousarray(np.broadcast_to(np.asarray(h, dtype=np.float64), (starts.shape[0],)))
    require(np.all(np.isfinite(hs)) and np.all(hs > 0), "rmsprop_dynamics:kernels:BadRate",
            "learning rates must be finite and > 0")
    a = np.ascontiguousarray(a, dtype=np.float64)
    require(a.shape == (3, 3), "rmsprop_dynamics:kernels:WrongShape", "a must be 3x3")
    checkpoints = np.asarray(options.checkpoints, dtype=np.int64)
    n, nc = starts.shape[0], checkpoints.shape[0]
    samples = np.empty((n, nc, options.window // options.stride, 6))
    ends = np.empty((n, nc, 6))
    exps = np.zeros((n, nc, options.qr_blocks, 6))
    if threads:
        import numba
        previous = numba.get_num_threads()
        numba.set_num_threads(int(threads))
    try:
        _all_jobs(starts, hs, a, options.beta, options.one_minus_beta, options.epsilon, checkpoints,
                  options.window, options.stride, options.qr_warm, options.qr_measure, options.qr_blocks,
                  samples, ends, exps)
    finally:
        if threads:
            numba.set_num_threads(previous)
    require(np.isfinite(samples).all() and np.isfinite(ends).all() and np.isfinite(exps).all(),
            "rmsprop_dynamics:kernels:NonFiniteTrajectory", "non-finite trajectory or QR output")
    return TrajectoryWindowResult(
        schema="rmsprop-trajectory-window-v1", starts=freeze(starts), h=freeze(hs),
        checkpoints=freeze(checkpoints, dtype=None), samples=freeze(samples), ends=freeze(ends),
        ftle_blocks=freeze(exps))


def qr_cocycle_chain(matrices, frame):
    """QR-propagate a frame through a sequence of matrices (wrapper of ``qr_chain``).

    Inputs
    ------
    matrices : (n, d, d) float64 (e.g. normal cocycle matrices)
    frame    : (d, r) float64 initial frame (copied)

    Outputs
    -------
    (frame_out (d,r), logs (n,r)) with logs[k, j] = log of the j-th diagonal
    entry of R after step k (two-pass modified Gram-Schmidt, as kernel.cpp).
    """
    matrices = np.ascontiguousarray(matrices, dtype=np.float64)
    frame = np.array(frame, dtype=np.float64, order="C", copy=True)
    require(matrices.ndim == 3 and matrices.shape[1] == matrices.shape[2] == frame.shape[0],
            "rmsprop_dynamics:kernels:WrongShape", "matrices (n,d,d) and frame (d,r) mismatch")
    logs = np.empty((matrices.shape[0], frame.shape[1]))
    qr_chain(matrices, frame, logs)
    return frame, logs
