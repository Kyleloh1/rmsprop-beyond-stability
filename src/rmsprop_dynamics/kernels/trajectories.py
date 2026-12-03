"""Long trajectories of P = G o G with windowed samples and QR Lyapunov rates.

These kernels fix the order of every operation and reproduce the orbit arrays behind the paper bit
for bit; they are FMA-free. State
(X1, X2, X3, W1, W2, W3); time counts P returns (two G steps) and rates are per P return. One G step
and its Jacobian at the pre-step state are, with b = (q g_i)/W'_i and c = (beta W_i)/W'_i,

    g_i = (A_i0 X_0 + A_i1 X_1) + A_i2 X_2,  W'_i = sqrt(((beta W_i) W_i) + ((q g_i) g_i)),
    den = W'_i + eps/h,  X'_i = X_i - g_i/den,
    J[i, j] = delta_ij - (1/den - (g_i b)/(den den)) A_ij,  J[i+3, j] = b A_ij,
    J[i, i+3] = (g_i c)/(den den),  J[i+3, i+3] = c.

For the rates Q <- J Q after each G step (sums from 0 over l = 0..5) and a two-pass modified
Gram-Schmidt QR follows each P return. Q is reset to the identity qr_warm + qr_measure returns before
each checkpoint, and log|r_jj| over the final qr_measure returns is averaged in ``qr_blocks`` blocks.
samples[job, c, s] is the state after P return end_c - window + (s+1) stride.
"""

from dataclasses import dataclass

import numpy as np

from ..constants import BETA, EPSILON, ONE_MINUS_BETA_RUNTIME
from ..errors import require
from ..results import ResultBase, freeze
from ._jit import jit, jit_parallel, prange


@jit
def step3(z, h, a, beta, q, eps, jac, want_jacobian):
    """Apply one G step to the (6,) state ``z`` in place; with ``want_jacobian`` also fill ``jac`` (6, 6) with DG(z).

    The Jacobian is that at the state before the step. Formulas are in the module docstring.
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
    """Orthonormalize the columns of ``v`` (d, r) in place by modified Gram-Schmidt; logs[j] = log r_jj.

    Each column is made orthogonal to the earlier ones twice, and r_jj is its norm before it is
    normalized. Zero growth is not floored, so it gives log(0) = -inf.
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
    """Replace ``frame`` (d, r) by ``jac`` times ``frame``, with sums in index order; ``work`` (d, r) is scratch."""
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
    """Multiply the orthonormal ``frame`` (d, r) by each of ``matrices`` (n, d, d) in turn, with a QR after each.

    logs[k, j] receives the log of the j-th diagonal entry of R after matrix k; ``frame`` ends as the
    last orthonormal frame.
    """
    n = matrices.shape[0]
    work = np.empty(frame.shape)
    for k in range(n):
        _left_multiply(matrices[k], frame, work)
        mgs_qr(frame, logs[k])


@jit
def _one_job(z, h, a, beta, q, eps, checkpoints, window, stride, qr_warm, qr_measure, qr_blocks,
             samples, ends, exps):
    """Run one orbit of P from ``z`` (6,), in place, and fill its samples, end states and block-mean rates.

    At each checkpoint c the arrays receive: samples[c] (window//stride, 6), every stride-th state of
    the last ``window`` returns; ends[c] (6,), the state at the checkpoint; exps[c] (qr_blocks, 6), the
    mean log r_jj per return of P in each block of the last qr_measure returns, for a frame set to the
    identity qr_warm + qr_measure returns before the checkpoint. ``exps`` must be zero on entry.
    """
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
    """Run ``_one_job`` for each row of ``starts`` (n, 6) in parallel, at learning rate hs[job].

    Entry ``job`` of each output array holds the results of that orbit.
    """
    for job in prange(starts.shape[0]):
        z = starts[job].copy()
        _one_job(z, hs[job], a, beta, q, eps, checkpoints, window, stride, qr_warm, qr_measure, qr_blocks,
                 samples[job], ends[job], exps[job])


@dataclass(frozen=True)
class TrajectoryWindowOptions:
    """Checkpoints, window and QR lengths (all in returns of P) and map constants of ``trajectory_windows``.

    Every script passes its own checkpoints and window; the default QR lengths are those of the basin screen of
    compute_circles_h1p0514, which does not pass them.
    """

    # increasing P-return counts at which windows end
    checkpoints: tuple = (50_000, 150_000, 300_000, 1_000_000, 2_000_000)
    window: int = 16384  # P returns per sampled window
    stride: int = 128  # keep every stride-th P return of the window
    qr_warm: int = 2048  # QR warm-up returns before the measured part
    qr_measure: int = 10_000  # P returns over which rates are averaged
    qr_blocks: int = 5  # number of equal blocks of the measured part
    beta: float = BETA
    one_minus_beta: float = ONE_MINUS_BETA_RUNTIME  # 1 - beta evaluated at run time
    epsilon: float = EPSILON

    def __post_init__(self):
        """Check the lengths: checkpoints must increase far enough apart that the windows and QR runs do not overlap."""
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
    """The sampled windows, end states and Lyapunov rates of the orbits run by ``trajectory_windows``."""


    starts: np.ndarray = None
    h: np.ndarray = None
    checkpoints: np.ndarray = None  # (nc,) P-return counts
    samples: np.ndarray = None  # (n, nc, window//stride, 6) sampled states
    ends: np.ndarray = None  # (n, nc, 6) state at each checkpoint
    ftle_blocks: np.ndarray = None  # (n, nc, qr_blocks, 6) block-mean log growth per P return, leading exponent first
    time_unit: str = "P return"


def trajectory_windows(starts, h, a, options=TrajectoryWindowOptions(), threads=0):
    """Run independent orbits of P from ``starts`` (n, 6) and return a ``TrajectoryWindowResult``.

    ``h`` is (n,) or a scalar. For each orbit and checkpoint the result holds sampled states, the end
    state and six Lyapunov rates per return of P (block means of log r_jj), as in the module docstring.
    ``threads`` = 0 keeps the numba default. Raises rmsprop_dynamics:kernels:NonFiniteTrajectory if a
    sample, end state or rate is not finite.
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
    """Return (frame, logs) of ``qr_chain``, applied to copies of the inputs.

    ``matrices`` is (n, d, d) and ``frame`` (d, r); the returned ``frame`` is the last orthonormal frame
    and ``logs`` (n, r) the logs of the diagonal entries of R after each matrix.
    """
    matrices = np.ascontiguousarray(matrices, dtype=np.float64)
    frame = np.array(frame, dtype=np.float64, order="C", copy=True)
    require(matrices.ndim == 3 and matrices.shape[1] == matrices.shape[2] == frame.shape[0],
            "rmsprop_dynamics:kernels:WrongShape", "matrices (n,d,d) and frame (d,r) mismatch")
    logs = np.empty((matrices.shape[0], frame.shape[1]))
    qr_chain(matrices, frame, logs)
    return frame, logs
