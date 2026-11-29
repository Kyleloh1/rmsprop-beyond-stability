"""Sequential learning-rate sweeps and the parity completion of sampled P-orbits.

The master sweep (epsilon outside, Figure 3) and the inside sweep (epsilon inside, Figure SM8, with
the Adam atlas constants) carry one state through increasing learning rates: the final state at h_i,
slightly perturbed, starts h_{i+1}. Time is per G step, state (X1, X2, X3, W1, W2, W3), and the
sweeps record X_1. Per row the master sweep sets X_j += jitter_ij and W_j = fmax(W_j, w_floor), then
repeats, with e = eps/h_i and each line for all j before the next,

    g_j = (A_j0 X_0 + A_j1 X_1) + A_j2 X_2,  W_j = sqrt((beta W_j) W_j + (q g_j) g_j),  X_j -= g_j/(W_j + e).

The inside sweep uses h_i = (h_max i)/(count-1), sets X_j += amp sin((i+1)(j+1)), and steps with
den_j = sqrt(W'_j W'_j + eps/(h_i h_i)) (+inf at h = 0) in place of W_j + e. The master sweep uses
the literal 0.02 for 1-beta and the inside sweep 1.0 - 0.98 evaluated at run time.

The kernels repeat the statements of the C++ programs and are FMA-free. The master sweep reproduces
its published array bit for bit. The inside-sweep program was built with clang's default
contraction, so only ``_inside_sweep_clang_contract`` (fp_contract='legacy_clang') reproduces that
array; the figure uses the FMA-free kernel.

The odd-parity completion of Figures 1, SM7 and SM9 applies G once to P-orbit samples of
``kernels.trajectories`` to get the states after an odd number of G steps. The published figures
formed A X there with NumPy ``einsum`` (Figure 1) or BLAS ``x @ A.T`` (Figures SM7, SM9), whose
roundings ``MATVEC_ORDERS`` names; they were identified with NumPy 2.1.2 on Accelerate (arm64), and
NumPy 2.5.1 on Accelerate rounds ``x @ A.T`` the same way.
"""

from dataclasses import dataclass

import numpy as np

from ..constants import BETA, EPSILON, ONE_MINUS_BETA_LITERAL, ONE_MINUS_BETA_RUNTIME
from ..errors import require
from ..results import ARITHMETIC_BINARY64, ResultBase, freeze
from ._jit import jit, llvm_fma

# Roundings of g_i = sum_j A_ij X_j. 'left_to_right' is (A_i0 X_0 + A_i1 X_1) + A_i2 X_2, FMA-free.
# 'einsum_neon' is fma(A_i2, X_2, A_i0 X_0) + A_i1 X_1, NumPy 2.1 einsum 'ij,nkj->nki' on arm64, whose
# two NEON lanes hold terms {0, 2} and {1}. 'blas_fma_chain' is fma(A_i2, X_2, fma(A_i1, X_1, A_i0 X_0)),
# Accelerate dgemm for x (m, 3) @ A.T with m >= 2.
MATVEC_ORDERS = ("left_to_right", "einsum_neon", "blas_fma_chain")


@jit
def _matvec_plain(a, x, out):
    """out[r, i] = (a[i, 0] x[r, 0] + a[i, 1] x[r, 1]) + a[i, 2] x[r, 2], FMA-free."""
    for r in range(x.shape[0]):
        for i in range(3):
            out[r, i] = a[i, 0] * x[r, 0] + a[i, 1] * x[r, 1] + a[i, 2] * x[r, 2]


@jit
def _matvec_fused(a, x, order, out):
    """Fused orders 1 = 'einsum_neon' and 2 = 'blas_fma_chain' of ``MATVEC_ORDERS``."""
    for r in range(x.shape[0]):
        for i in range(3):
            if order == 1:
                out[r, i] = llvm_fma(a[i, 2], x[r, 2], a[i, 0] * x[r, 0]) + a[i, 1] * x[r, 1]
            else:
                out[r, i] = llvm_fma(a[i, 2], x[r, 2], llvm_fma(a[i, 1], x[r, 1], a[i, 0] * x[r, 0]))


def matvec_rows(a, x, order="left_to_right"):
    """(m, 3) rows g = A x[r] for the (m, 3) rows of ``x``, rounded as stated by ``order`` (one of MATVEC_ORDERS)."""
    require(order in MATVEC_ORDERS, "rmsprop_dynamics:sweeps:BadMatvecOrder", f"order={order!r}")
    a = np.ascontiguousarray(a, dtype=np.float64)
    x = np.ascontiguousarray(x, dtype=np.float64)
    require(a.shape == (3, 3) and x.ndim == 2 and x.shape[1] == 3, "rmsprop_dynamics:sweeps:WrongShape",
            f"a {a.shape} must be (3,3) and x {x.shape} must be (m,3)")
    out = np.empty_like(x)
    if order == "left_to_right":
        _matvec_plain(a, x, out)
    else:
        _matvec_fused(a, x, MATVEC_ORDERS.index(order), out)
    return out


# Master sweep.


@jit
def _master_sweep(a, table, x, w, burn, record, beta, q, eps, w_floor, out):
    """Kernel of ``master_sweep``; carries ``x`` and ``w`` in place and writes out[i, k] = X_1 after step burn+k.

    Returns -1, or the first row after which the state is not finite (where the published sweep stopped).
    """
    n = table.shape[0]
    for i in range(n):
        for j in range(3):
            x[j] += table[i, 1 + j]
            if not (w[j] >= w_floor):  # std::fmax(w, floor), including fmax(NaN, floor) = floor
                w[j] = w_floor
        e = eps / table[i, 0]
        for k in range(burn + record):
            g0 = a[0, 0] * x[0] + a[0, 1] * x[1] + a[0, 2] * x[2]
            g1 = a[1, 0] * x[0] + a[1, 1] * x[1] + a[1, 2] * x[2]
            g2 = a[2, 0] * x[0] + a[2, 1] * x[1] + a[2, 2] * x[2]
            w[0] = np.sqrt(beta * w[0] * w[0] + q * g0 * g0)
            w[1] = np.sqrt(beta * w[1] * w[1] + q * g1 * g1)
            w[2] = np.sqrt(beta * w[2] * w[2] + q * g2 * g2)
            x[0] -= g0 / (w[0] + e)
            x[1] -= g1 / (w[1] + e)
            x[2] -= g2 / (w[2] + e)
            if k >= burn:
                out[i, k - burn] = x[0]
        if not (np.isfinite(x[0]) and np.isfinite(x[1]) and np.isfinite(x[2])):
            return i
    return -1


@dataclass(frozen=True)
class MasterSweepOptions:
    """Options of ``master_sweep``; the defaults are those of the published master sweep."""

    burn: int = 50_000  # discarded G steps per learning rate
    record: int = 150  # recorded G steps per learning rate
    start_x: tuple = (1e-8, 1e-8, 1e-8)  # initial state before row 0
    start_w: tuple = (1e-8, 1e-8, 1e-8)
    w_floor: float = 1e-8  # W_j <- fmax(W_j, w_floor) before each row
    beta: float = BETA
    one_minus_beta: float = ONE_MINUS_BETA_LITERAL  # the literal 0.02, as in the published sweep
    epsilon: float = EPSILON

    def __post_init__(self):
        require(self.burn >= 0 and self.record >= 1, "rmsprop_dynamics:sweeps:BadSteps",
                f"burn={self.burn}, record={self.record}")
        require(len(self.start_x) == 3 and len(self.start_w) == 3, "rmsprop_dynamics:sweeps:WrongShape",
                "start_x and start_w must have length 3")
        require(self.w_floor >= 0 and self.epsilon > 0, "rmsprop_dynamics:sweeps:BadConstant",
                f"w_floor={self.w_floor}, epsilon={self.epsilon}")


@dataclass(frozen=True)
class SweepResult(ResultBase):
    """Output of ``master_sweep`` and ``inside_sweep``."""

    h: np.ndarray = None  # (n,) learning rates in sweep order
    x1: np.ndarray = None  # (n, record) recorded X_1 values, row i at h[i]
    final_state: np.ndarray = None  # (6,) state after the last row
    time_unit: str = "G step"
    placement: str = "outside"  # 'outside' or 'inside'

    def legacy_bytes(self):
        """Bytes in the layout of the published output files, little-endian float64.

        Outside: the X_1 values row-major in (h index, step). Inside: pairs (h, X_1) per recorded step.
        """
        if self.placement == "outside":
            return np.ascontiguousarray(self.x1, dtype="<f8").tobytes()
        pairs = np.empty(self.x1.shape + (2,), dtype="<f8")
        pairs[..., 0] = self.h[:, None]
        pairs[..., 1] = self.x1
        return pairs.tobytes()


def master_sweep_input_table(h, seed=20260928, amplitude=1e-8):
    """Rebuild the (n, 4) master-sweep input table (h, jitter_1, jitter_2, jitter_3).

    jitter = amplitude (U - 0.5) with U = np.random.default_rng(seed).random((n, 3)); with the frozen
    grid ``h`` the table's '<f8' bytes are the published input file.
    """
    h = np.asarray(h, dtype=np.float64)
    require(h.ndim == 1 and h.size >= 1, "rmsprop_dynamics:sweeps:WrongShape", "h must be a non-empty vector")
    jitter = amplitude * (np.random.default_rng(seed).random((h.size, 3)) - .5)
    return np.column_stack([h, jitter])


def master_sweep(table, a, options=MasterSweepOptions()):
    """Carry one epsilon-outside state through the rows (h, jitter_1, jitter_2, jitter_3) of ``table``.

    The sweep is sequential, so a prefix of the table gives a prefix of the output. Raises
    rmsprop_dynamics:sweeps:NonFiniteSweep where the published sweep stopped with exit status 6.
    """
    table = np.ascontiguousarray(table, dtype=np.float64)
    a = np.ascontiguousarray(a, dtype=np.float64)
    require(table.ndim == 2 and table.shape[1] == 4, "rmsprop_dynamics:sweeps:WrongShape", "table must be (n,4)")
    require(a.shape == (3, 3), "rmsprop_dynamics:sweeps:WrongShape", "a must be 3x3")
    require(np.all(table[:, 0] > 0), "rmsprop_dynamics:sweeps:BadRate", "every h must be positive")
    x = np.array(options.start_x, dtype=np.float64)
    w = np.array(options.start_w, dtype=np.float64)
    out = np.empty((table.shape[0], options.record))
    failed = _master_sweep(a, table, x, w, options.burn, options.record, options.beta,
                           options.one_minus_beta, options.epsilon, options.w_floor, out)
    require(failed < 0, "rmsprop_dynamics:sweeps:NonFiniteSweep", f"state not finite after row {failed}")
    return SweepResult(schema="rmsprop-master-sweep-v1", h=freeze(table[:, 0]), x1=freeze(out),
                       final_state=freeze(np.concatenate([x, w])), placement="outside",
                       map_convention=("G(X,W): g=A X, W'=sqrt(beta W*W+(1-beta) g*g), X'=X-g/(W'+eps/h); "
                                       "1-beta = literal 0.02; one state carried across h"))


# Epsilon-inside sweep.


@jit
def _inside_sweep(a, start, stop, count, h_max, x, w, jitter_amplitude, burn, record, beta, q, eps,
                  out_h, out_x):
    """Kernel of ``inside_sweep`` for rows start..stop-1: out_h[i-start] = h_i, out_x[i-start, k] = X_1 after step burn+k."""
    divisor = float(count - 1)
    g = np.empty(3)
    xn = np.empty(3)
    wn = np.empty(3)
    for i in range(start, stop):
        h = h_max * float(i) / divisor
        for j in range(3):
            x[j] += jitter_amplitude * np.sin(float(i + 1) * float(j + 1))
        out_h[i - start] = h
        for k in range(burn + record):
            for j in range(3):
                g[j] = a[j, 0] * x[0] + a[j, 1] * x[1] + a[j, 2] * x[2]
            for j in range(3):
                wn[j] = np.sqrt(beta * w[j] * w[j] + q * g[j] * g[j])
                if h == 0.0:
                    den = np.inf
                else:
                    den = np.sqrt(wn[j] * wn[j] + eps / (h * h))
                xn[j] = x[j] - g[j] / den
            for j in range(3):
                x[j] = xn[j]
                w[j] = wn[j]
            if k >= burn:
                out_x[i - start, k - burn] = x[0]


@jit
def _inside_sweep_clang_contract(a, start, stop, count, h_max, x, w, jitter_amplitude, burn, record, beta, q,
                                 eps, out_h, out_x):
    """``_inside_sweep`` with the fused multiply-adds of the legacy clang build.

    Clang fuses a*b + c within one C++ expression, taking the left product when both operands of + are
    products. Here that fuses X_j + amp sin(...) as fma(amp, sin(...), X_j),
    g_j as fma(A_j2, X_2, fma(A_j0, X_0, A_j1 X_1)), b2 W W + (1-b2) g g as fma(b2 W, W, ((1-b2) g) g)
    and W' W' + eps/(h h) as fma(W', W', eps/(h h)).
    """
    divisor = float(count - 1)
    g = np.empty(3)
    xn = np.empty(3)
    wn = np.empty(3)
    for i in range(start, stop):
        h = h_max * float(i) / divisor
        for j in range(3):
            x[j] = llvm_fma(jitter_amplitude, np.sin(float(i + 1) * float(j + 1)), x[j])
        out_h[i - start] = h
        for k in range(burn + record):
            for j in range(3):
                g[j] = llvm_fma(a[j, 2], x[2], llvm_fma(a[j, 0], x[0], a[j, 1] * x[1]))
            for j in range(3):
                wn[j] = np.sqrt(llvm_fma(beta * w[j], w[j], q * g[j] * g[j]))
                if h == 0.0:
                    den = np.inf
                else:
                    den = np.sqrt(llvm_fma(wn[j], wn[j], eps / (h * h)))
                xn[j] = x[j] - g[j] / den
            for j in range(3):
                x[j] = xn[j]
                w[j] = wn[j]
            if k >= burn:
                out_x[i - start, k - burn] = x[0]


FP_CONTRACT_MODES = ("off", "legacy_clang")


@dataclass(frozen=True)
class InsideSweepOptions:
    """Options of ``inside_sweep``; the defaults are those of the published inside sweep."""

    count: int = 9999  # grid size of h_i = (h_max i)/(count-1)
    h_max: float = 0.006
    stop: object = None  # compute only rows 0..stop-1; None means all
    burn: int = 50_000  # discarded G steps per learning rate
    record: int = 150  # recorded G steps per learning rate
    jitter_amplitude: float = 1e-8  # X_j += amp sin((i+1)(j+1)) before row i
    start_x: tuple = (1e-8, 1e-8, 1e-8)
    start_w: tuple = (1e-8, 1e-8, 1e-8)
    beta: float = BETA
    one_minus_beta: float = ONE_MINUS_BETA_RUNTIME  # 1.0 - 0.98 evaluated at run time, as in the published sweep
    epsilon: float = EPSILON
    fp_contract: str = "off"  # 'off' (FMA-free) or 'legacy_clang' (reproduces the published array)

    def __post_init__(self):
        require(self.fp_contract in FP_CONTRACT_MODES, "rmsprop_dynamics:sweeps:BadContract",
                f"fp_contract={self.fp_contract!r}")
        require(self.count >= 2 and self.h_max > 0, "rmsprop_dynamics:sweeps:BadGrid",
                f"count={self.count}, h_max={self.h_max}")
        require(self.stop is None or 1 <= int(self.stop) <= self.count, "rmsprop_dynamics:sweeps:BadStop",
                f"stop={self.stop}")
        require(self.burn >= 0 and self.record >= 1, "rmsprop_dynamics:sweeps:BadSteps",
                f"burn={self.burn}, record={self.record}")
        require(len(self.start_x) == 3 and len(self.start_w) == 3, "rmsprop_dynamics:sweeps:WrongShape",
                "start_x and start_w must have length 3")


def inside_sweep(a, options=InsideSweepOptions()):
    """Carry one epsilon-inside state through h_i = (h_max i)/(count-1).

    At h = 0 the denominator is +inf, so X stays put while W relaxes. There is no finiteness check,
    as in the published sweep.
    """
    a = np.ascontiguousarray(a, dtype=np.float64)
    require(a.shape == (3, 3), "rmsprop_dynamics:sweeps:WrongShape", "a must be 3x3")
    stop = options.count if options.stop is None else int(options.stop)
    x = np.array(options.start_x, dtype=np.float64)
    w = np.array(options.start_w, dtype=np.float64)
    out_h = np.empty(stop)
    out_x = np.empty((stop, options.record))
    kernel = _inside_sweep if options.fp_contract == "off" else _inside_sweep_clang_contract
    kernel(a, 0, stop, options.count, options.h_max, x, w, options.jitter_amplitude, options.burn,
           options.record, options.beta, options.one_minus_beta, options.epsilon, out_h, out_x)
    return SweepResult(schema="rmsprop-inside-sweep-v1", h=freeze(out_h), x1=freeze(out_x),
                       final_state=freeze(np.concatenate([x, w])), placement="inside",
                       arithmetic=(ARITHMETIC_BINARY64 if options.fp_contract == "off" else
                                   "IEEE binary64, round to nearest; fused multiply-adds of the legacy clang "
                                   "build (-ffp-contract=on)"),
                       map_convention=("G_I(X,W): g=A X, W'=sqrt(beta W*W+(1-beta) g*g), "
                                       "X'=X-g/sqrt(W'*W'+eps/h^2); one state carried across h"))


# Parity completion of P-sampled orbits (Figures 1, SM7, SM9).


@jit
def _odd_parity_plain(states, h, a, beta, q, eps, out):
    """out = G(states) for (m, 6) states, epsilon outside, FMA-free."""
    c = eps / h
    for r in range(states.shape[0]):
        for i in range(3):
            g = a[i, 0] * states[r, 0] + a[i, 1] * states[r, 1] + a[i, 2] * states[r, 2]
            wi = states[r, 3 + i]
            wn = np.sqrt(beta * wi * wi + q * g * g)
            out[r, i] = states[r, i] - g / (wn + c)
            out[r, 3 + i] = wn


@jit
def _odd_parity_fused(states, h, a, beta, q, eps, order, out):
    """``_odd_parity_plain`` with g in a fused order (1 einsum_neon, 2 blas_fma_chain)."""
    c = eps / h
    for r in range(states.shape[0]):
        for i in range(3):
            if order == 1:
                g = llvm_fma(a[i, 2], states[r, 2], a[i, 0] * states[r, 0]) + a[i, 1] * states[r, 1]
            else:
                g = llvm_fma(a[i, 2], states[r, 2], llvm_fma(a[i, 1], states[r, 1], a[i, 0] * states[r, 0]))
            wi = states[r, 3 + i]
            wn = np.sqrt(beta * wi * wi + q * g * g)
            out[r, i] = states[r, i] - g / (wn + c)
            out[r, 3 + i] = wn


def odd_parity_states(even, h, a, beta=BETA, one_minus_beta=ONE_MINUS_BETA_LITERAL, epsilon=EPSILON,
                      matvec_order="left_to_right"):
    """Apply G once to P-orbit samples ``even`` (m, 6) or (n, m, 6) to get the other parity class.

    ``h`` is a float for (m, 6) input and (n,) otherwise. G is W' = sqrt((beta W) W + (q g) g),
    X' = X - g/(W' + eps/h) with g = A X summed in ``matvec_order``; the published figures used
    'einsum_neon' (Figure 1) and 'blas_fma_chain' (Figures SM7, SM9). The defaults use the literal 0.02
    for 1-beta, as the published reconstructions did, while the trajectory kernel that made ``even``
    uses 1.0 - 0.98, 5 ulp larger, so the interleaved sequence is not exactly one orbit of one map.
    """
    require(matvec_order in MATVEC_ORDERS, "rmsprop_dynamics:sweeps:BadMatvecOrder", f"order={matvec_order!r}")
    even = np.asarray(even, dtype=np.float64)
    a = np.ascontiguousarray(a, dtype=np.float64)
    require(a.shape == (3, 3) and even.shape[-1] == 6 and even.ndim in (2, 3), "rmsprop_dynamics:sweeps:WrongShape",
            f"even {even.shape} must be (m,6) or (n,m,6); a must be 3x3")
    batch = even if even.ndim == 3 else even[None]
    hs = np.broadcast_to(np.asarray(h, dtype=np.float64), (batch.shape[0],))
    out = np.empty_like(batch)
    order = MATVEC_ORDERS.index(matvec_order)
    for n in range(batch.shape[0]):
        states = np.ascontiguousarray(batch[n])
        require(float(hs[n]) > 0, "rmsprop_dynamics:sweeps:BadRate", f"h={hs[n]}")
        if order == 0:
            _odd_parity_plain(states, float(hs[n]), a, beta, one_minus_beta, epsilon, out[n])
        else:
            _odd_parity_fused(states, float(hs[n]), a, beta, one_minus_beta, epsilon, order, out[n])
    return out if even.ndim == 3 else out[0]


def interleave_parities(even, odd):
    """(2m, c) array with ``even`` in rows 0, 2, 4, ... and ``odd`` in rows 1, 3, 5, ..."""
    even = np.asarray(even)
    odd = np.asarray(odd)
    require(even.shape == odd.shape and even.ndim == 2, "rmsprop_dynamics:sweeps:WrongShape",
            f"even {even.shape} and odd {odd.shape} must be equal (m,c)")
    pair = np.empty((2 * even.shape[0], even.shape[1]), dtype=np.result_type(even, odd))
    pair[0::2] = even
    pair[1::2] = odd
    return pair


# Statistics of sweep clouds.


def centered_radius(y, quantile=0.95):
    """Quantile of the distances |y_k - mean(y)| of the (m, c) samples ``y`` (the radius of the published figures)."""
    y = np.asarray(y, dtype=np.float64)
    require(y.ndim == 2 and y.shape[0] >= 1, "rmsprop_dynamics:sweeps:WrongShape", f"y must be (m, c), got {y.shape}")
    require(0.0 < quantile < 1.0, "rmsprop_dynamics:sweeps:BadQuantile", f"quantile={quantile}")
    z = y - y.mean(axis=0)
    return float(np.quantile(np.linalg.norm(z, axis=1), quantile))
