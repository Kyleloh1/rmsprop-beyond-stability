"""Sequential learning-rate sweeps and the parity completion of sampled P-orbits.

numba ports of two legacy C++ programs in
RMSProp-Dynamics/investigations/symmetric_routes_to_chaos_2026-09-27/code/:

* ``asym_master_sweep.cpp``  epsilon-outside sweep of Figure 3 (upper cloud);
* ``asym_inside_sweep.cpp``  epsilon-inside sweep of supplementary Figure SM8
  (it ``#include``s ``asym_adam_atlas.cpp`` for A, b2 = .98 and eps = 1e-7).

Both carry ONE state through an increasing sequence of learning rates: the
final state at h_i (plus a small perturbation) is the initial state at
h_{i+1}. The kernels below repeat the C++ statements in the same order, with
the same constants, so that each binary64 operation is the same. They are
compiled without FMA contraction (``kernels._jit``); the master sweep then
reproduces the legacy A_sym_master_sweep_x1.bin bit for bit. The legacy
``asym_inside_sweep`` binary was compiled WITH clang's default contraction,
so the FMA-free port differs from A_sym_inside_sweep.bin (the Figure SM8
workflow decides statistically); a separate kernel with the four fused
multiply-adds clang emitted (``fp_contract='legacy_clang'``) reproduces that
file bit for bit and serves only as a diagnostic tier.

The module also holds the "odd parity" completion used by Figures 1, SM7 and
SM9: the P-orbit samples of ``kernels.trajectories`` are states after an even
number of G steps; applying G once more gives the odd-parity states. The
legacy scripts evaluated A X there with NumPy ``einsum`` (Figure 1) or the
BLAS product ``x @ A.T`` (Figures SM7, SM9), whose roundings differ from a
left-to-right sum; ``MATVEC_ORDERS`` names each rounding explicitly.

Equations
---------
Master sweep (epsilon outside), per learning rate h_i (row i of the input table):

    X_j <- X_j + jitter_ij ;  W_j <- fmax(W_j, w_floor)         (j = 0,1,2)
    e = eps / h_i
    repeat burn + record times:
        g_j = (A_j0 X_0 + A_j1 X_1) + A_j2 X_2                  (all j first)
        W_j = sqrt( (beta W_j) W_j + (q g_j) g_j )              (all j)
        X_j = X_j - g_j / (W_j + e)                             (all j)
        after the first ``burn`` steps record X_0

Inside sweep (epsilon inside), h_i = (h_max i)/(count-1), i = 0..count-1:

    X_j <- X_j + amp sin( (i+1)(j+1) )
    repeat burn + record times:
        g_j  = (A_j0 X_0 + A_j1 X_1) + A_j2 X_2
        W'_j = sqrt( (beta W_j) W_j + (q g_j) g_j )
        den  = +inf if h_i == 0 else sqrt( W'_j W'_j + eps/(h_i h_i) )
        X'_j = X_j - g_j/den ;  (X, W) <- (X', W')
        after the first ``burn`` steps record (h_i, X_0)

Odd parity completion: (X', W') = G(X, W) with W' = sqrt((beta W) W + (q g) g),
X' = X - g/(W' + eps/h), and g = A X summed in the order ``matvec_order``.

Conventions
-----------
* Time unit: one G step. The sweeps record X_1 (paper indexing; X_0 above).
* State order (X1, X2, X3, W1, W2, W3). Code name F = paper name G.
* The master sweep uses the LITERAL 0.02 for 1-beta (``ONE_MINUS_BETA_LITERAL``);
  the inside sweep uses (1-b2) = 1.0-0.98 (``ONE_MINUS_BETA_RUNTIME``).

Arithmetic
----------
binary64, round to nearest. The reference kernels (``_master_sweep``,
``_inside_sweep``, ``_matvec_plain``, ``_odd_parity_plain``) contain no FMA
(checked on the compiled assembly by the tests); libm sqrt and sin.

Opt-in legacy arithmetic: ``_inside_sweep_clang_contract``,
``_matvec_fused`` and ``_odd_parity_fused`` call ``kernels._jit.llvm_fma``
(one correctly rounded fused multiply-add per fused term) to reproduce a
legacy rounding, and are used only when an option selects them
(``fp_contract='legacy_clang'``, ``matvec_order`` / ``odd_matvec_order`` in
{'einsum_neon', 'blas_fma_chain'}). The rounding identifications were made
on the pinned environment (NumPy 2.1.2 linked to Accelerate, arm64); the
interpreter that drew Figures SM7 to SM9 (/opt/anaconda3, NumPy 2.5.1) also
links Accelerate and rounds ``x @ A.T`` the same way.

Contents
--------
master_sweep_input_table, MasterSweepOptions, master_sweep     Figure 3 sweep
InsideSweepOptions, inside_sweep (FP_CONTRACT_MODES)            Figure SM8 sweep
SweepResult                                                     result of both sweeps
MATVEC_ORDERS, matvec_rows, fma                                 explicit roundings of A X
odd_parity_states, interleave_parities                          parity completion
binned_quantiles, compare_envelopes, centered_radius            statistics of orbit clouds

Not claimed
-----------
Floating-point orbit samples only; no interval enclosure, no statement about
attractors, bifurcations or chaos.

Legacy source
-------------
RMSProp-Dynamics/investigations/symmetric_routes_to_chaos_2026-09-27/code/:
asym_master_sweep.cpp (main), asym_inside_sweep.cpp (main, with A, b2, eps
from asym_adam_atlas.cpp), plot_asym_high_h_scaling.py (odd parity with
np.einsum; ``radius``) and plot_asym_supplement_nonadam.py (high_h and
chaos_gallery: odd parity with x @ A.T).
"""

from dataclasses import dataclass

import numpy as np

from ..constants import BETA, EPSILON, ONE_MINUS_BETA_LITERAL, ONE_MINUS_BETA_RUNTIME
from ..errors import require
from ..results import ARITHMETIC_BINARY64, ResultBase, freeze
from ._jit import jit, llvm_fma

# ---------------------------------------------------------------------------
# Fused multiply-add (only for reproducing legacy einsum / BLAS / clang roundings)
# ---------------------------------------------------------------------------


@jit
def fma(a, b, c):
    """Correctly rounded fused multiply-add, callable from Python (for tests).

    Inputs
    ------
    a, b, c : float (binary64)

    Outputs
    -------
    float equal to a*b + c rounded once (``kernels._jit.llvm_fma``).
    """
    return llvm_fma(a, b, c)


# Summation orders for g_i = sum_j A_ij X_j (d = 3):
#   'left_to_right'  (A_i0 X_0 + A_i1 X_1) + A_i2 X_2                      no FMA
#   'einsum_neon'    fma(A_i2, X_2, A_i0 X_0) + A_i1 X_1   NumPy 2.1 einsum
#                    'ij,nkj->nki' (optimize=False) on arm64: two-lane NEON
#                    accumulator, lane 0 = {0,2}, lane 1 = {1}, then lane sum
#   'blas_fma_chain' fma(A_i2, X_2, fma(A_i1, X_1, A_i0 X_0))   Apple Accelerate
#                    dgemm for x (m,3) @ A.T (m >= 2) as used by NumPy 2.1 here
MATVEC_ORDERS = ("left_to_right", "einsum_neon", "blas_fma_chain")


@jit
def _matvec_plain(a, x, out):
    """out[r,i] = (a[i,0] x[r,0] + a[i,1] x[r,1]) + a[i,2] x[r,2]  (no FMA)."""
    for r in range(x.shape[0]):
        for i in range(3):
            out[r, i] = a[i, 0] * x[r, 0] + a[i, 1] * x[r, 1] + a[i, 2] * x[r, 2]


@jit
def _matvec_fused(a, x, order, out):
    """Fused orders: 1 = 'einsum_neon', 2 = 'blas_fma_chain' (see MATVEC_ORDERS)."""
    for r in range(x.shape[0]):
        for i in range(3):
            if order == 1:
                out[r, i] = llvm_fma(a[i, 2], x[r, 2], a[i, 0] * x[r, 0]) + a[i, 1] * x[r, 1]
            else:
                out[r, i] = llvm_fma(a[i, 2], x[r, 2], llvm_fma(a[i, 1], x[r, 1], a[i, 0] * x[r, 0]))


def matvec_rows(a, x, order="left_to_right"):
    """Return g = A x for every row of ``x`` with an explicit summation order.

    Inputs
    ------
    a     : (3,3) float64
    x     : (m,3) float64 rows X
    order : one of MATVEC_ORDERS (module comment above ``MATVEC_ORDERS``)

    Outputs
    -------
    (m,3) float64, row r = A x[r] rounded as stated by ``order``.

    Legacy source
    -------------
    'einsum_neon' = plot_asym_high_h_scaling.py (np.einsum); 'blas_fma_chain' =
    plot_asym_supplement_nonadam.py and run_comparison.run_batch (x @ A.T).
    Both identifications were made on the pinned environment (NumPy 2.1.2,
    Accelerate, arm64) and are tested against exact rational FMA.
    """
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


# ---------------------------------------------------------------------------
# Master sweep (asym_master_sweep.cpp)
# ---------------------------------------------------------------------------


@jit
def _master_sweep(a, table, x, w, burn, record, beta, q, eps, w_floor, out):
    """Kernel of ``master_sweep``; statement order of asym_master_sweep.cpp main().

    ``x``, ``w`` (length 3) are carried and modified in place; ``out[i, k]`` is
    X_1 after step burn+k at row i. Returns -1, or the first row after which
    the state is not finite (the C++ program exits with status 6 there).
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
    """Options of ``master_sweep`` (defaults = asym_master_sweep.cpp).

    Fields
    ------
    burn            discarded G steps per learning rate (50,000)
    record          recorded G steps per learning rate (150)
    start_x, start_w initial state before row 0 (1e-8 in every coordinate)
    w_floor         W_j <- fmax(W_j, w_floor) before each row (1e-8)
    beta            0.98
    one_minus_beta  the literal 0.02 (``ONE_MINUS_BETA_LITERAL``), as in the C++ source
    epsilon         1e-7; the step uses e = epsilon / h
    """

    burn: int = 50_000
    record: int = 150
    start_x: tuple = (1e-8, 1e-8, 1e-8)
    start_w: tuple = (1e-8, 1e-8, 1e-8)
    w_floor: float = 1e-8
    beta: float = BETA
    one_minus_beta: float = ONE_MINUS_BETA_LITERAL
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
    """Output of ``master_sweep`` and ``inside_sweep``.

    Fields (besides ResultBase)
    ------
    h            (n,) learning rates, in sweep order
    x1           (n, record) recorded X_1 values (row i = learning rate h[i])
    final_state  (6,) state (X1,X2,X3,W1,W2,W3) after the last row
    time_unit    'G step'
    placement    'outside' or 'inside'
    """

    h: np.ndarray = None
    x1: np.ndarray = None
    final_state: np.ndarray = None
    time_unit: str = "G step"
    placement: str = "outside"

    def legacy_bytes(self):
        """Bytes in the legacy output layout.

        outside: X_1 values, row-major (h index, step), little-endian float64
                 (layout of A_sym_master_sweep_x1.bin);
        inside : pairs (h, X_1) per recorded step (layout of A_sym_inside_sweep.bin).
        """
        if self.placement == "outside":
            return np.ascontiguousarray(self.x1, dtype="<f8").tobytes()
        pairs = np.empty(self.x1.shape + (2,), dtype="<f8")
        pairs[..., 0] = self.h[:, None]
        pairs[..., 1] = self.x1
        return pairs.tobytes()


def master_sweep_input_table(h, seed=20260928, amplitude=1e-8):
    """Rebuild the legacy master-sweep input table (h, jitter_1, jitter_2, jitter_3).

    Equations
    ---------
        jitter = amplitude * (U - 0.5),   U = np.random.default_rng(seed).random((n, 3))

    Inputs
    ------
    h         : (n,) float64 learning rates (the frozen grid master_sweep_h.npy)
    seed      : NumPy PCG64 seed (20260928)
    amplitude : jitter amplitude (1e-8)

    Outputs
    -------
    (n, 4) float64 table; ``table.astype('<f8').tobytes()`` is the legacy
    A_sym_master_sweep_input.bin (verified by SHA-256 in the Figure 3 workflow).

    Legacy source
    -------------
    The generator of A_sym_master_sweep_input.bin was not saved; this
    reconstruction reproduces its bytes exactly.
    """
    h = np.asarray(h, dtype=np.float64)
    require(h.ndim == 1 and h.size >= 1, "rmsprop_dynamics:sweeps:WrongShape", "h must be a non-empty vector")
    jitter = amplitude * (np.random.default_rng(seed).random((h.size, 3)) - .5)
    return np.column_stack([h, jitter])


def master_sweep(table, a, options=MasterSweepOptions()):
    """Carry one epsilon-outside state through the rows of ``table``.

    Equations
    ---------
    Module docstring, "Master sweep".

    Inputs
    ------
    table   : (n,4) float64 rows (h, jitter_1, jitter_2, jitter_3), h > 0,
              e.g. ``master_sweep_input_table(h)`` or a prefix of it
    a       : (3,3) float64 Hessian (A_sym)
    options : MasterSweepOptions

    Outputs
    -------
    SweepResult (schema 'rmsprop-master-sweep-v1', placement 'outside');
    raises rmsprop_dynamics:sweeps:NonFiniteSweep where the C++ program exits 6.

    Conventions
    -----------
    Rows are processed in the given order; a prefix of the table gives a
    prefix of the full output (the sweep is sequential).

    Arithmetic
    ----------
    binary64, no FMA, same statement order as the C++ loop (W updated for all
    three coordinates before X).

    Not claimed
    -----------
    Floating-point orbit samples only.

    Legacy source
    -------------
    investigations/symmetric_routes_to_chaos_2026-09-27/code/asym_master_sweep.cpp
    (progress messages on stderr are omitted).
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


# ---------------------------------------------------------------------------
# Epsilon-inside sweep (asym_inside_sweep.cpp)
# ---------------------------------------------------------------------------


@jit
def _inside_sweep(a, start, stop, count, h_max, x, w, jitter_amplitude, burn, record, beta, q, eps,
                  out_h, out_x):
    """Kernel of ``inside_sweep``; statement order of asym_inside_sweep.cpp main().

    Rows ``start..stop-1`` of the grid h_i = (h_max i)/(count-1) are computed;
    ``out_h[i-start]`` = h_i and ``out_x[i-start, k]`` = X_1 after step burn+k.
    """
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

    Apple clang with its default ``-ffp-contract=on`` fuses ``a*b + c`` within
    one C++ expression, choosing the LEFT multiplication operand when both
    operands of ``+`` are products (clang ``tryEmitFMulAdd``). Applied to the
    statements of asym_inside_sweep.cpp this gives

        X_j += amp sin(...)                  ->  fma(amp, sin(...), X_j)
        g_j = A_j0 X_0 + A_j1 X_1 + A_j2 X_2 ->  fma(A_j2, X_2, fma(A_j0, X_0, A_j1 X_1))
        b2 W W + (1-b2) g g                  ->  fma(b2 W, W, ((1-b2) g) g)
        W' W' + eps/(h h)                    ->  fma(W', W', eps/(h h))

    Used only to reproduce the legacy A_sym_inside_sweep.bin bit for bit (a
    diagnostic tier of the Figure SM8 workflow); the figure uses the FMA-free
    ``_inside_sweep``. (The jitter fusion does not change any stored value of
    the default sweep; it is kept because clang emits it.)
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
    """Options of ``inside_sweep`` (defaults = asym_inside_sweep.cpp).

    Fields
    ------
    count            grid size; h_i = (h_max i)/(count-1), i = 0..count-1 (9999)
    h_max            largest learning rate (0.006)
    stop             compute only rows 0..stop-1 (None = all; a prefix of the full sweep)
    burn, record     G steps discarded / recorded per learning rate (50,000 / 150)
    jitter_amplitude perturbation X_j += amp sin((i+1)(j+1)) before row i (1e-8)
    start_x, start_w initial state (1e-8 in every coordinate)
    beta             b2 = 0.98
    one_minus_beta   (1-b2) = 1.0-0.98 (``ONE_MINUS_BETA_RUNTIME``), as in the C++ source
    epsilon          1e-7 (den = sqrt(W'^2 + eps/h^2))
    fp_contract      'off' (default; no FMA, the repository convention) or
                     'legacy_clang' (the fused multiply-adds of the legacy clang
                     build; see ``_inside_sweep_clang_contract``)
    """

    count: int = 9999
    h_max: float = 0.006
    stop: object = None
    burn: int = 50_000
    record: int = 150
    jitter_amplitude: float = 1e-8
    start_x: tuple = (1e-8, 1e-8, 1e-8)
    start_w: tuple = (1e-8, 1e-8, 1e-8)
    beta: float = BETA
    one_minus_beta: float = ONE_MINUS_BETA_RUNTIME
    epsilon: float = EPSILON
    fp_contract: str = "off"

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

    Equations
    ---------
    Module docstring, "Inside sweep". At h = 0 the denominator is +inf, so X
    does not move (g/inf = 0) while W relaxes.

    Inputs
    ------
    a       : (3,3) float64 Hessian (A_sym)
    options : InsideSweepOptions

    Outputs
    -------
    SweepResult (schema 'rmsprop-inside-sweep-v1', placement 'inside').
    No finiteness gate (the C++ program has none); the workflow checks.

    Arithmetic
    ----------
    fp_contract='off': binary64, no FMA, libm sqrt and sin; statement order of
    the C++ loop (g for all j, then W' and X' per j, then the copy).
    fp_contract='legacy_clang': the same with the four fused multiply-adds
    listed in ``_inside_sweep_clang_contract``.

    Not claimed
    -----------
    Floating-point orbit samples only.

    Legacy source
    -------------
    investigations/symmetric_routes_to_chaos_2026-09-27/code/asym_inside_sweep.cpp
    with A, b2, eps from asym_adam_atlas.cpp. The legacy binary was compiled
    with clang's default FMA contraction; 'legacy_clang' reproduces its output
    A_sym_inside_sweep.bin bit for bit on arm64 (checked by the Figure SM8
    workflow), 'off' does not.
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
                                   "build (-ffp-contract=on); floating-point evaluation only"),
                       map_convention=("G_I(X,W): g=A X, W'=sqrt(beta W*W+(1-beta) g*g), "
                                       "X'=X-g/sqrt(W'*W'+eps/h^2); one state carried across h"))


# ---------------------------------------------------------------------------
# Parity completion of P-sampled orbits (Figures 1, SM7, SM9)
# ---------------------------------------------------------------------------


@jit
def _odd_parity_plain(states, h, a, beta, q, eps, out):
    """out = G(states) (epsilon outside, no FMA); states and out are (m,6)."""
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
    """As ``_odd_parity_plain`` with g in a fused order (1 einsum_neon, 2 blas_fma_chain)."""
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
    """Apply G once to P-orbit samples to obtain the other parity class.

    Equations
    ---------
        g   = A X                         (summation order ``matvec_order``)
        W'  = sqrt( (beta W) W + (q g) g )
        X'  = X - g / (W' + eps/h)

    Inputs
    ------
    even  : (m,6) or (n,m,6) float64 states (X1,X2,X3,W1,W2,W3)
    h     : float for (m,6) input, or (n,) float64 (one learning rate per orbit)
    a     : (3,3) float64 Hessian
    beta, one_minus_beta, epsilon : map constants; the legacy odd-parity
            reconstructions used the literals .98 and .02 (defaults)
    matvec_order : one of MATVEC_ORDERS; the legacy choices are 'einsum_neon'
            (Figure 1) and 'blas_fma_chain' (Figures SM7, SM9)

    Outputs
    -------
    Array shaped like ``even`` holding G(even).

    Conventions
    -----------
    Samples of ``kernels.trajectories`` are taken every P return (two G
    steps); interleaving ``even`` and the returned states
    (``interleave_parities``) gives consecutive G states.

    Mixed 1-beta (as in the legacy scripts): the even states come from the
    trajectory kernel, which uses 1-beta = 1.0-0.98 evaluated at run time
    (``ONE_MINUS_BETA_RUNTIME``), while this odd step uses the literal 0.02
    by default (``ONE_MINUS_BETA_LITERAL``, 5 ulp smaller). The interleaved
    sequence is therefore not exactly one orbit of a single map; the two
    values differ by 5 ulp and the effect is at the rounding level.

    Arithmetic
    ----------
    binary64. matvec_order='left_to_right' (default) is FMA-free; the fused
    orders are opt-in legacy arithmetic (one ``llvm_fma`` rounding per fused
    term). Everything after g follows the legacy NumPy expression order.

    Not claimed
    -----------
    Floating-point evaluation only.

    Legacy source
    -------------
    plot_asym_high_h_scaling.py (einsum) and plot_asym_supplement_nonadam.py
    functions high_h and chaos_gallery (x @ A.T), in
    investigations/symmetric_routes_to_chaos_2026-09-27/code/.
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
    """Interleave two parity classes into consecutive G states.

    Inputs
    ------
    even, odd : (m, c) arrays (the same columns)

    Outputs
    -------
    (2m, c) array with rows 0,2,4,... = even and 1,3,5,... = odd (the legacy
    ``pair[0::2] = even; pair[1::2] = odd``).
    """
    even = np.asarray(even)
    odd = np.asarray(odd)
    require(even.shape == odd.shape and even.ndim == 2, "rmsprop_dynamics:sweeps:WrongShape",
            f"even {even.shape} and odd {odd.shape} must be equal (m,c)")
    pair = np.empty((2 * even.shape[0], even.shape[1]), dtype=np.result_type(even, odd))
    pair[0::2] = even
    pair[1::2] = odd
    return pair


# ---------------------------------------------------------------------------
# Statistics of sweep clouds (decisive comparisons of chaotic sweeps)
# ---------------------------------------------------------------------------


def binned_quantiles(h, x1, edges, quantiles=(0.01, 0.5, 0.99)):
    """Quantile envelope of a sweep cloud in learning-rate bins.

    Equations
    ---------
    For bin b = [edges[b], edges[b+1]) (the last bin is closed), pool every
    recorded value x1[i, k] with h[i] in the bin and return its empirical
    quantiles (``np.quantile``, linear interpolation).

    Inputs
    ------
    h         : (n,) learning rates of the sweep rows
    x1        : (n, record) recorded X_1 values
    edges     : (nb+1,) increasing bin edges
    quantiles : probabilities (default 1%, 50%, 99%)

    Outputs
    -------
    (nb, len(quantiles)) float64; rows of empty bins are NaN.

    Conventions
    -----------
    Pooling ~150 rows x 150 samples per bin makes the envelope insensitive to
    which individual chaotic samples a sweep produced, unlike per-row min/max
    (150 samples of a chaotic orbit). Used to compare sweeps whose last-bit
    rounding differs (legacy compiler flags) or whose rows were perturbed.

    Not claimed
    -----------
    A descriptive statistic of floating-point samples.
    """
    h = np.asarray(h, dtype=np.float64)
    x1 = np.asarray(x1, dtype=np.float64)
    edges = np.asarray(edges, dtype=np.float64)
    require(x1.ndim == 2 and x1.shape[0] == h.size, "rmsprop_dynamics:sweeps:WrongShape", "x1 must be (len(h), record)")
    require(edges.ndim == 1 and edges.size >= 2 and np.all(np.diff(edges) > 0), "rmsprop_dynamics:sweeps:BadEdges",
            "edges must be increasing")
    index = np.searchsorted(edges, h, side="right") - 1
    index[h == edges[-1]] = edges.size - 2
    out = np.full((edges.size - 1, len(quantiles)), np.nan)
    for b in range(edges.size - 1):
        values = x1[index == b]
        if values.size:
            out[b] = np.quantile(values, quantiles)
    return out


def compare_envelopes(new, reference, tolerance):
    """Compare two ``binned_quantiles`` envelopes bin by bin; never passes vacuously.

    Inputs
    ------
    new, reference : (nb, nq) float64 envelopes from ``binned_quantiles`` on the
                     same edges and quantiles; a NaN row is an empty bin
    tolerance      : a bin agrees when every quantile differs by <= tolerance

    Outputs
    -------
    dict with
      reference_bins  bins populated in ``reference``
      compared_bins   bins populated in both envelopes
      one_sided_bins  bins populated in exactly one envelope
      agreeing_bins   compared bins whose every quantile is within ``tolerance``
      fraction_within agreeing_bins / (bins populated in either envelope); a
                      one-sided bin counts as a disagreement; 0.0 when nothing
                      is compared
      max_abs         largest |difference| over compared bins; +inf when a bin
                      is one-sided or nothing is compared
      complete        compared_bins == reference_bins > 0 and no one-sided bin

    Conventions
    -----------
    Workflows check ``complete`` (exact) together with bands on ``max_abs``
    and ``fraction_within`` (statistical), so a comparison in which bins are
    missing on either side, or no bin is compared, fails.

    Not claimed
    -----------
    A descriptive comparison of floating-point samples.
    """
    new = np.asarray(new, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    require(new.shape == reference.shape and new.ndim == 2, "rmsprop_dynamics:sweeps:WrongShape",
            f"envelopes differ in shape: {new.shape} vs {reference.shape}")
    require(tolerance >= 0, "rmsprop_dynamics:sweeps:BadTolerance", f"tolerance={tolerance}")
    new_populated = ~np.isnan(new).any(axis=1)
    reference_populated = ~np.isnan(reference).any(axis=1)
    both = new_populated & reference_populated
    one_sided = new_populated ^ reference_populated
    either = int((new_populated | reference_populated).sum())
    difference = np.abs(new[both] - reference[both])
    agreeing = int(np.sum(np.all(difference <= tolerance, axis=1)))
    compared = int(both.sum())
    max_abs = float(difference.max()) if compared else float("inf")
    if one_sided.any():
        max_abs = float("inf")
    return dict(reference_bins=int(reference_populated.sum()), compared_bins=compared,
                one_sided_bins=int(one_sided.sum()), agreeing_bins=agreeing,
                fraction_within=agreeing / either if (either and compared) else 0.0, max_abs=max_abs,
                complete=bool(compared > 0 and compared == int(reference_populated.sum()) and not one_sided.any()))


def centered_radius(y, quantile=0.95):
    """Quantile of the distance of orbit samples from their mean (legacy ``radius``).

    Inputs
    ------
    y        : (m, c) float64 samples, one state (or projection) per row
    quantile : probability in (0, 1) (default 0.95)

    Outputs
    -------
    float  np.quantile(|y_k - mean_k(y)|_2, quantile) (linear interpolation)

    Arithmetic
    ----------
    The legacy NumPy expression: ``y - y.mean(axis=0)``, ``np.linalg.norm``
    along rows, ``np.quantile``.

    Legacy source
    -------------
    plot_asym_high_h_scaling.py: radius.
    """
    y = np.asarray(y, dtype=np.float64)
    require(y.ndim == 2 and y.shape[0] >= 1, "rmsprop_dynamics:sweeps:WrongShape", f"y must be (m, c), got {y.shape}")
    require(0.0 < quantile < 1.0, "rmsprop_dynamics:sweeps:BadQuantile", f"quantile={quantile}")
    z = y - y.mean(axis=0)
    return float(np.quantile(np.linalg.norm(z, axis=1), quantile))
