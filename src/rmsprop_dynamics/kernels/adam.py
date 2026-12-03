"""Autonomous-Adam kernels: the step G_beta1, orbit galleries, the FTLE scan and atlas-cell helpers.

State z = (X1, X2, X3, M1, M2, M3, W1, W2, W3); times and exponents are per G step. With g = A X,
q2 = 1-beta2 (a binary64 constant) and den_i = W'_i + eps/h, one step is

    M'_i = beta1 M_i + (1-beta1) g_i,  W'_i = sqrt(beta2 W_i W_i + q2 g_i g_i),  X'_i = X_i - M'_i/den_i,

and its tangent has dW'_i = (beta2 W_i dW_i + q2 g_i dg_i)/W'_i (0 when W'_i <= w_floor) and
dX'_i = dX_i - dM'_i/den_i + M'_i dW'_i/(den_i den_i). The leading FTLE renormalizes the tangent
after every step. A non-finite norm resets the tangent to e_1 and adds log 1 = 0; the gallery also
resets on a zero norm, while the atlas replaces a zero norm by norm_floor. The atlas status has bit 1
for a non-finite final or tail state and bit 2 for at least one tangent reset.

Atlas recurrence errors use the final m = 128 states q_k and S = max(1, max_k |q_k|):
e_j = median_{k=2..m-1} |q_k - q_{k-j}| / S for j = 1, 2. Both lags start at k = 2, so lag 1
omits the pair (q_1, q_0). With thresholds lam_thr (1e-3 by default; the paper uses 2e-4, equation (47),
passed by ``diagnostics.paper_survey``) and rec_thr = 1e-6 the classes are 0 origin (lambda < -lam_thr, e1 <=
rec_thr), 1 period two (lambda < -lam_thr, e2 <= rec_thr < e1), 2 circle or torus (|lambda| <= lam_thr), 3
chaotic (lambda > lam_thr), and 4 other; classes 2 and 3 need e1, e2 > rec_thr.

Sums run from 0 in index order. fp_contract='off' (default) is the FMA-free reference arithmetic.
The arrays behind the paper's Adam figures were computed with fused multiply-adds, and the
``_fused`` kernels (fp_contract='fma') reproduce them byte for byte by fusing, with fma = llvm_fma,
g_i = fma(A_i2, X_2, fma(A_i0, X_0, A_i1 X_1)) (dg_i likewise), M'_i = fma(beta1, M_i, (1-beta1) g_i),
W'_i = sqrt(fma(beta2 W_i, W_i, (q2 g_i) g_i)), dM'_i and the numerator of dW'_i likewise, and every
sum of squares as s = fma(v, v, s). Divisions and the X updates are not fused. At h = 1.05e-6 the
start lies between coexisting attractors, so there the two arithmetics reach different attractors.
"""

from dataclasses import dataclass

import numpy as np

from ..constants import BETA, EPSILON, ONE_MINUS_BETA_RUNTIME
from ..errors import require
from ..results import ADAM_STATE_ORDER, ARITHMETIC_BINARY64, ResultBase, freeze
from ._jit import jit, jit_parallel, llvm_fma, numba_threads, prange
from .orientation import median_of
from .sweeps import FP_CONTRACT_MODES

ARITHMETIC_FMA = ("IEEE binary64, round to nearest; fused multiply-adds as listed in kernels.adam, "
                           "computed with llvm.fma; used only to reproduce the arrays behind the paper")

ADAM_START = (0.3, 0.4, -0.3, 0.0, 0.0, 0.0, 0.2, 0.2, 0.2)
GALLERY_HEADER_DTYPE = np.dtype([("h", "<f8"), ("a", "<f8"), ("ftle", "<f8"), ("burn", "<i4"),
                                 ("measure", "<i4"), ("kept", "<i4"), ("pad", "<i4")])
ADAM_MAP_CONVENTION = ("G_beta1(X,M,W): g=A X, M'=beta1 M+(1-beta1) g, W'=sqrt(beta2 W*W+(1-beta2) g*g), "
                       "X'=X-M'/(W'+eps/h); P = G o G")


# FMA-free reference kernels.
@jit
def adam_step9(z, t, beta1, h, a, beta2, q2, eps, w_floor, tangent):
    """Apply one step of G_beta1 to the (9,) state ``z`` in place; with ``tangent`` also replace ``t`` by DG(z) t.

    ``a`` is the (3, 3) Hessian, h the learning rate and q2 the value of 1-beta2. The formulas are
    those of the module docstring; dW' is set to 0 when W' <= w_floor. ``t`` is not normalized here.
    """
    g0 = a[0, 0] * z[0] + a[0, 1] * z[1] + a[0, 2] * z[2]
    g1 = a[1, 0] * z[0] + a[1, 1] * z[1] + a[1, 2] * z[2]
    g2 = a[2, 0] * z[0] + a[2, 1] * z[1] + a[2, 2] * z[2]
    d0 = 0.0
    d1 = 0.0
    d2 = 0.0
    if tangent:
        d0 = a[0, 0] * t[0] + a[0, 1] * t[1] + a[0, 2] * t[2]
        d1 = a[1, 0] * t[0] + a[1, 1] * t[1] + a[1, 2] * t[2]
        d2 = a[2, 0] * t[0] + a[2, 1] * t[1] + a[2, 2] * t[2]
    one_minus_beta1 = 1.0 - beta1
    for i in range(3):
        if i == 0:
            gi, dgi = g0, d0
        elif i == 1:
            gi, dgi = g1, d1
        else:
            gi, dgi = g2, d2
        mp = beta1 * z[i + 3] + one_minus_beta1 * gi
        wp = np.sqrt(beta2 * z[i + 6] * z[i + 6] + q2 * gi * gi)
        den = wp + eps / h
        if tangent:
            dmp = beta1 * t[i + 3] + one_minus_beta1 * dgi
            dwp = 0.0
            if wp > w_floor:
                dwp = (beta2 * z[i + 6] * t[i + 6] + q2 * gi * dgi) / wp
            t[i] = t[i] - dmp / den + mp * dwp / (den * den)
            t[i + 3] = dmp
            t[i + 6] = dwp
        z[i] = z[i] - mp / den
        z[i + 3] = mp
        z[i + 6] = wp


@jit
def _reset_tangent(t):
    """Set the (9,) tangent ``t`` to the first unit vector e_1, in place."""
    for j in range(9):
        t[j] = 0.0
    t[0] = 1.0


@jit
def _guard_atlas(norm, t, norm_floor):
    """Divide the tangent ``t`` by its ``norm`` in place, handling zero and non-finite norms as the atlas does.

    A zero norm is replaced by ``norm_floor``; a non-finite norm is replaced by 1 and ``t`` is reset
    to e_1. Returns (the norm used, 1 if the tangent was reset and 0 otherwise); the caller adds the
    logarithm of the norm to the exponent.
    """
    reset = 0
    if not (norm > 0) and np.isfinite(norm):
        norm = norm_floor
    if not np.isfinite(norm):
        norm = 1.0
        reset = 1
        _reset_tangent(t)
    for j in range(9):
        t[j] /= norm
    return norm, reset


@jit
def _guard_gallery(norm, t):
    """Divide the tangent ``t`` by its ``norm`` in place, handling zero and non-finite norms as the gallery runs do.

    A zero or non-finite norm is replaced by 1 and ``t`` is reset to e_1. Returns the norm used.
    """
    if not (norm > 0) or not np.isfinite(norm):
        norm = 1.0
        _reset_tangent(t)
    for j in range(9):
        t[j] /= norm
    return norm


@jit
def _sum_squares(v):
    """Return the sum of squares of the vector ``v``, added in index order."""
    s = 0.0
    for j in range(v.shape[0]):
        s += v[j] * v[j]
    return s


@jit
def _tail_recurrence(tail, maxnorm):
    """Return the recurrence errors (e1, e2) of the stored final states ``tail``, shape (m, 9).

    e_j is the median over k = 2..m-1 of |q_k - q_{k-j}| divided by ``maxnorm``, for j = 1, 2. An orbit
    close to a fixed point has a small e1, and one close to a period-two orbit of G a small e2.
    """
    m = tail.shape[0]
    first = np.empty(m - 2)
    second = np.empty(m - 2)
    for k in range(2, m):
        s1 = 0.0
        s2 = 0.0
        for j in range(tail.shape[1]):
            u = tail[k, j] - tail[k - 1, j]
            v = tail[k, j] - tail[k - 2, j]
            s1 += u * u
            s2 += v * v
        first[k - 2] = np.sqrt(s1)
        second[k - 2] = np.sqrt(s2)
    return median_of(first) / maxnorm, median_of(second) / maxnorm


@jit
def _classify(ftle, e1, e2, lam_thr, rec_thr):
    """Return the atlas class 0..4 of a cell from its exponent and recurrence errors (rule in the module docstring)."""
    if ftle < -lam_thr and e1 <= rec_thr:
        return 0
    if ftle < -lam_thr and e1 > rec_thr and e2 <= rec_thr:
        return 1
    if abs(ftle) <= lam_thr and e1 > rec_thr and e2 > rec_thr:
        return 2
    if ftle > lam_thr and e1 > rec_thr and e2 > rec_thr:
        return 3
    return 4


@jit
def _state_status(z, tail):
    """Return 1 if the final state ``z`` or any stored state of ``tail`` is not finite, else 0."""
    for j in range(z.shape[0]):
        if not np.isfinite(z[j]):
            return 1
    for k in range(tail.shape[0]):
        for j in range(tail.shape[1]):
            if not np.isfinite(tail[k, j]):
                return 1
    return 0


@jit
def _finish_cell(acc, measure, z, tail, maxnorm, resets, lam_thr, rec_thr, out):
    """Write (ftle, e1, e2, kind, status) of one atlas cell into ``out`` (5,).

    ``acc`` is the sum of log tangent growth over ``measure`` steps, so ftle = acc/measure is per G
    step. e1 and e2 come from ``_tail_recurrence``, the class from ``_classify``, and the status is
    ``_state_status`` plus 2 if the tangent was reset (``resets`` > 0).
    """
    e1, e2 = _tail_recurrence(tail, maxnorm)
    ftle = acc / measure
    status = _state_status(z, tail)
    if resets > 0:
        status += 2
    out[0] = ftle
    out[1] = e1
    out[2] = e2
    out[3] = _classify(ftle, e1, e2, lam_thr, rec_thr)
    out[4] = status


@jit
def gallery_orbit(start, beta1, h, a, beta2, q2, eps, w_floor, burn, measure, kept, out):
    """Run one orbit of G_beta1 from ``start`` and store the (X1, X2) of its last states in ``out`` (kept, 2).

    The orbit makes ``burn`` discarded steps and then ``measure`` steps, of which the last ``kept``
    consecutive ones are stored.
    """
    z = start.copy()
    t = np.zeros(9)
    for _k in range(burn):
        adam_step9(z, t, beta1, h, a, beta2, q2, eps, w_floor, False)
    for k in range(measure):
        adam_step9(z, t, beta1, h, a, beta2, q2, eps, w_floor, False)
        if k >= measure - kept:
            out[k - (measure - kept), 0] = z[0]
            out[k - (measure - kept), 1] = z[1]


@jit_parallel
def _gallery_all(hs, beta1s, measures, start, a, beta2, q2, eps, w_floor, burn, kept, out):
    """Run ``gallery_orbit`` for n parameter pairs in parallel; out[e] (kept, 2) holds orbit e.

    ``hs``, ``beta1s`` and ``measures`` have shape (n,); all orbits start at ``start``.
    """
    for e in prange(hs.shape[0]):
        gallery_orbit(start, beta1s[e], hs[e], a, beta2, q2, eps, w_floor, burn, measures[e], kept, out[e])


@jit
def ftle_gallery_guard(start, beta1, h, a, beta2, q2, eps, w_floor, burn, measure):
    """Return the leading finite-time Lyapunov exponent per G step of one orbit from ``start``.

    The state makes ``burn`` steps without a tangent; the tangent then starts at e_1 and is
    renormalized after each of the ``measure`` steps, and the logs of its norms are averaged. Zero
    and non-finite norms are handled by ``_guard_gallery``.
    """
    z = start.copy()
    t = np.zeros(9)
    t[0] = 1.0
    for _k in range(burn):
        adam_step9(z, t, beta1, h, a, beta2, q2, eps, w_floor, False)
    acc = 0.0
    for _k in range(measure):
        adam_step9(z, t, beta1, h, a, beta2, q2, eps, w_floor, True)
        acc += np.log(_guard_gallery(np.sqrt(_sum_squares(t)), t))
    return acc / measure


@jit_parallel
def _ftle_scan_all(beta1s, h, start, a, beta2, q2, eps, w_floor, burn, measure, out):
    """Run ``ftle_gallery_guard`` at each momentum of ``beta1s`` (n,) in parallel; out[e] is exponent e, per G step."""
    for e in prange(beta1s.shape[0]):
        out[e] = ftle_gallery_guard(start, beta1s[e], h, a, beta2, q2, eps, w_floor, burn, measure)


# fma kernels, fused as listed in the module docstring.
@jit
def adam_step9_fused(z, t, beta1, h, a, beta2, q2, eps, w_floor, tangent):
    """Apply ``adam_step9`` with the fused multiply-adds listed in the module docstring."""
    g0 = llvm_fma(a[0, 2], z[2], llvm_fma(a[0, 0], z[0], a[0, 1] * z[1]))
    g1 = llvm_fma(a[1, 2], z[2], llvm_fma(a[1, 0], z[0], a[1, 1] * z[1]))
    g2 = llvm_fma(a[2, 2], z[2], llvm_fma(a[2, 0], z[0], a[2, 1] * z[1]))
    d0 = 0.0
    d1 = 0.0
    d2 = 0.0
    if tangent:
        d0 = llvm_fma(a[0, 2], t[2], llvm_fma(a[0, 0], t[0], a[0, 1] * t[1]))
        d1 = llvm_fma(a[1, 2], t[2], llvm_fma(a[1, 0], t[0], a[1, 1] * t[1]))
        d2 = llvm_fma(a[2, 2], t[2], llvm_fma(a[2, 0], t[0], a[2, 1] * t[1]))
    one_minus_beta1 = 1.0 - beta1
    for i in range(3):
        if i == 0:
            gi, dgi = g0, d0
        elif i == 1:
            gi, dgi = g1, d1
        else:
            gi, dgi = g2, d2
        mp = llvm_fma(beta1, z[i + 3], one_minus_beta1 * gi)
        wp = np.sqrt(llvm_fma(beta2 * z[i + 6], z[i + 6], q2 * gi * gi))
        den = wp + eps / h
        if tangent:
            dmp = llvm_fma(beta1, t[i + 3], one_minus_beta1 * dgi)
            dwp = 0.0
            if wp > w_floor:
                dwp = llvm_fma(beta2 * z[i + 6], t[i + 6], q2 * gi * dgi) / wp
            t[i] = t[i] - dmp / den + mp * dwp / (den * den)
            t[i + 3] = dmp
            t[i + 6] = dwp
        z[i] = z[i] - mp / den
        z[i + 3] = mp
        z[i + 6] = wp


@jit
def _sum_squares_fused(v):
    """Return the sum of squares of the vector ``v`` in index order, each addition as one fused multiply-add."""
    s = 0.0
    for j in range(v.shape[0]):
        s = llvm_fma(v[j], v[j], s)
    return s


@jit
def _max_state_norm_fused(tail):
    """Return max(1, largest Euclidean norm of the rows of ``tail``), with fused sums of squares."""
    maxnorm = 1.0
    for k in range(tail.shape[0]):
        r = np.sqrt(_sum_squares_fused(tail[k]))
        if maxnorm < r:
            maxnorm = r
    return maxnorm


@jit
def gallery_orbit_fused(start, beta1, h, a, beta2, q2, eps, w_floor, burn, measure, kept, out):
    """Run ``gallery_orbit`` with fused multiply-adds."""
    z = start.copy()
    t = np.zeros(9)
    for _k in range(burn):
        adam_step9_fused(z, t, beta1, h, a, beta2, q2, eps, w_floor, False)
    for k in range(measure):
        adam_step9_fused(z, t, beta1, h, a, beta2, q2, eps, w_floor, False)
        if k >= measure - kept:
            out[k - (measure - kept), 0] = z[0]
            out[k - (measure - kept), 1] = z[1]


@jit_parallel
def _gallery_all_fused(hs, beta1s, measures, start, a, beta2, q2, eps, w_floor, burn, kept, out):
    """Run ``gallery_orbit_fused`` for n parameter pairs in parallel, with the arguments of ``_gallery_all``."""
    for e in prange(hs.shape[0]):
        gallery_orbit_fused(start, beta1s[e], hs[e], a, beta2, q2, eps, w_floor, burn, measures[e], kept, out[e])


@jit
def ftle_gallery_guard_fused(start, beta1, h, a, beta2, q2, eps, w_floor, burn, measure):
    """Return the exponent of ``ftle_gallery_guard``, computed with fused multiply-adds."""
    z = start.copy()
    t = np.zeros(9)
    t[0] = 1.0
    for _k in range(burn):
        adam_step9_fused(z, t, beta1, h, a, beta2, q2, eps, w_floor, False)
    acc = 0.0
    for _k in range(measure):
        adam_step9_fused(z, t, beta1, h, a, beta2, q2, eps, w_floor, True)
        acc += np.log(_guard_gallery(np.sqrt(_sum_squares_fused(t)), t))
    return acc / measure


@jit_parallel
def _ftle_scan_all_fused(beta1s, h, start, a, beta2, q2, eps, w_floor, burn, measure, out):
    """Run ``ftle_gallery_guard_fused`` at each momentum in parallel, with the arguments of ``_ftle_scan_all``."""
    for e in prange(beta1s.shape[0]):
        out[e] = ftle_gallery_guard_fused(start, beta1s[e], h, a, beta2, q2, eps, w_floor, burn, measure)


# Options and results.
def _validate_map_constants(area, beta2, one_minus_beta2, epsilon, w_floor, fp_contract):
    """Check the map constants of an options object; a failure raises an error with ``area`` in its identifier."""
    require(fp_contract in FP_CONTRACT_MODES, f"rmsprop_dynamics:{area}:BadContract", f"fp_contract={fp_contract!r}")
    require(0.0 <= beta2 < 1.0 and one_minus_beta2 > 0, f"rmsprop_dynamics:{area}:BadBeta2",
            f"beta2={beta2}, 1-beta2={one_minus_beta2}")
    require(epsilon > 0, f"rmsprop_dynamics:{area}:BadEpsilon", f"epsilon={epsilon}")
    require(w_floor >= 0, f"rmsprop_dynamics:{area}:BadFloor", f"w_floor={w_floor}")


def _hessian(a, area):
    """Return ``a`` as a contiguous float64 array after checking that it is a finite 3x3 matrix.

    A failure raises an error with ``area`` in its identifier.
    """
    a = np.ascontiguousarray(a, dtype=np.float64)
    require(a.shape == (3, 3) and np.all(np.isfinite(a)), f"rmsprop_dynamics:{area}:WrongShape",
            f"a must be a finite 3x3 matrix, got shape {a.shape}")
    return a


def _arithmetic(fp_contract):
    """Return the description of the arithmetic recorded in results, for ``fp_contract`` 'off' or 'fma'."""
    return ARITHMETIC_BINARY64 if fp_contract == "off" else ARITHMETIC_FMA


@dataclass(frozen=True)
class AdamAtlasOptions:
    """Grid, window lengths, thresholds and map constants of the Adam (h, beta1) atlas.

    The grid is that of Figure 17. The run lengths, start and threshold are short settings for tests;
    Figure 17 uses M_0 = W_0 = 0, 100,000 discarded and 10^7 measured G_beta1 steps and the threshold
    2e-4 (equation (47)), passed by ``diagnostics.paper_survey`` (compute_adam_atlas).
    """

    h_low: float = 0.10  # h_low and h_high are the scaled endpoints of the uniform h grid
    h_high: float = 3.20
    h_intervals: int = 192  # number of h intervals (193 values)
    h_unit: float = 1e-6  # unit of the scaled grid
    h_extra: tuple = (1.92e-6, 3.00e-6)  # learning rates appended after the grid
    beta1_max: float = 0.9  # largest momentum
    beta1_intervals: int = 180  # number of beta1 intervals (181 values)
    burn: int = 12_000  # discarded G steps
    measure: int = 8_000  # G steps of the exponent window
    tail: int = 128  # final states used by the recurrence errors
    start: tuple = ADAM_START
    ftle_threshold: float = 1e-3  # |lambda| threshold of the classes, per G step
    recurrence_threshold: float = 1e-6  # threshold of e1 and e2
    norm_floor: float = 1e-300  # replaces a zero tangent norm
    w_floor: float = 1e-300  # dW' is set to 0 when W' <= w_floor
    beta2: float = BETA
    one_minus_beta2: float = ONE_MINUS_BETA_RUNTIME  # 1.0 - 0.98 evaluated in binary64
    epsilon: float = EPSILON
    fp_contract: str = "off"  # 'off' (FMA-free reference) or 'fma' (reproduces the arrays behind the paper)

    def __post_init__(self):
        """Check that the grid, the windows, the thresholds and the map constants are valid."""
        require(self.h_intervals >= 1 and self.beta1_intervals >= 1, "rmsprop_dynamics:adam_atlas:BadGrid",
                f"h_intervals={self.h_intervals}, beta1_intervals={self.beta1_intervals} (both >= 1)")
        require(0 < self.h_low < self.h_high and self.h_unit > 0 and all(h > 0 for h in self.h_extra),
                "rmsprop_dynamics:adam_atlas:BadGrid", "learning rates must be positive and increasing")
        require(0.0 <= self.beta1_max < 1.0, "rmsprop_dynamics:adam_atlas:BadBeta1", f"beta1_max={self.beta1_max}")
        require(self.tail >= 3 and self.measure >= self.tail and self.burn >= 0,
                "rmsprop_dynamics:adam_atlas:BadWindow", "need burn >= 0 and measure >= tail >= 3")
        require(len(self.start) == 9, "rmsprop_dynamics:adam_atlas:BadStart", "start must have 9 entries")
        require(self.ftle_threshold > 0 and self.recurrence_threshold > 0, "rmsprop_dynamics:adam_atlas:BadThreshold",
                "thresholds must be positive")
        _validate_map_constants("adam_atlas", self.beta2, self.one_minus_beta2, self.epsilon, self.w_floor,
                                self.fp_contract)

    def h_grid(self):
        """Return the learning rates of the atlas as a 1-D array.

        They are (h_low + (h_high - h_low) i / n) h_unit for i = 0..n, followed by ``h_extra``, where
        n = h_intervals.
        """
        n = self.h_intervals
        grid = [(self.h_low + (self.h_high - self.h_low) * i / n) * self.h_unit for i in range(n + 1)]
        return np.array(grid + list(self.h_extra), dtype=np.float64)

    def beta1_grid(self):
        """Return the momenta (beta1_max k) / beta1_intervals, k = 0..beta1_intervals, as a 1-D array."""
        n = self.beta1_intervals
        return np.array([self.beta1_max * k / n for k in range(n + 1)], dtype=np.float64)


PAPER_GALLERY_GROUPS = (
    (1.92e-6, (0.0, .01, .02, .025, .05, .10, .15, .20, .25, .30, .4, .5, .6, .7, .8, .9)),
    (3e-6, (0.0, .01, .02, .05, .10, .15, .20, .25, .30, .4, .5, .6, .7, .8, .9)),
    (1.05e-6, (0.0, .02, .10, .30, .50, .65, .70, .72, .73, .270, .272, .274, .276, .278, .280)),
)


@dataclass(frozen=True)
class AdamGalleryOptions:
    """Parameter pairs, run lengths and map constants of ``adam_gallery``.

    The parameter pairs and run lengths are those of Figures SM11-SM16 (Table SM10). The default start has
    W_0 = 0.2 for tests; the figures start with M_0 = W_0 = 0, passed by compute_adam_gallery.
    """

    groups: tuple = PAPER_GALLERY_GROUPS  # ((h, (beta1, ...)), ...) in the order of the figures, 46 orbits
    burn: int = 100_000  # discarded G steps
    measure: int = 240_000  # G steps after the burn
    measure_overrides: tuple = ((1.05e-6, 50_000),)  # ((h, measure), ...) exceptions to ``measure``
    kept: int = 50_000  # final states whose (X1, X2) are stored
    start: tuple = ADAM_START
    w_floor: float = 1e-300  # unused without tangents, passed to the kernel
    beta2: float = BETA
    one_minus_beta2: float = ONE_MINUS_BETA_RUNTIME
    epsilon: float = EPSILON
    fp_contract: str = "off"  # 'off' (FMA-free reference) or 'fma' (reproduces the arrays behind the paper)

    def __post_init__(self):
        """Check that the parameter groups, the run lengths, the start state and the map constants are valid."""
        require(len(self.groups) >= 1 and all(len(g) == 2 and len(g[1]) >= 1 for g in self.groups),
                "rmsprop_dynamics:adam_gallery:BadGroups", "groups must be ((h, (beta1, ...)), ...)")
        require(self.burn >= 0 and self.kept >= 1, "rmsprop_dynamics:adam_gallery:BadWindow", "burn >= 0, kept >= 1")
        for _h, measure in ((None, self.measure),) + tuple(self.measure_overrides):
            require(measure >= self.kept, "rmsprop_dynamics:adam_gallery:BadWindow",
                    f"measure {measure} must be at least kept {self.kept}")
        require(len(self.start) == 9, "rmsprop_dynamics:adam_gallery:BadStart", "start must have 9 entries")
        _validate_map_constants("adam_gallery", self.beta2, self.one_minus_beta2, self.epsilon, self.w_floor,
                                self.fp_contract)

    def entries(self):
        """Return the list of (h, beta1, measure), one per orbit, in the order of the figures.

        ``measure`` is the number of G steps after the burn, with ``measure_overrides`` applied.
        """
        overrides = dict(self.measure_overrides)
        return [(float(h), float(b), int(overrides.get(h, self.measure))) for h, betas in self.groups for b in betas]


def gallery_key(h, beta1):
    """Return the integer pair (round(1e8 h), round(1000 beta1)) by which a gallery orbit is looked up."""
    return (round(float(h) * 1e8), round(float(beta1) * 1000))


@dataclass(frozen=True)
class AdamGalleryResult(ResultBase):
    """The orbits computed by ``adam_gallery``, with their parameters and run lengths."""

    h: np.ndarray = None  # (n,) parameters of each orbit, in the order of the figures
    beta1: np.ndarray = None
    burn: int = 0
    measure: np.ndarray = None  # (n,) G steps after the burn
    kept: int = 0
    xy: np.ndarray = None  # (n, kept, 2) X1, X2 of the final ``kept`` states, consecutive G steps

    def panel(self, h, beta1):
        """Return the stored (X1, X2) orbit at (h, beta1), a read-only (kept, 2) array.

        The parameter pair is matched by ``gallery_key``.
        """
        return self.xy[self._index(h, beta1)]

    def measure_of(self, h, beta1):
        """Return the number of G steps after the burn of the orbit at (h, beta1)."""
        return int(self.measure[self._index(h, beta1)])

    def _index(self, h, beta1):
        """Return the position of the orbit at (h, beta1) in the arrays; raise ``RmspropError`` if there is none."""
        key = gallery_key(h, beta1)
        for j in range(self.h.shape[0]):
            if gallery_key(self.h[j], self.beta1[j]) == key:
                return j
        require(False, "rmsprop_dynamics:adam_gallery:NoSuchPanel", f"no orbit at h={h}, beta1={beta1}")

    def paper_bytes(self):
        """Return all orbits as one byte string, in the layout whose SHA-256 hashes are saved.

        Each orbit is a 40-byte header {h, beta1, ftle = 0 (f8); burn, measure, kept, pad (i4)} followed by
        kept x 2 little-endian doubles.
        """
        chunks = []
        for j in range(self.h.shape[0]):
            head = np.zeros(1, dtype=GALLERY_HEADER_DTYPE)
            head["h"], head["a"], head["ftle"] = self.h[j], self.beta1[j], 0.0
            head["burn"], head["measure"], head["kept"] = self.burn, self.measure[j], self.kept
            chunks.append(head.tobytes())
            chunks.append(np.ascontiguousarray(self.xy[j], dtype="<f8").tobytes())
        return b"".join(chunks)

    def to_arrays(self):
        """Return a dict of the arrays h, beta1, burn, measure, kept and xy, for ``ScriptContext.save_npz``."""
        return dict(h=self.h, beta1=self.beta1, burn=np.int64(self.burn), measure=self.measure,
                    kept=np.int64(self.kept), xy=self.xy)


def load_gallery(path):
    """Read the .npz file at ``path``, saved from ``to_arrays``, and return it as an ``AdamGalleryResult``."""
    with np.load(path) as data:
        return AdamGalleryResult(
            schema="rmsprop-adam-gallery-v1", map_convention=ADAM_MAP_CONVENTION, state_order=("X1", "X2"),
            h=freeze(data["h"]), beta1=freeze(data["beta1"]), burn=int(data["burn"]),
            measure=freeze(np.asarray(data["measure"], dtype=np.int64), dtype=None), kept=int(data["kept"]),
            xy=freeze(data["xy"]))


def adam_gallery(a, options=AdamGalleryOptions(), threads=0):
    """Compute the long orbits of Figures SM11-SM16 and of the panels of Figure 17; returns an ``AdamGalleryResult``.

    ``a`` is the (3, 3) Hessian. One orbit of G_beta1 is run for each entry of ``options``, on
    ``threads`` threads (0 keeps the numba default). Raises
    rmsprop_dynamics:adam_gallery:NonFinite if a stored state is not finite.
    """
    a = _hessian(a, "adam_gallery")
    entries = options.entries()
    hs = np.array([e[0] for e in entries])
    beta1s = np.array([e[1] for e in entries])
    measures = np.array([e[2] for e in entries], dtype=np.int64)
    out = np.zeros((len(entries), options.kept, 2))
    kernel = _gallery_all if options.fp_contract == "off" else _gallery_all_fused
    with numba_threads(threads):
        kernel(hs, beta1s, measures, np.array(options.start, dtype=np.float64), a, options.beta2,
               options.one_minus_beta2, options.epsilon, options.w_floor, options.burn, options.kept, out)
    require(np.isfinite(out).all(), "rmsprop_dynamics:adam_gallery:NonFinite", "non-finite orbit")
    return AdamGalleryResult(schema="rmsprop-adam-gallery-v1", map_convention=ADAM_MAP_CONVENTION,
                             arithmetic=_arithmetic(options.fp_contract), state_order=("X1", "X2"),
                             h=freeze(hs), beta1=freeze(beta1s), burn=options.burn,
                             measure=freeze(measures, dtype=None), kept=options.kept, xy=freeze(out))


@dataclass(frozen=True)
class AdamFtleScanOptions:
    """Learning rate, momentum grid, run lengths and map constants of ``adam_ftle_scan``.

    The learning rate and grid are those of Figure SM17. The run lengths and start are short settings for
    tests; Figure SM17 uses M_0 = W_0 = 0, 100,000 discarded and 10^7 measured G_beta1 steps (Section SM8.2),
    passed by compute_adam_gallery.
    """

    h: float = 1.05e-6
    count: int = 81  # number of momenta
    beta1_step: float = 0.01  # beta1_k = k * beta1_step, in this operation order
    burn: int = 30_000  # discarded G steps
    measure: int = 20_000  # G steps of the exponent
    start: tuple = ADAM_START
    w_floor: float = 1e-300
    beta2: float = BETA
    one_minus_beta2: float = ONE_MINUS_BETA_RUNTIME
    epsilon: float = EPSILON
    fp_contract: str = "off"  # 'off' (FMA-free reference) or 'fma' (reproduces the arrays behind the paper)

    def __post_init__(self):
        """Check that the momentum grid, the run lengths, the start state and the map constants are valid."""
        require(self.h > 0 and self.count >= 1 and self.beta1_step > 0, "rmsprop_dynamics:adam_ftle:BadGrid",
                "h, count and beta1_step must be positive")
        require((self.count - 1) * self.beta1_step < 1.0, "rmsprop_dynamics:adam_ftle:BadGrid", "beta1 must stay < 1")
        require(self.burn >= 0 and self.measure >= 1, "rmsprop_dynamics:adam_ftle:BadWindow", "measure >= 1")
        require(len(self.start) == 9, "rmsprop_dynamics:adam_ftle:BadStart", "start must have 9 entries")
        _validate_map_constants("adam_ftle", self.beta2, self.one_minus_beta2, self.epsilon, self.w_floor,
                                self.fp_contract)

    def beta1_grid(self):
        """Return the momenta k * beta1_step, k = 0..count-1, as a 1-D array."""
        return np.array([k * self.beta1_step for k in range(self.count)], dtype=np.float64)


@dataclass(frozen=True)
class AdamFtleScanResult(ResultBase):
    """The leading exponents computed by ``adam_ftle_scan``, one per momentum, at a fixed learning rate."""

    beta1: np.ndarray = None
    ftle: np.ndarray = None  # (n,) leading FTLE per G step
    h: float = 0.0
    burn: int = 0
    measure: int = 0  # G steps of each exponent
    time_unit: str = "G step"

    def paper_bytes(self):
        """Return the (beta1, ftle) pairs as n x 2 little-endian doubles, the layout whose SHA-256 hash is saved."""
        return np.ascontiguousarray(np.column_stack([self.beta1, self.ftle]), dtype="<f8").tobytes()


def adam_ftle_scan(a, options=AdamFtleScanOptions(), threads=0):
    """Compute the leading Lyapunov exponent per G step as a function of beta1 at fixed h (Figure SM17).

    ``a`` is the (3, 3) Hessian, and ``threads`` = 0 keeps the numba default. Each momentum of
    ``options.beta1_grid()`` gets one run of ``ftle_gallery_guard`` (or its fused form); returns an
    ``AdamFtleScanResult``. Raises rmsprop_dynamics:adam_ftle:NonFinite if an exponent is not finite.
    """
    a = _hessian(a, "adam_ftle")
    beta1s = options.beta1_grid()
    out = np.zeros(beta1s.shape[0])
    kernel = _ftle_scan_all if options.fp_contract == "off" else _ftle_scan_all_fused
    with numba_threads(threads):
        kernel(beta1s, options.h, np.array(options.start, dtype=np.float64), a, options.beta2,
               options.one_minus_beta2, options.epsilon, options.w_floor, options.burn, options.measure, out)
    require(np.isfinite(out).all(), "rmsprop_dynamics:adam_ftle:NonFinite", "non-finite exponent")
    return AdamFtleScanResult(schema="rmsprop-adam-ftle-scan-v1", map_convention=ADAM_MAP_CONVENTION,
                              arithmetic=_arithmetic(options.fp_contract),
                              state_order=ADAM_STATE_ORDER, beta1=freeze(beta1s), ftle=freeze(out),
                              h=float(options.h), burn=options.burn, measure=options.measure)


def data_file(stem, fp_contract):
    """Return the file name of a saved Adam result: '<stem>.npz' for fp_contract 'off', '<stem>_fma.npz' for 'fma'.

    ``stem`` is 'adam_gallery' or 'adam_ftle_scan'.
    """
    require(fp_contract in FP_CONTRACT_MODES, "rmsprop_dynamics:adam:BadContract", f"fp_contract={fp_contract!r}")
    require(stem in ("adam_gallery", "adam_ftle_scan"), "rmsprop_dynamics:adam:BadStem", f"stem={stem!r}")
    return f"{stem}.npz" if fp_contract == "off" else f"{stem}_{fp_contract}.npz"
