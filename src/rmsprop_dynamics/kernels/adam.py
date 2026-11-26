"""Autonomous-Adam orbit kernels: the (h, beta1) atlas, orbit galleries and FTLE scans.

numba ports of RMSProp-Dynamics/investigations/symmetric_routes_to_chaos_2026-09-27/
code/asym_adam_atlas.cpp (``step``, ``median``, the atlas loop) and
asym_adam_gallery.cpp (orbit gallery and the h = 1.05e-6 FTLE scan). The
arithmetic follows the C++ statement by statement.

Equations
---------
One step G_{beta1} (``adam_step9``; state z = (X, M, W), i = 0, 1, 2):

    g_i  = (A_i0 X_0 + A_i1 X_1) + A_i2 X_2
    M'_i = (beta1 M_i) + ((1-beta1) g_i)
    W'_i = sqrt( ((beta2 W_i) W_i) + ((q2 g_i) g_i) )          q2 = 1-beta2
    den  = W'_i + eps/h
    X'_i = X_i - M'_i/den

Tangent step (Jacobian-vector product DG(z) t at the pre-step state):

    dg_i  = (A_i0 t_0 + A_i1 t_1) + A_i2 t_2
    dM'_i = (beta1 t_{i+3}) + ((1-beta1) dg_i)
    dW'_i = (((beta2 W_i) t_{i+6}) + ((q2 g_i) dg_i)) / W'_i   if W'_i > w_floor, else 0
    dX'_i = (t_i - dM'_i/den) + (M'_i dW'_i)/(den den)

Leading FTLE per G step: after every tangent step the vector is renormalized,
lambda = (1/n) sum log|t|. The two legacy programs guard degenerate norms
differently, and both guards are kept:

    atlas   (asym_adam_atlas.cpp):   if not(norm>0) and finite: norm = norm_floor;
                                     if not finite: norm = 1, t = e_1   ("tangent reset")
    gallery (asym_adam_gallery.cpp): if not(norm>0) or not finite: norm = 1, t = e_1

A tangent reset adds log 1 = 0, so an orbit that diverges keeps a finite
exponent. The atlas therefore records a per-cell status (bit 1: a
non-finite state in the final state or the stored tail; bit 2: at least one
tangent reset) that the legacy program did not have.

Atlas recurrence errors (final ``tail`` states q_0..q_{m-1}, m = 128),
legacy quirk kept: BOTH lags are formed for k = 2..m-1 only, so lag 1 omits
the pair (q_1, q_0) that main.tex Eq. (recurrence-error) would include (the
same quirk as the RMSProp (h, beta) atlas, kernels/atlases.py):

    S   = max(1, max_k ||q_k||_2)
    e_1 = median_{k=2..m-1} ||q_k - q_{k-1}||_2 / S
    e_2 = median_{k=2..m-1} ||q_k - q_{k-2}||_2 / S

Atlas classes (the 2026-09-30 rule eq:two-parameter-classification, thresholds
lam_thr = 1e-3 and rec_thr = 1e-6; identical to
``diagnostics.survey.classify_two_parameter``, checked by the tests):

    0 origin       lambda < -lam_thr and e_1 <= rec_thr
    1 period two   lambda < -lam_thr and e_1 > rec_thr and e_2 <= rec_thr
    2 circle/torus |lambda| <= lam_thr and e_1, e_2 > rec_thr
    3 chaotic      lambda > lam_thr and e_1, e_2 > rec_thr
    4 other        none of the above (including NaN recurrence errors of a diverged orbit)

Conventions
-----------
* State order (X1, X2, X3, M1, M2, M3, W1, W2, W3).
* Time and exponents are per one G step (per Adam step), as in main.tex.
* Atlas rows follow the legacy order: outer loop over beta1, inner loop over h
  (row = i_beta1 * n_h + i_h).

Arithmetic
----------
binary64; sums from 0 in index order; libm sqrt/log; (x)^2 written x*x where
the C++ has std::pow(x,2) (LLVM lowers that pow to one multiplication); the
median is ``kernels.orientation.median_of`` ((a+b)/2 of the middle pair, the
same bits as the C++ 0.5*(hi+lo)).

Two arithmetics (``fp_contract``). The legacy binaries were built by Apple
clang with its default ``-ffp-contract=on``, which fuses a*b+c. Rebuilding the
unmodified legacy sources that way reproduces the legacy ``.bin`` files byte
for byte; with ``-ffp-contract=off`` it does not (2026-09-29, Apple clang
21.0.0, -O3, arm64).

* ``fp_contract='off'`` (default) is the REFERENCE ARITHMETIC: FMA-free
  kernels (numba ``fastmath=False``; checked on the compiled assembly), equal
  bit for bit to the FMA-free rebuild of the legacy sources.
* ``fp_contract='legacy_clang'`` exists ONLY to reproduce the published
  arrays. Separate kernels (suffix ``_clang``) apply the fused multiply-adds
  clang emitted: clang fuses a*b + c inside one C++ expression and, when both
  operands of ``+`` are products, fuses the LEFT one (``tryEmitFMulAdd``);
  compound ``s += v*v`` fuses as fma(v, v, s); std::pow(d, 2) is a call when
  clang fuses, so it is not fused. With fma = ``kernels._jit.llvm_fma``:

      g_i   = fma(A_i2, X_2, fma(A_i0, X_0, A_i1 X_1))       (dg_i likewise with t)
      M'_i  = fma(beta1, M_i, (1-beta1) g_i)
      W'_i  = sqrt( fma(beta2 W_i, W_i, (q2 g_i) g_i) )
      dM'_i = fma(beta1, t_{i+3}, (1-beta1) dg_i)
      dW'_i = fma(beta2 W_i, t_{i+6}, (q2 g_i) dg_i) / W'_i
      norm  = fma(t_j, t_j, norm)   and   S = fma(q_j, q_j, S)   (sums of squares)

  Everything else (divisions, X' and the tangent X' update, the recurrence
  differences) is unchanged. This reproduces A_sym_adam_atlas.bin,
  A_sym_adam_gallery.bin and A_sym_adam_h105_ftle.bin byte for byte on the
  build platform (checked by the tests and the shared workflows). At
  h = 1.05e-6 (beta1 = 0 and 0.272) the caption's start lies in a
  rounding-sensitive region between coexisting attractors, so the two
  arithmetics settle on different attractors; finite-time exponents of
  chaotic orbits and 609 atlas classes also differ.

Not claimed
-----------
Finite-time Lyapunov estimates and recurrence classes of floating-point
orbits; no proof of chaos, of invariant circles or tori, or of attraction.

Legacy source
-------------
investigations/symmetric_routes_to_chaos_2026-09-27/code/asym_adam_atlas.cpp
and asym_adam_gallery.cpp; lookup key of plot_asym_adam_atlas_gallery.py.
"""

from dataclasses import dataclass

import numpy as np

from ..constants import BETA, EPSILON, ONE_MINUS_BETA_RUNTIME
from ..errors import require
from ..results import ADAM_STATE_ORDER, ARITHMETIC_BINARY64, ResultBase, freeze
from ._jit import jit, jit_parallel, llvm_fma, numba_threads, prange
from .orientation import median_of
from .sweeps import FP_CONTRACT_MODES

ARITHMETIC_LEGACY_CLANG = ("IEEE binary64, round to nearest; fused multiply-adds of the legacy Apple clang "
                           "-O3 build (-ffp-contract=on), reproduced with llvm.fma; used only to reproduce "
                           "published arrays; floating-point evaluation only (no interval enclosure)")

ADAM_START = (0.3, 0.4, -0.3, 0.0, 0.0, 0.0, 0.2, 0.2, 0.2)
KIND_LABELS = ("origin", "period two", "invariant circles / tori", "chaotic dynamics", "other samples")
STATUS_NONFINITE_STATE = 1
STATUS_TANGENT_RESET = 2
ATLAS_ROW_DTYPE = np.dtype([("h", "<f8"), ("a", "<f8"), ("ftle", "<f8"), ("e1", "<f8"), ("e2", "<f8"),
                            ("kind", "<i4"), ("pad", "<i4")])
GALLERY_HEADER_DTYPE = np.dtype([("h", "<f8"), ("a", "<f8"), ("ftle", "<f8"), ("burn", "<i4"),
                                 ("measure", "<i4"), ("kept", "<i4"), ("pad", "<i4")])
ADAM_MAP_CONVENTION = ("G_beta1(X,M,W): g=A X, M'=beta1 M+(1-beta1) g, W'=sqrt(beta2 W*W+(1-beta2) g*g), "
                       "X'=X-M'/(W'+eps/h); code name F == paper name G_beta1; P = G o G")


# ---------------------------------------------------------------------------
# compiled kernels (FMA-free reference arithmetic)
# ---------------------------------------------------------------------------
@jit
def adam_step9(z, t, beta1, h, a, beta2, q2, eps, w_floor, tangent):
    """One G_{beta1} step in place (module docstring equations), optionally with its tangent.

    Inputs
    ------
    z        : (9,) float64 state, overwritten by G(z)
    t        : (9,) float64 tangent vector, overwritten by DG(z) t when ``tangent``
    beta1, h : momentum and learning rate
    a        : (3,3) float64 Hessian
    beta2, q2, eps : map constants (q2 = 1-beta2 as a binary64 value)
    w_floor  : W' below which dW' is set to 0
    tangent  : bool

    Outputs
    -------
    None (in place).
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
    for j in range(9):
        t[j] = 0.0
    t[0] = 1.0


@jit
def _guard_atlas(norm, t, norm_floor):
    """asym_adam_atlas.cpp guard and renormalization; returns (norm used, 1 if the tangent was reset)."""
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
    """asym_adam_gallery.cpp guard and renormalization; returns the norm used."""
    if not (norm > 0) or not np.isfinite(norm):
        norm = 1.0
        _reset_tangent(t)
    for j in range(9):
        t[j] /= norm
    return norm


@jit
def _sum_squares(v):
    s = 0.0
    for j in range(v.shape[0]):
        s += v[j] * v[j]
    return s


@jit
def _max_state_norm(tail):
    """max(1, max_k ||q_k||_2) with plain sums of squares (std::max semantics: NaN never wins)."""
    maxnorm = 1.0
    for k in range(tail.shape[0]):
        r = np.sqrt(_sum_squares(tail[k]))
        if maxnorm < r:
            maxnorm = r
    return maxnorm


@jit
def _tail_recurrence(tail, maxnorm):
    """(e1, e2) of the stored tail, both lags over k = 2..m-1 (legacy quirk; module docstring)."""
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
    """Class 0..4 of the 2026-09-30 rule eq:two-parameter-classification (module docstring)."""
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
    """STATUS_NONFINITE_STATE if the final state or any stored tail entry is not finite, else 0."""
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
    """Write (ftle, e1, e2, kind, status) of one atlas cell into ``out``."""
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
def atlas_cell(start, beta1, h, a, beta2, q2, eps, w_floor, norm_floor, burn, measure, tail_length,
               lam_thr, rec_thr, out):
    """One atlas sample of asym_adam_atlas.cpp (FMA-free).

    Inputs
    ------
    start          : (9,) initial state
    beta1, h, a    : parameters and (3,3) Hessian
    beta2, q2, eps, w_floor, norm_floor : map constants and guards
    burn, measure  : discarded G steps and G steps of the exponent window
    tail_length    : stored final states (m = 128)
    lam_thr, rec_thr : class thresholds (1e-3, 1e-6)
    out            : (5,) float64 output

    Outputs
    -------
    out = (ftle per G step, e1, e2, kind 0..4, status bits) (module docstring).
    """
    z = start.copy()
    t = np.zeros(9)
    t[0] = 1.0
    for _k in range(burn):
        adam_step9(z, t, beta1, h, a, beta2, q2, eps, w_floor, False)
    tail = np.zeros((tail_length, 9))
    acc = 0.0
    resets = 0
    for k in range(measure):
        adam_step9(z, t, beta1, h, a, beta2, q2, eps, w_floor, True)
        norm, reset = _guard_atlas(np.sqrt(_sum_squares(t)), t, norm_floor)
        resets += reset
        acc += np.log(norm)
        if k >= measure - tail_length:
            for j in range(9):
                tail[k - (measure - tail_length), j] = z[j]
    _finish_cell(acc, measure, z, tail, _max_state_norm(tail), resets, lam_thr, rec_thr, out)


@jit_parallel
def _atlas_all(hs, beta1s, start, a, beta2, q2, eps, w_floor, norm_floor, burn, measure, tail_length,
               lam_thr, rec_thr, out):
    nh = hs.shape[0]
    ncell = beta1s.shape[0] * nh
    for cell in prange(ncell):
        ia = cell // nh
        ih = cell - ia * nh
        atlas_cell(start, beta1s[ia], hs[ih], a, beta2, q2, eps, w_floor, norm_floor, burn, measure,
                   tail_length, lam_thr, rec_thr, out[cell])


@jit
def gallery_orbit(start, beta1, h, a, beta2, q2, eps, w_floor, burn, measure, kept, out):
    """One gallery orbit of asym_adam_gallery.cpp (FMA-free).

    Inputs
    ------
    start, beta1, h, a, beta2, q2, eps, w_floor : as in ``atlas_cell``
    burn, measure : discarded G steps and G steps after the burn
    kept          : number of final states stored
    out           : (kept, 2) float64 output

    Outputs
    -------
    out[k] = (X1, X2) after G step burn + measure - kept + k + 1.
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
    for e in prange(hs.shape[0]):
        gallery_orbit(start, beta1s[e], hs[e], a, beta2, q2, eps, w_floor, burn, measures[e], kept, out[e])


@jit
def ftle_gallery_guard(start, beta1, h, a, beta2, q2, eps, w_floor, burn, measure):
    """Leading FTLE of asym_adam_gallery.cpp (second part) with its norm guard (FMA-free).

    Inputs
    ------
    start, beta1, h, a, beta2, q2, eps, w_floor : as in ``atlas_cell``
    burn, measure : discarded G steps and G steps of the exponent

    Outputs
    -------
    float, the mean log growth per G step over ``measure`` steps.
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
    for e in prange(beta1s.shape[0]):
        out[e] = ftle_gallery_guard(start, beta1s[e], h, a, beta2, q2, eps, w_floor, burn, measure)


@jit
def ftle_windows(start, beta1, h, a, beta2, q2, eps, w_floor, norm_floor, burn, window, out):
    """Consecutive-window leading FTLEs with the atlas guard (FMA-free).

    Inputs
    ------
    start, beta1, h, a, beta2, q2, eps, w_floor, norm_floor : as in ``atlas_cell``
    burn   : G steps before the first window
    window : G steps per window
    out    : (count,) float64 output

    Outputs
    -------
    out[w] = mean log growth per G step in window w; the tangent is carried
    across windows. With burn = 12,000 and window = 8,000, out[0] equals the
    atlas exponent of the same (h, beta1) bit for bit.
    """
    z = start.copy()
    t = np.zeros(9)
    t[0] = 1.0
    for _k in range(burn):
        adam_step9(z, t, beta1, h, a, beta2, q2, eps, w_floor, False)
    for w in range(out.shape[0]):
        acc = 0.0
        for _k in range(window):
            adam_step9(z, t, beta1, h, a, beta2, q2, eps, w_floor, True)
            norm, _reset = _guard_atlas(np.sqrt(_sum_squares(t)), t, norm_floor)
            acc += np.log(norm)
        out[w] = acc / window


# ---------------------------------------------------------------------------
# legacy_clang kernels: the fused multiply-adds of the legacy build (module docstring)
# ---------------------------------------------------------------------------
@jit
def adam_step9_clang(z, t, beta1, h, a, beta2, q2, eps, w_floor, tangent):
    """``adam_step9`` with the legacy clang contraction (fp_contract='legacy_clang').

    Inputs
    ------
    As ``adam_step9``.

    Outputs
    -------
    None (in place); the fused multiply-adds are listed in the module docstring.
    """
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
def _sum_squares_clang(v):
    s = 0.0
    for j in range(v.shape[0]):
        s = llvm_fma(v[j], v[j], s)
    return s


@jit
def _max_state_norm_clang(tail):
    """``_max_state_norm`` with the fused sums of squares."""
    maxnorm = 1.0
    for k in range(tail.shape[0]):
        r = np.sqrt(_sum_squares_clang(tail[k]))
        if maxnorm < r:
            maxnorm = r
    return maxnorm


@jit
def atlas_cell_clang(start, beta1, h, a, beta2, q2, eps, w_floor, norm_floor, burn, measure, tail_length,
                     lam_thr, rec_thr, out):
    """``atlas_cell`` with the legacy clang contraction (state and tangent norms fused, differences not).

    Inputs
    ------
    As ``atlas_cell``.

    Outputs
    -------
    As ``atlas_cell``. The recurrence differences, median, classification and
    status are the shared FMA-free helpers (``_finish_cell``), as in the
    legacy build, where those statements contain no fusible product.
    """
    z = start.copy()
    t = np.zeros(9)
    t[0] = 1.0
    for _k in range(burn):
        adam_step9_clang(z, t, beta1, h, a, beta2, q2, eps, w_floor, False)
    tail = np.zeros((tail_length, 9))
    acc = 0.0
    resets = 0
    for k in range(measure):
        adam_step9_clang(z, t, beta1, h, a, beta2, q2, eps, w_floor, True)
        norm, reset = _guard_atlas(np.sqrt(_sum_squares_clang(t)), t, norm_floor)
        resets += reset
        acc += np.log(norm)
        if k >= measure - tail_length:
            for j in range(9):
                tail[k - (measure - tail_length), j] = z[j]
    _finish_cell(acc, measure, z, tail, _max_state_norm_clang(tail), resets, lam_thr, rec_thr, out)


@jit_parallel
def _atlas_all_clang(hs, beta1s, start, a, beta2, q2, eps, w_floor, norm_floor, burn, measure, tail_length,
                     lam_thr, rec_thr, out):
    nh = hs.shape[0]
    ncell = beta1s.shape[0] * nh
    for cell in prange(ncell):
        ia = cell // nh
        ih = cell - ia * nh
        atlas_cell_clang(start, beta1s[ia], hs[ih], a, beta2, q2, eps, w_floor, norm_floor, burn, measure,
                         tail_length, lam_thr, rec_thr, out[cell])


@jit
def gallery_orbit_clang(start, beta1, h, a, beta2, q2, eps, w_floor, burn, measure, kept, out):
    """``gallery_orbit`` with the legacy clang contraction.

    Inputs
    ------
    As ``gallery_orbit``.

    Outputs
    -------
    As ``gallery_orbit``.
    """
    z = start.copy()
    t = np.zeros(9)
    for _k in range(burn):
        adam_step9_clang(z, t, beta1, h, a, beta2, q2, eps, w_floor, False)
    for k in range(measure):
        adam_step9_clang(z, t, beta1, h, a, beta2, q2, eps, w_floor, False)
        if k >= measure - kept:
            out[k - (measure - kept), 0] = z[0]
            out[k - (measure - kept), 1] = z[1]


@jit_parallel
def _gallery_all_clang(hs, beta1s, measures, start, a, beta2, q2, eps, w_floor, burn, kept, out):
    for e in prange(hs.shape[0]):
        gallery_orbit_clang(start, beta1s[e], hs[e], a, beta2, q2, eps, w_floor, burn, measures[e], kept, out[e])


@jit
def ftle_gallery_guard_clang(start, beta1, h, a, beta2, q2, eps, w_floor, burn, measure):
    """``ftle_gallery_guard`` with the legacy clang contraction.

    Inputs
    ------
    As ``ftle_gallery_guard``.

    Outputs
    -------
    As ``ftle_gallery_guard``.
    """
    z = start.copy()
    t = np.zeros(9)
    t[0] = 1.0
    for _k in range(burn):
        adam_step9_clang(z, t, beta1, h, a, beta2, q2, eps, w_floor, False)
    acc = 0.0
    for _k in range(measure):
        adam_step9_clang(z, t, beta1, h, a, beta2, q2, eps, w_floor, True)
        acc += np.log(_guard_gallery(np.sqrt(_sum_squares_clang(t)), t))
    return acc / measure


@jit_parallel
def _ftle_scan_all_clang(beta1s, h, start, a, beta2, q2, eps, w_floor, burn, measure, out):
    for e in prange(beta1s.shape[0]):
        out[e] = ftle_gallery_guard_clang(start, beta1s[e], h, a, beta2, q2, eps, w_floor, burn, measure)


# ---------------------------------------------------------------------------
# options and results
# ---------------------------------------------------------------------------
def _validate_map_constants(area, beta2, one_minus_beta2, epsilon, w_floor, fp_contract):
    require(fp_contract in FP_CONTRACT_MODES, f"rmsprop_dynamics:{area}:BadContract", f"fp_contract={fp_contract!r}")
    require(0.0 <= beta2 < 1.0 and one_minus_beta2 > 0, f"rmsprop_dynamics:{area}:BadBeta2",
            f"beta2={beta2}, 1-beta2={one_minus_beta2}")
    require(epsilon > 0, f"rmsprop_dynamics:{area}:BadEpsilon", f"epsilon={epsilon}")
    require(w_floor >= 0, f"rmsprop_dynamics:{area}:BadFloor", f"w_floor={w_floor}")


def _hessian(a, area):
    a = np.ascontiguousarray(a, dtype=np.float64)
    require(a.shape == (3, 3) and np.all(np.isfinite(a)), f"rmsprop_dynamics:{area}:WrongShape",
            f"a must be a finite 3x3 matrix, got shape {a.shape}")
    return a


def _arithmetic(fp_contract):
    return ARITHMETIC_BINARY64 if fp_contract == "off" else ARITHMETIC_LEGACY_CLANG


@dataclass(frozen=True)
class AdamAtlasOptions:
    """Options of ``adam_atlas`` (defaults = asym_adam_atlas.cpp and the 2026-09-30 Figure 18 caption).

    Fields
    ------
    h_low, h_high     scaled endpoints of the uniform h grid (0.10, 3.20)
    h_intervals       number of intervals (192, i.e. 193 values)
    h_unit            unit of the scaled grid (1e-6); h_i = (h_low+(h_high-h_low) i/n) h_unit
    h_extra           learning rates appended after the grid (1.92e-6, 3.00e-6)
    beta1_max         largest momentum (0.9)
    beta1_intervals   number of beta1 intervals, at least 1 (180, i.e. 181 values); beta1_k = (0.9 k)/180
    burn              discarded G steps (12,000)
    measure           G steps of the exponent window (8,000)
    tail              final states used by the recurrence errors (128)
    start             initial state (X, M, W) = ((0.3,0.4,-0.3), 0, (0.2,0.2,0.2))
    ftle_threshold    |lambda| threshold of the classes (1e-3 per G step)
    recurrence_threshold  e_1, e_2 threshold (1e-6)
    norm_floor        replacement of a zero tangent norm (1e-300)
    w_floor           W' below which dW' is set to 0 in the tangent step (1e-300)
    beta2             second-moment decay (0.98)
    one_minus_beta2   binary64 value of 1-beta2 (1.0-0.98 evaluated at run time,
                      0x1.47ae147ae1480p-6, as in the C++ constexpr (1-b2))
    epsilon           regularizer (1e-7)
    fp_contract       'off' (default; FMA-free reference arithmetic) or 'legacy_clang'
                      (fused multiply-adds of the legacy build; only to reproduce the
                      published arrays; module docstring)
    """

    h_low: float = 0.10
    h_high: float = 3.20
    h_intervals: int = 192
    h_unit: float = 1e-6
    h_extra: tuple = (1.92e-6, 3.00e-6)
    beta1_max: float = 0.9
    beta1_intervals: int = 180
    burn: int = 12_000
    measure: int = 8_000
    tail: int = 128
    start: tuple = ADAM_START
    ftle_threshold: float = 1e-3
    recurrence_threshold: float = 1e-6
    norm_floor: float = 1e-300
    w_floor: float = 1e-300
    beta2: float = BETA
    one_minus_beta2: float = ONE_MINUS_BETA_RUNTIME
    epsilon: float = EPSILON
    fp_contract: str = "off"

    def __post_init__(self):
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
        """Learning rates in legacy order (uniform grid, then ``h_extra``).

        Inputs
        ------
        None (uses the fields).

        Outputs
        -------
        (h_intervals + 1 + len(h_extra),) float64, legacy operation order
        ((h_low + (h_high - h_low) i / n) h_unit).
        """
        n = self.h_intervals
        grid = [(self.h_low + (self.h_high - self.h_low) * i / n) * self.h_unit for i in range(n + 1)]
        return np.array(grid + list(self.h_extra), dtype=np.float64)

    def beta1_grid(self):
        """Momenta in legacy order.

        Inputs
        ------
        None (uses the fields).

        Outputs
        -------
        (beta1_intervals + 1,) float64 with beta1_k = (beta1_max k)/beta1_intervals.
        """
        n = self.beta1_intervals
        return np.array([self.beta1_max * k / n for k in range(n + 1)], dtype=np.float64)


@dataclass(frozen=True)
class AdamAtlasResult(ResultBase):
    """Output of ``adam_atlas``.

    Fields (besides ResultBase)
    ------
    h_grid, beta1_grid   learning rates (legacy order) and momenta
    h, beta1             (n_cell,) parameters of each row (row = i_beta1 n_h + i_h)
    ftle                 (n_cell,) leading FTLE per G step over ``measure`` steps
    e1, e2               (n_cell,) recurrence errors
    kind                 (n_cell,) int32 class 0..4 (module docstring), read-only
    status               (n_cell,) int32 bits: 1 non-finite state or tail, 2 tangent reset, read-only
    time_unit            'G step'
    """

    h_grid: np.ndarray = None
    beta1_grid: np.ndarray = None
    h: np.ndarray = None
    beta1: np.ndarray = None
    ftle: np.ndarray = None
    e1: np.ndarray = None
    e2: np.ndarray = None
    kind: np.ndarray = None
    status: np.ndarray = None
    time_unit: str = "G step"

    def counts(self):
        """Number of cells per class.

        Inputs
        ------
        None.

        Outputs
        -------
        dict class (0..4) -> number of cells.
        """
        return {k: int(np.count_nonzero(self.kind == k)) for k in range(5)}

    def diverged(self):
        """Number of cells whose final state or stored tail is not finite (status bit 1).

        Inputs
        ------
        None.

        Outputs
        -------
        int.
        """
        return int(np.count_nonzero(self.status & STATUS_NONFINITE_STATE))

    def kind_map(self):
        """Class map with columns sorted by h (legacy plot order).

        Inputs
        ------
        None.

        Outputs
        -------
        (h_sorted (n_h,), beta1_grid (n_beta1,), kind (n_beta1, n_h)).
        """
        nh = self.h_grid.shape[0]
        kind = np.asarray(self.kind).reshape(self.beta1_grid.shape[0], nh)
        order = np.argsort(self.h_grid)
        return self.h_grid[order], self.beta1_grid, kind[:, order]

    def cell(self, h, beta1):
        """Row index of the sample with learning rate ``h`` and momentum ``beta1``.

        Inputs
        ------
        h, beta1 : floats equal (bit for bit) to a grid value

        Outputs
        -------
        int row; rmsprop_dynamics:adam_atlas:NoSuchCell when there is no unique match.
        """
        rows = np.flatnonzero((self.h == h) & (self.beta1 == beta1))
        require(rows.size == 1, "rmsprop_dynamics:adam_atlas:NoSuchCell", f"no unique cell h={h}, beta1={beta1}")
        return int(rows[0])

    def legacy_bytes(self):
        """Rows in the legacy A_sym_adam_atlas.bin layout.

        Inputs
        ------
        None.

        Outputs
        -------
        bytes of struct {h, a, ftle, e1, e2 (f8); kind, pad (i4)} per row (48 bytes);
        the status column is not part of the legacy layout.
        """
        rows = np.zeros(self.h.shape[0], dtype=ATLAS_ROW_DTYPE)
        rows["h"], rows["a"], rows["ftle"] = self.h, self.beta1, self.ftle
        rows["e1"], rows["e2"], rows["kind"] = self.e1, self.e2, self.kind
        return rows.tobytes()


def adam_atlas(a, options=AdamAtlasOptions(), threads=0):
    """Classify autonomous-Adam orbits on the (h, beta1) grid (v1 data of Figure 17).

    Inputs
    ------
    a       : (3,3) float64 Hessian (A_sym)
    options : AdamAtlasOptions
    threads : numba threads (0 = numba default; ``kernels._jit.numba_threads``)

    Outputs
    -------
    AdamAtlasResult (schema 'rmsprop-adam-atlas-v1'), rows in legacy order,
    with the per-cell ``status``. Raises rmsprop_dynamics:adam_atlas:NonFinite if
    an exponent is not finite (a diverged orbit may still have a finite
    exponent: see ``status`` and ``AdamAtlasResult.diverged``).

    Legacy source
    -------------
    asym_adam_atlas.cpp main (A_sym_adam_atlas.bin).
    """
    a = _hessian(a, "adam_atlas")
    hs = options.h_grid()
    beta1s = options.beta1_grid()
    out = np.zeros((beta1s.shape[0] * hs.shape[0], 5))
    kernel = _atlas_all if options.fp_contract == "off" else _atlas_all_clang
    with numba_threads(threads):
        kernel(hs, beta1s, np.array(options.start, dtype=np.float64), a, options.beta2, options.one_minus_beta2,
               options.epsilon, options.w_floor, options.norm_floor, options.burn, options.measure, options.tail,
               options.ftle_threshold, options.recurrence_threshold, out)
    require(np.isfinite(out[:, 0]).all(), "rmsprop_dynamics:adam_atlas:NonFinite", "non-finite exponent")
    h_rows = np.tile(hs, beta1s.shape[0])
    beta1_rows = np.repeat(beta1s, hs.shape[0])
    return AdamAtlasResult(
        schema="rmsprop-adam-atlas-v1", map_convention=ADAM_MAP_CONVENTION, state_order=ADAM_STATE_ORDER,
        arithmetic=_arithmetic(options.fp_contract),
        h_grid=freeze(hs), beta1_grid=freeze(beta1s), h=freeze(h_rows), beta1=freeze(beta1_rows),
        ftle=freeze(out[:, 0]), e1=freeze(out[:, 1]), e2=freeze(out[:, 2]),
        kind=freeze(out[:, 3].astype(np.int32), dtype=None), status=freeze(out[:, 4].astype(np.int32), dtype=None))


LEGACY_GALLERY_GROUPS = (
    (1.92e-6, (0.0, .01, .02, .025, .05, .10, .15, .20, .25, .30, .4, .5, .6, .7, .8, .9)),
    (3e-6, (0.0, .01, .02, .05, .10, .15, .20, .25, .30, .4, .5, .6, .7, .8, .9)),
    (1.05e-6, (0.0, .02, .10, .30, .50, .65, .70, .72, .73, .270, .272, .274, .276, .278, .280)),
)


@dataclass(frozen=True)
class AdamGalleryOptions:
    """Options of ``adam_gallery`` (defaults = asym_adam_gallery.cpp and the 2026-09-30 S7-S13, S15 captions).

    Fields
    ------
    groups            ((h, (beta1, ...)), ...) in legacy order (46 orbits)
    burn              discarded G steps (100,000)
    measure           G steps after the burn (240,000)
    measure_overrides ((h, measure), ...) exceptions (h = 1.05e-6 uses 50,000)
    kept              final states whose (X1, X2) are stored (50,000)
    start             initial state ((0.3,0.4,-0.3), 0, (0.2,0.2,0.2))
    w_floor           W' threshold of the tangent formula (unused without tangents; kept for the kernel)
    beta2, one_minus_beta2, epsilon   map constants (0.98, run-time 1.0-0.98, 1e-7)
    fp_contract       'off' (default, FMA-free reference) or 'legacy_clang' (reproduces the legacy file)
    """

    groups: tuple = LEGACY_GALLERY_GROUPS
    burn: int = 100_000
    measure: int = 240_000
    measure_overrides: tuple = ((1.05e-6, 50_000),)
    kept: int = 50_000
    start: tuple = ADAM_START
    w_floor: float = 1e-300
    beta2: float = BETA
    one_minus_beta2: float = ONE_MINUS_BETA_RUNTIME
    epsilon: float = EPSILON
    fp_contract: str = "off"

    def __post_init__(self):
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
        """Orbits in legacy order.

        Inputs
        ------
        None (uses the fields).

        Outputs
        -------
        list of (h, beta1, measure) triples.
        """
        overrides = dict(self.measure_overrides)
        return [(float(h), float(b), int(overrides.get(h, self.measure))) for h, betas in self.groups for b in betas]


def gallery_key(h, beta1):
    """Legacy lookup key of plot_asym_adam_atlas_gallery.py.

    Inputs
    ------
    h, beta1 : floats

    Outputs
    -------
    (round(h 1e8), round(beta1 1000)) as a tuple of ints.
    """
    return (round(float(h) * 1e8), round(float(beta1) * 1000))


@dataclass(frozen=True)
class AdamGalleryResult(ResultBase):
    """Output of ``adam_gallery``.

    Fields (besides ResultBase)
    ------
    h, beta1   (n,) parameters of each orbit (legacy order)
    burn       discarded G steps
    measure    (n,) int64 G steps after the burn (read-only)
    kept       stored final states
    xy         (n, kept, 2) X1, X2 of the final ``kept`` states (consecutive G steps)
    """

    h: np.ndarray = None
    beta1: np.ndarray = None
    burn: int = 0
    measure: np.ndarray = None
    kept: int = 0
    xy: np.ndarray = None

    def panel(self, h, beta1):
        """The stored orbit with parameters (h, beta1).

        Inputs
        ------
        h, beta1 : floats (matched with the legacy rounding key ``gallery_key``)

        Outputs
        -------
        (kept, 2) read-only array; rmsprop_dynamics:adam_gallery:NoSuchPanel when absent.
        """
        return self.xy[self._index(h, beta1)]

    def measure_of(self, h, beta1):
        """G steps measured after the burn for the orbit (h, beta1).

        Inputs
        ------
        h, beta1 : floats (legacy rounding key)

        Outputs
        -------
        int.
        """
        return int(self.measure[self._index(h, beta1)])

    def _index(self, h, beta1):
        key = gallery_key(h, beta1)
        for j in range(self.h.shape[0]):
            if gallery_key(self.h[j], self.beta1[j]) == key:
                return j
        require(False, "rmsprop_dynamics:adam_gallery:NoSuchPanel", f"no orbit at h={h}, beta1={beta1}")

    def legacy_bytes(self):
        """Orbits in the legacy A_sym_adam_gallery.bin layout.

        Inputs
        ------
        None.

        Outputs
        -------
        bytes: per orbit a 40-byte header {h, a, ftle=0 (f8); burn, measure, kept, pad (i4)}
        followed by kept x 2 little-endian doubles.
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
        """Arrays of the scripts/adam/compute_adam_gallery data contract.

        Inputs
        ------
        None.

        Outputs
        -------
        dict h, beta1, burn, measure, kept, xy (for ``WorkflowContext.save_npz``).
        """
        return dict(h=self.h, beta1=self.beta1, burn=np.int64(self.burn), measure=self.measure,
                    kept=np.int64(self.kept), xy=self.xy)


def load_gallery(path):
    """Read an ``AdamGalleryResult`` saved with ``to_arrays``.

    Inputs
    ------
    path : .npz of the scripts/adam/compute_adam_gallery data contract

    Outputs
    -------
    AdamGalleryResult (schema 'rmsprop-adam-gallery-v1').
    """
    with np.load(path) as data:
        return AdamGalleryResult(
            schema="rmsprop-adam-gallery-v1", map_convention=ADAM_MAP_CONVENTION, state_order=("X1", "X2"),
            h=freeze(data["h"]), beta1=freeze(data["beta1"]), burn=int(data["burn"]),
            measure=freeze(np.asarray(data["measure"], dtype=np.int64), dtype=None), kept=int(data["kept"]),
            xy=freeze(data["xy"]))


def adam_gallery(a, options=AdamGalleryOptions(), threads=0):
    """Long autonomous-Adam orbits for the orbit-cloud galleries (Figs. SM11-SM16, v1 panels of Fig. 17).

    Inputs
    ------
    a       : (3,3) float64 Hessian (A_sym)
    options : AdamGalleryOptions
    threads : numba threads (0 = numba default)

    Outputs
    -------
    AdamGalleryResult (schema 'rmsprop-adam-gallery-v1'); rmsprop_dynamics:adam_gallery:NonFinite
    if a stored state is not finite.

    Legacy source
    -------------
    asym_adam_gallery.cpp main, first part (A_sym_adam_gallery.bin).
    """
    a = _hessian(a, "adam_gallery")
    entries = options.entries()
    hs = np.array([e[0] for e in entries])
    beta1s = np.array([e[1] for e in entries])
    measures = np.array([e[2] for e in entries], dtype=np.int64)
    out = np.zeros((len(entries), options.kept, 2))
    kernel = _gallery_all if options.fp_contract == "off" else _gallery_all_clang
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
    """Options of ``adam_ftle_scan`` (defaults = asym_adam_gallery.cpp and the 2026-09-30 Fig. S14 caption).

    Fields
    ------
    h            learning rate (1.05e-6)
    count        number of momenta (81)
    beta1_step   spacing; beta1_k = k * 0.01 (legacy operation order)
    burn         discarded G steps (30,000)
    measure      G steps of the exponent (20,000)
    start, w_floor, beta2, one_minus_beta2, epsilon   as in AdamAtlasOptions
    fp_contract  'off' (default, FMA-free reference) or 'legacy_clang' (reproduces the legacy file)
    """

    h: float = 1.05e-6
    count: int = 81
    beta1_step: float = 0.01
    burn: int = 30_000
    measure: int = 20_000
    start: tuple = ADAM_START
    w_floor: float = 1e-300
    beta2: float = BETA
    one_minus_beta2: float = ONE_MINUS_BETA_RUNTIME
    epsilon: float = EPSILON
    fp_contract: str = "off"

    def __post_init__(self):
        require(self.h > 0 and self.count >= 1 and self.beta1_step > 0, "rmsprop_dynamics:adam_ftle:BadGrid",
                "h, count and beta1_step must be positive")
        require((self.count - 1) * self.beta1_step < 1.0, "rmsprop_dynamics:adam_ftle:BadGrid", "beta1 must stay < 1")
        require(self.burn >= 0 and self.measure >= 1, "rmsprop_dynamics:adam_ftle:BadWindow", "measure >= 1")
        require(len(self.start) == 9, "rmsprop_dynamics:adam_ftle:BadStart", "start must have 9 entries")
        _validate_map_constants("adam_ftle", self.beta2, self.one_minus_beta2, self.epsilon, self.w_floor,
                                self.fp_contract)

    def beta1_grid(self):
        """Momenta of the scan.

        Inputs
        ------
        None (uses the fields).

        Outputs
        -------
        (count,) float64 with beta1_k = k * beta1_step (legacy ``ia*.01``).
        """
        return np.array([k * self.beta1_step for k in range(self.count)], dtype=np.float64)


@dataclass(frozen=True)
class AdamFtleScanResult(ResultBase):
    """Output of ``adam_ftle_scan``.

    Fields (besides ResultBase)
    ------
    beta1      (n,) momenta
    ftle       (n,) leading FTLE per G step
    h          learning rate
    burn       discarded G steps
    measure    G steps of each exponent
    time_unit  'G step'
    """

    beta1: np.ndarray = None
    ftle: np.ndarray = None
    h: float = 0.0
    burn: int = 0
    measure: int = 0
    time_unit: str = "G step"

    def legacy_bytes(self):
        """(beta1, ftle) pairs in the legacy A_sym_adam_h105_ftle.bin layout.

        Inputs
        ------
        None.

        Outputs
        -------
        bytes of n x 2 little-endian doubles.
        """
        return np.ascontiguousarray(np.column_stack([self.beta1, self.ftle]), dtype="<f8").tobytes()


def adam_ftle_scan(a, options=AdamFtleScanOptions(), threads=0):
    """Leading FTLE versus beta1 at fixed h (supplementary Fig. SM17).

    Inputs
    ------
    a       : (3,3) float64 Hessian (A_sym)
    options : AdamFtleScanOptions
    threads : numba threads (0 = numba default)

    Outputs
    -------
    AdamFtleScanResult (schema 'rmsprop-adam-ftle-scan-v1'); rmsprop_dynamics:adam_ftle:NonFinite
    if an exponent is not finite.

    Legacy source
    -------------
    asym_adam_gallery.cpp main, second part (A_sym_adam_h105_ftle.bin); gallery norm guard.
    """
    a = _hessian(a, "adam_ftle")
    beta1s = options.beta1_grid()
    out = np.zeros(beta1s.shape[0])
    kernel = _ftle_scan_all if options.fp_contract == "off" else _ftle_scan_all_clang
    with numba_threads(threads):
        kernel(beta1s, options.h, np.array(options.start, dtype=np.float64), a, options.beta2,
               options.one_minus_beta2, options.epsilon, options.w_floor, options.burn, options.measure, out)
    require(np.isfinite(out).all(), "rmsprop_dynamics:adam_ftle:NonFinite", "non-finite exponent")
    return AdamFtleScanResult(schema="rmsprop-adam-ftle-scan-v1", map_convention=ADAM_MAP_CONVENTION,
                              arithmetic=_arithmetic(options.fp_contract),
                              state_order=ADAM_STATE_ORDER, beta1=freeze(beta1s), ftle=freeze(out),
                              h=float(options.h), burn=options.burn, measure=options.measure)


def adam_ftle_windows(a, h, beta1, burn, window, count, start=ADAM_START, beta2=BETA,
                      one_minus_beta2=ONE_MINUS_BETA_RUNTIME, epsilon=EPSILON, w_floor=1e-300,
                      norm_floor=1e-300):
    """Leading FTLE on ``count`` consecutive windows of ``window`` G steps after ``burn`` (FMA-free only).

    Equations
    ---------
    lambda_w = (1/window) sum_{steps of window w} log|t| with the atlas norm
    guard; the tangent vector is carried across windows (never reset).

    Inputs
    ------
    a        : (3,3) float64 Hessian
    h, beta1 : parameters
    burn, window, count : ints (burn >= 0, window >= 1, count >= 1)
    start, beta2, one_minus_beta2, epsilon, w_floor, norm_floor : as in AdamAtlasOptions

    Outputs
    -------
    (count,) float64 window exponents per G step. With burn = 12,000 and
    window = 8,000, entry 0 equals the v1 atlas exponent (2026-09-30 Figure 18) bit for bit.
    The spread of the windows measures the finite-time fluctuation of an
    8,000-step exponent.
    """
    a = _hessian(a, "adam_ftle")
    require(burn >= 0 and window >= 1 and count >= 1, "rmsprop_dynamics:adam_ftle:BadWindow",
            f"burn={burn}, window={window}, count={count}")
    require(len(start) == 9, "rmsprop_dynamics:adam_ftle:BadStart", "start must have 9 entries")
    out = np.zeros(int(count))
    ftle_windows(np.array(start, dtype=np.float64), float(beta1), float(h), a, beta2, one_minus_beta2, epsilon,
                 w_floor, norm_floor, int(burn), int(window), out)
    return out


def data_file(stem, fp_contract):
    """Data-contract file name of a shared Adam output for an arithmetic mode.

    Inputs
    ------
    stem        : 'adam_gallery', 'adam_ftle_scan' or 'adam_atlas'
    fp_contract : 'off' or 'legacy_clang'

    Outputs
    -------
    '<stem>.npz' for 'off' (the reference arithmetic), '<stem>_legacy_clang.npz' otherwise.
    """
    require(fp_contract in FP_CONTRACT_MODES, "rmsprop_dynamics:adam:BadContract", f"fp_contract={fp_contract!r}")
    require(stem in ("adam_gallery", "adam_ftle_scan", "adam_atlas"), "rmsprop_dynamics:adam:BadStem", f"stem={stem!r}")
    return f"{stem}.npz" if fp_contract == "off" else f"{stem}_{fp_contract}.npz"
