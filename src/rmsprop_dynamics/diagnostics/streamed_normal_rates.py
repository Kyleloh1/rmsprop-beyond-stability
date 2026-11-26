"""Normal Lyapunov exponents of circles and tori over 10^7 returns, formed in chunks.

``circles.cocycle.normal_rates`` and ``tori.normal.torus_normal_rates`` store
the whole normal cocycle, several GB at 10^7 returns of P. Here the same
cocycle matrices are formed chunk by chunk with the library functions and
pushed through the library QR chain, carrying the frame from one chunk to the
next, so the per-step log growths are those of the library. The weighted and
ordinary sums are accumulated chunk by chunk instead of being formed by one
dot product, which changes them at the rounding level. This is the
computation of the manuscript's Table 1, Tables SM4 and SM5, the torus rates
of Section SM3 and the C0 bracket (the original ``phase2.py``),
reproduced operation for operation.

Equations
---------
With l_k (k = -pull, ..., H-1) the per-step QR log growths of the normal
cocycle (``circles.cocycle``, ``tori.normal``) and s_k = (k + 1/2)/H,

    weighted_j = (sum_{0<=k<H} w_k l_k,j) / (sum_{0<=k<H} w_k),
                 w_k = exp(-1/(s_k (1 - s_k))),
    ordinary_j = (1/H) sum_{0<=k<H} l_k,j,

where each sum is accumulated over consecutive chunks of ``chunk`` steps
starting at k = -pull (the chunk sums are w @ l and l.sum(axis=0)).

Conventions
-----------
Rates are per return of P = G o G (code F == paper G); column 0 is the
leading rate. Circles: phase advance 2 omega per return, spline grid
``grid``, frame from numpy default_rng(frame_seed) (5 x 5). Tori: phase
advance Omega per return, (n1, n2) spline grid, 4 x 4 frame. Sign counts use
the stated threshold, which is stored in every row.

Arithmetic
----------
binary64. Cocycle matrices: ``circles.cocycle.normal_cocycle_matrices`` and,
for tori, the spline, complete-QR and three-factor einsum construction of
``tori.normal.torus_normal_cocycle`` evaluated per chunk; QR chain:
``kernels.trajectories.qr_cocycle_chain``. The chunk boundaries (default
2^17 steps from k = -pull) are part of the summation order, so they must be
kept to reproduce the manuscript values bit for bit. The run that produced
the manuscript values limited BLAS to one thread.

Not claimed
-----------
Finite-horizon floating-point estimates of normal Lyapunov exponents on
interpolated parametrizations; no interval enclosure, no normal
hyperbolicity, and a sign change of a sampled rate is not a validated
bifurcation.

Legacy source
-------------
RMSProp-Dynamics/investigations/lyapunov_10m_2026-11-23/scripts/phase2.py
(Accumulator, circle_rates, TorusSplines, torus_rates), run with
PULL = 100,000 by lyapunov_uniform_10m_2026-11-24/scripts/round51_local.py.
"""

import numpy as np
from scipy.ndimage import map_coordinates, spline_filter

from ..circles.cocycle import NormalRateOptions, NormalRateTrialsResult, SplineCircle, normal_cocycle_matrices
from ..errors import require
from ..kernels.trajectories import qr_cocycle_chain
from ..numerics import fp_flags_silenced, require_finite
from ..results import freeze
from ..tori import fourier2
from ..tori.invariance import torus_return_jacobians, validate_torus
from ..tori.normal import TorusNormalOptions, TorusNormalRatesResult

CHUNK = 1 << 17
PAPER_PULL = 100_000
PAPER_HORIZONS = (1_000_000, 10_000_000)


class BirkhoffAccumulator:
    """Running weighted-Birkhoff and ordinary sums of per-step logs for several horizons.

    Inputs
    ------
    horizons : measured horizons H (returns of P)
    d        : number of QR columns
    """

    def __init__(self, horizons, d):
        self.horizons = tuple(int(n) for n in horizons)
        self.weighted = {n: np.zeros(d) for n in self.horizons}
        self.weight = {n: 0.0 for n in self.horizons}
        self.ordinary = {n: np.zeros(d) for n in self.horizons}

    def add(self, k, logs):
        """Add the per-step logs of one chunk.

        Inputs
        ------
        k    : (m,) int64 step indices (negative indices are pull-in steps)
        logs : (m, d) per-step log growths

        Outputs
        -------
        None (the sums of every horizon are updated).
        """
        for n in self.horizons:
            sel = (k >= 0) & (k < n)
            if not sel.any():
                continue
            s = (k[sel] + .5) / n
            w = np.exp(-1 / (s * (1 - s)))
            self.weighted[n] += w @ logs[sel]
            self.weight[n] += w.sum()
            self.ordinary[n] += logs[sel].sum(axis=0)

    def rows(self, pull, sign_threshold, head):
        """One row per horizon with the weighted and ordinary rates.

        Inputs
        ------
        pull           : discarded returns (stored in the rows)
        sign_threshold : |rate| beyond which a weighted rate is counted as a sign
        head           : dict of trial labels placed after horizon and pull

        Outputs
        -------
        list of dicts with keys horizon, pull, the ``head`` keys, weighted,
        ordinary, rank2_mean, count_positive, count_negative, sign_threshold.
        """
        out = []
        for n in self.horizons:
            rates = self.weighted[n] / self.weight[n]
            out.append(dict(horizon=n, pull=int(pull), **head, weighted=rates.tolist(),
                            ordinary=(self.ordinary[n] / n).tolist(), rank2_mean=float(rates[:2].mean()),
                            count_positive=int(np.sum(rates > sign_threshold)),
                            count_negative=int(np.sum(rates < -sign_threshold)),
                            sign_threshold=float(sign_threshold)))
        return out


def initial_frame(d, seed):
    """Orthonormal initial frame of the normal QR chain.

    Inputs
    ------
    d    : dimension of the normal cocycle
    seed : numpy default_rng seed

    Outputs
    -------
    (d, d) C-contiguous Q factor of a standard normal matrix (as ``circles.cocycle.cocycle_rates``).
    """
    return np.ascontiguousarray(np.linalg.qr(np.random.default_rng(seed).normal(size=(d, d)))[0])


def _validate(pull, horizons, chunk, sign_threshold):
    require(int(pull) >= 0 and int(chunk) >= 1, "rmsprop_dynamics:streamed_normal:BadLengths",
            f"pull={pull}, chunk={chunk}")
    require(len(horizons) >= 1 and all(int(n) >= 2 for n in horizons), "rmsprop_dynamics:streamed_normal:BadHorizons",
            f"horizons={horizons}")
    require(sign_threshold >= 0, "rmsprop_dynamics:streamed_normal:BadThreshold", f"sign_threshold={sign_threshold}")


def streamed_circle_normal_rates(k1, k2, omega, h, spec, phase=0.0, grid=16384, pull=PAPER_PULL,
                                 horizons=PAPER_HORIZONS, frame_seed=2, sign_threshold=1e-7, chunk=CHUNK,
                                 splines=None):
    """Weighted and ordinary normal rates of a circle pair, accumulated chunk by chunk.

    Inputs
    ------
    k1, k2, omega, h, spec : circle pair, rotation (radians), learning rate, RMSPropMapSpec
    phase          : initial phase t_0 (radians)
    grid           : spline resolution of the cocycle (16384)
    pull           : discarded returns of P (100,000)
    horizons       : measured horizons in returns of P ((10^6, 10^7))
    frame_seed     : seed of the initial 5 x 5 frame (2)
    sign_threshold : |rate| per return counted as a sign (1e-7)
    chunk          : returns per chunk (2^17; part of the summation order)
    splines        : optional SplineCircle of k1 at ``grid`` (reused)

    Outputs
    -------
    list of rows, one per horizon, with the keys of ``circles.cocycle.normal_rates``
    rows (horizon, pull, phase, frame_seed, cocycle_grid, weighted, ordinary,
    rank2_mean, count_positive, count_negative, sign_threshold); rates per return.
    """
    _validate(pull, horizons, chunk, sign_threshold)
    splines = splines or SplineCircle(k1, grid)
    frame = initial_frame(5, frame_seed)
    accumulator = BirkhoffAccumulator(horizons, 5)
    n = max(int(v) for v in horizons)
    for start in range(-int(pull), n, int(chunk)):
        k = np.arange(start, min(start + int(chunk), n))
        theta = phase + k * 2 * omega
        matrices = normal_cocycle_matrices(k1, k2, omega, h, spec, theta, grid, splines)
        frame, logs = qr_cocycle_chain(matrices, frame)
        require_finite(logs, "rmsprop_dynamics:streamed_normal:NonFinite", "non-finite QR log growth")
        accumulator.add(k, logs)
    head = dict(phase=float(phase), frame_seed=int(frame_seed), cocycle_grid=int(grid))
    return accumulator.rows(pull, sign_threshold, head)


def streamed_circle_rate_trials(k1, k2, omega, h, spec, phases, options=NormalRateOptions(), chunk=CHUNK):
    """Chunked normal rates of a circle pair at several start phases with one shared spline.

    Inputs
    ------
    k1, k2, omega, h, spec : circle pair, rotation, learning rate, RMSPropMapSpec
    phases  : start phases (radians)
    options : NormalRateOptions (grid, pull, horizons, frame seed, sign threshold; its phase is ignored)
    chunk   : returns per chunk (2^17)

    Outputs
    -------
    NormalRateTrialsResult (schema 'rmsprop-normal-rate-trials-streamed-v1'), phase-major and
    horizon-minor, with the fields of ``circles.cocycle.normal_rate_trials``.
    """
    require(len(phases) >= 1, "rmsprop_dynamics:streamed_normal:BadPhases", "at least one phase is required")
    splines = SplineCircle(k1, options.grid)
    trials = []
    for phase in phases:
        trials.extend(streamed_circle_normal_rates(k1, k2, omega, h, spec, phase=float(phase), grid=options.grid,
                                                   pull=options.pull, horizons=tuple(options.horizons),
                                                   frame_seed=options.frame_seed,
                                                   sign_threshold=options.sign_threshold, chunk=chunk,
                                                   splines=splines))
    counts = tuple(dict(positive=t["count_positive"], negative=t["count_negative"]) for t in trials)
    leading = tuple(float(t["weighted"][0]) for t in trials)
    return NormalRateTrialsResult(schema="rmsprop-normal-rate-trials-streamed-v1", trials=tuple(trials),
                                  sign_threshold=float(options.sign_threshold), sign_counts=counts, leading=leading,
                                  leading_spread=float(np.ptp(leading)))


class TorusSplines:
    """Periodic cubic B-spline coefficients of K, D_1 K and D_2 K on an (n1, n2) grid.

    Inputs
    ------
    K      : (m1, m2, 6) torus component
    n1, n2 : interpolation grid (each field is Fourier-resized to it, as ``tori.normal``)
    """

    def __init__(self, K, n1, n2):
        self.n1, self.n2 = int(n1), int(n2)
        self.coefficients = []
        for order in (None, 0, 1):
            src = K if order is None else fourier2.spectral_derivative(K, order)
            fine = fourier2.resize(src, self.n1, self.n2)
            self.coefficients.append([spline_filter(fine[:, :, j], order=3, mode="grid-wrap") for j in range(6)])

    def values(self, coords):
        """Spline values at grid coordinates.

        Inputs
        ------
        coords : (2, m) grid coordinates (phase_i * n_i / (2 pi))

        Outputs
        -------
        [K, D_1 K, D_2 K], each an (m, 6) array.
        """
        return [np.stack([map_coordinates(c, coords, order=3, prefilter=False, mode="grid-wrap") for c in field],
                         axis=1) for field in self.coefficients]


def _coords(phase, t, omega, n1, n2):
    ph = np.remainder(np.array(phase, dtype=float) + t[:, None] * omega, 2 * np.pi)
    return ph, np.stack([ph[:, 0] * n1 / (2 * np.pi), ph[:, 1] * n2 / (2 * np.pi)])


def streamed_torus_normal_rates(K, omega, h, spec, options=TorusNormalOptions(), chunk=CHUNK):
    """Weighted and ordinary normal rates of a torus component, accumulated chunk by chunk.

    Inputs
    ------
    K       : (n1, n2, 6) torus component
    omega   : (2,) rotation vector (radians per return of P)
    h, spec : learning rate and RMSPropMapSpec (d = 3, epsilon outside)
    options : TorusNormalOptions (grid, phase, seed, pull, horizons, audit, sign threshold)
    chunk   : returns per chunk (2^17; part of the summation order)

    Outputs
    -------
    TorusNormalRatesResult (schema 'rmsprop-torus-normal-rates-streamed-v1'); each row
    has horizon, pull, grid, phase, frame_seed, weighted (4,), ordinary (4,),
    rank2_mean, count_positive, count_negative, sign_threshold. The interpolation
    audit is that of ``tori.normal.torus_normal_cocycle`` (same phases).
    """
    o = options
    _validate(o.pull, o.horizons, chunk, o.sign_threshold)
    K, omega = validate_torus(K, omega, h, spec)
    splines = TorusSplines(K, o.n1, o.n2)
    frame = initial_frame(4, o.seed)
    accumulator = BirkhoffAccumulator(o.horizons, 4)
    n = max(int(v) for v in o.horizons)
    for start in range(-int(o.pull), n, int(chunk)):
        stop = min(start + int(chunk), n)
        t = np.arange(start, stop + 1)
        _, coords = _coords(o.phase, t, omega, o.n1, o.n2)
        z, d1, d2 = splines.values(coords)
        require(np.isfinite(z).all() and np.all(z[:, 3:] > 0), "rmsprop_dynamics:streamed_normal:BadOrbit",
                "interpolated torus states must be finite with positive memory")
        Q = np.linalg.qr(np.stack([d1, d2], axis=-1), mode="complete")[0][:, :, 2:]
        M = torus_return_jacobians(z[:-1], h, spec)
        N = np.ascontiguousarray(np.einsum("nji,njk,nkl->nil", Q[1:], M, Q[:-1]))
        with fp_flags_silenced():
            frame, logs = qr_cocycle_chain(N, frame)
        require_finite(logs, "rmsprop_dynamics:streamed_normal:NonFinite", "non-finite QR log growth")
        accumulator.add(t[:-1], logs)
    head = dict(grid=[int(o.n1), int(o.n2)], phase=[float(p) for p in o.phase], frame_seed=int(o.seed))
    rows = accumulator.rows(o.pull, o.sign_threshold, head)
    indices = np.random.default_rng(o.audit_seed).integers(0, int(o.pull) + n + 1, o.audit_points)
    ph, coords = _coords(o.phase, indices - int(o.pull), omega, o.n1, o.n2)
    audit = [float(np.max(np.abs(fourier2.evaluate(K, ph[:, 0], ph[:, 1], derivative=order) - values)))
             for order, values in zip((None, 0, 1), splines.values(coords))]
    longest = [r for r in rows if r["horizon"] == n][0]
    return TorusNormalRatesResult(
        schema="rmsprop-torus-normal-rates-streamed-v1", h=float(h), omega=freeze(omega), grid=(o.n1, o.n2),
        phase=tuple(float(p) for p in o.phase), seed=int(o.seed), pull=int(o.pull), rows=tuple(rows),
        rates=freeze(longest["weighted"]), sign_threshold=float(o.sign_threshold),
        count_positive=int(longest["count_positive"]), count_negative=int(longest["count_negative"]),
        pointwise_errors=freeze(audit))
