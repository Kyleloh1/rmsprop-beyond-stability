"""Normal Lyapunov exponents of circles and tori over 10^7 returns, formed in chunks.

circles.cocycle.normal_rates and tori.normal.torus_normal_rates store the whole normal cocycle,
several GB at 10^7 returns of P. Here the same cocycle matrices are formed chunk by chunk with the
library functions and pushed through the library QR chain (kernels.trajectories.qr_cocycle_chain),
carrying the frame from one chunk to the next. This is the computation of Table 1, Tables SM4 and
SM5, the torus rates of Section SM3.6 and the C0 bracket.

With l_k (k = -pull, ..., H-1) the per-step QR log growths and s_k = (k + 1/2)/H,
    weighted_j = (sum_{0<=k<H} w_k l_k,j) / (sum_{0<=k<H} w_k),   w_k = exp(-1/(s_k (1 - s_k))),
    ordinary_j = (1/H) sum_{0<=k<H} l_k,j,
each sum accumulated over consecutive chunks starting at k = -pull (chunk sums w @ l and
l.sum(axis=0)). The chunk boundaries (default 2^17 steps) are part of the summation order and must
be kept to reproduce the paper's values bit for bit; that run limited BLAS to one thread.
Rates are per return of P = G o G, column 0 the leading one. Circles use a 5 x 5 frame from
numpy default_rng(frame_seed) and phase advance 2 omega per return; tori a 4 x 4 frame and phase
advance Omega per return.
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
    """Running weighted and ordinary sums of the log growths of d columns, for several numbers of returns of P."""

    def __init__(self, horizons, d):
        """Start all sums at zero for the window lengths ``horizons`` and ``d`` columns."""
        self.horizons = tuple(int(n) for n in horizons)
        self.weighted = {n: np.zeros(d) for n in self.horizons}
        self.weight = {n: 0.0 for n in self.horizons}
        self.ordinary = {n: np.zeros(d) for n in self.horizons}

    def add(self, k, logs):
        """Add the (m, d) log growths of one chunk, with return indices k (m,).

        Negative k are the returns discarded before the measurement, and each window uses 0 <= k < horizon.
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
        """Return one dict per window length with the weighted and ordinary rates per return of P.

        A row also has the mean of the first two weighted rates (rank2_mean) and the numbers of weighted rates
        above sign_threshold and below -sign_threshold. The entries of the dict ``head`` follow horizon and pull.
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
    """Return the orthonormal (d, d) initial frame, the Q factor of a default_rng(seed) normal matrix.

    It is the frame that circles.cocycle uses.
    """
    return np.ascontiguousarray(np.linalg.qr(np.random.default_rng(seed).normal(size=(d, d)))[0])


def _validate(pull, horizons, chunk, sign_threshold):
    """Check the numbers of returns, the chunk size and the sign threshold."""
    require(int(pull) >= 0 and int(chunk) >= 1, "rmsprop_dynamics:streamed_normal:BadLengths",
            f"pull={pull}, chunk={chunk}")
    require(len(horizons) >= 1 and all(int(n) >= 2 for n in horizons), "rmsprop_dynamics:streamed_normal:BadHorizons",
            f"horizons={horizons}")
    require(sign_threshold >= 0, "rmsprop_dynamics:streamed_normal:BadThreshold", f"sign_threshold={sign_threshold}")


def streamed_circle_normal_rates(k1, k2, omega, h, spec, phase=0.0, grid=16384, pull=PAPER_PULL,
                                 horizons=PAPER_HORIZONS, frame_seed=2, sign_threshold=1e-7, chunk=CHUNK,
                                 splines=None):
    """Compute the weighted and ordinary normal rates of a circle pair, forming the cocycle chunk by chunk.

    k1, k2 are the (M, 6) samples of the pair. Returns one dict per horizon with the keys of the
    circles.cocycle.normal_rates rows; rates and the sign threshold are per return of P. ``phase`` is the
    start angle, ``pull`` the discarded returns, and ``splines`` optionally reuses a SplineCircle of k1 at grid.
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
    """Compute the normal rates of a circle pair at several start phases, forming the cocycle chunk by chunk.

    Returns a ``NormalRateTrialsResult`` with one row per phase and horizon (all horizons of the first phase
    first) and the fields of circles.cocycle.normal_rate_trials. All phases share one spline, and the phase
    in ``options`` is ignored. Rates are per return of P.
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
    """Periodic cubic splines of K, D_1 K and D_2 K of a torus, for evaluation at arbitrary angles.

    Each field is first resampled by Fourier interpolation on an (n1, n2) grid.
    """

    def __init__(self, K, n1, n2):
        """Compute the spline coefficients of the torus K, shape (m1, m2, 6), on an (n1, n2) grid."""
        self.n1, self.n2 = int(n1), int(n2)
        self.coefficients = []
        for order in (None, 0, 1):
            src = K if order is None else fourier2.spectral_derivative(K, order)
            fine = fourier2.resize(src, self.n1, self.n2)
            self.coefficients.append([spline_filter(fine[:, :, j], order=3, mode="grid-wrap") for j in range(6)])

    def values(self, coords):
        """Return [K, D_1 K, D_2 K] as (m, 6) arrays at (2, m) grid coordinates phase_i n_i/(2 pi)."""
        return [np.stack([map_coordinates(c, coords, order=3, prefilter=False, mode="grid-wrap") for c in field],
                         axis=1) for field in self.coefficients]


def _coords(phase, t, omega, n1, n2):
    """Return the angles phase + t omega mod 2 pi, shape (m, 2), and their (2, m) coordinates on the (n1, n2) grid.

    t (m,) counts returns of P and omega is the rotation vector in radians per return.
    """
    ph = np.remainder(np.array(phase, dtype=float) + t[:, None] * omega, 2 * np.pi)
    return ph, np.stack([ph[:, 0] * n1 / (2 * np.pi), ph[:, 1] * n2 / (2 * np.pi)])


def streamed_torus_normal_rates(K, omega, h, spec, options=TorusNormalOptions(), chunk=CHUNK):
    """Compute the weighted and ordinary normal rates of an (n1, n2, 6) torus component, chunk by chunk.

    omega is the rotation vector in radians per return of P, and rates are per return. Each row of the
    returned ``TorusNormalRatesResult`` has horizon, pull, grid, phase, frame_seed, weighted (4,), ordinary
    (4,), rank2_mean, the sign counts and sign_threshold. pointwise_errors are the largest differences of
    the splines of K, D_1 K and D_2 K from direct Fourier evaluation, at the randomly chosen phases that
    tori.normal.torus_normal_cocycle also uses.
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
