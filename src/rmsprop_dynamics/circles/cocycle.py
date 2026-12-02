"""Normal return cocycle along a circle pair and its weighted-Birkhoff rates.

Along the P-invariant component K1, with phase advance 2 omega per P return, the 5x5 normal cocycle is
    N(t) = Q(t + 2 omega)^T DG(G(K1(t))) DG(K1(t)) Q(t), rows and columns 2..6,
where the Householder reflection Q(t) maps e_1 to the unit tangent of K1. G(K1(t)) stands in for
K2(t + omega), as in the saved runs. An orthonormal frame (QR of a standard normal matrix from
default_rng(frame_seed)) is pushed through N(phase + 2 omega k), k = -pull..n-1, with a QR after each step.
With l_k the log growth of each column after the pull-in, the rates over a horizon H are the ordinary mean
of l_k and the weighted Birkhoff average sum w_k l_k of Das, Saiki, Sander and Yorke, with
w_k proportional to exp(-1/(s_k (1 - s_k))), s_k = (k + 1/2)/H, sum w_k = 1. Rates are per P return;
``rank2_mean`` is the mean of the first two weighted rates (the log-modulus of a complex normal pair).
A rate counts as positive (negative) above +threshold (below -threshold). The periodic spline only speeds up
evaluation; ``direct_normal_cocycle`` is the reference. DP is that of model.maps; the saved values used BLAS
for A X and einsum for the product, so matrices agree with them to rounding level.
"""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline

from ..errors import require
from ..io.manifest import sha256_array
from ..kernels.trajectories import qr_cocycle_chain
from ..model.maps import rmsprop_return_jacobian
from ..numerics import require_finite
from ..results import ResultBase
from . import fourier


def householder_normal(tangent):
    """Return the Householder reflections H = I - 2 u u^T with H e_1 = T/|T| for (n, 6) tangents T.

    The result has shape (n, 6, 6), and columns 2..6 of H are an orthonormal basis of the space normal
    to T. Undefined when T/|T| = e_1 exactly.
    """
    tangent = tangent / np.linalg.norm(tangent, axis=-1, keepdims=True)
    e1 = np.zeros(6)
    e1[0] = 1.0
    u = tangent - e1
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    return np.eye(6)[None] - 2 * u[:, :, None] * u[:, None, :]


def periodic_spline(K, grid):
    """Return the periodic cubic spline on [0, 2 pi] through (M, d) grid data K resampled to ``grid`` nodes."""
    values = fourier.resample(K, grid)
    values = np.vstack([values, values[0]])
    return CubicSpline(np.linspace(0, 2 * np.pi, grid + 1), values, bc_type="periodic")


class SplineCircle:
    """Periodic splines ``position`` and ``tangent`` of K1 and dK1/dtheta, kept for repeated evaluation.

    ``k1_sha256`` hashes K1 so that ``require_matches`` refuses use with another K1 or grid.
    """

    def __init__(self, k1, grid=16384):
        """Build the two splines of the (M, 6) grid ``k1`` on ``grid`` nodes."""
        require(int(grid) >= 16, "rmsprop_dynamics:circles:BadGrid", f"grid={grid}")
        k1 = np.ascontiguousarray(k1, dtype=float)
        self.grid = int(grid)
        self.k1_sha256 = sha256_array(k1)
        self.position = periodic_spline(k1, self.grid)
        self.tangent = periodic_spline(fourier.spectral_derivative(k1), self.grid)

    def require_matches(self, k1, grid):
        """Raise rmsprop_dynamics:circles:SplineMismatch unless the splines were built from ``k1`` on ``grid`` nodes."""
        require(self.grid == int(grid) and self.k1_sha256 == sha256_array(np.ascontiguousarray(k1, dtype=float)),
                "rmsprop_dynamics:circles:SplineMismatch", "SplineCircle was built from another K1 or grid")


def normal_cocycle_matrices(k1, k2, omega, h, spec, theta, grid=16384, splines=None):
    """Return the 5x5 normal cocycle matrices N(theta) of one P return, shape (n, 5, 5), C-contiguous.

    ``theta`` (n,) are phases in radians. K1 and its tangent are evaluated with ``splines``, built here from
    K1 and ``grid`` when None. ``k2`` is not used, since G(K1(t)) replaces K2(t + omega).
    """
    if splines is None:
        splines = SplineCircle(k1, grid)
    splines.require_matches(k1, grid)
    t0 = np.remainder(theta, 2 * np.pi)
    z = splines.position(t0)
    q0 = householder_normal(splines.tangent(t0))[:, :, 1:]
    q1 = householder_normal(splines.tangent(np.remainder(theta + 2 * omega, 2 * np.pi)))[:, :, 1:]
    a = rmsprop_return_jacobian(z, h, spec)
    return np.ascontiguousarray(np.einsum("nji,njk,nkl->nil", q1, a, q0))


def direct_normal_cocycle(k1, k2, omega, h, spec, theta):
    """Return the 5x5 normal cocycle matrices N(theta), shape (n, 5, 5), by direct Fourier interpolation.

    This is the reference for ``normal_cocycle_matrices``, which uses splines; ``k2`` is not used.
    """
    theta = np.atleast_1d(np.asarray(theta, dtype=float))
    tangent_grid = fourier.spectral_derivative(k1)
    z1 = fourier.evaluate_grid(k1, theta)
    q0 = householder_normal(fourier.evaluate_grid(tangent_grid, theta))[:, :, 1:]
    q1 = householder_normal(fourier.evaluate_grid(tangent_grid, theta + 2 * omega))[:, :, 1:]
    a = rmsprop_return_jacobian(z1, h, spec)
    out = np.einsum("nji,njk,nkl->nil", q1, a, q0)
    return require_finite(out, "rmsprop_dynamics:circles:NonFinite", "non-finite direct normal cocycle")


def birkhoff_weights(size):
    """Return the ``size`` weights of the weighted Birkhoff average, summing to 1.

    The formula is at the top of this module; the weights at the ends may underflow to 0.
    """
    s = (np.arange(size) + .5) / size
    weights = np.exp(-1 / (s * (1 - s)))
    return weights / weights.sum()


@dataclass(frozen=True)
class NormalRateOptions:
    """Settings of ``normal_rates``: the orbit, the starting frame, and the averaging windows."""


    phase: float = 0.0  # initial phase t_0 (radians)
    frame_seed: int = 2  # default_rng seed of the initial 5x5 frame
    grid: int = 16384  # spline resolution of the cocycle
    pull: int = 8192  # discarded pull-in steps
    horizons: tuple = (65536, 131072, 262144)  # measured horizons in P returns
    sign_threshold: float = 1e-6  # |rate| per P return beyond which a rate is counted; scripts pass their own

    def __post_init__(self):
        """Check that the horizons are positive and the other lengths and the threshold are not negative."""
        require(len(self.horizons) >= 1 and all(int(n) > 0 for n in self.horizons),
                "rmsprop_dynamics:circles:BadHorizons", f"horizons={self.horizons}")
        require(int(self.pull) >= 0, "rmsprop_dynamics:circles:BadPull", f"pull={self.pull}")
        require(self.sign_threshold >= 0, "rmsprop_dynamics:circles:BadThreshold", f"{self.sign_threshold}")


@dataclass(frozen=True)
class NormalRatesResult(ResultBase):
    """Normal rates of a circle pair per P return, from ``normal_rates``; one row per horizon.

    Keys of a row: horizon, pull, phase, frame_seed, cocycle_grid, weighted and ordinary (5 rates each),
    rank2_mean, count_positive, count_negative, sign_threshold.
    """

    rows: tuple = ()
    time_unit: str = "P return"

    def row(self, horizon):
        """Return the row measured over ``horizon`` P returns; ``KeyError`` if there is none."""
        for r in self.rows:
            if r["horizon"] == horizon:
                return r
        raise KeyError(horizon)


def normal_rates(k1, k2, omega, h, spec, options=NormalRateOptions(), splines=None):
    """Compute the five normal Lyapunov rates of a circle pair, per P return, over several horizons.

    The normal cocycle is evaluated along theta_k = phase + 2 omega k and averaged by ``cocycle_rates``, with
    the ordinary and the weighted Birkhoff mean. ``splines`` is a ``SplineCircle`` of K1 to use again.
    Returns a ``NormalRatesResult``.
    """
    pull = int(options.pull)
    n = max(int(v) for v in options.horizons)
    theta = options.phase + np.arange(-pull, n) * 2 * omega
    if splines is None:
        splines = SplineCircle(k1, options.grid)
    matrices = normal_cocycle_matrices(k1, k2, omega, h, spec, theta, options.grid, splines)
    rows = []
    for row in cocycle_rates(matrices, pull, options.horizons, options.frame_seed, options.sign_threshold):
        # Reorder the keys as in the saved files: horizon, pull, phase, frame_seed, cocycle_grid, then the rest.
        head = dict(horizon=row.pop("horizon"), pull=row.pop("pull"), phase=float(options.phase),
                    frame_seed=row.pop("frame_seed"), cocycle_grid=int(options.grid))
        rows.append({**head, **row})
    return NormalRatesResult(schema="rmsprop-normal-rates-v1", rows=tuple(rows))


def cocycle_rates(matrices, pull, horizons, frame_seed=2, sign_threshold=1e-6):
    """Return the Lyapunov rates of a matrix sequence, by QR and by ordinary and weighted Birkhoff averages.

    ``matrices`` has shape (n, d, d), n >= pull + max(horizons). They are applied in order to an orthonormal
    frame drawn from ``frame_seed``, with a QR factorization after each, and the log growths of the first
    ``pull`` steps are discarded. Returns one dict per horizon with the row keys of ``NormalRatesResult``
    except phase and cocycle_grid; rates are per matrix, that is per P return for the normal cocycle.
    """
    matrices = np.ascontiguousarray(matrices, dtype=float)
    require(matrices.ndim == 3 and matrices.shape[1] == matrices.shape[2] >= 2, "rmsprop_dynamics:circles:WrongShape",
            "matrices must be (n,d,d) with d >= 2")
    d = matrices.shape[1]
    pull = int(pull)
    require(all(pull + int(size) <= len(matrices) for size in horizons), "rmsprop_dynamics:circles:BadHorizons",
            "pull + horizon exceeds the number of matrices")
    require(sign_threshold >= 0, "rmsprop_dynamics:circles:BadThreshold", f"sign_threshold={sign_threshold}")
    frame = np.ascontiguousarray(np.linalg.qr(np.random.default_rng(frame_seed).normal(size=(d, d)))[0])
    _, logs = qr_cocycle_chain(matrices, frame)
    require_finite(logs, "rmsprop_dynamics:circles:NonFiniteRates", "non-finite QR log growth")
    rows = []
    for size in horizons:
        size = int(size)
        values = logs[pull:pull + size]
        rates = birkhoff_weights(size) @ values
        rows.append(dict(horizon=size, pull=pull, frame_seed=int(frame_seed), weighted=rates.tolist(),
                         ordinary=values.mean(axis=0).tolist(), rank2_mean=float(rates[:2].mean()),
                         count_positive=int(np.sum(rates > sign_threshold)),
                         count_negative=int(np.sum(rates < -sign_threshold)),
                         sign_threshold=float(sign_threshold)))
    return rows


def sign_counts(weighted, threshold):
    """Return dict(positive, negative), the numbers of rates above ``threshold`` and below -``threshold``."""
    rates = np.asarray(weighted, dtype=float)
    return dict(positive=int(np.sum(rates > threshold)), negative=int(np.sum(rates < -threshold)))


@dataclass(frozen=True)
class NormalRateTrialsResult(ResultBase):
    """Normal rates of one circle pair from several starting phases, from ``normal_rate_trials``."""

    trials: tuple = ()  # ``normal_rates`` rows, phase-major, horizon-minor
    sign_threshold: float = None  # threshold of the counts (per P return)
    sign_counts: tuple = ()  # dict(positive, negative) per trial
    leading: tuple = ()  # first weighted rate of each trial
    leading_spread: float = None  # max - min of ``leading``
    time_unit: str = "P return"

    def trial(self, horizon, phase):
        """Return the row of the trial with the given horizon and starting phase; ``KeyError`` if there is none."""
        for t in self.trials:
            if t["horizon"] == horizon and t["phase"] == phase:
                return t
        raise KeyError((horizon, phase))

    def all_counts(self, expected):
        """Return True if there is a trial and every trial has the sign counts ``expected``.

        ``expected`` is a dict(positive, negative).
        """
        return bool(self.sign_counts) and all(s == dict(expected) for s in self.sign_counts)


def normal_rate_trials(k1, k2, omega, h, spec, phases, options=NormalRateOptions()):
    """Compute the normal rates of a circle pair from each starting phase in ``phases`` (radians).

    Each phase replaces ``options.phase``, and one set of splines serves all trials. Returns a
    ``NormalRateTrialsResult`` with the rows, their sign counts and the spread of the leading rate.
    """
    require(len(phases) >= 1, "rmsprop_dynamics:circles:BadPhases", "at least one phase is required")
    splines = SplineCircle(k1, options.grid)
    trials = []
    for phase in phases:
        trial_options = NormalRateOptions(phase=float(phase), frame_seed=options.frame_seed, grid=options.grid,
                                          pull=options.pull, horizons=tuple(options.horizons),
                                          sign_threshold=options.sign_threshold)
        trials.extend(normal_rates(k1, k2, omega, h, spec, trial_options, splines).rows)
    counts = tuple(dict(positive=t["count_positive"], negative=t["count_negative"]) for t in trials)
    leading = tuple(float(t["weighted"][0]) for t in trials)
    return NormalRateTrialsResult(schema="rmsprop-normal-rate-trials-v1", trials=tuple(trials),
                                  sign_threshold=float(options.sign_threshold), sign_counts=counts, leading=leading,
                                  leading_spread=float(np.ptp(leading)))
