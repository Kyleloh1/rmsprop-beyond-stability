"""Sampled normal Lyapunov rates of a torus component along a rigid-rotation orbit.

Along theta_t = phase + t Omega (mod 2 pi), t = -pull..horizon in P returns, with z_t = K(theta_t),
    Q_t = columns 3..6 of the complete QR factor of [D_1 K(theta_t), D_2 K(theta_t)]   (6 x 4 normal frame)
    N_t = Q_{t+1}^T DP(z_t) Q_t                                                       (4 x 4 normal cocycle)
and N_t goes to ``circles.cocycle.cocycle_rates`` for the ordinary and weighted-Birkhoff QR rates and the
sign counts. Rates are per P return, column 0 the leading direction. K, D_1 K and D_2 K are evaluated at the
orbit phases by periodic cubic B-splines of the fields Fourier-resampled to an (n1, n2) grid, and the
interpolation error is audited at random orbit phases against the exact trigonometric interpolant.
"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates, spline_filter

from ..circles.cocycle import cocycle_rates
from ..errors import require
from ..numerics import fp_flags_silenced, require_finite
from ..results import ResultBase, freeze
from . import fourier2
from .invariance import torus_return_jacobians, validate_torus

ROW_KEYS = ("horizon", "pull", "frame_seed", "weighted", "ordinary", "count_positive", "count_negative")


@dataclass(frozen=True)
class TorusNormalOptions:
    """Settings of ``torus_normal_rates``; the defaults are the base trial of the saved runs."""

    n1: int = 2048  # interpolation grid; the fine cross-check of the saved runs used (4096, 512)
    n2: int = 256
    phase: tuple = (0.0, 0.0)  # initial orbit phase (radians); fine check (0.73, 1.17)
    seed: int = 2  # seed of the random initial 4 x 4 frame; fine check 7
    horizons: tuple = (131072, 262144)  # measured horizons in P returns, (N/2, N)
    pull: int = 8192  # discarded initial P returns
    audit_points: int = 32  # interpolation-audit phases
    audit_seed: int = 13  # seed of the audit phases
    sign_threshold: float = 0.0  # tau of the sign counts; 0 counts strict signs

    def __post_init__(self):
        """Check that the grid, phase, horizons and counts are in range."""
        require(self.n1 >= 4 and self.n2 >= 4, "rmsprop_dynamics:tori:BadGrid", f"n1={self.n1}, n2={self.n2}")
        require(len(self.phase) == 2, "rmsprop_dynamics:tori:BadPhase", f"phase={self.phase}")
        require(len(self.horizons) >= 1 and all(int(h) >= 2 for h in self.horizons),
                "rmsprop_dynamics:tori:BadHorizon", f"horizons={self.horizons}")
        require(self.pull >= 0 and self.audit_points >= 1, "rmsprop_dynamics:tori:BadOptions", "pull/audit_points")
        require(self.sign_threshold >= 0, "rmsprop_dynamics:tori:BadThreshold", f"sign_threshold={self.sign_threshold}")


@dataclass(frozen=True)
class TorusNormalRatesResult(ResultBase):
    """The four normal rates of a torus per P return and the interpolation errors, from ``torus_normal_rates``."""

    h: float = 0.0
    omega: np.ndarray = None
    grid: tuple = ()  # (n1, n2) interpolation grid
    phase: tuple = ()
    seed: int = 0  # frame seed
    pull: int = 0  # discarded P returns
    rows: tuple = ()  # dicts with the keys ROW_KEYS, one per horizon
    rates: np.ndarray = None  # (4,) weighted rates at the longest horizon
    sign_threshold: float = 0.0  # tau of the counts
    count_positive: int = 0  # #{rates > tau} at the longest horizon
    count_negative: int = 0  # #{rates < -tau} at the longest horizon
    pointwise_errors: np.ndarray = None  # (3,) max audit errors for K, D_1 K, D_2 K
    time_unit: str = "P return"

    def as_dict(self):
        """Return the results as a dict for JSON: the keys of the saved files, the sign counts and their threshold."""
        return dict(h_hex=float(self.h).hex(), Omega=self.omega.tolist(), grid=list(self.grid),
                    phase=list(self.phase), seed=self.seed, pull=self.pull,
                    pointwise_errors_K_D1_D2=self.pointwise_errors.tolist(), rows=list(self.rows),
                    rates=self.rates.tolist(), sign_threshold=self.sign_threshold,
                    count_positive=self.count_positive, count_negative=self.count_negative,
                    time_unit=self.time_unit)


def _interpolate(src, coords, n1, n2):
    """Return the values (n, 6) of the field ``src`` at n grid coordinates, by periodic cubic B-splines.

    ``src`` is (n1', n2', 6), resampled here to an (n1, n2) grid, and ``coords`` (2, n) holds the positions in
    units of that grid.
    """
    fine = fourier2.resize(src, n1, n2)
    values = np.empty((coords.shape[1], 6))
    for j in range(6):
        coefficient = spline_filter(fine[:, :, j], order=3, mode="grid-wrap")
        values[:, j] = map_coordinates(coefficient, coords, order=3, prefilter=False, mode="grid-wrap")
    return values


def torus_normal_cocycle(K, omega, h, spec, options=TorusNormalOptions()):
    """Return the 4x4 normal cocycle matrices of a torus component along its orbit, and the interpolation errors.

    The matrices N_t (see the top of this module), t = -pull..max(horizons) - 1, have shape
    (pull + max(horizons), 4, 4). The (3,) errors are the largest differences between the splines of K, D_1 K,
    D_2 K and the exact interpolants, at randomly chosen orbit phases.
    """
    K, omega = validate_torus(K, omega, h, spec)
    n_max = int(max(options.horizons))
    t = np.arange(-options.pull, n_max + 1)
    ph = np.remainder(np.array(options.phase, dtype=float) + t[:, None] * omega, 2 * np.pi)
    coords = np.stack([ph[:, 0] * options.n1 / (2 * np.pi), ph[:, 1] * options.n2 / (2 * np.pi)])
    indices = np.random.default_rng(options.audit_seed).integers(0, len(ph), options.audit_points)
    arrays, audit = [], []
    for order in (None, 0, 1):
        src = K if order is None else fourier2.spectral_derivative(K, order)
        values = _interpolate(src, coords, options.n1, options.n2)
        arrays.append(values)
        exact = fourier2.evaluate(K, ph[indices, 0], ph[indices, 1], derivative=order)
        audit.append(float(np.max(np.abs(exact - values[indices]))))
    z, d1, d2 = arrays
    require(np.all(np.isfinite(z)) and np.all(z[:, 3:] > 0), "rmsprop_dynamics:tori:BadOrbit",
            "interpolated torus states must be finite with positive memory")
    Q = np.linalg.qr(np.stack([d1, d2], axis=-1), mode="complete")[0][:, :, 2:]
    M = torus_return_jacobians(z[:-1], h, spec)
    N = np.ascontiguousarray(np.einsum("nji,njk,nkl->nil", Q[1:], M, Q[:-1]))
    return require_finite(N, "rmsprop_dynamics:tori:NonFinite", "non-finite normal cocycle"), np.array(audit)


def torus_normal_rates(K, omega, h, spec, options=TorusNormalOptions()):
    """Compute the four normal Lyapunov rates of a torus component, per P return, over several horizons.

    The normal cocycle of ``torus_normal_cocycle`` is averaged by ``circles.cocycle.cocycle_rates``, with the
    ordinary and the weighted Birkhoff mean; one row per horizon, without the circle-specific ``rank2_mean``.
    Returns a ``TorusNormalRatesResult``.
    """
    K, omega = validate_torus(K, omega, h, spec)
    matrices, audit = torus_normal_cocycle(K, omega, h, spec, options)
    with fp_flags_silenced():
        raw = cocycle_rates(matrices, options.pull, options.horizons, options.seed, options.sign_threshold)
    rows = tuple({key: row[key] for key in ROW_KEYS} for row in raw)
    for row in rows:
        require_finite(row["weighted"], "rmsprop_dynamics:tori:NonFinite", "non-finite weighted rate")
    longest = [r for r in rows if r["horizon"] == int(max(options.horizons))][0]
    return TorusNormalRatesResult(
        schema="rmsprop-torus-normal-rates-v1", h=float(h), omega=freeze(omega), grid=(options.n1, options.n2),
        phase=tuple(float(p) for p in options.phase), seed=int(options.seed), pull=int(options.pull),
        rows=rows, rates=freeze(longest["weighted"]), sign_threshold=float(options.sign_threshold),
        count_positive=int(longest["count_positive"]), count_negative=int(longest["count_negative"]),
        pointwise_errors=freeze(audit))
