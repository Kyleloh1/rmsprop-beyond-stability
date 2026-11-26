"""Sampled normal Lyapunov rates of a torus component along a rigid-rotation orbit.

Equations
---------
Along the torus the phase advances rigidly, theta_t = phase + t Omega
(mod 2 pi), t = -pull, ..., horizon (in P returns). At each theta_t

    z_t   = K(theta_t),   T_t = [D_1 K(theta_t), D_2 K(theta_t)]    (6 x 2)
    Q_t   = columns 3..6 of the complete QR factor of T_t        (6 x 4 normal frame)
    N_t   = Q_{t+1}^T DP(z_t) Q_t                                (4 x 4 normal cocycle)

with P = G o G. The rank-4 cocycle N_t is passed to
``circles.cocycle.cocycle_rates``: QR propagation
(``kernels.trajectories.qr_cocycle_chain``, two-pass modified Gram-Schmidt,
the kernel.cpp qr_chain) from the orthonormal Q factor of a 4 x 4 standard
normal matrix (numpy default_rng(seed)); the first ``pull`` steps are
discarded. For each horizon n the rates are

    ordinary_j = (1/n) sum_{s<n} log r_jj(s)
    weighted_j = sum_{s<n} w_s log r_jj(s),  w_s ~ exp(-1/(q_s (1-q_s))),
                 q_s = (s + 1/2)/n,  sum w_s = 1   (weighted Birkhoff average,
                 ``circles.cocycle.birkhoff_weights``).

Sign counts use a stated threshold tau: count_positive = #{weighted_j > tau},
count_negative = #{weighted_j < -tau}; tau is stored with the counts.

The values of K, D_1 K and D_2 K at the orbit phases are interpolated: each
field is Fourier-resampled to an (n1, n2) grid and evaluated by periodic cubic
B-splines (scipy.ndimage.spline_filter order 3 + map_coordinates order 3,
mode 'grid-wrap'). The interpolation error is audited at ``audit_points``
random orbit phases against the exact trigonometric interpolant.

Conventions
-----------
Rates are per P return (P = G o G, code F == paper G); column j of the
rates is the j-th QR direction (column 0 = leading). State order X1..W3.

Arithmetic
----------
binary64. DP is ``model.maps.rmsprop_return_jacobian`` (via
``tori.invariance``); the batched complete QR and the three-factor einsum
use NumPy/LAPACK; the chain is the FMA-free numba port of kernel.cpp. The
Birkhoff dot products run inside ``numerics.fp_flags_silenced`` and are
checked with ``require_finite``.

Not claimed
-----------
Finite-horizon floating-point estimates on an interpolated parametrization.
Signs of rates of order 1e-6 are numerical diagnostics; no normal
hyperbolicity, stability or instability is established.

Legacy source
-------------
RMSProp-Dynamics/investigations/torus_downward_2026-09-05/code/normal.py:rates
(which read a file path; this function takes arrays).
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
    """Options of ``torus_normal_rates`` (defaults = legacy normal.rates base trial).

    Fields
    ------
    n1, n2          interpolation grid (2048, 256); the legacy fine cross-check
                    used (4096, 512)
    phase           initial phase (radians) of the orbit ((0, 0); fine check (0.73, 1.17))
    seed            seed of the random initial 4 x 4 frame (2; fine check 7)
    horizons        measured horizons in P returns ((131072, 262144) = (N/2, N))
    pull            discarded initial P returns (8192)
    audit_points    interpolation-audit phases (32)
    audit_seed      seed of the audit phase choice (13)
    sign_threshold  tau of the stored sign counts (0.0: the strict signs asserted by
                    the legacy check_h10514_secondary_ns.py)
    """

    n1: int = 2048
    n2: int = 256
    phase: tuple = (0.0, 0.0)
    seed: int = 2
    horizons: tuple = (131072, 262144)
    pull: int = 8192
    audit_points: int = 32
    audit_seed: int = 13
    sign_threshold: float = 0.0

    def __post_init__(self):
        require(self.n1 >= 4 and self.n2 >= 4, "rmsprop_dynamics:tori:BadGrid", f"n1={self.n1}, n2={self.n2}")
        require(len(self.phase) == 2, "rmsprop_dynamics:tori:BadPhase", f"phase={self.phase}")
        require(len(self.horizons) >= 1 and all(int(h) >= 2 for h in self.horizons),
                "rmsprop_dynamics:tori:BadHorizon", f"horizons={self.horizons}")
        require(self.pull >= 0 and self.audit_points >= 1, "rmsprop_dynamics:tori:BadOptions", "pull/audit_points")
        require(self.sign_threshold >= 0, "rmsprop_dynamics:tori:BadThreshold", f"sign_threshold={self.sign_threshold}")


@dataclass(frozen=True)
class TorusNormalRatesResult(ResultBase):
    """Output of ``torus_normal_rates`` (schema 'rmsprop-torus-normal-rates-v1').

    Fields (besides ResultBase)
    ------
    h, omega           map parameter and rotation vector used
    grid               (n1, n2) interpolation grid
    phase, seed        orbit phase and frame seed
    pull               discarded P returns
    rows               tuple of dicts {horizon, pull, frame_seed, weighted (4,),
                       ordinary (4,), count_positive, count_negative}
    rates              (4,) weighted rates at the longest horizon (per P return)
    sign_threshold     tau used for count_positive / count_negative
    count_positive     #{rates > tau} at the longest horizon
    count_negative     #{rates < -tau} at the longest horizon
    pointwise_errors   (3,) max audit errors for K, D_1 K, D_2 K
    time_unit          'P return'
    """

    h: float = 0.0
    omega: np.ndarray = None
    grid: tuple = ()
    phase: tuple = ()
    seed: int = 0
    pull: int = 0
    rows: tuple = ()
    rates: np.ndarray = None
    sign_threshold: float = 0.0
    count_positive: int = 0
    count_negative: int = 0
    pointwise_errors: np.ndarray = None
    time_unit: str = "P return"

    def as_dict(self):
        """JSON-friendly dict (legacy keys plus the sign counts and their threshold)."""
        return dict(h_hex=float(self.h).hex(), Omega=self.omega.tolist(), grid=list(self.grid),
                    phase=list(self.phase), seed=self.seed, pull=self.pull,
                    pointwise_errors_K_D1_D2=self.pointwise_errors.tolist(), rows=list(self.rows),
                    rates=self.rates.tolist(), sign_threshold=self.sign_threshold,
                    count_positive=self.count_positive, count_negative=self.count_negative,
                    time_unit=self.time_unit)


def _interpolate(src, coords, n1, n2):
    fine = fourier2.resize(src, n1, n2)
    values = np.empty((coords.shape[1], 6))
    for j in range(6):
        coefficient = spline_filter(fine[:, :, j], order=3, mode="grid-wrap")
        values[:, j] = map_coordinates(coefficient, coords, order=3, prefilter=False, mode="grid-wrap")
    return values


def torus_normal_cocycle(K, omega, h, spec, options=TorusNormalOptions()):
    """Rank-4 normal cocycle of a torus component along its rigid-rotation orbit.

    Inputs
    ------
    K, omega, h, spec : torus component (n1, n2, 6), rotation vector (2,) per P
                        return, learning rate and RMSPropMapSpec
    options           : TorusNormalOptions (grid, phase, horizons, pull, audit)

    Outputs
    -------
    (matrices, pointwise_errors): matrices (pull + max(horizons), 4, 4) are
    N_t = Q_{t+1}^T DP(z_t) Q_t (module docstring); pointwise_errors (3,) are
    the max audit errors of the spline interpolation of K, D_1 K, D_2 K.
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
    """Weighted and ordinary normal rates of a torus component (module docstring).

    Inputs
    ------
    K       : (n1, n2, 6) torus component (computational grid)
    omega   : (2,) rotation vector of P (radians per P return)
    h       : learning rate
    spec    : RMSPropMapSpec (A_sym), d = 3, epsilon outside
    options : TorusNormalOptions

    Outputs
    -------
    TorusNormalRatesResult; ``rows`` has one entry per horizon with the
    weighted and ordinary averages of the four QR log-growth rates and the
    sign counts at ``options.sign_threshold`` (``circles.cocycle.cocycle_rates``,
    whose circle-specific ``rank2_mean`` is dropped).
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
