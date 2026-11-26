"""Normal return cocycle along a circle pair and its weighted Birkhoff rates.

Equations
---------
Along the P-invariant component K1, with phase advance 2 omega per P return:

    z(t)      = K1(t)                       (evaluated through a periodic spline)
    DP(t)     = DG(G(z(t))) DG(z(t))        (return Jacobian, 6x6)
    Q(t)      = Householder reflection mapping e_1 to the unit tangent
                T(t) = K1'(t)/|K1'(t)|;   columns 2..6 of Q(t) span T(t)^perp
    N(t)      = Q(t + 2 omega)^T  DP(t)  Q(t)   restricted to columns/rows 2..6
                (5x5 normal cocycle; the tangent direction is dropped)

Normal rates: starting from an orthonormal 5x5 frame (QR of a standard normal
matrix from numpy default_rng(frame_seed)), the frame is pushed through
N(t_k), t_k = phase + 2 omega k for k = -pull..n-1, with a two-pass modified
Gram-Schmidt QR after every step (the kernel.cpp ``qr_chain``). With
l_k = log r_jj(k) the per-step log growth of column j after the ``pull``
steps, the rates per P return over a horizon H are

    ordinary_j = (1/H) sum_{k<H} l_k,j
    weighted_j = sum_{k<H} w_k l_k,j,   w_k ~ exp(-1/(s_k (1 - s_k))),
                 s_k = (k + 1/2)/H,  sum w_k = 1

(the weighted Birkhoff average of Das, Saiki, Sander and Yorke). Column 0
is the leading rate; ``rank2_mean`` is the mean of the first two weighted
rates (the log-modulus of a complex-conjugate normal pair). A rate counts as
positive (negative) when it exceeds +threshold (is below -threshold); the
threshold is stored in every row.

Conventions
-----------
* Rates are per P = G o G return; the spline is a cubic periodic spline of the
  FFT-resampled K1 (``grid`` points), used only to accelerate evaluation (the
  direct Fourier cocycle ``direct_normal_cocycle`` is the reference).
* G(K1(t)) is used in place of K2(t + omega), as in the legacy normal_mats.
* State order X1..W3; F (code) == G (paper).

Arithmetic
----------
binary64; DP from
``model.maps.rmsprop_return_jacobian`` (explicit sums for A X, the 6x6
product through np.matmul; the legacy code used BLAS for A X and einsum for
the product, so matrices agree to rounding level); the normal projection is
the legacy einsum on real arrays; the QR chain is kernels.trajectories
``qr_cocycle_chain`` (bitwise port of kernel.cpp ``qr_chain``).

Not claimed
-----------
Finite-horizon floating-point estimates of normal Lyapunov exponents. They
are not validated normal hyperbolicity, and a sign change of a sampled rate
is not a validated bifurcation.

Legacy source
-------------
empirical_stages_A_F_2026-09-05/code/common.py (spline, normal_mats,
normal_rates) and multistability_c0_c1_c2_2026-08-19/
refine_c1_c2_stability_losses_weighted.py (householder_normal, NormalCocycle).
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
    """Householder reflections mapping e_1 to the unit tangent.

    Inputs
    ------
    tangent : (n,6) tangent vectors (any nonzero length)

    Outputs
    -------
    (n,6,6) symmetric orthogonal matrices H = I - 2 u u^T with
    u = (T - e_1)/|T - e_1|, T = tangent/|tangent|, so H e_1 = T and columns
    1..5 of H span T^perp. (Undefined when T = e_1 exactly.)

    Legacy source: refine_c1_c2_stability_losses_weighted.py:householder_normal.
    """
    tangent = tangent / np.linalg.norm(tangent, axis=-1, keepdims=True)
    e1 = np.zeros(6)
    e1[0] = 1.0
    u = tangent - e1
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    return np.eye(6)[None] - 2 * u[:, :, None] * u[:, None, :]


def periodic_spline(K, grid):
    """Periodic cubic spline of FFT-resampled grid data.

    Inputs
    ------
    K    : (M,d) values on theta_j = 2 pi j / M
    grid : number of resampled points (legacy 16384)

    Outputs
    -------
    scipy CubicSpline on [0, 2 pi] (bc_type 'periodic') through
    resample(K, grid) at theta = 2 pi j / grid, j = 0..grid.

    Legacy source: empirical_stages_A_F_2026-09-05/code/common.py:spline.
    """
    values = fourier.resample(K, grid)
    values = np.vstack([values, values[0]])
    return CubicSpline(np.linspace(0, 2 * np.pi, grid + 1), values, bc_type="periodic")


class SplineCircle:
    """Periodic splines of K1 and of dK1/dtheta, bound to that K1 and grid.

    Inputs
    ------
    k1   : (M,6) grid values of the component K1
    grid : spline resolution (16384)

    Attributes: grid, k1_sha256 (content hash of k1), position, tangent
    (CubicSpline objects). ``require_matches`` refuses reuse with another K1
    or grid.
    """

    def __init__(self, k1, grid=16384):
        require(int(grid) >= 16, "rmsprop_dynamics:circles:BadGrid", f"grid={grid}")
        k1 = np.ascontiguousarray(k1, dtype=float)
        self.grid = int(grid)
        self.k1_sha256 = sha256_array(k1)
        self.position = periodic_spline(k1, self.grid)
        self.tangent = periodic_spline(fourier.spectral_derivative(k1), self.grid)

    def require_matches(self, k1, grid):
        """Raise rmsprop_dynamics:circles:SplineMismatch unless built from this K1 at this grid.

        Inputs: k1 (M,6), grid (int). Outputs: None.
        """
        require(self.grid == int(grid) and self.k1_sha256 == sha256_array(np.ascontiguousarray(k1, dtype=float)),
                "rmsprop_dynamics:circles:SplineMismatch", "SplineCircle was built from another K1 or grid")


def normal_cocycle_matrices(k1, k2, omega, h, spec, theta, grid=16384, splines=None):
    """5x5 normal return cocycle N(theta) through the spline (legacy normal_mats).

    Inputs
    ------
    k1, k2 : (M,6) circle pair (k2 is not used: G(K1(t)) replaces K2(t+omega),
             as in the legacy code)
    omega, h, spec : rotation, learning rate, RMSPropMapSpec
    theta  : (n,) phases
    grid   : spline resolution
    splines: optional SplineCircle of k1 at ``grid`` (checked with require_matches)

    Outputs
    -------
    (n,5,5) C-contiguous array N(theta_k).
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
    """5x5 normal return cocycle by direct Fourier evaluation (reference for the spline).

    Inputs
    ------
    k1, k2 : (M,6) circle pair (k2 not used, as in ``normal_cocycle_matrices``)
    omega, h, spec : rotation, learning rate, RMSPropMapSpec
    theta  : (n,) phases

    Outputs
    -------
    (n,5,5) array N(theta_k) with z = K1(theta) and the tangents evaluated
    by ``fourier.evaluate_grid`` (trigonometric interpolation, no spline).

    Legacy source: refine_c1_c2_stability_losses_weighted.py:NormalCocycle
    (which used K2(t + omega) for G(K1(t))).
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
    """Normalized weighted-Birkhoff weights.

    Inputs
    ------
    size : horizon H (number of weights)

    Outputs
    -------
    (H,) float weights w_k proportional to exp(-1/(s_k (1 - s_k))),
    s_k = (k + 1/2)/H, summing to 1 (endpoint weights may underflow to 0).
    """
    s = (np.arange(size) + .5) / size
    weights = np.exp(-1 / (s * (1 - s)))
    return weights / weights.sum()


@dataclass(frozen=True)
class NormalRateOptions:
    """Options of ``normal_rates`` (defaults = legacy AF.normal_rates).

    Fields
    ------
    phase           initial phase t_0 (radians; 0)
    frame_seed      numpy default_rng seed of the initial 5x5 frame (2)
    grid            spline resolution of the cocycle (16384)
    pull            discarded pull-in steps before measuring (8192)
    horizons        measured horizons in P returns (65536, 131072, 262144)
    sign_threshold  |rate| per P return beyond which a rate is counted in
                    count_positive / count_negative (legacy 1e-6; stored in
                    every row). Workflows pass their own documented value.
    """

    phase: float = 0.0
    frame_seed: int = 2
    grid: int = 16384
    pull: int = 8192
    horizons: tuple = (65536, 131072, 262144)
    sign_threshold: float = 1e-6

    def __post_init__(self):
        require(len(self.horizons) >= 1 and all(int(n) > 0 for n in self.horizons),
                "rmsprop_dynamics:circles:BadHorizons", f"horizons={self.horizons}")
        require(int(self.pull) >= 0, "rmsprop_dynamics:circles:BadPull", f"pull={self.pull}")
        require(self.sign_threshold >= 0, "rmsprop_dynamics:circles:BadThreshold", f"{self.sign_threshold}")


@dataclass(frozen=True)
class NormalRatesResult(ResultBase):
    """Output of ``normal_rates`` (schema 'rmsprop-normal-rates-v1').

    Fields
    ------
    rows       tuple of dicts, one per horizon, with the legacy keys horizon,
               pull, phase, frame_seed, cocycle_grid, weighted (5 rates),
               ordinary (5 rates), rank2_mean, count_positive, count_negative,
               plus sign_threshold
    time_unit  'P return'
    """

    rows: tuple = ()
    time_unit: str = "P return"

    def row(self, horizon):
        """The row of a given horizon (Inputs: horizon; Outputs: dict)."""
        for r in self.rows:
            if r["horizon"] == horizon:
                return r
        raise KeyError(horizon)


def normal_rates(k1, k2, omega, h, spec, options=NormalRateOptions(), splines=None):
    """Weighted-Birkhoff normal rates of a circle pair (module docstring).

    Inputs
    ------
    k1, k2, omega, h, spec : circle pair, learning rate, RMSPropMapSpec
    options : NormalRateOptions
    splines : optional SplineCircle of k1 at options.grid (reused; checked)

    Outputs
    -------
    NormalRatesResult; rates are per P return.
    """
    pull = int(options.pull)
    n = max(int(v) for v in options.horizons)
    theta = options.phase + np.arange(-pull, n) * 2 * omega
    if splines is None:
        splines = SplineCircle(k1, options.grid)
    matrices = normal_cocycle_matrices(k1, k2, omega, h, spec, theta, options.grid, splines)
    rows = []
    for row in cocycle_rates(matrices, pull, options.horizons, options.frame_seed, options.sign_threshold):
        # legacy key order: horizon, pull, phase, frame_seed, cocycle_grid, weighted, ...
        head = dict(horizon=row.pop("horizon"), pull=row.pop("pull"), phase=float(options.phase),
                    frame_seed=row.pop("frame_seed"), cocycle_grid=int(options.grid))
        rows.append({**head, **row})
    return NormalRatesResult(schema="rmsprop-normal-rates-v1", rows=tuple(rows))


def cocycle_rates(matrices, pull, horizons, frame_seed=2, sign_threshold=1e-6):
    """Weighted-Birkhoff QR rates of a precomputed matrix cocycle.

    Inputs
    ------
    matrices       (pull + max(horizons), d, d) cocycle matrices N_k, applied in order
    pull           number of initial steps discarded
    horizons       measured horizons H (each <= len(matrices) - pull)
    frame_seed     numpy default_rng seed of the initial d x d orthonormal frame
                   (QR of a standard normal matrix)
    sign_threshold |rate| threshold of count_positive / count_negative

    Outputs
    -------
    list of dicts (one per horizon) with keys horizon, pull, frame_seed,
    weighted, ordinary, rank2_mean, count_positive, count_negative,
    sign_threshold (module docstring for the formulas). Rates are per cocycle
    step.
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
    """Counts of rates beyond +-threshold.

    Inputs
    ------
    weighted  : sequence of rates
    threshold : nonnegative threshold

    Outputs
    -------
    dict(positive=#{rate > threshold}, negative=#{rate < -threshold}).
    """
    rates = np.asarray(weighted, dtype=float)
    return dict(positive=int(np.sum(rates > threshold)), negative=int(np.sum(rates < -threshold)))


@dataclass(frozen=True)
class NormalRateTrialsResult(ResultBase):
    """Output of ``normal_rate_trials`` (schema 'rmsprop-normal-rate-trials-v1').

    Fields (besides ResultBase)
    ------
    trials           tuple of ``normal_rates`` rows, phase-major, horizon-minor
    sign_threshold   threshold used for the counts (per P return)
    sign_counts      tuple of dict(positive, negative), one per trial
    leading          tuple of the first weighted rate of each trial
    leading_spread   max - min of ``leading``
    time_unit        'P return'
    """

    trials: tuple = ()
    sign_threshold: float = None
    sign_counts: tuple = ()
    leading: tuple = ()
    leading_spread: float = None
    time_unit: str = "P return"

    def trial(self, horizon, phase):
        """The trial row with the given horizon and phase (Inputs: horizon, phase; Outputs: dict)."""
        for t in self.trials:
            if t["horizon"] == horizon and t["phase"] == phase:
                return t
        raise KeyError((horizon, phase))

    def all_counts(self, expected):
        """True when every trial has sign counts equal to ``expected`` (Inputs: dict; Outputs: bool)."""
        return all(s == dict(expected) for s in self.sign_counts)


def normal_rate_trials(k1, k2, omega, h, spec, phases, options=NormalRateOptions()):
    """Normal rates at several start phases with one shared spline.

    Inputs
    ------
    k1, k2, omega, h, spec : circle pair, rotation, learning rate, RMSPropMapSpec
    phases  : start phases (radians); each replaces ``options.phase``
    options : NormalRateOptions (grid, pull, horizons, frame seed, sign threshold)

    Outputs
    -------
    NormalRateTrialsResult (every ``normal_rates`` row of every phase).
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
