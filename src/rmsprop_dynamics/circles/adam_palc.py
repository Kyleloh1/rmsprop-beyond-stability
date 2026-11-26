"""Pseudo-arclength continuation of autonomous-Adam circles in beta1 with a tangent predictor.

This is the continuation of the submitted manuscript (main.tex Section 9,
"Continuation of invariant circles into Adam"; supplement Section SM8.1 and
Table SM9). It follows one P-invariant component of an Adam period-two circle
from beta1 = 0 at fixed h until the circle's spatial amplitude falls below a
stop threshold near the period-two orbit. Compared with the secant
continuation of ``circles.adam_circle`` (the 2026-09-30 version), it uses a
tangent predictor, a bordered Newton corrector, quality and continuity gates
on every accepted point, and a finer grid on the h = 7.80889203e-7 branch.

Equations
---------
Unknowns q = (K, delta, beta1): one component K on theta_j = 2 pi j/M (an
(M, 9) array), the return rotation delta (radians per P return) and beta1.

    invariance   P_{beta1}(K(theta_j)) - (S(delta) K)_j = 0                    (9M rows)
    phase        (1/M) sum_j <K_j - R_j, R'_j> = 0      R = K of the last accepted point
    arclength    <q - q_pred, t>_w = 0,  q_pred = q_0 + ds t

The invariance and phase rows, their Jacobian J in (K, delta) and the beta1
column c are those of ``circles.adam_circle.invariance_system``. The weighted
inner product is <u, v>_w = (1/M) sum u_K v_K + u_delta v_delta + u_beta1 v_beta1.

* Initial tangent: J t_y = -c, t = (t_y, 1)/|(t_y, 1)|_w (beta1 increasing).
* Later tangents: the secant of the last two accepted points, normalized in
  the w-norm and oriented by <t_new, t_old>_w > 0.
* Corrector: Newton on the bordered system [[J, c], [w t]] with a dense LU
  solve and a damped line search (factors 2^-p, p = 0..6, accepted when the
  max-norm residual decreases), converged when the max-norm residual of all
  rows is below 1e-11.
* Step control: ds_0 = min(0.008, 0.003/|t_beta1|); after an accepted point
  ds <- min(1.15 ds, 0.008); after a rejected trial ds <- ds/2 (at most 14
  trials per point, and never below 1e-7).
* Acceptance of a trial point: Newton converged; quality gate (off-grid P
  defect < 1e-10 on 3 x 2048 shifted phases, outermost Fourier coefficient
  < 1e-8, spatial amplitude > 1e-6, every W > 0, min_j |K'(theta_j)| > 1e-7);
  continuity gate (w-distance from the predictor < 0.6 ds, spatial-amplitude
  ratio to the previous point in (0.65, 1.4), |delta change| < 0.03); and
  0 <= beta1 < 0.6.
* Stop: the spatial amplitude of an accepted point is below 2e-6 (a numerical
  stop near the period-two orbit), beta1 > 0.35, a point cannot be accepted,
  or 1200 points.
* Matched circles: when the path crosses a prescribed beta1 (target), the
  fixed-beta1 Newton system is solved at that beta1 from the linear
  interpolation of (K, delta) between the two accepted points, with the
  interpolated K as phase reference.

The spatial amplitude of a grid K is max_i (max_j X_i(theta_j) - min_j X_i(theta_j)).
The off-grid P defect is max |P(K(theta)) - K(theta + delta)| over
theta = 2 pi (j + o)/2048, j = 0..2047, o in (0.213, 0.417, 0.731), through the
trigonometric interpolant.

Conventions
-----------
* State order (X1, X2, X3, M1, M2, M3, W1, W2, W3); grids are endpoint-free;
  M odd (no Nyquist mode); Fourier coefficients in NumPy FFT order.
* The code name F equals the paper's G_{beta1}; P = G o G; delta is per P
  return. The second component of the period-two circle is G_{beta1}(K).
* The matrix is the one of the given ``AdamMapSpec`` (A_sym for the paper).

Arithmetic
----------
binary64. Map evaluation uses ``model.adam`` (explicit left-to-right A X).
Fourier operations use ``circles.fourier`` through ``circles.adam_circle``.
The linear systems are solved by LAPACK LU (scipy.linalg.solve), so the
iterates are not bitwise reproducible across machines; the source run of the
manuscript used GMRES with the exact LU of J as preconditioner, which gives the
same Newton steps up to rounding.

Not claimed
-----------
Floating-point continuation only; no interval enclosure. An accepted point is
a numerical solution of the discretized invariance equation with small sampled
defects. The amplitude stop is a numerical stop rule near the period-two
orbit, not a proof that the family ends there or that it meets the orbit.

References
----------
H. B. Keller (1977), "Numerical solution of bifurcation and nonlinear
eigenvalue problems", in P. H. Rabinowitz (ed.), Applications of Bifurcation
Theory, Academic Press, New York, pp. 359-384 (pseudo-arclength continuation).
A. Haro, M. Canadell, J.-Ll. Figueras, A. Luque, J. M. Mondelo (2016), The
Parameterization Method for Invariant Manifolds: From Rigorous Results to
Effective Computations, Applied Mathematical Sciences 195, Springer,
doi:10.1007/978-3-319-29662-3 (invariance equation of a circle with a phase
condition).

Legacy source
-------------
investigations/full_palc_reproduction_2026-10-07/code/adam_full.py (run,
quality, compare) and investigations/palc_consistency_2026-10-07/code/benchmark.py
(correct), which produced the data of Figs. 16 and SM10 and Table SM9.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import solve

from ..errors import require
from ..model.adam import AdamMapSpec, adam_step
from ..numerics import fp_flags_silenced, require_finite
from ..results import ADAM_STATE_ORDER, History, ResultBase, freeze
from . import fourier
from .adam_circle import (ADAM_CIRCLE_CONVENTION, DIM, fourier_diagnostics, grid, interpolate, invariance_residual,
                          invariance_system)

STOP_NEAR_PERIOD_TWO = "near_period_two_amplitude_stop"
STOP_RANGE = "beta1_range_stop"
STOP_CORRECTOR = "corrector_quality_or_continuity_stop"
STOP_STEP_CAP = "step_cap"


# ---------------------------------------------------------------------------
# options
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AdamPalcOptions:
    """Options of the tangent-predictor continuation (defaults = adam_full.py and benchmark.py).

    Fields
    ------
    newton_tol           max-norm residual of all rows accepted as converged (1e-11)
    newton_evaluations   residual evaluations per Newton solve (12)
    line_search          damping factors 2^-p, p = 0..line_search-1 (7)
    initial_beta1_step   beta1 increment of the first step: ds_0 = min(max_ds, this/|t_beta1|) (0.003)
    max_ds               largest arclength step (0.008)
    ds_growth            step multiplier after an accepted point (1.15)
    ds_shrink            step multiplier after a rejected trial (0.5)
    max_trials           trials per point before the continuation stops (14)
    min_ds               smallest arclength step (1e-7)
    max_points           accepted points after the start (1200)
    beta1_window         admissible beta1 of an accepted point, [low, high) ((0.0, 0.6))
    beta1_stop           stop once an accepted point has beta1 above this (0.35)
    stop_amplitude       stop once an accepted point has spatial amplitude below this (2e-6)
    offgrid_points       phases per off-grid defect pass (2048)
    offgrid_offsets      phase offsets of the passes, in grid units ((0.213, 0.417, 0.731))
    offgrid_bound        quality gate: off-grid P defect bound (1e-10)
    tail_bound           quality gate: bound of the outermost Fourier coefficient norm (1e-8)
    min_amplitude        quality gate: lower bound of the spatial amplitude (1e-6)
    min_immersion        quality gate: lower bound of min_j |K'(theta_j)| (1e-7)
    max_correction       continuity gate: w-distance from the predictor below this times ds (0.6)
    amplitude_ratio      continuity gate: open interval of the amplitude ratio to the previous point ((0.65, 1.4))
    max_rotation_jump    continuity gate: bound of |delta change| per point (0.03)
    fd_step              step of the finite-difference check of the Jacobian at the start (1e-6)
    fd_seed              seed of the random direction of that check (7108)
    """

    newton_tol: float = 1e-11
    newton_evaluations: int = 12
    line_search: int = 7
    initial_beta1_step: float = 0.003
    max_ds: float = 0.008
    ds_growth: float = 1.15
    ds_shrink: float = 0.5
    max_trials: int = 14
    min_ds: float = 1e-7
    max_points: int = 1200
    beta1_window: tuple = (0.0, 0.6)
    beta1_stop: float = 0.35
    stop_amplitude: float = 2e-6
    offgrid_points: int = 2048
    offgrid_offsets: tuple = (0.213, 0.417, 0.731)
    offgrid_bound: float = 1e-10
    tail_bound: float = 1e-8
    min_amplitude: float = 1e-6
    min_immersion: float = 1e-7
    max_correction: float = 0.6
    amplitude_ratio: tuple = (0.65, 1.4)
    max_rotation_jump: float = 0.03
    fd_step: float = 1e-6
    fd_seed: int = 7108

    def __post_init__(self):
        require(self.newton_tol > 0 and self.newton_evaluations >= 1 and self.line_search >= 1,
                "rmsprop_dynamics:adam_palc:BadNewton", "newton_tol > 0, newton_evaluations >= 1, line_search >= 1")
        require(0 < self.initial_beta1_step and 0 < self.max_ds and self.ds_growth >= 1 and 0 < self.ds_shrink < 1
                and self.max_trials >= 1 and 0 < self.min_ds < self.max_ds and self.max_points >= 1,
                "rmsprop_dynamics:adam_palc:BadStep", "step controls out of range")
        require(len(self.beta1_window) == 2 and self.beta1_window[0] < self.beta1_stop < self.beta1_window[1],
                "rmsprop_dynamics:adam_palc:BadWindow", f"beta1_window={self.beta1_window}, beta1_stop={self.beta1_stop}")
        require(self.offgrid_points >= 3 and len(self.offgrid_offsets) >= 1,
                "rmsprop_dynamics:adam_palc:BadGrid", "offgrid_points >= 3 and at least one offset")
        require(min(self.offgrid_bound, self.tail_bound, self.min_amplitude, self.min_immersion, self.stop_amplitude,
                    self.max_correction, self.max_rotation_jump, self.fd_step) > 0
                and 0 < self.amplitude_ratio[0] < 1 < self.amplitude_ratio[1],
                "rmsprop_dynamics:adam_palc:BadGate", "gate bounds must be positive and the ratio window must contain 1")


# ---------------------------------------------------------------------------
# geometry and quality
# ---------------------------------------------------------------------------
def spatial_amplitude(k):
    """Spatial amplitude of a circle grid (Table SM9 definition, on the grid nodes).

    Inputs
    ------
    k : (M, 9) grid

    Outputs
    -------
    float max_i (max_j X_i(theta_j) - min_j X_i(theta_j)), i = 1, 2, 3.
    """
    return float(np.max(np.ptp(np.asarray(k)[:, :3], axis=0)))


def offgrid_defect(k, delta, beta1, h, spec, points=2048, offsets=(0.213, 0.417, 0.731)):
    """Invariance error of P = G_{beta1}^2 on shifted phase grids (Table SM9 definition).

    Inputs
    ------
    k, delta    : (M, 9) grid and return rotation (radians per P return)
    beta1, h    : parameters;  spec : AdamMapSpec
    points      : phases per pass (2048)
    offsets     : phase offsets in grid units, one pass each ((0.213, 0.417, 0.731))

    Outputs
    -------
    float max over passes of max_theta |P(K(theta)) - K(theta + delta)|,
    theta = 2 pi (j + offset)/points, through the trigonometric interpolant.
    """
    worst = 0.0
    for offset in offsets:
        theta = 2.0 * np.pi * (np.arange(points) + offset) / points
        u = interpolate(k, theta)
        image = adam_step(adam_step(u, h, beta1, spec), h, beta1, spec)
        worst = max(worst, float(np.max(np.abs(image - interpolate(k, theta + delta)))))
    return worst


def point_quality(k, delta, beta1, h, spec, options=AdamPalcOptions()):
    """Quality record and gate of one continuation point.

    Inputs
    ------
    k, delta, beta1, h, spec : point and parameters
    options : AdamPalcOptions (gate bounds and off-grid phases)

    Outputs
    -------
    dict offgrid (``offgrid_defect``), tail (largest coefficient norm of the
    three outermost |modes|), tail_ratio, amplitude (``spatial_amplitude``),
    min_memory (min W on the grid), min_tangent (min_j |K'(theta_j)|) and
    pass_gate (all five quality bounds hold).
    """
    off = offgrid_defect(k, delta, beta1, h, spec, options.offgrid_points, options.offgrid_offsets)
    with fp_flags_silenced():
        tangent = fourier.spectral_derivative(np.asarray(k, dtype=float))
    require_finite(tangent, "rmsprop_dynamics:adam_palc:NonFinite", "non-finite spectral derivative")
    tail, ratio, _ = fourier_diagnostics(k)
    amplitude = spatial_amplitude(k)
    minimum = float(np.min(np.asarray(k)[:, 6:9]))
    immersion = float(np.min(np.linalg.norm(tangent, axis=1)))
    passed = bool(off < options.offgrid_bound and tail < options.tail_bound and amplitude > options.min_amplitude
                  and minimum > 0 and immersion > options.min_immersion)
    return dict(offgrid=off, tail=tail, tail_ratio=ratio, amplitude=amplitude, min_memory=minimum,
                min_tangent=immersion, pass_gate=passed)


# ---------------------------------------------------------------------------
# bordered Newton
# ---------------------------------------------------------------------------
def _metric(m):
    return np.r_[np.full(m * DIM, 1.0 / m), 1.0, 1.0]


def _unpack(q, m):
    return q[: m * DIM].reshape(m, DIM), float(q[m * DIM]), float(q[m * DIM + 1])


def _pack(k, delta, beta1):
    return np.r_[np.asarray(k, dtype=float).ravel(), float(delta), float(beta1)]


def bordered_newton(q0, h, spec, phase_ref, options=AdamPalcOptions(), tangent=None, ds=None):
    """Newton correction of one point, at fixed beta1 or on the pseudo-arclength hyperplane.

    Inputs
    ------
    q0        : (9M+2,) point (K raveled node-major, delta, beta1)
    h, spec   : learning rate and AdamMapSpec
    phase_ref : (M, 9) reference grid R of the phase condition
    options   : AdamPalcOptions (tolerance, evaluations, line search)
    tangent   : None for a fixed-beta1 solve, else the (9M+2,) unit tangent t
    ds        : arclength step (with ``tangent``); the predictor is q0 + ds t

    Outputs
    -------
    (q, residuals, converged): the last iterate, the max-norm residual of each
    evaluation and whether it fell below ``options.newton_tol``. A fixed-beta1
    solve keeps beta1 = q0[-1].

    Equations
    ---------
    Fixed beta1: J d = -r. Pseudo-arclength: [[J, c], [w t]] d = -(r, <q - q_pred, t>_w).
    Line search q <- q + 2^-p d, p = 0..line_search-1, accepted when every entry
    of the new residual is finite and its max norm decreases.

    Legacy source
    -------------
    investigations/palc_consistency_2026-10-07/code/benchmark.py ``correct``.
    """
    q0 = np.asarray(q0, dtype=float)
    m = (q0.size - 2) // DIM
    require(q0.size == m * DIM + 2 and m >= 5, "rmsprop_dynamics:adam_palc:BadPoint", f"point size {q0.size}")
    metric = _metric(m)
    palc = tangent is not None
    predictor = q0 + ds * np.asarray(tangent, dtype=float) if palc else q0.copy()
    weights = metric * tangent if palc else None
    q = predictor.copy()
    residuals = []

    def residual(point):
        k, delta, beta1 = _unpack(point, m)
        r = invariance_residual(k, delta, beta1, h, spec, phase_ref)
        return np.r_[r, weights @ (point - predictor)] if palc else r

    r = residual(q)
    for _ in range(options.newton_evaluations):
        error = float(np.max(np.abs(r)))
        residuals.append(error)
        if error < options.newton_tol:
            return q, residuals, True
        k, delta, beta1 = _unpack(q, m)
        _, jac, column = invariance_system(k, delta, beta1, h, spec, phase_ref)
        if palc:
            jac = np.vstack([np.column_stack([jac, column]), weights])
        step = solve(jac, -r, assume_a="gen", check_finite=False)
        if not np.all(np.isfinite(step)):
            return q, residuals, False
        improved = False
        for power in range(options.line_search):
            trial = q.copy()
            if palc:
                trial += 0.5 ** power * step
            else:
                trial[:-1] += 0.5 ** power * step
            rr = residual(trial)
            if np.all(np.isfinite(rr)) and float(np.max(np.abs(rr))) < error:
                q, r, improved = trial, rr, True
                break
        if not improved:
            return q, residuals, False
    return q, residuals, False


# ---------------------------------------------------------------------------
# continuation
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AdamPalcBranch(ResultBase):
    """A pseudo-arclength branch of Adam circles at fixed h (schema 'rmsprop-adam-palc-branch-v1').

    Fields (besides ResultBase)
    ------
    h              learning rate
    k              (n, M, 9) accepted grids; point 0 is the corrected start at beta1 = beta1_start
    delta, beta1   (n,) return rotations (radians per P return) and momenta
    points         tuple of per-point records (beta1, ds, parameter tangent, quality, Newton
                   residuals, correction); point 0 has the start record
    failed_trials  number of rejected trials
    status         'near_period_two_amplitude_stop', 'beta1_range_stop',
                   'corrector_quality_or_continuity_stop' or 'step_cap'
    matched        tuple of dicts, one per crossed target: index, beta1, k (M, 9), delta,
                   converged, residuals, quality
    start          dict: start Newton residuals, derivative_error (finite-difference check of
                   [J, c]), tangent_linear_relative (|J t_y + c|/|c|), initial ds
    ``converged`` is True when the branch ended by the amplitude or beta1 stop rule;
    ``residual`` is the largest off-grid P defect of the accepted points.
    """

    h: float = 0.0
    k: np.ndarray = None
    delta: np.ndarray = None
    beta1: np.ndarray = None
    points: tuple = ()
    failed_trials: int = 0
    status: str = ""
    matched: tuple = ()
    start: dict = field(default_factory=dict)

    @property
    def count(self):
        """Number of accepted points, the start included."""
        return int(self.beta1.shape[0])

    def to_arrays(self):
        """Arrays of the scripts/adam/compute_adam_circles PALC data contract.

        Inputs
        ------
        None.

        Outputs
        -------
        dict h, K (n, M, 9), delta (n,), beta1 (n,), matched_index (m,), matched_beta1 (m,),
        matched_K (m, M, 9), matched_delta (m,) (for ``WorkflowContext.save_npz``).
        """
        m = self.k.shape[1]
        return dict(h=np.float64(self.h), K=self.k, delta=self.delta, beta1=self.beta1,
                    matched_index=np.array([r["index"] for r in self.matched], dtype=np.int64),
                    matched_beta1=np.array([r["beta1"] for r in self.matched], dtype=float),
                    matched_K=(np.array([r["k"] for r in self.matched]) if self.matched
                               else np.zeros((0, m, DIM))),
                    matched_delta=np.array([r["delta"] for r in self.matched], dtype=float))


def _match(index, target, left, right, h, spec, options, m):
    weight = (target - left[-1]) / (right[-1] - left[-1])
    guess = (1.0 - weight) * left + weight * right
    guess[-1] = target
    k_guess, _, _ = _unpack(guess, m)
    q, residuals, ok = bordered_newton(guess, h, spec, k_guess.copy(), options)
    k, delta, _ = _unpack(q, m)
    return dict(index=int(index), beta1=float(target), k=k.copy(), delta=delta, converged=bool(ok),
                residuals=residuals, quality=point_quality(k, delta, target, h, spec, options))


def continue_adam_palc(k0, delta0, h, spec, options=AdamPalcOptions(), beta1_start=0.0, targets=()):
    """Correct a start circle and continue it in beta1 by pseudo-arclength steps (module docstring).

    Inputs
    ------
    k0, delta0  : (M, 9) start grid (M odd) and rotation (radians per P return)
    h, spec     : learning rate and AdamMapSpec
    options     : AdamPalcOptions
    beta1_start : beta1 of the start circle (0.0)
    targets     : ((index, beta1), ...) momenta at which matched circles are solved when the
                  path crosses them (a target equal to beta1_start is not solved)

    Outputs
    -------
    AdamPalcBranch. Raises rmsprop_dynamics:adam_palc:Start when the start
    correction fails or the start point fails the quality gate.

    Legacy source
    -------------
    investigations/full_palc_reproduction_2026-10-07/code/adam_full.py ``run``.
    """
    require(isinstance(spec, AdamMapSpec), "rmsprop_dynamics:adam_palc:BadSpec", "spec must be an AdamMapSpec")
    k0 = np.asarray(k0, dtype=float)
    m = k0.shape[0]
    require(k0.shape == (m, DIM) and m % 2 == 1 and m >= 5, "rmsprop_dynamics:adam_palc:BadGrid",
            f"start grid {k0.shape} must be (M, 9) with M odd >= 5")
    metric = _metric(m)
    q, residuals, ok = bordered_newton(_pack(k0, delta0, beta1_start), h, spec, k0.copy(), options)
    k, delta, beta1 = _unpack(q, m)
    quality = point_quality(k, delta, beta1, h, spec, options)
    require(ok and quality["pass_gate"], "rmsprop_dynamics:adam_palc:Start",
            f"start correction failed: converged={ok}, residuals={residuals}, quality={quality}")
    # finite-difference check of [J, c] along a random unit direction, then the initial tangent
    ref = k.copy()
    _, jac, column = invariance_system(k, delta, beta1, h, spec, ref)
    direction = np.random.default_rng(options.fd_seed).normal(size=q.size)
    direction /= np.linalg.norm(direction)
    e = options.fd_step

    def base(point):
        kk, dd, bb = _unpack(point, m)
        return invariance_residual(kk, dd, bb, h, spec, ref)

    fd = (base(q + e * direction) - base(q - e * direction)) / (2.0 * e)
    t_y = solve(jac, -column, assume_a="gen", check_finite=False)
    with fp_flags_silenced():
        derivative_error = float(np.max(np.abs(fd - jac @ direction[:-1] - column * direction[-1])))
        tangent_linear = float(np.linalg.norm(jac @ t_y + column) / np.linalg.norm(column))
    require(np.isfinite(derivative_error) and np.isfinite(tangent_linear), "rmsprop_dynamics:adam_palc:NonFinite",
            "non-finite start diagnostics")
    tangent = np.r_[t_y, 1.0]
    tangent /= np.sqrt((metric * tangent) @ tangent)
    ds = min(options.max_ds, options.initial_beta1_step / abs(tangent[-1]))
    start = dict(residuals=residuals, quality=quality, derivative_error=derivative_error,
                 tangent_linear_relative=tangent_linear, initial_ds=ds)
    points = [q.copy()]
    records = [dict(step=-1, beta1=beta1, ds=0.0, parameter_tangent=float(tangent[-1]), quality=quality,
                    residuals=residuals, correction=0.0)]
    pending = [(int(i), float(b)) for i, b in targets if float(b) != float(beta1_start)]
    matched = []
    failed = 0
    previous_quality = quality
    low, high = options.beta1_window
    status = STOP_STEP_CAP
    history = History()
    for step in range(options.max_points):
        accepted = False
        for _trial in range(options.max_trials):
            candidate, residuals, ok = bordered_newton(q, h, spec, _unpack(q, m)[0].copy(), options, tangent, ds)
            kc, dc, bc = _unpack(candidate, m)
            qc = point_quality(kc, dc, bc, h, spec, options)
            offset = candidate - q - ds * tangent
            correction = float(np.sqrt((metric * offset) @ offset))
            ratio = qc["amplitude"] / previous_quality["amplitude"]
            continuity = bool(correction < options.max_correction * ds
                              and options.amplitude_ratio[0] < ratio < options.amplitude_ratio[1]
                              and abs(dc - q[-2]) < options.max_rotation_jump)
            if ok and qc["pass_gate"] and continuity and low <= bc < high:
                accepted = True
                break
            failed += 1
            history = history.append(step, "rejected_ds", ds,
                                     f"converged={ok} gate={qc['pass_gate']} continuity={continuity} beta1={bc}")
            ds *= options.ds_shrink
            if ds < options.min_ds:
                break
        if not accepted:
            status = STOP_CORRECTOR
            break
        previous = q
        secant = candidate - q
        secant /= np.sqrt((metric * secant) @ secant)
        if (metric * secant) @ tangent < 0:
            secant = -secant
        q, tangent = candidate, secant
        points.append(q.copy())
        records.append(dict(step=step, beta1=float(q[-1]), ds=float(ds), parameter_tangent=float(tangent[-1]),
                            quality=qc, residuals=residuals, correction=correction))
        for index, target in list(pending):
            if (previous[-1] - target) * (q[-1] - target) <= 0:
                matched.append(_match(index, target, previous, q, h, spec, options, m))
                pending.remove((index, target))
        previous_quality = qc
        ds = min(ds * options.ds_growth, options.max_ds)
        if qc["amplitude"] < options.stop_amplitude:
            status = STOP_NEAR_PERIOD_TWO
            break
        if q[-1] > options.beta1_stop:
            status = STOP_RANGE
            break
    stack = np.array(points)
    matched.sort(key=lambda r: r["index"])
    return AdamPalcBranch(
        schema="rmsprop-adam-palc-branch-v1", map_convention=ADAM_CIRCLE_CONVENTION, state_order=ADAM_STATE_ORDER,
        converged=status in (STOP_NEAR_PERIOD_TWO, STOP_RANGE),
        residual=max(r["quality"]["offgrid"] for r in records), history=history, h=float(h),
        k=freeze(stack[:, : m * DIM].reshape(-1, m, DIM)), delta=freeze(stack[:, m * DIM]),
        beta1=freeze(stack[:, m * DIM + 1]), points=tuple(records), failed_trials=failed, status=status,
        matched=tuple(matched), start=start)


def resample_start(k, nodes):
    """Trigonometric interpolant of a grid evaluated on a grid of ``nodes`` points.

    Inputs
    ------
    k     : (M, 9) grid on theta_j = 2 pi j/M
    nodes : new grid size (odd, >= M keeps every mode)

    Outputs
    -------
    (nodes, 9) float64 values K(2 pi j/nodes) (the resize of adam_full.py).
    """
    require(int(nodes) >= 5 and int(nodes) % 2 == 1, "rmsprop_dynamics:adam_palc:BadGrid", f"nodes={nodes}")
    return interpolate(np.asarray(k, dtype=float), grid(int(nodes)))
