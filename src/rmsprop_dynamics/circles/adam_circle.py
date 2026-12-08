"""Invariant circles of the second iterate of the autonomous Adam map and their continuation in beta1 (Section 9.1).

A lifted RMSProp circle pair is corrected at beta1 = 0, bootstrapped to beta1 = 0.005 and followed by
pseudo-arclength continuation in beta1 at fixed h until the spatial amplitude collapses. The state order is
(X1, X2, X3, M1, M2, M3, W1, W2, W3); one P-invariant component K is an (M, 9) grid on theta_j = 2 pi j / M,
with M odd so that there is no Nyquist mode. The unknowns are K, the rotation delta per P return and, for
pseudo-arclength steps, beta1; the equations are
    P_beta1(K_j) - (S(delta) K)_j = 0                                      (9M rows, node-major)
    (1/M) sum_j <K_j - R_j, R'_j> = 0                                      (phase, reference grid R)
    (1/M) sum_j <K_j - Kp_j, tK_j> + (delta - dp) td + (beta1 - bp) tb = 0  (arclength)
with S(delta) the spectral shift of circles.fourier and ' the spectral derivative. Newton steps are damped by
scales 2^-p, p = 0..8, accepted when the max-norm residual decreases; convergence means residual < 2e-11.
The lift at beta1 = 0 of an RMSProp pair G(K1(t)) = K2(t + omega), G(K2(t)) = K1(t + omega) gives K1 the
gradient at its predecessor as momentum, Ktilde_1(theta) = (X_1(theta), A X_2(theta - omega), W_1(theta)), with
delta = 2 omega. Rotation numbers rho_P = delta / (2 pi) are in turns per P return. Map evaluation uses
model.adam with explicit sums for A X; dense LU and QR go through LAPACK and are not bitwise reproducible
across machines. The recomputed branches agree with the saved ones to 1e-8.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import solve

from ..errors import require
from ..model.adam import AdamMapSpec, adam_return_with_derivatives, adam_step
from ..model.maps import matvec
from ..numerics import fp_flags_silenced, require_finite
from ..results import ADAM_STATE_ORDER, History, ResultBase, freeze
from . import fourier

DIM = 9
ADAM_CIRCLE_CONVENTION = ("P_beta1(K(theta)) = K(theta + delta), P = G_beta1 o G_beta1; one component K "
                          "on theta_j = 2 pi j/M; delta radians per P return")


@dataclass(frozen=True)
class AdamNewtonOptions:
    """Settings of the two Newton iterations of this module; the defaults are those of the saved branches."""

    tol: float = 2.0e-11  # max-norm residual accepted as converged
    max_newton: int = 11  # residual evaluations of the Newton loop
    max_halvings: int = 9  # line-search scales 2^-p, p = 0..max_halvings-1
    beta1_bounds: tuple = (-0.02, 0.9)  # open interval of admissible PALC trial beta1

    def __post_init__(self):
        """Check that the tolerance, limits and beta1 interval are valid."""
        require(self.tol > 0 and self.max_newton >= 1 and self.max_halvings >= 1,
                "rmsprop_dynamics:adam_circle:BadNewton", "tol > 0, max_newton >= 1, max_halvings >= 1")
        require(len(self.beta1_bounds) == 2 and self.beta1_bounds[0] < self.beta1_bounds[1],
                "rmsprop_dynamics:adam_circle:BadBounds", f"beta1_bounds={self.beta1_bounds}")


@dataclass(frozen=True)
class AdamContinuationOptions:
    """Settings of ``continue_adam_circle``; the defaults are those of the saved branches.

    A node of a branch is one solved circle, at one value of beta1.
    """

    nodes: int = 49  # grid size M (odd)
    newton: AdamNewtonOptions = AdamNewtonOptions()
    bootstrap_beta1: float = 0.005  # beta1 of the fixed-beta1 bootstrap node
    initial_step: float = 0.01  # initial beta1 increment of the predictor
    step_growth: float = 1.2  # step multiplier after an easy node
    growth_max_iterations: int = 4  # a node is easy when Newton needed at most this many steps
    growth_step_cap: float = 0.015  # the step grows only while below this
    step_shrink: float = 0.5  # step multiplier after a failure
    max_failures: int = 4  # consecutive failures that stop the branch
    min_step: float = 2.5e-4  # smallest beta1 step before stopping
    beta1_stop: float = 0.65  # stop once the last node reaches this beta1
    max_nodes: int = 70  # stop at this many nodes
    collapse_amplitude: float = 1.0e-6  # stop when max_i ptp(X_i) of a new node is below this
    min_tangent_beta1: float = 1e-5  # floor of |t_beta1| in ds = step / |t_beta1|
    min_progress: float = 1e-5  # accept a PALC node only if beta1 grows by more than this
    cocycle_steps: int = 6000  # P returns of the cocycle Lyapunov diagnostic
    cocycle_theta0: float = 0.123456789  # initial phase of the cocycle diagnostic
    offgrid_nodes: int = 151  # off-grid phases of the defect check
    offgrid_offset: float = 0.314  # phase offset of the defect check, in grid units
    diagnostics: bool = True  # compute the cocycle exponents of every node

    def __post_init__(self):
        """Check that the grid size is odd and that the beta1 range, step controls and limits are valid."""
        require(self.nodes >= 5 and self.nodes % 2 == 1, "rmsprop_dynamics:adam_circle:BadGrid",
                f"nodes={self.nodes} must be odd and >= 5 (no Nyquist mode)")
        require(0 < self.bootstrap_beta1 < self.beta1_stop < 1, "rmsprop_dynamics:adam_circle:BadRange",
                "need 0 < bootstrap_beta1 < beta1_stop < 1")
        require(self.initial_step > 0 and self.step_growth >= 1 and 0 < self.step_shrink < 1,
                "rmsprop_dynamics:adam_circle:BadStep", "step controls out of range")
        require(self.max_nodes >= 2 and self.max_failures >= 1 and self.cocycle_steps >= 1,
                "rmsprop_dynamics:adam_circle:BadLimits", "max_nodes >= 2, max_failures >= 1, cocycle_steps >= 1")
        require(self.offgrid_nodes >= 3, "rmsprop_dynamics:adam_circle:BadGrid", "offgrid_nodes >= 3")


# Fourier helpers: circles.fourier with floating-point flags silenced and finite results required.
def grid(m):
    """Return the m phases theta_j = 2 pi j/m, j = 0..m-1."""
    return 2.0 * np.pi * np.arange(m) / m


def interpolate(k, theta):
    """Return the trigonometric interpolant of (M, d) grid data at the phases ``theta`` (n,), shape (n, d).

    A non-finite value raises an error.
    """
    with fp_flags_silenced():
        values = fourier.evaluate_grid(np.asarray(k, dtype=float), theta)
    return require_finite(values, "rmsprop_dynamics:adam_circle:NonFinite", "non-finite Fourier evaluation")


def _shift(k, delta):
    """Return the shift matrix S(delta), the shifted grid S(delta) K and its derivative in delta.

    K is (M, d) grid data, S is (M, M), and the derivative is the spectral derivative of S(delta) K.
    """
    with fp_flags_silenced():
        s = fourier.shift_matrix(k.shape[0], delta)
        shifted = s @ k
        shifted_d = fourier.spectral_derivative(shifted)
    for array in (s, shifted, shifted_d):
        require_finite(array, "rmsprop_dynamics:adam_circle:NonFinite", "non-finite spectral shift")
    return s, shifted, shifted_d


def _tangent(k):
    """Return the spectral derivative dK/dtheta of (M, d) grid data, required to be finite."""
    with fp_flags_silenced():
        values = fourier.spectral_derivative(k)
    return require_finite(values, "rmsprop_dynamics:adam_circle:NonFinite", "non-finite spectral derivative")


# Lift from an RMSProp circle pair.
@dataclass(frozen=True)
class AdamCircleSeed(ResultBase):
    """Starting guess at beta1 = 0 for an Adam circle, made from an RMSProp pair by ``lift_rmsprop_pair``."""

    k: np.ndarray = None  # (M, 9) Ktilde_1
    k2: np.ndarray = None  # (M, 9) Ktilde_2, for plots and checks
    delta: float = 0.0  # 2 omega (radians per P return)
    h: float = 0.0  # learning rate of the RMSProp pair
    omega: float = 0.0  # rotation of the RMSProp pair (radians per G step)
    source: str = ""  # provenance of the RMSProp pair
    source_sha256: str = ""


def lift_rmsprop_pair(pair, spec, nodes=49):
    """Lift an RMSProp circle pair to an Adam circle at beta1 = 0, on ``nodes`` nodes.

    Ktilde_1(theta) = (X_1(theta), A X_2(theta - omega), W_1(theta)) and Ktilde_2 likewise with 1 and 2
    swapped, delta = 2 omega; ``pair`` is a ``CirclePair``, evaluated by trigonometric interpolation. The
    momentum uses the matrix of ``spec`` (A for the paper). Returns an ``AdamCircleSeed``.
    """
    require(isinstance(spec, AdamMapSpec), "rmsprop_dynamics:adam_circle:BadSpec", "spec must be an AdamMapSpec")
    theta = grid(int(nodes))
    k1 = interpolate(pair.k1, theta)
    k2 = interpolate(pair.k2, theta)
    x2_prev = interpolate(pair.k2, theta - pair.omega)[:, :3]
    x1_prev = interpolate(pair.k1, theta - pair.omega)[:, :3]
    lifted1 = np.column_stack([k1[:, :3], matvec(spec.a, x2_prev), k1[:, 3:6]])
    lifted2 = np.column_stack([k2[:, :3], matvec(spec.a, x1_prev), k2[:, 3:6]])
    return AdamCircleSeed(schema="rmsprop-adam-circle-seed-v1", map_convention=ADAM_CIRCLE_CONVENTION,
                          state_order=ADAM_STATE_ORDER, k=freeze(lifted1), k2=freeze(lifted2),
                          delta=2.0 * float(pair.omega), h=float(pair.h), omega=float(pair.omega),
                          source=pair.source, source_sha256=pair.source_sha256)


# Newton systems.
def invariance_residual(k, delta, beta1, h, spec, phase_ref):
    """Return the 9M + 1 residuals of the equations at fixed beta1: the invariance rows, then the phase row.

    k is an (M, 9) grid, delta the rotation in radians per P return and ``phase_ref`` the (M, 9) reference grid
    of the phase equation. The invariance rows P(K_j) - (S(delta) K)_j are ordered node by node.
    """
    m = k.shape[0]
    image = adam_step(adam_step(k, h, beta1, spec), h, beta1, spec)
    _, shifted, _ = _shift(k, delta)
    phase = np.sum((k - phase_ref) * _tangent(phase_ref)) / m
    return np.concatenate([(image - shifted).ravel(), [phase]])


def invariance_defect(k, delta, beta1, h, spec):
    """Return the largest invariance error max_j |P(K_j) - (S(delta) K)_j| over the nodes of the grid."""
    return float(np.max(np.abs(invariance_residual(k, delta, beta1, h, spec, k)[:-1])))


def invariance_system(k, delta, beta1, h, spec, phase_ref):
    """Return the residual, the Jacobian in (K, delta) and the derivative in beta1 of the fixed-beta1 equations.

    The arguments are those of ``invariance_residual``. The unknown vector is (K, delta) with K node by node;
    the residual and the beta1 column have shape (9M+1,) and the Jacobian (9M+1, 9M+1).
    """
    m = k.shape[0]
    image, dg, da = adam_return_with_derivatives(k, h, beta1, spec)
    s, shifted, shifted_d = _shift(k, delta)
    tangent = _tangent(phase_ref)
    phase = np.sum((k - phase_ref) * tangent) / m
    residual = np.concatenate([(image - shifted).ravel(), [phase]])
    jac = -np.kron(s, np.eye(DIM))
    for i in range(m):
        sl = slice(i * DIM, (i + 1) * DIM)
        jac[sl, sl] += dg[i]
    jac = np.column_stack([jac, -shifted_d.ravel()])
    jac = np.vstack([jac, np.concatenate([tangent.ravel() / m, [0.0]])])
    beta1_column = np.concatenate([da.ravel(), [0.0]])
    return residual, jac, beta1_column


@dataclass(frozen=True)
class AdamCircleNewtonResult(ResultBase):
    """Result of a Newton correction of an Adam circle, by method 'fixed-beta1' or 'pseudo-arclength'.

    ``iterations`` counts the steps accepted by the line search (on success those taken before the residual fell
    below the tolerance, as in the saved branches). ``history`` holds the residual at the start of each Newton
    iteration and ``residual`` is the last of these; if the iteration limit was reached, ``k`` has taken one more
    step since then.
    """

    k: np.ndarray = None
    delta: float = 0.0
    beta1: float = 0.0
    iterations: int = 0
    method: str = ""


def _newton_result(k, delta, beta1, converged, steps, norms, method):
    """Pack the final iterate, the convergence flag and the list ``norms`` of residuals into the result object."""
    history = History()
    for step, value in enumerate(norms):
        history = history.append(step, "residual", value)
    return AdamCircleNewtonResult(schema="rmsprop-adam-circle-newton-v1", map_convention=ADAM_CIRCLE_CONVENTION,
                                  state_order=ADAM_STATE_ORDER, converged=bool(converged),
                                  residual=float(norms[-1]) if norms else None, history=history, k=freeze(k),
                                  delta=float(delta), beta1=float(beta1), iterations=int(steps), method=method)


def newton_fixed_beta1(k0, delta0, beta1, h, spec, phase_ref, options=AdamNewtonOptions()):
    """Solve for (K, delta) of an Adam circle at fixed beta1 and h, by damped Newton steps.

    ``k0`` (M, 9) and ``delta0`` are the starting guess and ``phase_ref`` the reference grid of the phase
    equation. Returns an ``AdamCircleNewtonResult``, not converged when the iteration limit is reached or no
    trial step decreases the residual.
    """
    k, delta = np.array(k0, dtype=float, copy=True), float(delta0)
    phase_ref = np.asarray(phase_ref, dtype=float)
    m = k.shape[0]
    norms = []
    steps = 0
    for _iteration in range(options.max_newton):
        residual, jac, _ = invariance_system(k, delta, beta1, h, spec, phase_ref)
        norm = float(np.max(np.abs(residual)))
        norms.append(norm)
        if norm < options.tol:
            return _newton_result(k, delta, beta1, True, steps, norms, "fixed-beta1")
        step = solve(jac, -residual, assume_a="gen", check_finite=False)
        accepted = False
        for power in range(options.max_halvings):
            scale = 0.5 ** power
            trial_k = k + scale * step[:-1].reshape(m, DIM)
            trial_delta = delta + scale * step[-1]
            trial = invariance_residual(trial_k, trial_delta, beta1, h, spec, phase_ref)
            if np.max(np.abs(trial)) < norm:
                k, delta, accepted = trial_k, trial_delta, True
                steps += 1
                break
        if not accepted:
            break
    return _newton_result(k, delta, beta1, False, steps, norms, "fixed-beta1")


def weighted_norm(dk, ddelta, dbeta1):
    """Return the arclength norm sqrt(sum(dK * dK)/M + ddelta^2 + dbeta1^2) of an increment (dK, ddelta, dbeta1)."""
    return float(np.sqrt(np.sum(dk * dk) / dk.shape[0] + ddelta * ddelta + dbeta1 * dbeta1))


def newton_palc(predictor, tangent, h, spec, phase_ref, options=AdamNewtonOptions()):
    """Solve for (K, delta, beta1) with the pseudo-arclength equation, by damped Newton steps.

    ``predictor`` is (Kp, dp, bp) and ``tangent`` is (tK, td, tb), a unit vector in ``weighted_norm``; the
    predictor is also the starting guess. Trial steps with beta1 outside ``options.beta1_bounds`` are skipped
    by the line search. Returns an ``AdamCircleNewtonResult``.
    """
    kp, dp, bp = predictor
    tk, td, tb = tangent
    k, delta, beta1 = np.array(kp, dtype=float, copy=True), float(dp), float(bp)
    m = k.shape[0]
    lower, upper = options.beta1_bounds
    norms = []
    steps = 0

    def arc(kk, dd, bb):
        """Return the left side of the arclength equation at (kk, dd, bb)."""
        return np.sum((kk - kp) * tk) / m + (dd - dp) * td + (bb - bp) * tb

    for _iteration in range(options.max_newton):
        base, base_jac, beta1_column = invariance_system(k, delta, beta1, h, spec, phase_ref)
        residual = np.concatenate([base, [arc(k, delta, beta1)]])
        jac = np.column_stack([base_jac, beta1_column])
        jac = np.vstack([jac, np.concatenate([tk.ravel() / m, [td, tb]])])
        norm = float(np.max(np.abs(residual)))
        norms.append(norm)
        if norm < options.tol:
            return _newton_result(k, delta, beta1, True, steps, norms, "pseudo-arclength")
        step = solve(jac, -residual, assume_a="gen", check_finite=False)
        accepted = False
        for power in range(options.max_halvings):
            scale = 0.5 ** power
            trial_k = k + scale * step[: m * DIM].reshape(m, DIM)
            trial_delta = delta + scale * step[m * DIM]
            trial_beta1 = beta1 + scale * step[m * DIM + 1]
            if not (lower < trial_beta1 < upper):
                continue
            base_trial = invariance_residual(trial_k, trial_delta, trial_beta1, h, spec, phase_ref)
            arc_trial = arc(trial_k, trial_delta, trial_beta1)
            if max(np.max(np.abs(base_trial)), abs(arc_trial)) < norm:
                k, delta, beta1, accepted = trial_k, trial_delta, trial_beta1, True
                steps += 1
                break
        if not accepted:
            break
    return _newton_result(k, delta, beta1, False, steps, norms, "pseudo-arclength")


# Diagnostics and geometry.
def fourier_diagnostics(k):
    """Return three measures (tail_max, tail_ratio, coefficient_max) of the Fourier decay of an (M, 9) grid.

    tail_max is the largest coefficient norm among the three outermost |modes|, tail_ratio their l2 share of all
    coefficient norms, and coefficient_max the largest coefficient norm.
    """
    m = k.shape[0]
    coeff = fourier.coefficients(k)
    absolute = np.abs(fourier.modes(m))
    q = np.linalg.norm(coeff, axis=1)
    outer = q[absolute >= np.max(absolute) - 2]
    ratio = float(np.linalg.norm(outer) / max(np.linalg.norm(q), np.finfo(float).tiny))
    return float(np.max(outer)), ratio, float(np.max(q))


def rms_amplitude_x(k):
    """Return the amplitude sqrt(sum over X coordinates and m != 0 of |c_m|^2) of a circle grid.

    It does not depend on the phase origin, so it can compare branches with different ones.
    """
    c = fourier.coefficients(np.asarray(k)[:, :3])
    return float(np.sqrt(np.sum(np.abs(c[1:]) ** 2)))


def geometry_summary(k):
    """Return the mean and the rms of each coordinate of a circle grid, as lists in dict(mean, rms).

    The mean is the zero Fourier mode and the rms the root of the energy of the non-constant modes.
    """
    c = fourier.coefficients(np.asarray(k))
    return dict(mean=[float(v) for v in c[0].real], rms=[float(v) for v in np.sqrt(np.sum(np.abs(c[1:]) ** 2, axis=0))])


def cocycle_exponents(k, delta, beta1, h, spec, steps=6000, theta0=0.123456789):
    """Return the 9 Lyapunov exponents per P return of the circle, in decreasing order.

    They are those of the cocycle DP(K(theta)) over theta -> theta + delta, by QR:
    Q_{n+1} R_{n+1} = DP(K(theta_n)) Q_n and lambda_i = (1/steps) sum_n log max(|R_n,ii|, 1e-300). The circle
    dynamics is taken to be the rigid rotation by delta, as it is for a solution of the invariance equation.
    """
    q = np.eye(DIM)
    sums = np.zeros(DIM)
    theta = float(theta0)
    for _ in range(int(steps)):
        z = interpolate(k, np.array([theta]))
        _, jac, _ = adam_return_with_derivatives(z, h, beta1, spec)
        q, r = np.linalg.qr(jac[0] @ q)
        sums += np.log(np.maximum(np.abs(np.diag(r)), 1e-300))
        theta = (theta + delta) % (2.0 * np.pi)
    return np.sort(sums / steps)[::-1]


def offgrid_return_defect(k, delta, beta1, h, spec, nodes=151, offset=0.314):
    """Return max |P(K(theta)) - K(theta + delta)| over the phases theta = 2 pi (j + offset)/nodes, j = 0..nodes-1.

    K is interpolated between its grid points; delta is in radians per P return.
    """
    theta = 2.0 * np.pi * (np.arange(nodes) + offset) / nodes
    u = interpolate(k, theta)
    v = interpolate(k, theta + delta)
    p = adam_step(adam_step(u, h, beta1, spec), h, beta1, spec)
    return float(np.max(np.abs(p - v)))


def spatial_amplitude(k):
    """Return the spatial amplitude of a circle grid, the largest range max - min of X_1, X_2, X_3 (Table SM9)."""
    return float(np.max(np.ptp(np.asarray(k)[:, :3], axis=0)))


def offgrid_defect(k, delta, beta1, h, spec, points=2048, offsets=(0.213, 0.417, 0.731)):
    """Return the invariance error of P = G_beta1^2 on shifted phase grids, as defined for Table SM9.

    This is the max over the offsets of max |P(K(theta)) - K(theta + delta)|, theta = 2 pi (j + offset)/points.
    """
    worst = 0.0
    for offset in offsets:
        theta = 2.0 * np.pi * (np.arange(points) + offset) / points
        u = interpolate(k, theta)
        image = adam_step(adam_step(u, h, beta1, spec), h, beta1, spec)
        worst = max(worst, float(np.max(np.abs(image - interpolate(k, theta + delta)))))
    return worst


def node_quality(k, delta, beta1, h, spec, options=AdamContinuationOptions()):
    """Return the invariance errors of a circle on its grid ('residual') and between its nodes ('offgrid_P_defect')."""
    return dict(residual=invariance_defect(k, delta, beta1, h, spec),
                offgrid_P_defect=offgrid_return_defect(k, delta, beta1, h, spec, options.offgrid_nodes,
                                                       options.offgrid_offset))


def node_diagnostics(k, delta, beta1, h, spec, iterations, method, options=AdamContinuationOptions()):
    """Return the dict recorded for one solved circle of a branch: errors, Fourier tail, amplitudes and exponents.

    ``rotation_number_turns`` is delta/2 pi per P return and ``phase_residual`` is 0 by construction. With
    ``options.diagnostics`` the record also holds the Lyapunov exponents of ``cocycle_exponents``, the tangent
    exponent (closest to 0) and the nearest normal exponent (closest to 0 among the others).
    """
    m = k.shape[0]
    tail_max, tail_ratio, coeff_max = fourier_diagnostics(k)
    quality = node_quality(k, delta, beta1, h, spec, options)
    record = dict(
        beta1=float(beta1), h=float(h), M=int(m), N_effective=(m - 1) // 2,
        delta_return_radians=float(delta), rotation_number_turns=float(delta / (2.0 * np.pi)),
        newton_residual_max=quality["residual"], phase_residual=0.0,
        newton_iterations=int(iterations), continuation_method=method, tail_max_outer3=tail_max,
        tail_l2_ratio_outer3=tail_ratio, coefficient_max=coeff_max, minimum_W=float(np.min(k[:, 6:9])),
        amplitude_X=float(np.max(np.ptp(k[:, :3], axis=0))), rms_amplitude_X=rms_amplitude_x(k),
        offgrid_P_defect=quality["offgrid_P_defect"])
    if options.diagnostics:
        exponents = cocycle_exponents(k, delta, beta1, h, spec, options.cocycle_steps, options.cocycle_theta0)
        tangent_index = int(np.argmin(np.abs(exponents)))
        normal = np.delete(exponents, tangent_index)
        nearest = float(normal[np.argmin(np.abs(normal))])
        record.update(tangent_exponent=float(exponents[tangent_index]), nearest_normal_exponent=nearest,
                      nearest_normal_multiplier=float(np.exp(nearest)),
                      lyapunov_return=[float(v) for v in exponents])
    return record


# Continuation in beta1.
STOP_COLLAPSE = "amplitude_collapse"
STOP_BETA1 = "beta1_stop_or_max_nodes"
STOP_SOLVER = "solver_failure"


@dataclass(frozen=True)
class AdamCircleBranch(ResultBase):
    """A branch of Adam circles at fixed h, followed in beta1 by ``continue_adam_circle``.

    ``converged`` is True when the branch ended by a stop rule (amplitude collapse, beta1_stop, max_nodes) and
    False when Newton failed after step halving; every stored node is a converged Newton solution either way.
    ``residual`` is the largest node residual.
    """

    h: float = 0.0
    k: np.ndarray = None  # (n, M, 9) node grids
    delta: np.ndarray = None  # (n,) return rotations (radians per P return)
    beta1: np.ndarray = None  # (n,) momenta
    nodes: tuple = ()  # per-node dicts of ``node_diagnostics``
    stop: str = ""  # one of the STOP_* codes
    breakdown: dict = field(default_factory=dict)  # reason and last beta1 of the stop rule or solver limit
    seed_delta: float = 0.0  # delta of the lifted seed

    @property
    def count(self):
        """Number of solved circles in the branch."""
        return int(self.beta1.shape[0])

    def to_arrays(self):
        """Return the arrays h, K (n, M, 9), delta (n,), beta1 (n,) as a dict, for saving."""
        return dict(h=np.float64(self.h), K=self.k, delta=self.delta, beta1=self.beta1)


def continue_adam_circle(seed, spec, options=AdamContinuationOptions()):
    """Correct the starting guess ``seed`` at beta1 = 0 and follow the circle in beta1; returns a branch.

    Newton runs first at beta1 = 0 with the seed as phase reference, then at bootstrap_beta1 from that solution;
    both must converge (rmsprop_dynamics:adam_circle:InitialCorrection otherwise). Then, while beta1 < beta1_stop
    and there are fewer than max_nodes nodes, the secant through the last two nodes (oriented so t_beta1 >= 0)
    gives a predictor at ds = step/max(|t_beta1|, min_tangent_beta1), corrected by ``newton_palc`` with the last
    node as phase reference. A node is accepted when Newton converges and beta1 advances by more than
    min_progress. The run stops when the X amplitude of a new node falls below collapse_amplitude; otherwise the
    step grows after an easy node and is multiplied by step_shrink after a failure, and the run stops after
    max_failures consecutive failures or when the step drops below min_step.
    """
    require(isinstance(spec, AdamMapSpec), "rmsprop_dynamics:adam_circle:BadSpec", "spec must be an AdamMapSpec")
    h = seed.h
    k_seed = np.asarray(seed.k, dtype=float)
    require(k_seed.shape == (options.nodes, DIM), "rmsprop_dynamics:adam_circle:WrongShape",
            f"seed grid {k_seed.shape} != ({options.nodes}, 9)")
    newton = options.newton
    first = newton_fixed_beta1(k_seed, seed.delta, 0.0, h, spec, k_seed, newton)
    require(first.converged, "rmsprop_dynamics:adam_circle:InitialCorrection",
            f"beta1=0 correction failed: residuals {first.history.values('residual')}")
    states = [(first.k, first.delta, 0.0)]
    records = [node_diagnostics(first.k, first.delta, 0.0, h, spec, first.iterations,
                                "fixed-beta1 initialization", options)]
    boot = newton_fixed_beta1(first.k, first.delta, options.bootstrap_beta1, h, spec, first.k, newton)
    require(boot.converged, "rmsprop_dynamics:adam_circle:InitialCorrection",
            f"beta1={options.bootstrap_beta1} bootstrap failed: residuals {boot.history.values('residual')}")
    states.append((boot.k, boot.delta, options.bootstrap_beta1))
    records.append(node_diagnostics(boot.k, boot.delta, options.bootstrap_beta1, h, spec, boot.iterations,
                                    "fixed-beta1 bootstrap", options))
    step = options.initial_step
    failures = 0
    stop = STOP_BETA1
    breakdown = dict(reason="beta1_stop or max_nodes reached")
    history = History()
    while states[-1][2] < options.beta1_stop and len(states) < options.max_nodes:
        km, dm, bm = states[-2]
        k, d, b = states[-1]
        dk, dd, db = k - km, d - dm, b - bm
        norm = weighted_norm(dk, dd, db)
        tangent = (dk / norm, dd / norm, db / norm)
        if tangent[2] < 0:
            tangent = tuple(-x for x in tangent)
        ds = step / max(abs(tangent[2]), options.min_tangent_beta1)
        predictor = (k + ds * tangent[0], d + ds * tangent[1], b + ds * tangent[2])
        result = newton_palc(predictor, tangent, h, spec, k, newton)
        history = history.append(len(states), "palc_step", step,
                                 f"converged={result.converged} steps={result.iterations}")
        if result.converged and result.beta1 > b + options.min_progress:
            states.append((result.k, result.delta, result.beta1))
            records.append(node_diagnostics(result.k, result.delta, result.beta1, h, spec, result.iterations,
                                            "pseudo-arclength", options))
            failures = 0
            if records[-1]["amplitude_X"] < options.collapse_amplitude:
                stop = STOP_COLLAPSE
                breakdown = dict(
                    reason=(f"X amplitude of the last node fell below {options.collapse_amplitude:g} "
                            "(numerical collapse toward the period-two pair); stop rule, not a termination "
                            "theorem"),
                    last_beta1=result.beta1, last_nondegenerate_beta1=records[-2]["beta1"])
                break
            if result.iterations <= options.growth_max_iterations and step < options.growth_step_cap:
                step *= options.step_growth
        else:
            step *= options.step_shrink
            failures += 1
            if failures >= options.max_failures or step < options.min_step:
                stop = STOP_SOLVER
                breakdown = dict(reason="Newton/PALC failure after step halving (solver limit, not an endpoint)",
                                 last_beta1=states[-1][2], attempt_history=result.history.values("residual"))
                break
    breakdown.setdefault("last_beta1", states[-1][2])
    return AdamCircleBranch(
        schema="rmsprop-adam-circle-branch-v1", map_convention=ADAM_CIRCLE_CONVENTION, state_order=ADAM_STATE_ORDER,
        converged=stop != STOP_SOLVER, residual=max(r["newton_residual_max"] for r in records), history=history,
        h=float(h), k=freeze(np.array([s[0] for s in states])), delta=freeze(np.array([s[1] for s in states])),
        beta1=freeze(np.array([s[2] for s in states])), nodes=tuple(records), stop=stop, breakdown=breakdown,
        seed_delta=float(seed.delta))


def correct_at_beta1(branch, target, spec, options=AdamContinuationOptions()):
    """Solve for the circle at a prescribed beta1 strictly inside the range of an increasing branch.

    (K, delta) are interpolated linearly in beta1 between the two bracketing nodes and corrected by
    ``newton_fixed_beta1`` with node 0 as phase reference. Returns the AdamCircleNewtonResult and a dict with
    its convergence, invariance errors and the two nodes used.
    """
    beta1 = np.asarray(branch.beta1)
    require(beta1[0] < target < beta1[-1], "rmsprop_dynamics:adam_circle:OutOfRange",
            f"target {target} outside ({beta1[0]}, {beta1[-1]})")
    j = int(np.searchsorted(beta1, target))
    i = j - 1
    weight = (target - beta1[i]) / (beta1[j] - beta1[i])
    k = (1 - weight) * branch.k[i] + weight * branch.k[j]
    delta = (1 - weight) * branch.delta[i] + weight * branch.delta[j]
    result = newton_fixed_beta1(k, delta, target, branch.h, spec, branch.k[0], options.newton)
    quality = node_quality(result.k, result.delta, target, branch.h, spec, options)
    record = dict(beta1=float(target), converged=bool(result.converged), newton_iterations=int(result.iterations),
                  newton_residual_max=quality["residual"], delta=float(result.delta), interpolated_between=[i, j],
                  offgrid_P_defect=quality["offgrid_P_defect"])
    return result, record


def circle_pair_curves(k, beta1, h, spec, samples=1000, closed=False):
    """Return dense curves (u, v) of a circle and of its image v = G_beta1(u), for plotting.

    Both have shape (samples, 9), at the phases 2 pi j/samples, j = 0..samples-1. With ``closed`` the phase
    j = samples is added, so that the curve closes.
    """
    count = samples + 1 if closed else samples
    u = interpolate(np.asarray(k, dtype=float), 2.0 * np.pi * np.arange(count) / samples)
    return u, adam_step(u, h, beta1, spec)
