"""Invariant circles of the autonomous Adam return map and their continuation in beta1.

A lifted RMSProp circle pair (Section 9.1, "Continuation of invariant circles
into Adam") is corrected at beta1 = 0, bootstrapped to beta1 = 0.005 and then
followed by pseudo-arclength continuation in beta1 at fixed h until the
circle's spatial amplitude collapses.

Equations
---------
Unknowns: one P-invariant component K sampled on theta_j = 2 pi j/M
(M = 49, an (M, 9) array), the return rotation delta (radians per P return)
and, for pseudo-arclength steps, beta1.

    invariance   P_{beta1}(K(theta_j)) - (S(delta) K)_j = 0               (9M equations)
    phase        (1/M) sum_j <K_j - R_j, R'_j> = 0                        (R = reference grid)
    arclength    (1/M) sum_j <K_j - Kp_j, tK_j> + (delta - dp) td + (beta1 - bp) tb = 0

S(delta) is the spectral shift matrix of grid data (``circles.fourier.shift_matrix``:
(S K)(theta_j) = K(theta_j + delta)); the delta-derivative of S(delta) K is the
spectral derivative of S(delta) K (``fourier.spectral_derivative``; M odd, so no
Nyquist mode); R' is the spectral derivative of R. Newton steps solve the
(9M+1) or (9M+2) square system with the Jacobian

    [ blockdiag(DP(K_j)) - S(delta) (x) I_9 | -d(S K)/ddelta | dP/dbeta1 ]
    [ R'^T / M                              |  0             |  0        ]
    [ tK^T / M                              |  td            |  tb       ]  (PALC only)

followed by a backtracking line search (step scale 2^-p, p = 0..8, accepted
when the max-norm residual decreases). Convergence: max-norm residual < 2e-11.

The invariance defect of a grid K is max_j |P(K_j) - (S(delta) K)_j| (the
invariance rows of the residual); the off-grid P defect is the same quantity
at 151 shifted phases through the trigonometric interpolant.

Lift at beta1 = 0 (Section 9.1)
-------------------------------
For an RMSProp pair G(K1(t)) = K2(t + omega), G(K2(t)) = K1(t + omega) with
K_j = (X_j, W_j), the momentum of K1(theta) is the gradient at its
predecessor K2(theta - omega):

    Ktilde_1(theta) = (X_1(theta), A X_2(theta - omega), W_1(theta)),  delta = 2 omega.

Conventions
-----------
* State order (X1, X2, X3, M1, M2, M3, W1, W2, W3); grids are endpoint-free,
  coefficients in NumPy FFT order (``np.fft.fftfreq``); M odd avoids the
  Nyquist mode.
* The code name F equals the paper's G_{beta1}; P = G o G; delta and every
  exponent here are per P return; rho_P = delta/(2 pi) turns per P return.
* The second component is K2(theta) = G(K1(theta - delta/2)) up to a phase
  shift; plots draw K1 and its image G(K1).

Arithmetic
----------
binary64. Map evaluation uses ``model.adam`` (explicit left-to-right A X).
Fourier operations use ``circles.fourier``; they agree with a
dense-exponential construction of the shift to about 1e-13, and the
recomputed branches agree with the saved branches
(reference/printed_values/compute_adam_circles.json) to 1e-8 (checked
by scripts/adam/compute_adam_circles). Complex products are wrapped in
``numerics.fp_flags_silenced`` and checked with ``numerics.require_finite``.
Linear algebra (dense LU, QR) uses LAPACK/BLAS and is not bitwise
reproducible across machines.

Not claimed
-----------
Floating-point Newton/continuation only. A converged node is a numerical
solution of the discretized invariance equation with a small off-grid defect;
no existence, normal hyperbolicity or bifurcation is proved. A continuation
stop (amplitude collapse, step-size failure) is not evidence that the
mathematical family terminates.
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


# ---------------------------------------------------------------------------
# options
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AdamNewtonOptions:
    """Newton options (defaults = the saved branches).

    Fields
    ------
    tol              max-norm residual accepted as converged (2e-11)
    max_newton       residual evaluations of the Newton loop (11)
    max_halvings     line-search trial scales 2^-p, p = 0..max_halvings-1 (9)
    beta1_bounds     open interval of admissible PALC trial beta1 (-0.02, 0.9)
    """

    tol: float = 2.0e-11
    max_newton: int = 11
    max_halvings: int = 9
    beta1_bounds: tuple = (-0.02, 0.9)

    def __post_init__(self):
        require(self.tol > 0 and self.max_newton >= 1 and self.max_halvings >= 1,
                "rmsprop_dynamics:adam_circle:BadNewton", "tol > 0, max_newton >= 1, max_halvings >= 1")
        require(len(self.beta1_bounds) == 2 and self.beta1_bounds[0] < self.beta1_bounds[1],
                "rmsprop_dynamics:adam_circle:BadBounds", f"beta1_bounds={self.beta1_bounds}")


@dataclass(frozen=True)
class AdamContinuationOptions:
    """Continuation options (defaults = the saved branches).

    Fields
    ------
    nodes                grid size M of the circle component (49)
    newton               AdamNewtonOptions
    bootstrap_beta1      beta1 of the fixed-beta1 bootstrap node (0.005)
    initial_step         initial beta1 increment of the predictor (0.01)
    step_growth          step multiplier after an easy node (1.2)
    growth_max_iterations  a node is easy when Newton needed at most this many steps (4)
    growth_step_cap      the step grows only while it is below this value (0.015)
    step_shrink          step multiplier after a failure (0.5)
    max_failures         consecutive failures that stop the branch (4)
    min_step             smallest beta1 step before stopping (2.5e-4)
    beta1_stop           stop once the last node reaches this beta1 (0.65)
    max_nodes            stop at this many nodes (70)
    collapse_amplitude   stop when max_i ptp(X_i) of a new node is below this (1e-6)
    min_tangent_beta1    floor of |t_beta1| in ds = step/|t_beta1| (1e-5)
    min_progress         accept a PALC node only if beta1 grows by more than this (1e-5)
    cocycle_steps        P returns of the cocycle Lyapunov diagnostic (6000)
    cocycle_theta0       initial phase of the cocycle diagnostic (0.123456789)
    offgrid_nodes        off-grid phases of the defect check (151)
    offgrid_offset       phase offset of the defect check, in grid units (0.314)
    diagnostics          compute the cocycle exponents of every node (True)
    """

    nodes: int = 49
    newton: AdamNewtonOptions = AdamNewtonOptions()
    bootstrap_beta1: float = 0.005
    initial_step: float = 0.01
    step_growth: float = 1.2
    growth_max_iterations: int = 4
    growth_step_cap: float = 0.015
    step_shrink: float = 0.5
    max_failures: int = 4
    min_step: float = 2.5e-4
    beta1_stop: float = 0.65
    max_nodes: int = 70
    collapse_amplitude: float = 1.0e-6
    min_tangent_beta1: float = 1e-5
    min_progress: float = 1e-5
    cocycle_steps: int = 6000
    cocycle_theta0: float = 0.123456789
    offgrid_nodes: int = 151
    offgrid_offset: float = 0.314
    diagnostics: bool = True

    def __post_init__(self):
        require(self.nodes >= 5 and self.nodes % 2 == 1, "rmsprop_dynamics:adam_circle:BadGrid",
                f"nodes={self.nodes} must be odd and >= 5 (no Nyquist mode)")
        require(0 < self.bootstrap_beta1 < self.beta1_stop < 1, "rmsprop_dynamics:adam_circle:BadRange",
                "need 0 < bootstrap_beta1 < beta1_stop < 1")
        require(self.initial_step > 0 and self.step_growth >= 1 and 0 < self.step_shrink < 1,
                "rmsprop_dynamics:adam_circle:BadStep", "step controls out of range")
        require(self.max_nodes >= 2 and self.max_failures >= 1 and self.cocycle_steps >= 1,
                "rmsprop_dynamics:adam_circle:BadLimits", "max_nodes >= 2, max_failures >= 1, cocycle_steps >= 1")
        require(self.offgrid_nodes >= 3, "rmsprop_dynamics:adam_circle:BadGrid", "offgrid_nodes >= 3")


# ---------------------------------------------------------------------------
# Fourier helpers (circles.fourier with the flag/finite discipline of numerics)
# ---------------------------------------------------------------------------
def grid(m):
    """Endpoint-free phase grid.

    Inputs
    ------
    m : int number of nodes

    Outputs
    -------
    (m,) float64 theta_j = 2 pi j / m.
    """
    return 2.0 * np.pi * np.arange(m) / m


def interpolate(k, theta):
    """Trigonometric interpolant of grid data at arbitrary phases (``fourier.evaluate_grid``).

    Inputs
    ------
    k     : (M, d) grid values on ``grid(M)``
    theta : scalar or (n,) phases

    Outputs
    -------
    (n, d) float64 values; rmsprop_dynamics:adam_circle:NonFinite if any is not finite.
    """
    with fp_flags_silenced():
        values = fourier.evaluate_grid(np.asarray(k, dtype=float), theta)
    return require_finite(values, "rmsprop_dynamics:adam_circle:NonFinite", "non-finite Fourier evaluation")


def _shift(k, delta):
    """(S(delta), S(delta) K, d(S(delta) K)/ddelta) for grid data K (module docstring)."""
    with fp_flags_silenced():
        s = fourier.shift_matrix(k.shape[0], delta)
        shifted = s @ k
        shifted_d = fourier.spectral_derivative(shifted)
    for array in (s, shifted, shifted_d):
        require_finite(array, "rmsprop_dynamics:adam_circle:NonFinite", "non-finite spectral shift")
    return s, shifted, shifted_d


def _tangent(k):
    with fp_flags_silenced():
        values = fourier.spectral_derivative(k)
    return require_finite(values, "rmsprop_dynamics:adam_circle:NonFinite", "non-finite spectral derivative")


# ---------------------------------------------------------------------------
# lift from an RMSProp circle pair
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AdamCircleSeed(ResultBase):
    """Lifted beta1 = 0 initial guess (schema 'rmsprop-adam-circle-seed-v1').

    Fields (besides ResultBase)
    ------
    k        (M, 9) Ktilde_1 on theta_j = 2 pi j/M
    k2       (M, 9) Ktilde_2 (for plots and checks)
    delta    2 omega (radians per P return)
    h        learning rate of the RMSProp pair
    omega    rotation of the RMSProp pair (radians per G step)
    source, source_sha256   provenance of the RMSProp pair
    """

    k: np.ndarray = None
    k2: np.ndarray = None
    delta: float = 0.0
    h: float = 0.0
    omega: float = 0.0
    source: str = ""
    source_sha256: str = ""


def lift_rmsprop_pair(pair, spec, nodes=49):
    """Lift an RMSProp circle pair to an autonomous-Adam circle at beta1 = 0.

    Inputs
    ------
    pair  : io.checkpoints.CirclePair with G(K1(t)) = K2(t+omega), G(K2(t)) = K1(t+omega)
    spec  : AdamMapSpec; its matrix builds the momentum (A_sym for the paper)
    nodes : grid size M of the Adam component (49)

    Outputs
    -------
    AdamCircleSeed with Ktilde_1(theta) = (X_1(theta), A X_2(theta-omega), W_1(theta)),
    Ktilde_2(theta) = (X_2(theta), A X_1(theta-omega), W_2(theta)) and
    delta = 2 omega; the RMSProp components are evaluated with their
    trigonometric interpolants.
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


# ---------------------------------------------------------------------------
# Newton systems
# ---------------------------------------------------------------------------
def invariance_residual(k, delta, beta1, h, spec, phase_ref):
    """Residual of the fixed-parameter system (module docstring).

    Inputs
    ------
    k         : (M, 9) grid;  delta : rotation (radians per P return)
    beta1, h  : parameters;   spec  : AdamMapSpec
    phase_ref : (M, 9) reference grid R of the phase condition

    Outputs
    -------
    (9M + 1,) float64: invariance rows P(K_j) - (S K)_j (node-major, 9 per node), then the phase row.
    """
    m = k.shape[0]
    image = adam_step(adam_step(k, h, beta1, spec), h, beta1, spec)
    _, shifted, _ = _shift(k, delta)
    phase = np.sum((k - phase_ref) * _tangent(phase_ref)) / m
    return np.concatenate([(image - shifted).ravel(), [phase]])


def invariance_defect(k, delta, beta1, h, spec):
    """On-grid invariance defect max_j |P(K_j) - (S(delta) K)_j| (the invariance rows of the residual).

    Inputs
    ------
    k, delta, beta1, h, spec : as in ``invariance_residual``

    Outputs
    -------
    float (max norm over nodes and coordinates).
    """
    return float(np.max(np.abs(invariance_residual(k, delta, beta1, h, spec, k)[:-1])))


def invariance_system(k, delta, beta1, h, spec, phase_ref):
    """Residual, Jacobian in (K, delta) and the beta1 column of the fixed-parameter system.

    Inputs
    ------
    k, delta, beta1, h, spec, phase_ref : as in ``invariance_residual``

    Outputs
    -------
    (residual (9M+1,), jacobian (9M+1, 9M+1), beta1_column (9M+1,)); the
    unknown vector is (K raveled node-major, delta).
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
    """Result of a Newton correction.

    Fields (besides ResultBase)
    ------
    k (M,9), delta, beta1
    iterations  Newton steps accepted by the line search (on success, the steps
                taken before the residual fell below the tolerance, as in the
                saved branches; residual evaluations are in ``history``)
    method      'fixed-beta1' or 'pseudo-arclength'
    ``converged`` is True when the max-norm residual fell below ``tol``;
    ``residual`` is the last residual evaluated and ``history`` holds one
    'residual' entry per evaluation.
    """

    k: np.ndarray = None
    delta: float = 0.0
    beta1: float = 0.0
    iterations: int = 0
    method: str = ""


def _newton_result(k, delta, beta1, converged, steps, norms, method):
    history = History()
    for step, value in enumerate(norms):
        history = history.append(step, "residual", value)
    return AdamCircleNewtonResult(schema="rmsprop-adam-circle-newton-v1", map_convention=ADAM_CIRCLE_CONVENTION,
                                  state_order=ADAM_STATE_ORDER, converged=bool(converged),
                                  residual=float(norms[-1]) if norms else None, history=history, k=freeze(k),
                                  delta=float(delta), beta1=float(beta1), iterations=int(steps), method=method)


def newton_fixed_beta1(k0, delta0, beta1, h, spec, phase_ref, options=AdamNewtonOptions()):
    """Damped Newton for (K, delta) at fixed beta1 and h.

    Inputs
    ------
    k0 (M,9), delta0 : initial guess; beta1, h : parameters; spec : AdamMapSpec
    phase_ref (M,9)  : reference grid R of the phase condition
    options          : AdamNewtonOptions

    Outputs
    -------
    AdamCircleNewtonResult (method 'fixed-beta1'). Not converged when the loop
    ends or no trial step decreases the residual.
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
    """Arclength metric of the pseudo-arclength continuation.

    Inputs
    ------
    dk : (M, 9) grid difference; ddelta, dbeta1 : floats

    Outputs
    -------
    float sqrt(sum(dK*dK)/M + ddelta^2 + dbeta1^2).
    """
    return float(np.sqrt(np.sum(dk * dk) / dk.shape[0] + ddelta * ddelta + dbeta1 * dbeta1))


def newton_palc(predictor, tangent, h, spec, phase_ref, options=AdamNewtonOptions()):
    """Damped Newton for (K, delta, beta1) with the pseudo-arclength condition.

    Inputs
    ------
    predictor : (Kp (M,9), dp, bp)
    tangent   : (tK (M,9), td, tb), unit in ``weighted_norm``
    h, spec, phase_ref, options : as in ``newton_fixed_beta1``

    Outputs
    -------
    AdamCircleNewtonResult (method 'pseudo-arclength'). Trial beta1 outside
    ``options.beta1_bounds`` are skipped by the line search.
    """
    kp, dp, bp = predictor
    tk, td, tb = tangent
    k, delta, beta1 = np.array(kp, dtype=float, copy=True), float(dp), float(bp)
    m = k.shape[0]
    lower, upper = options.beta1_bounds
    norms = []
    steps = 0

    def arc(kk, dd, bb):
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


# ---------------------------------------------------------------------------
# diagnostics and geometry
# ---------------------------------------------------------------------------
def fourier_diagnostics(k):
    """Fourier tail measures over the three outermost |modes|.

    Inputs
    ------
    k : (M, 9) grid

    Outputs
    -------
    (tail_max, tail_ratio, coefficient_max): largest coefficient norm among
    the three outermost |modes|, their l2 share of all coefficient norms, and
    the largest coefficient norm.
    """
    m = k.shape[0]
    coeff = fourier.coefficients(k)
    absolute = np.abs(fourier.modes(m))
    q = np.linalg.norm(coeff, axis=1)
    outer = q[absolute >= np.max(absolute) - 2]
    ratio = float(np.linalg.norm(outer) / max(np.linalg.norm(q), np.finfo(float).tiny))
    return float(np.max(outer)), ratio, float(np.max(q))


def rms_amplitude_x(k):
    """Phase-invariant spatial amplitude of a circle grid.

    Inputs
    ------
    k : (M, 9) grid

    Outputs
    -------
    float sqrt(sum_{i<3} sum_{m != 0} |c_{m,i}|^2), c = FFT coefficients / M
    (invariant under phase shifts; used to compare branches with different
    phase origins).
    """
    c = fourier.coefficients(np.asarray(k)[:, :3])
    return float(np.sqrt(np.sum(np.abs(c[1:]) ** 2)))


def geometry_summary(k):
    """Phase-invariant summary of a circle grid per coordinate.

    Inputs
    ------
    k : (M, 9) grid

    Outputs
    -------
    dict mean (the zero Fourier mode of each coordinate, 9 floats) and rms
    (sqrt of the energy of the non-constant modes of each coordinate, 9 floats).
    """
    c = fourier.coefficients(np.asarray(k))
    return dict(mean=[float(v) for v in c[0].real], rms=[float(v) for v in np.sqrt(np.sum(np.abs(c[1:]) ** 2, axis=0))])


def cocycle_exponents(k, delta, beta1, h, spec, steps=6000, theta0=0.123456789):
    """Lyapunov exponents per P return of the cocycle DP(K(theta)) over theta -> theta + delta.

    Equations
    ---------
    Q_{n+1} R_{n+1} = DP(K(theta_n)) Q_n (NumPy QR), theta_{n+1} = theta_n + delta mod 2 pi,
    lambda_i = (1/steps) sum_n log max(|R_n,ii|, 1e-300), sorted decreasing.
    Assumes the circle dynamics is the rigid rotation by delta in the chosen
    parametrization (true for a solution of the invariance equation).

    Inputs
    ------
    k, delta, beta1, h, spec : circle and parameters (as in ``invariance_residual``)
    steps  : P returns (6000)
    theta0 : initial phase (0.123456789)

    Outputs
    -------
    (9,) float64 exponents per P return, decreasing.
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
    """Off-grid invariance defect through the trigonometric interpolant.

    Inputs
    ------
    k, delta, beta1, h, spec : circle and parameters
    nodes  : number of phases (151)
    offset : phase offset in grid units (0.314)

    Outputs
    -------
    float max |P(K(theta)) - K(theta + delta)| over theta = 2 pi (j + offset)/nodes.
    """
    theta = 2.0 * np.pi * (np.arange(nodes) + offset) / nodes
    u = interpolate(k, theta)
    v = interpolate(k, theta + delta)
    p = adam_step(adam_step(u, h, beta1, spec), h, beta1, spec)
    return float(np.max(np.abs(p - v)))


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


def node_quality(k, delta, beta1, h, spec, options=AdamContinuationOptions()):
    """On-grid and off-grid invariance defects of one circle (the per-node acceptance quantities).

    Inputs
    ------
    k, delta, beta1, h, spec : circle and parameters
    options : AdamContinuationOptions (off-grid phases and offset)

    Outputs
    -------
    dict residual (``invariance_defect``) and offgrid_P_defect (``offgrid_return_defect``).
    """
    return dict(residual=invariance_defect(k, delta, beta1, h, spec),
                offgrid_P_defect=offgrid_return_defect(k, delta, beta1, h, spec, options.offgrid_nodes,
                                                       options.offgrid_offset))


def node_diagnostics(k, delta, beta1, h, spec, iterations, method, options=AdamContinuationOptions()):
    """Per-node record of the saved branches plus the off-grid defect.

    Inputs
    ------
    k, delta, beta1, h, spec : node and parameters
    iterations : Newton steps of the node's correction
    method     : how the node was obtained (recorded)
    options    : AdamContinuationOptions (off-grid and cocycle settings)

    Outputs
    -------
    dict with beta1, h, M, N_effective, delta_return_radians,
    rotation_number_turns (= delta/2pi, per P return), newton_residual_max
    (``invariance_defect``), phase_residual (0 by construction), newton_iterations,
    continuation_method, Fourier tail measures, minimum_W, amplitude_X
    (max_i ptp X_i), rms_amplitude_X, offgrid_P_defect and, when
    ``options.diagnostics``, the cocycle exponents per P return (tangent =
    closest to 0, nearest normal = closest to 0 among the others).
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


# ---------------------------------------------------------------------------
# continuation
# ---------------------------------------------------------------------------
STOP_COLLAPSE = "amplitude_collapse"
STOP_BETA1 = "beta1_stop_or_max_nodes"
STOP_SOLVER = "solver_failure"


@dataclass(frozen=True)
class AdamCircleBranch(ResultBase):
    """A continued branch of Adam circles at fixed h (schema 'rmsprop-adam-circle-branch-v1').

    Fields (besides ResultBase)
    ------
    h            learning rate
    k            (n, M, 9) node grids
    delta        (n,) return rotations (radians per P return)
    beta1        (n,) momenta
    nodes        tuple of per-node diagnostic dicts (``node_diagnostics``)
    stop         'amplitude_collapse', 'beta1_stop_or_max_nodes' or 'solver_failure'
    breakdown    dict: reason and last beta1 (a stop rule or solver limit, never a termination theorem)
    seed_delta   delta of the lifted seed
    ``converged`` is True when the branch ended by one of its stop rules
    (amplitude collapse, beta1_stop, max_nodes) and False when it ended because
    Newton/PALC failed after step halving; every stored node is a converged
    Newton solution in both cases. ``residual`` is the largest node residual.
    """

    h: float = 0.0
    k: np.ndarray = None
    delta: np.ndarray = None
    beta1: np.ndarray = None
    nodes: tuple = ()
    stop: str = ""
    breakdown: dict = field(default_factory=dict)
    seed_delta: float = 0.0

    @property
    def count(self):
        """Number of accepted nodes."""
        return int(self.beta1.shape[0])

    def to_arrays(self):
        """Arrays of the scripts/adam/compute_adam_circles data contract.

        Inputs
        ------
        None.

        Outputs
        -------
        dict h, K (n, M, 9), delta (n,), beta1 (n,) (for ``WorkflowContext.save_npz``).
        """
        return dict(h=np.float64(self.h), K=self.k, delta=self.delta, beta1=self.beta1)


def continue_adam_circle(seed, spec, options=AdamContinuationOptions()):
    """Correct a lifted seed at beta1 = 0 and continue it in beta1.

    Inputs
    ------
    seed    : AdamCircleSeed (``lift_rmsprop_pair``) at learning rate seed.h
    spec    : AdamMapSpec
    options : AdamContinuationOptions

    Equations
    ---------
    1. Newton at beta1 = 0 with the seed as phase reference (must converge).
    2. Newton at beta1 = bootstrap_beta1 from node 0 (phase reference node 0).
    3. While beta1 < beta1_stop and fewer than max_nodes nodes: secant tangent
       of the last two nodes (oriented so that t_beta1 >= 0), step
       ds = step/max(|t_beta1|, min_tangent_beta1), PALC Newton with the last
       node as phase reference. Accept if converged and beta1 advanced by more
       than min_progress; then stop if the new node's X amplitude (max_i ptp X_i)
       is below collapse_amplitude, else grow the step by step_growth when Newton
       needed at most growth_max_iterations steps and step < growth_step_cap.
       On failure halve the step; stop after max_failures consecutive failures
       or when the step drops below min_step.

    Outputs
    -------
    AdamCircleBranch (``converged`` as documented there). Raises
    rmsprop_dynamics:adam_circle:InitialCorrection when step 1 or 2 fails.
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
    """Solve the circle at a prescribed beta1 by interpolating the branch.

    Inputs
    ------
    branch  : AdamCircleBranch with increasing beta1
    target  : beta1 strictly inside the branch's range
    spec, options : as in ``continue_adam_circle``

    Equations
    ---------
    j = first node with beta1_j >= target, i = j-1; linear interpolation of
    (K, delta) in beta1 between nodes i and j; ``newton_fixed_beta1`` with
    node 0 as the phase reference.

    Outputs
    -------
    (AdamCircleNewtonResult, record) where record holds beta1, converged,
    newton_iterations (Newton steps), newton_residual_max (``invariance_defect``),
    delta, interpolated_between and offgrid_P_defect.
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
    """Dense curves of a circle and its partner component for plotting.

    Inputs
    ------
    k, beta1, h, spec : circle grid (M, 9) and parameters
    samples : number of phase intervals (1000)
    closed  : False (default) samples theta = 2 pi j/samples, j = 0..samples-1;
              True also includes j = samples, so the drawn curve is closed
              (1,001 points for samples = 1000)

    Outputs
    -------
    (u, v): u = K at the phases, v = G_{beta1}(u), each (samples, 9), or
    (samples + 1, 9) when ``closed``.
    """
    count = samples + 1 if closed else samples
    u = interpolate(np.asarray(k, dtype=float), 2.0 * np.pi * np.arange(count) / samples)
    return u, adam_step(u, h, beta1, spec)
