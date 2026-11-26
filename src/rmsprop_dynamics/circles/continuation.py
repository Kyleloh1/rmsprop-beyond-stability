"""Circle branches near a Neimark-Sacker point: amplitude-anchored Newton and h continuation.

Near the birth of a circle from a period-two orbit, h is a poor coordinate:
the circle amplitude grows like sqrt(h - h_c), so at fixed h the Newton
iteration is ill-conditioned and may slide to the collapsed solution (the
period-two orbit itself solves the invariance equations for every omega).
Two tools are provided.

``correct_circle_pair_amplitude``
    Newton on the unknowns (K1, K2, omega, h) with the 12M+2 equations

        R1 = G_h(K1) - S_omega K2 = 0,  R2 = G_h(K2) - S_omega K1 = 0
        phi   = < K1(theta_0) - v0 , eta >                  = 0   (phase)
        alpha = < K1(theta_0) - K1(theta_{M/2}) , a > - s   = 0   (amplitude)

    where a is a unit vector and s the prescribed amplitude. The extra Jacobian
    column is dG/dh evaluated on K1 and K2
    (``model.maps.rmsprop_parameter_derivative_h``). The damped line search is
    that of ``correct.correct_circle_pair`` (positive W, positive h, strictly
    lower max-norm residual).

``seed_from_floquet``
    Linear seed K1(theta) = z + r Re(v e^{i theta}), omega = arg(mu)/2,
    K2 = S_{-omega} G(K1), from a period-two point z, its partner p = G(z),
    and a complex eigenpair (mu, v) of DP(z) = DG(p) DG(z) with Im mu > 0.
    Then P(K1(theta)) = K1(theta + arg mu) + O(r^2) and G(K1(t)) = K2(t+omega).

``continue_in_amplitude``
    Branch continuation with the amplitude s as parameter (h an unknown),
    using ``correct_circle_pair_amplitude`` and a secant predictor in s; it
    stops once h passes a prescribed value.

``continue_in_h``
    Natural-parameter continuation through a list of h values with the
    fixed-h corrector and a secant predictor (linear extrapolation of the grid
    values and omega in h from the last two solutions).

Conventions
-----------
Circle pair conventions of circles.correct; P = G o G; rho_P = omega/pi.

Arithmetic
----------
binary64; dense ``numpy.linalg.solve`` for the (12M+2)-dimensional amplitude
system (intended for small M, e.g. 64).

Not claimed
-----------
Floating-point continuation. It gives no proof of a Neimark-Sacker
bifurcation, of branch existence between computed points, or of uniqueness.

Legacy source
-------------
No saved legacy code: the primary-birth cross-check was requested for the
supplement. The equations reuse high_h_src/circle.py (residual, Jacobian
layout).
"""

from dataclasses import dataclass

import numpy as np

from ..errors import require
from ..model.maps import rmsprop_parameter_derivative_h, rmsprop_step
from ..results import History, ResultBase, freeze
from . import fourier
from .correct import (CircleCorrectionOptions, CircleCorrectionResult, circle_pair_jacobian, circle_pair_residual,
                      correct_circle_pair, default_phase_condition)


@dataclass(frozen=True)
class AmplitudeCorrectionOptions:
    """Options of ``correct_circle_pair_amplitude``.

    Fields
    ------
    tolerance       max-norm residual of all 12M+2 equations (1e-14)
    max_iterations  Newton iterations (40)
    max_halvings    step halvings in the line search (30)
    """

    tolerance: float = 1e-14
    max_iterations: int = 40
    max_halvings: int = 30

    def __post_init__(self):
        require(self.tolerance > 0 and int(self.max_iterations) >= 1 and int(self.max_halvings) >= 1,
                "rmsprop_dynamics:circles:BadAmplitudeOptions", f"{self}")


@dataclass(frozen=True)
class AmplitudeCorrectionResult(ResultBase):
    """Output of ``correct_circle_pair_amplitude`` (schema 'rmsprop-circle-amplitude-correction-v1').

    Fields: k1, k2, omega, h (solved), amplitude s, amplitude_direction a,
    phase_anchor v0, phase_direction eta, iterations, initial_residual,
    failure; residual / converged / history as in ResultBase.
    """

    k1: np.ndarray = None
    k2: np.ndarray = None
    omega: float = None
    h: float = None
    amplitude: float = None
    amplitude_direction: np.ndarray = None
    phase_anchor: np.ndarray = None
    phase_direction: np.ndarray = None
    iterations: int = None
    initial_residual: float = None
    failure: str = ""

    def summary(self):
        """JSON-friendly summary (no arrays)."""
        return dict(schema=self.schema, nodes=len(self.k1), h=self.h, h_hex=float(self.h).hex(), omega=self.omega,
                    amplitude=self.amplitude, iterations=self.iterations, initial_residual=self.initial_residual,
                    residual=self.residual, converged=self.converged, failure=self.failure,
                    history=self.history.as_list())


def _amplitude_residual(k1, k2, omega, h, spec, anchor, direction, amplitude_direction, amplitude):
    m = len(k1)
    r1, r2 = circle_pair_residual(k1, k2, omega, h, spec)
    return np.concatenate((r1.ravel(), r2.ravel(), [np.dot(k1[0] - anchor, direction),
                                                    np.dot(k1[0] - k1[m // 2], amplitude_direction) - amplitude]))


def correct_circle_pair_amplitude(k1, k2, omega, h, spec, amplitude_direction, amplitude,
                                  options=AmplitudeCorrectionOptions(), anchor=None, direction=None):
    """Newton for (K1, K2, omega, h) at prescribed amplitude (module docstring).

    Inputs
    ------
    k1, k2    : (M,6) seed grid values, M even
    omega, h  : seed rotation and learning rate
    spec      : RMSPropMapSpec (placement 'outside')
    amplitude_direction : (6,) vector a (normalized internally)
    amplitude : s, target value of < K1(theta_0) - K1(theta_{M/2}), a >
    options   : AmplitudeCorrectionOptions
    anchor, direction : phase condition (None = legacy K1(theta_0), unit tangent)

    Outputs
    -------
    AmplitudeCorrectionResult (converged flag; no exception on failure).
    """
    k1 = np.array(k1, dtype=float, copy=True)
    k2 = np.array(k2, dtype=float, copy=True)
    m = len(k1)
    require(k1.shape == k2.shape and k1.shape[1] == 6 and m % 2 == 0, "rmsprop_dynamics:circles:WrongShape",
            "K1, K2 must be (M,6) with M even")
    a = np.asarray(amplitude_direction, dtype=float)
    a = a / np.linalg.norm(a)
    default_anchor, default_direction = default_phase_condition(k1)
    anchor = default_anchor if anchor is None else np.asarray(anchor, dtype=float)
    direction = default_direction if direction is None else np.asarray(direction, dtype=float)
    n = 12 * m
    history = History()
    initial, failure, converged = None, "", False
    iterations = int(options.max_iterations)
    residual = None
    for it in range(int(options.max_iterations)):
        rhs = _amplitude_residual(k1, k2, omega, h, spec, anchor, direction, a, amplitude)
        rn = float(np.max(np.abs(rhs)))
        initial = rn if initial is None else initial
        history = history.append(it, "residual", rn)
        if rn < options.tolerance:
            converged, iterations, residual = True, it, rn
            break
        jac = np.zeros((n + 2, n + 2))
        jac[:n + 1, :n + 1] = circle_pair_jacobian(k1, k2, omega, h, spec, direction)
        jac[:6 * m, n + 1] = rmsprop_parameter_derivative_h(k1, h, spec).ravel()
        jac[6 * m:n, n + 1] = rmsprop_parameter_derivative_h(k2, h, spec).ravel()
        jac[n + 1, 0:6] = a
        jac[n + 1, 6 * (m // 2):6 * (m // 2) + 6] = -a
        try:
            du = np.linalg.solve(jac, -rhs)
        except np.linalg.LinAlgError as error:
            failure, iterations, residual = f"linear solve failed: {error}", it, rn
            break
        u = np.concatenate((k1.ravel(), k2.ravel(), [omega, h]))
        lam, accepted = 1.0, False
        for _ in range(int(options.max_halvings)):
            trial = u + lam * du
            t1 = trial[:6 * m].reshape(m, 6)
            t2 = trial[6 * m:n].reshape(m, 6)
            if np.all(t1[:, 3:] > 0) and np.all(t2[:, 3:] > 0) and trial[n + 1] > 0:
                nt = np.max(np.abs(_amplitude_residual(t1, t2, trial[n], trial[n + 1], spec, anchor, direction,
                                                       a, amplitude)))
                if nt < rn:
                    accepted = True
                    break
            lam *= 0.5
        if not accepted:
            failure, iterations, residual = "line search found no decrease", it, rn
            break
        history = history.append(it, "step_length", lam)
        k1, k2, omega, h = t1.copy(), t2.copy(), float(trial[n]), float(trial[n + 1])
    else:
        residual = float(np.max(np.abs(_amplitude_residual(k1, k2, omega, h, spec, anchor, direction, a,
                                                             amplitude))))
        converged = residual < options.tolerance
        failure = "" if converged else "iteration cap reached"
    return AmplitudeCorrectionResult(
        schema="rmsprop-circle-amplitude-correction-v1", converged=bool(converged), residual=float(residual),
        history=history, k1=freeze(k1), k2=freeze(k2), omega=float(omega), h=float(h), amplitude=float(amplitude),
        amplitude_direction=freeze(a), phase_anchor=freeze(anchor), phase_direction=freeze(direction),
        iterations=int(iterations), initial_residual=float(initial), failure=failure)


def seed_from_floquet(z, h, spec, mu, v, radius, nodes):
    """Linear circle seed around a period-two point (module docstring).

    Inputs
    ------
    z      : (6,) period-two point (P(z) = z)
    h      : learning rate at which K2 = S_{-omega} G_h(K1) is formed
    spec   : RMSPropMapSpec
    mu, v  : complex eigenvalue (Im mu > 0) and eigenvector of DP(z)
    radius : r in K1 = z + r Re(v e^{i theta}) (v as given)
    nodes  : M

    Outputs
    -------
    (K1, K2, omega) with omega = arg(mu)/2 in (0, pi/2).
    """
    require(np.imag(mu) > 0, "rmsprop_dynamics:circles:BadEigenvalue", "use the eigenvalue with Im mu > 0")
    theta = 2 * np.pi * np.arange(int(nodes)) / int(nodes)
    k1 = np.asarray(z, dtype=float)[None, :] + radius * np.real(np.asarray(v)[None, :] * np.exp(1j * theta)[:, None])
    omega = float(np.angle(mu) / 2)
    k2 = fourier.spectral_shift(rmsprop_step(k1, h, spec), -omega)
    return k1, k2, omega


@dataclass(frozen=True)
class ContinuationStep:
    """One accepted step of ``continue_in_h``.

    Fields
    ------
    h                   learning rate of the step
    omega               corrected rotation (radians)
    iterations          Newton steps of the fixed-h correction
    residual            final max-norm residual (all 12M+1 equations)
    predictor_distance  max node distance between the secant prediction and
                        the corrected grids
    """

    h: float
    omega: float
    iterations: int
    residual: float
    predictor_distance: float


@dataclass(frozen=True)
class HContinuationResult(ResultBase):
    """Output of ``continue_in_h`` (schema 'rmsprop-circle-h-continuation-v1').

    Fields (besides ResultBase; converged = every step converged)
    ------
    final   CircleCorrectionResult at the last h
    steps   tuple of ContinuationStep, one per h value
    """

    final: CircleCorrectionResult = None
    steps: tuple = ()


def continue_in_h(first, second, h_values, spec, options=CircleCorrectionOptions(raise_on_failure=False)):
    """Natural-parameter continuation of a circle pair in h with a secant predictor.

    Inputs
    ------
    first, second : (k1, k2, omega, h) tuples of two converged solutions on the
                    same grid (second is the most recent)
    h_values      : increasing or decreasing targets beyond second's h
    spec          : RMSPropMapSpec
    options       : CircleCorrectionOptions for each fixed-h correction

    Outputs
    -------
    HContinuationResult. Stops with rmsprop_dynamics:circles:ContinuationFailed if
    a correction fails, so a returned result always has converged = True.

    Phase condition of each step: the legacy anchor of the predicted K1.
    """
    require(len(h_values) >= 1, "rmsprop_dynamics:circles:BadContinuation", "no h values given")
    previous, current = first, second
    steps = []
    result = None
    for h in h_values:
        dh = current[3] - previous[3]
        require(dh != 0, "rmsprop_dynamics:circles:BadContinuation", "two solutions at the same h")
        t = (h - current[3]) / dh
        predicted = [current[i] + t * (current[i] - previous[i]) for i in range(3)]
        result = correct_circle_pair(predicted[0], predicted[1], predicted[2], h, spec, options)
        require(result.converged, "rmsprop_dynamics:circles:ContinuationFailed",
                f"correction failed at h={h!r}: {result.failure} (residual {result.residual})")
        distance = float(np.max([np.max(np.abs(result.k1 - predicted[0])), np.max(np.abs(result.k2 - predicted[1]))]))
        steps.append(ContinuationStep(float(h), result.omega, result.iterations, float(result.residual), distance))
        previous, current = current, (result.k1, result.k2, result.omega, float(h))
    return HContinuationResult(schema="rmsprop-circle-h-continuation-v1", converged=True, residual=result.residual,
                               final=result, steps=tuple(steps))


@dataclass(frozen=True)
class AmplitudeContinuationResult(ResultBase):
    """Output of ``continue_in_amplitude`` (schema 'rmsprop-circle-amplitude-continuation-v1').

    Fields (besides ResultBase; converged = every correction converged)
    ------
    chain           tuple of AmplitudeCorrectionResult (the two inputs first)
    reached_stop_h  True when a solution passed stop_h, False when the
                    amplitudes ran out first, None when no stop_h was given
    """

    chain: tuple = ()
    reached_stop_h: object = None


def continue_in_amplitude(first, second, amplitudes, spec, amplitude_direction,
                          options=AmplitudeCorrectionOptions(), stop_h=None):
    """Continue a circle branch with the amplitude s as parameter (h is an unknown).

    Inputs
    ------
    first, second : AmplitudeCorrectionResult of two converged solutions
    amplitudes    : further amplitude values s (monotone)
    spec          : RMSPropMapSpec
    amplitude_direction : vector a of the amplitude condition
    options       : AmplitudeCorrectionOptions
    stop_h        : stop after the first solution whose h passes stop_h
                    (in the direction of travel); None runs all amplitudes

    Outputs
    -------
    AmplitudeContinuationResult. Stops with
    rmsprop_dynamics:circles:ContinuationFailed if a correction fails.

    Predictor: linear extrapolation in s of (K1, K2, omega, h).
    """
    require(first.converged and second.converged, "rmsprop_dynamics:circles:BadContinuation",
            "both starting solutions must be converged")
    results = [first, second]
    direction = np.sign(second.h - first.h)
    reached = None if stop_h is None else False
    for s in amplitudes:
        a, b = results[-2], results[-1]
        t = (s - b.amplitude) / (b.amplitude - a.amplitude)
        guess = [getattr(b, f) + t * (getattr(b, f) - getattr(a, f)) for f in ("k1", "k2", "omega", "h")]
        result = correct_circle_pair_amplitude(guess[0], guess[1], guess[2], guess[3], spec, amplitude_direction, s,
                                               options)
        require(result.converged, "rmsprop_dynamics:circles:ContinuationFailed",
                f"amplitude correction failed at s={s!r}: {result.failure} (residual {result.residual})")
        results.append(result)
        if stop_h is not None and direction * (result.h - stop_h) >= 0:
            reached = True
            break
    return AmplitudeContinuationResult(schema="rmsprop-circle-amplitude-continuation-v1", converged=True,
                                       residual=results[-1].residual, chain=tuple(results), reached_stop_h=reached)


__all__ = ["AmplitudeCorrectionOptions", "AmplitudeCorrectionResult", "correct_circle_pair_amplitude",
           "seed_from_floquet", "ContinuationStep", "HContinuationResult", "continue_in_h",
           "AmplitudeContinuationResult", "continue_in_amplitude"]
