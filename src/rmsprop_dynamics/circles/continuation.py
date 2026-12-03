"""Circle branches near a Neimark-Sacker point: amplitude-anchored Newton, seeds, and continuation.

Near the birth of a circle from a period-two orbit the amplitude grows like sqrt(h - h_c), so at fixed h
Newton is ill-conditioned and can slide to the period-two orbit, which solves the pair equations of
circles.correct for every omega. ``correct_circle_pair_amplitude`` therefore makes h an unknown and adds the
amplitude condition <K1(theta_0) - K1(theta_{M/2}), a> = s for a unit vector a, solving 12M+2 equations with
a dense ``numpy.linalg.solve`` (meant for small M, e.g. 64).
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
    """Settings of the Newton iteration in ``correct_circle_pair_amplitude``."""

    tolerance: float = 1e-14  # max-norm residual of all 12M+2 equations
    max_iterations: int = 40  # Newton iterations
    max_halvings: int = 30  # step halvings in the line search

    def __post_init__(self):
        """Check that the tolerance and the iteration limits are positive."""
        require(self.tolerance > 0 and int(self.max_iterations) >= 1 and int(self.max_halvings) >= 1,
                "rmsprop_dynamics:circles:BadAmplitudeOptions", f"{self}")


@dataclass(frozen=True)
class AmplitudeCorrectionResult(ResultBase):
    """A circle pair and learning rate solved at a prescribed amplitude, from ``correct_circle_pair_amplitude``."""

    k1: np.ndarray = None
    k2: np.ndarray = None
    omega: float = None
    h: float = None  # solved learning rate
    amplitude: float = None  # s
    amplitude_direction: np.ndarray = None  # a, normalized
    phase_anchor: np.ndarray = None  # v0
    phase_direction: np.ndarray = None  # eta
    iterations: int = None
    initial_residual: float = None
    failure: str = ""

    def summary(self):
        """Return a dict of the scalar results and the history, without the grids, for JSON."""
        return dict(schema=self.schema, nodes=len(self.k1), h=self.h, h_hex=float(self.h).hex(), omega=self.omega,
                    amplitude=self.amplitude, iterations=self.iterations, initial_residual=self.initial_residual,
                    residual=self.residual, converged=self.converged, failure=self.failure,
                    history=self.history.as_list())


def _amplitude_residual(k1, k2, omega, h, spec, anchor, direction, amplitude_direction, amplitude):
    """Return the 12M+2 residuals: both invariance equations, the phase equation and the amplitude equation."""
    m = len(k1)
    r1, r2 = circle_pair_residual(k1, k2, omega, h, spec)
    return np.concatenate((r1.ravel(), r2.ravel(), [np.dot(k1[0] - anchor, direction),
                                                    np.dot(k1[0] - k1[m // 2], amplitude_direction) - amplitude]))


def correct_circle_pair_amplitude(k1, k2, omega, h, spec, amplitude_direction, amplitude,
                                  options=AmplitudeCorrectionOptions(), anchor=None, direction=None):
    """Solve for (K1, K2, omega, h) of a circle pair with amplitude ``amplitude`` = s, by damped Newton steps.

    The (M, 6) grids, omega and h given are the starting guess; M must be even. ``amplitude_direction`` (6,)
    is the vector a of the amplitude equation, normalized here. ``anchor`` and ``direction`` are as in
    ``correct_circle_pair``, as is the step rule, which here also requires h > 0. The extra column of the
    Jacobian is dG/dh on K1 and K2. Failure is reported through ``converged``, not an exception.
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
    """Return a starting guess (K1, K2, omega) for the circle pair near a period-two point z, by linearization.

    (mu, v) is a complex eigenpair of DP(z) with Im mu > 0, ``radius`` = r and ``nodes`` = M. The circle is
    K1 = z + r Re(v e^{i theta}), with omega = arg(mu)/2 and K2 = S_{-omega} G_h(K1), so that
    P(K1(theta)) = K1(theta + arg mu) + O(r^2) when |mu| = 1, at the crossing.
    """
    require(np.imag(mu) > 0, "rmsprop_dynamics:circles:BadEigenvalue", "use the eigenvalue with Im mu > 0")
    theta = 2 * np.pi * np.arange(int(nodes)) / int(nodes)
    k1 = np.asarray(z, dtype=float)[None, :] + radius * np.real(np.asarray(v)[None, :] * np.exp(1j * theta)[:, None])
    omega = float(np.angle(mu) / 2)
    k2 = fourier.spectral_shift(rmsprop_step(k1, h, spec), -omega)
    return k1, k2, omega


@dataclass(frozen=True)
class ContinuationStep:
    """One accepted step of ``continue_in_h``."""

    h: float
    omega: float
    iterations: int
    residual: float  # final max-norm residual of all 12M+1 equations
    predictor_distance: float  # max node distance between prediction and corrected grids


@dataclass(frozen=True)
class HContinuationResult(ResultBase):
    """Circle pairs followed through a list of learning rates, from ``continue_in_h``."""

    final: CircleCorrectionResult = None  # CircleCorrectionResult at the last h
    steps: tuple = ()  # one ContinuationStep per h value


def continue_in_h(first, second, h_values, spec, options=CircleCorrectionOptions(raise_on_failure=False)):
    """Follow a circle pair through the learning rates ``h_values``, correcting it at each one.

    ``first`` and ``second`` are (k1, k2, omega, h) tuples of two converged solutions on one grid, ``second`` the
    most recent. Each starting guess extrapolates the grids and omega linearly in h from the last two solutions;
    the phase equation is the default one of the predicted K1. A failed correction raises
    rmsprop_dynamics:circles:ContinuationFailed, or CorrectorFailed when options.raise_on_failure is True.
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
    """Circle pairs followed in their amplitude, from ``continue_in_amplitude``."""


    chain: tuple = ()  # AmplitudeCorrectionResults, the two inputs first
    reached_stop_h: object = None  # None when no stop_h was given


def continue_in_amplitude(first, second, amplitudes, spec, amplitude_direction,
                          options=AmplitudeCorrectionOptions(), stop_h=None):
    """Follow a circle branch through the amplitudes ``amplitudes``, with h an unknown at each one.

    ``first`` and ``second`` are converged AmplitudeCorrectionResults. Each starting guess extrapolates
    (K1, K2, omega, h) linearly in s from the last two solutions and is corrected by
    ``correct_circle_pair_amplitude``. With ``stop_h`` the run stops after the first solution whose h reaches or
    passes stop_h in the direction of travel. Raises rmsprop_dynamics:circles:ContinuationFailed if a correction
    fails.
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

