"""Fourier representation of invariant circles sampled on a uniform phase grid.

Equations
---------
For grid data K_j = K(theta_j), theta_j = 2 pi j / M, j = 0..M-1, the
coefficients are c_m = (1/M) sum_j K_j exp(-i m theta_j) with m in NumPy FFT
order (``np.fft.fftfreq``), and the trigonometric interpolant is

    K(theta) = Re sum_m c_m exp(i m theta).

Spectral operators act on the coefficients: shift S_omega multiplies c_m by
exp(i m omega), the derivative multiplies by i m. The tail ratio is the share
of non-constant Fourier energy in the top quarter of |m|.

Conventions
-----------
* A circle component K is stored on the endpoint-free grid
  theta_j = 2 pi j / M as an (M, 6) array (columns X1..W3).
* A circle *pair* (K1, K2) for the one-step map G satisfies
      G(K1(theta)) = K2(theta + omega),   G(K2(theta)) = K1(theta + omega),
  so each component is invariant under P = G o G, which advances the phase by
  2 omega; the return rotation number is rho_P = omega / pi per P return.
* For even M the Nyquist coefficient c_{M/2} of real data is real, so
  ``evaluate_grid`` (the coefficient kept un-split at mode -M/2, then the real
  part taken) and ``resample`` (scipy splits it between +-M/2) give the same
  interpolant c_{M/2} cos(M theta / 2). ``spectral_derivative`` returns the
  real part of i m c_m, which drops the Nyquist term; this is exact on the
  grid (the derivative of cos(M theta/2) vanishes at every theta_j) but not
  between nodes.
* "Centered" coefficient arrays (legacy MATLAB ``Gamma`` layout) have modes
  -N..N along axis 0, the zero mode in row N, and 12 columns K1 | K2.

Arithmetic
----------
binary64; NumPy pocketfft FFTs; scipy.signal.resample; complex matrix products
through the platform BLAS, run inside ``numerics.fp_flags_silenced`` (spurious
Accelerate flags) and checked with ``numerics.require_finite``.

Not claimed
-----------
Spectral interpolation of floating-point data; no enclosure of the
interpolation error.

Legacy source
-------------
learning_rate_bifurcation_timeline_2026-08-14/code/common/high_h_src/circle.py
(shift, dtheta, tail_ratio, shift_matrix, fourier, gamma_to_grid) and
empirical_stages_A_F_2026-09-05/code/common.py (evaluate);
symmetric_routes_to_chaos_2026-09-27/code/plot_asym_primary_birth.py (evaluate).
"""

from dataclasses import dataclass

import numpy as np
from scipy.signal import resample as _scipy_resample

from ..errors import require
from ..numerics import fp_flags_silenced, require_finite
from ..results import ResultBase, freeze


def modes(m):
    """Integer Fourier modes of an M-point grid in NumPy FFT order.

    Inputs
    ------
    m : int, number of grid nodes M

    Outputs
    -------
    (M,) float array fftfreq(M, 1/M) = 0, 1, ..., -1.
    """
    return np.fft.fftfreq(m, 1.0 / m)


def coefficients(K):
    """Fourier coefficients of grid data, FFT order, normalized by M.

    Inputs
    ------
    K : (M, d) values on theta_j = 2 pi j / M

    Outputs
    -------
    (M, d) complex c = fft(K, axis=0) / M.
    """
    return np.fft.fft(K, axis=0) / K.shape[0]


def evaluate_grid(K, theta):
    """Evaluate the trigonometric interpolant of grid data ``K`` at phases ``theta``.

    Inputs
    ------
    K     : (M, d) values on theta_j = 2 pi j / M
    theta : scalar or (n,) phases (radians)

    Outputs
    -------
    (n, d) real values  Re( sum_m c_m exp(i m theta) ), c = fft(K)/M, m = fftfreq.

    Notes
    -----
    NumPy's complex matrix product on macOS (Apple Accelerate) can raise
    spurious divide/overflow/invalid flags on finite data; they are silenced
    here and the result is required to be finite instead.
    """
    c = np.fft.fft(K, axis=0) / len(K)
    m = modes(len(K))
    with np.errstate(all="ignore"):
        values = np.real(np.exp(1j * np.outer(np.atleast_1d(theta), m)) @ c)
    require(np.all(np.isfinite(values)) or not np.all(np.isfinite(K)), "rmsprop_dynamics:circles:NonFinite",
            "non-finite interpolant of finite grid data")
    return values


def spectral_shift(K, omega):
    """Spectral phase shift (S_omega K)(theta_j) = K(theta_j + omega) on the same grid.

    Inputs
    ------
    K     : (M, d) grid values
    omega : shift in radians

    Outputs
    -------
    (M, d) real part of ifft(fft(K) exp(i m omega)).
    """
    m = modes(K.shape[0])
    c = np.fft.fft(K, axis=0)
    return np.real(np.fft.ifft(c * np.exp(1j * m * omega)[:, None], axis=0))


def spectral_derivative(K):
    """Spectral derivative dK/dtheta on the same grid.

    Inputs
    ------
    K : (M, d) grid values

    Outputs
    -------
    (M, d) real part of ifft(fft(K) i m) (drops the Nyquist term for even M;
    see the module Conventions).
    """
    m = modes(K.shape[0])
    c = np.fft.fft(K, axis=0)
    return np.real(np.fft.ifft(c * (1j * m)[:, None], axis=0))


def shift_matrix(m, omega):
    """Real matrix of the spectral shift acting on grid data.

    Inputs
    ------
    m     : number of grid nodes M
    omega : shift in radians

    Outputs
    -------
    (M, M) real matrix S with (S K)[j] = spectral_shift(K, omega)[j] for every
    column of grid data K.
    """
    k = modes(m)
    w = np.fft.fft(np.eye(m), axis=0)
    return np.real(np.fft.ifft(w * np.exp(1j * k * omega)[:, None], axis=0))


def tail_ratio(K, fraction=0.25):
    """Relative Fourier energy in the top ``fraction`` of modes.

    Inputs
    ------
    K        : (M, d) grid values
    fraction : share of the mode range counted as the tail (0.25:
               |m| > 0.75 (M // 2))

    Outputs
    -------
    float sum_{tail} |c_m|^2 / sum_{m != 0} |c_m|^2 (0 for constant data). A
    small value (< 1e-8 in the acceptance gates) means the grid resolves the circle.
    """
    c = np.abs(np.fft.fft(K, axis=0)) / K.shape[0]
    m = K.shape[0]
    k = modes(m).astype(int)
    high = np.abs(k) > (1 - fraction) * (m // 2)
    total = np.sum(c[1:] ** 2)
    return float(np.sum(c[high] ** 2) / total) if total > 0 else 0.0


def resample(K, m):
    """Resample grid data to ``m`` nodes by Fourier interpolation.

    Inputs
    ------
    K : (M, d) grid values
    m : new number of nodes (>= 3)

    Outputs
    -------
    (m, d) values scipy.signal.resample(K, m, axis=0) on theta_j = 2 pi j / m.
    """
    require(int(m) >= 3, "rmsprop_dynamics:circles:BadGrid", f"m={m}")
    return _scipy_resample(K, int(m), axis=0)


def evaluate_centered(gamma, theta):
    """Evaluate centered coefficients (modes -N..N along axis 0) at phases ``theta``.

    Inputs
    ------
    gamma : (2N+1, c) complex coefficients, zero mode in row N
    theta : (n,) phases

    Outputs
    -------
    (n, c) real values Re( sum_{k=-N}^{N} gamma_k exp(i k theta) ); the
    summation order of the legacy plot_asym_primary_birth.evaluate
    (``einsum('tk,kj->tj', optimize=False)``).
    """
    gamma = np.asarray(gamma)
    require((gamma.shape[0] - 1) % 2 == 0, "rmsprop_dynamics:circles:BadCoefficients",
            "centered coefficients need an odd number of rows (modes -N..N)")
    n = (gamma.shape[0] - 1) // 2
    k = np.arange(-n, n + 1)
    basis = np.exp(1j * np.asarray(theta)[:, None] * k[None, :])
    return np.real(np.einsum("tk,kj->tj", basis, gamma, optimize=False))


def centered_to_grid(gamma, m):
    """Evaluate a centered circle-pair record on an M-node grid.

    Inputs
    ------
    gamma : (2N+1, 12) complex centered coefficients, columns K1 | K2
    m     : number of grid nodes M

    Outputs
    -------
    (K1, K2), each (m, 6), the values at theta_j = 2 pi j / m
    (``evaluate_centered``).
    """
    values = evaluate_centered(gamma, 2 * np.pi * np.arange(m) / m)
    return values[:, :6].copy(), values[:, 6:].copy()


@dataclass(frozen=True)
class PhaseAlignmentOptions:
    """Options of ``align_pair_phase``.

    Fields
    ------
    oversample    search grid of oversample * M phases (16)
    newton_steps  Newton refinements of the shift (20; stops at a step below
                  ``step_tolerance``)
    step_tolerance  Newton step size at which refinement stops (1e-17)
    """

    oversample: int = 16
    newton_steps: int = 20
    step_tolerance: float = 1e-17

    def __post_init__(self):
        require(int(self.oversample) >= 1 and int(self.newton_steps) >= 0 and self.step_tolerance > 0,
                "rmsprop_dynamics:circles:BadAlignmentOptions", f"{self}")


@dataclass(frozen=True)
class PhaseAlignmentResult(ResultBase):
    """Output of ``align_pair_phase`` (schema 'rmsprop-circle-phase-alignment-v1').

    Fields (besides ResultBase)
    ------
    shift              phase shift s (radians) applied to the candidate
    swapped            True when the candidate components were exchanged
    k1, k2             aligned candidate grids (read-only)
    max_node_distance  max |aligned - reference| over both components
    """

    shift: float = None
    swapped: bool = None
    k1: np.ndarray = None
    k2: np.ndarray = None
    max_node_distance: float = None


def align_pair_phase(reference, candidate, options=PhaseAlignmentOptions()):
    """Phase shift (and component order) that best aligns one circle pair with another.

    Equations
    ---------
    For a candidate pair (C1, C2) and each order sigma in {(C1, C2), (C2, C1)},
    the shift s maximizes the correlation

        corr(s) = Re sum_m w_m exp(i m s),   w_m = sum_{components} conj(r_m) c_m,

    of the Fourier coefficients r (reference) and c (candidate), i.e. it
    minimizes the L2 distance between reference(theta) and candidate(theta + s).
    s is located on a grid of oversample*M phases and refined by Newton's
    method on corr'(s) = Re sum i m w_m exp(i m s) = 0, which locates the
    maximum to rounding accuracy (a function-value search is limited to about
    sqrt(machine epsilon)). A pair solving the exchange equations also solves
    them after theta -> theta + s and after swapping K1 and K2, so both
    freedoms are removed.

    Inputs
    ------
    reference : (K1, K2) grids (M,6) each
    candidate : (K1, K2) grids on the same M
    options   : PhaseAlignmentOptions

    Outputs
    -------
    PhaseAlignmentResult (the order with the smaller max node distance).

    Not claimed: an alignment by least squares; the reported distance is a
    floating-point comparison of two numerical parametrizations.
    """
    r1, r2 = (np.asarray(k, dtype=float) for k in reference)
    c1, c2 = (np.asarray(k, dtype=float) for k in candidate)
    require(r1.shape == c1.shape == r2.shape == c2.shape, "rmsprop_dynamics:circles:WrongShape",
            "reference and candidate pairs must share the grid")
    m = r1.shape[0]
    k = modes(m)
    best = None
    for swapped, (a, b) in ((False, (c1, c2)), (True, (c2, c1))):
        weights = (np.conj(coefficients(r1)) * coefficients(a)).sum(axis=1) + \
                  (np.conj(coefficients(r2)) * coefficients(b)).sum(axis=1)
        grid = 2 * np.pi * np.arange(int(options.oversample) * m) / (int(options.oversample) * m)
        with fp_flags_silenced():
            values = np.real(np.exp(1j * np.outer(grid, k)) @ weights)
        require_finite(values, "rmsprop_dynamics:circles:NonFinite", "non-finite phase correlation")
        shift = float(grid[int(np.argmax(values))])
        for _ in range(int(options.newton_steps)):
            phase = np.exp(1j * k * shift)
            first = float(np.real(np.sum(1j * k * weights * phase)))
            second = float(np.real(np.sum(-(k * k) * weights * phase)))
            if second >= 0:
                break
            step = first / second
            shift -= step
            if abs(step) < options.step_tolerance:
                break
        aligned1, aligned2 = spectral_shift(a, shift), spectral_shift(b, shift)
        distance = float(np.max([np.max(np.abs(aligned1 - r1)), np.max(np.abs(aligned2 - r2))]))
        require_finite(distance, "rmsprop_dynamics:circles:NonFinite", "non-finite alignment distance")
        if best is None or distance < best[4]:
            best = (shift, swapped, aligned1, aligned2, distance)
    return PhaseAlignmentResult(schema="rmsprop-circle-phase-alignment-v1", converged=None, residual=best[4],
                                shift=best[0], swapped=bool(best[1]), k1=freeze(best[2]), k2=freeze(best[3]),
                                max_node_distance=best[4])
