"""Fourier representation of circles sampled on the uniform grid theta_j = 2 pi j / M, j = 0..M-1.

Coefficients are c_m = (1/M) sum_j K_j exp(-i m theta_j) with m in NumPy FFT order 0, 1, ..., -1, and the
interpolant is K(theta) = Re sum_m c_m exp(i m theta). A circle component is an (M, 6) array (columns X1..W3).
For even M the Nyquist coefficient of real data is real, so ``evaluate_grid`` and ``resample`` give the same
interpolant; ``spectral_derivative`` drops the Nyquist term, which is exact on the grid but not between nodes.
Centered coefficient arrays (the saved ``*_Gamma`` arrays) hold modes -N..N along axis 0, the zero mode in
row N, and 12 columns K1 | K2.
"""

from dataclasses import dataclass

import numpy as np
from scipy.signal import resample as _scipy_resample

from ..errors import require
from ..numerics import fp_flags_silenced, require_finite
from ..results import ResultBase, freeze


def modes(m):
    """Return the integer Fourier modes 0, 1, ..., -1 of an m-point grid, in NumPy FFT order."""
    return np.fft.fftfreq(m, 1.0 / m)


def coefficients(K):
    """Return the Fourier coefficients c_m = fft(K, axis=0)/M of (M, d) grid data, in FFT order."""
    return np.fft.fft(K, axis=0) / K.shape[0]


def evaluate_grid(K, theta):
    """Return the values at the phases ``theta`` (n,) of the trigonometric interpolant of (M, d) grid data.

    The result has shape (n, d). Accelerate's complex matrix product can raise spurious floating-point
    flags on finite data, so they are silenced and the result is required to be finite instead.
    """
    c = np.fft.fft(K, axis=0) / len(K)
    m = modes(len(K))
    with np.errstate(all="ignore"):
        values = np.real(np.exp(1j * np.outer(np.atleast_1d(theta), m)) @ c)
    require(np.all(np.isfinite(values)) or not np.all(np.isfinite(K)), "rmsprop_dynamics:circles:NonFinite",
            "non-finite interpolant of finite grid data")
    return values


def spectral_shift(K, omega):
    """Return K(theta_j + omega) on the same grid, for (M, d) grid data K and a shift omega in radians.

    Each Fourier coefficient is multiplied by exp(i m omega); this is the operator S_omega.
    """
    m = modes(K.shape[0])
    c = np.fft.fft(K, axis=0)
    return np.real(np.fft.ifft(c * np.exp(1j * m * omega)[:, None], axis=0))


def spectral_derivative(K):
    """Return dK/dtheta on the same grid, for (M, d) grid data K.

    Each Fourier coefficient is multiplied by i m; for even M the Nyquist term is dropped.
    """
    m = modes(K.shape[0])
    c = np.fft.fft(K, axis=0)
    return np.real(np.fft.ifft(c * (1j * m)[:, None], axis=0))


def shift_matrix(m, omega):
    """Return the real (m, m) matrix S with S @ K = spectral_shift(K, omega) for m-node grid data K."""
    k = modes(m)
    w = np.fft.fft(np.eye(m), axis=0)
    return np.real(np.fft.ifft(w * np.exp(1j * k * omega)[:, None], axis=0))


def tail_ratio(K, fraction=0.25):
    """Return the share of the non-constant Fourier energy in the high modes of (M, d) grid data.

    The high modes are those with |m| > (1 - fraction) (M // 2), and the energy is the sum of the
    squared coefficient moduli. The result is 0 for constant data. The acceptance test of
    ``circles.quality`` requires a value below 1e-8.
    """
    c = np.abs(np.fft.fft(K, axis=0)) / K.shape[0]
    m = K.shape[0]
    k = modes(m).astype(int)
    high = np.abs(k) > (1 - fraction) * (m // 2)
    total = np.sum(c[1:] ** 2)
    return float(np.sum(c[high] ** 2) / total) if total > 0 else 0.0


def resample(K, m):
    """Return (M, d) grid data resampled to ``m`` nodes by Fourier interpolation (scipy.signal.resample)."""
    require(int(m) >= 3, "rmsprop_dynamics:circles:BadGrid", f"m={m}")
    return _scipy_resample(K, int(m), axis=0)


def evaluate_centered(gamma, theta):
    """Return the values at the phases ``theta`` (n,) of a Fourier series given by centered coefficients.

    ``gamma`` has shape (2N+1, c), with row k + N holding mode k, and the result has shape (n, c). The
    sum over modes is taken in the order of ``einsum('tk,kj->tj', optimize=False)``.
    """
    gamma = np.asarray(gamma)
    require((gamma.shape[0] - 1) % 2 == 0, "rmsprop_dynamics:circles:BadCoefficients",
            "centered coefficients need an odd number of rows (modes -N..N)")
    n = (gamma.shape[0] - 1) // 2
    k = np.arange(-n, n + 1)
    basis = np.exp(1j * np.asarray(theta)[:, None] * k[None, :])
    return np.real(np.einsum("tk,kj->tj", basis, gamma, optimize=False))


def centered_to_grid(gamma, m):
    """Return the grids (K1, K2), each (m, 6), of a circle pair given by centered (2N+1, 12) coefficients."""
    values = evaluate_centered(gamma, 2 * np.pi * np.arange(m) / m)
    return values[:, :6].copy(), values[:, 6:].copy()


@dataclass(frozen=True)
class PhaseAlignmentOptions:
    """Settings of the phase search in ``align_pair_phase``."""

    oversample: int = 16  # the search grid has oversample * M phases
    newton_steps: int = 20  # maximum Newton refinements of the shift
    step_tolerance: float = 1e-17  # Newton refinement stops at a step below this

    def __post_init__(self):
        """Check that the search grid and tolerance are positive and the step count is not negative."""
        require(int(self.oversample) >= 1 and int(self.newton_steps) >= 0 and self.step_tolerance > 0,
                "rmsprop_dynamics:circles:BadAlignmentOptions", f"{self}")


@dataclass(frozen=True)
class PhaseAlignmentResult(ResultBase):
    """A circle pair moved to the phase and component order of a reference pair, from ``align_pair_phase``."""

    shift: float = None  # phase shift s (radians) applied to the candidate
    swapped: bool = None  # True when the candidate components were exchanged
    k1: np.ndarray = None  # aligned candidate grids (read-only)
    k2: np.ndarray = None
    max_node_distance: float = None  # max |aligned - reference| over both components


def align_pair_phase(reference, candidate, options=PhaseAlignmentOptions()):
    """Find the phase shift s and component order that best align a candidate circle pair with a reference.

    ``reference`` and ``candidate`` are pairs of (M, 6) grids. A solution of the pair equations remains one
    after theta -> theta + s and after swapping K1 and K2. For each order, s maximizes
    corr(s) = Re sum_m w_m exp(i m s), w_m = sum over components of conj(r_m) c_m, where r and c are the
    Fourier coefficients of reference and candidate. This minimizes the L2 distance between reference(theta)
    and candidate(theta + s). The maximum is located on a grid of oversample * M phases and refined by
    Newton's method on corr'(s) = 0, which reaches rounding accuracy, where a search on function values
    stops near sqrt(machine epsilon). The order with the smaller max node distance is returned.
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
