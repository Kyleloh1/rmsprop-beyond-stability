"""Two-dimensional Fourier representation of tori on the product grid (2 pi i / n1, 2 pi j / n2).

A torus component is an (n1, n2, 6) array (columns X1..W3). Coefficients are c = fft2(K) / (n1 n2) with both
axes in NumPy FFT order 0, 1, ..., -1, and K(theta) = Re sum_m c_m exp(i (m1 theta1 + m2 theta2)). Shifts and
derivatives multiply every mode, including an unsplit Nyquist mode, by exp(i (m1 a1 + m2 a2)) or i m_k. The
operation order is that of the computation of the saved tori, so results agree with it bit for bit on the same
machine.
"""

import numpy as np
from scipy.linalg import circulant
from scipy.signal import resample

from ..errors import require
from ..numerics import fp_flags_silenced, require_finite


def _check_field(K):
    """Return K as an array after checking that it has at least two axes."""
    K = np.asarray(K)
    require(K.ndim >= 2, "rmsprop_dynamics:tori:WrongShape", f"torus field must be (n1,n2,...), got {K.shape}")
    return K


def modes(n1, n2):
    """Return the integer modes m1 (n1, 1) and m2 (1, n2) of an (n1, n2) grid, in FFT order.

    The shapes broadcast against an (n1, n2) array of coefficients.
    """
    require(int(n1) >= 1 and int(n2) >= 1, "rmsprop_dynamics:tori:BadGrid", f"n1={n1}, n2={n2}")
    return (np.fft.fftfreq(int(n1), 1 / int(n1))[:, None],
            np.fft.fftfreq(int(n2), 1 / int(n2))[None, :])


def coefficients(K):
    """Return the Fourier coefficients fft2(K)/(n1 n2) of (n1, n2, c) grid values."""
    K = _check_field(K)
    return np.fft.fft2(K, axes=(0, 1)) / np.prod(K.shape[:2])


def spectral_shift(K, omega):
    """Return K(theta1 + omega_1, theta2 + omega_2) on the same grid, for (n1, n2, c) values K; omega in radians."""
    K = _check_field(K)
    a, b = modes(*K.shape[:2])
    phase = np.exp(1j * (a * omega[0] + b * omega[1]))
    return np.fft.ifft2(np.fft.fft2(K, axes=(0, 1)) * phase[:, :, None], axes=(0, 1)).real


def spectral_derivative(K, axis):
    """Return the partial derivative dK/dtheta1 (axis 0) or dK/dtheta2 (axis 1) on the same grid, spectrally."""
    K = _check_field(K)
    require(axis in (0, 1), "rmsprop_dynamics:tori:BadAxis", f"axis={axis}")
    a, b = modes(*K.shape[:2])
    factor = (1j * [a, b][axis])
    return np.fft.ifft2(np.fft.fft2(K, axes=(0, 1)) * factor[:, :, None], axes=(0, 1)).real


def resize(K, n1, n2):
    """Return grid values resampled to an (n1, n2) grid by Fourier interpolation, axis 0 first.

    scipy splits the Nyquist mode of an even grid.
    """
    K = _check_field(K)
    require(int(n1) >= 3 and int(n2) >= 3, "rmsprop_dynamics:tori:BadGrid", f"n1={n1}, n2={n2}")
    return resample(resample(K, int(n1), axis=0), int(n2), axis=1)


def evaluate(K, theta1, theta2, derivative=None):
    """Return the trigonometric interpolant of K at the t phase pairs (theta1, theta2), shape (t, c).

    With ``derivative`` 0 or 1 the result is its partial derivative in theta1 or theta2. The sum is
    ``einsum('ti,ijc,tj->tc', ..., optimize=True)``.
    """
    K = _check_field(K)
    m1, m2 = modes(*K.shape[:2])
    c = coefficients(K)
    if derivative is not None:
        require(derivative in (0, 1), "rmsprop_dynamics:tori:BadAxis", f"derivative={derivative}")
        c = c * (1j * [m1, m2][derivative])[:, :, None]
    theta1 = np.atleast_1d(np.asarray(theta1, dtype=float))
    theta2 = np.atleast_1d(np.asarray(theta2, dtype=float))
    with fp_flags_silenced():
        values = np.einsum("ti,ijc,tj->tc", np.exp(1j * theta1[:, None] * m1[:, 0]), c,
                           np.exp(1j * theta2[:, None] * m2[0]), optimize=True).real
    return require_finite(values, "rmsprop_dynamics:tori:NonFinite", "non-finite torus interpolant")


def tail_amplitudes(K, margin1=2, margin2=1):
    """Return the largest coefficient moduli (tail1, tail2) near the Nyquist edge of each axis, over all coordinates.

    tail1 is taken over |m1| >= n1 // 2 - margin1 and tail2 over |m2| >= n2 // 2 - margin2; the defaults are
    those of ``torus_quality``.
    """
    K = _check_field(K)
    n1, n2 = K.shape[:2]
    co = coefficients(K)
    a, b = modes(n1, n2)
    tail1 = float(np.max(np.abs(co[np.abs(a[:, 0]) >= n1 // 2 - margin1])))
    tail2 = float(np.max(np.abs(co[:, np.abs(b[0]) >= n2 // 2 - margin2])))
    return tail1, tail2


def shift_circulant(n, omega):
    """Return the real (n, n) circulant S with (S v)_j = v(theta_j + omega), the one-dimensional spectral shift."""
    require(int(n) >= 1, "rmsprop_dynamics:tori:BadGrid", f"n={n}")
    k = np.fft.fftfreq(int(n), 1 / int(n))
    return circulant(np.fft.ifft(np.exp(1j * k * omega)).real)
