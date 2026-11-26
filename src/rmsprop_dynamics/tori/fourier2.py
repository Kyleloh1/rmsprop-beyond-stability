"""Two-dimensional Fourier representation of invariant tori on a product grid.

Equations
---------
    K(theta1, theta2) = Re sum_{m1, m2} c_{m1 m2} exp(i (m1 theta1 + m2 theta2)),
    c = fft2(K) / (n1 n2)                                   (grid coefficients)
    S_a K = K(theta + a)   : c_{m} -> c_{m} exp(i (m1 a1 + m2 a2))
    D_k K = dK/dtheta_k     : c_{m} -> c_{m} i m_k

Conventions
-----------
* A torus component K is stored on the endpoint-free product grid
      (theta1_i, theta2_j) = (2 pi i / n1, 2 pi j / n2),  i < n1, j < n2,
  as an (n1, n2, 6) array (columns X1, X2, X3, W1, W2, W3).
* The component is invariant under the return map P = G o G (code name
  F == paper name G) with rotation vector Omega (radians per P return):
      P(K(theta1, theta2)) = K(theta1 + Omega_1, theta2 + Omega_2).
* Grid coefficients use NumPy FFT order along both axes
  (``np.fft.fftfreq``), normalized by n1 n2 in ``coefficients``.
* Shifts and derivatives are spectral: every mode (including the Nyquist
  mode of an even grid, which the legacy code does not split) is multiplied
  by exp(i (m1 a + m2 b)) or i m.

Arithmetic
----------
binary64 FFTs (pocketfft through NumPy / SciPy); the operation order of the
legacy ``torus.py`` is kept so that results agree with it bit for bit on the
same machine.

Not claimed
-----------
Spectral interpolation of floating-point data; no enclosure of truncation or
aliasing errors.

Legacy source
-------------
RMSProp-Dynamics/investigations/torus_downward_2026-09-05/code/torus.py:
modes, shift, diff, resize (and the exact evaluation in normal.py and the
tail rule in torus.quality).
"""

import numpy as np
from scipy.linalg import circulant
from scipy.signal import resample

from ..errors import require
from ..numerics import fp_flags_silenced, require_finite


def _check_field(K):
    K = np.asarray(K)
    require(K.ndim >= 2, "rmsprop_dynamics:tori:WrongShape", f"torus field must be (n1,n2,...), got {K.shape}")
    return K


def modes(n1, n2):
    """Integer Fourier modes of an (n1, n2) product grid in NumPy FFT order.

    Inputs
    ------
    n1, n2 : int, grid sizes along theta1 and theta2

    Outputs
    -------
    (m1, m2) with m1 of shape (n1, 1) and m2 of shape (1, n2), so that
    ``m1 * a + m2 * b`` broadcasts to the (n1, n2) grid of mode phases.
    Legacy ``torus.modes(K)``.
    """
    require(int(n1) >= 1 and int(n2) >= 1, "rmsprop_dynamics:tori:BadGrid", f"n1={n1}, n2={n2}")
    return (np.fft.fftfreq(int(n1), 1 / int(n1))[:, None],
            np.fft.fftfreq(int(n2), 1 / int(n2))[None, :])


def coefficients(K):
    """Fourier coefficients of grid values on the product grid.

    Inputs
    ------
    K : (n1, n2, c) grid values

    Outputs
    -------
    (n1, n2, c) complex array fft2(K)/(n1 n2) in FFT order along both axes.
    """
    K = _check_field(K)
    return np.fft.fft2(K, axes=(0, 1)) / np.prod(K.shape[:2])


def spectral_shift(K, omega):
    """(S_omega K)(theta) = K(theta1 + omega_1, theta2 + omega_2) on the same grid.

    Equations
    ---------
        S_omega K = Re ifft2( fft2(K) exp(i (m1 omega_1 + m2 omega_2)) )

    Inputs
    ------
    K     : (n1, n2, c) grid values
    omega : (2,) shift in radians

    Outputs
    -------
    (n1, n2, c) real array. Legacy ``torus.shift``.
    """
    K = _check_field(K)
    a, b = modes(*K.shape[:2])
    phase = np.exp(1j * (a * omega[0] + b * omega[1]))
    return np.fft.ifft2(np.fft.fft2(K, axes=(0, 1)) * phase[:, :, None], axes=(0, 1)).real


def spectral_derivative(K, axis):
    """Partial derivative d K / d theta_{axis+1} on the same grid.

    Inputs
    ------
    K    : (n1, n2, c) grid values
    axis : 0 (theta1) or 1 (theta2)

    Outputs
    -------
    (n1, n2, c) real array. Legacy ``torus.diff(K, d)``.

    Equations
    ---------
        D_1 K = Re ifft2( fft2(K) i m1 ),   D_2 K = Re ifft2( fft2(K) i m2 )
    """
    K = _check_field(K)
    require(axis in (0, 1), "rmsprop_dynamics:tori:BadAxis", f"axis={axis}")
    a, b = modes(*K.shape[:2])
    factor = (1j * [a, b][axis])
    return np.fft.ifft2(np.fft.fft2(K, axes=(0, 1)) * factor[:, :, None], axes=(0, 1)).real


def resize(K, n1, n2):
    """Fourier-resample grid values to an (n1, n2) grid.

    Inputs
    ------
    K      : (m1, m2, c) grid values
    n1, n2 : target grid sizes (>= 3)

    Outputs
    -------
    (n1, n2, c) array: ``scipy.signal.resample`` along axis 0 and then along
    axis 1 (legacy ``torus.resize``); with an even target size the Nyquist
    mode is split by scipy.
    """
    K = _check_field(K)
    require(int(n1) >= 3 and int(n2) >= 3, "rmsprop_dynamics:tori:BadGrid", f"n1={n1}, n2={n2}")
    return resample(resample(K, int(n1), axis=0), int(n2), axis=1)


def evaluate(K, theta1, theta2, derivative=None):
    """Evaluate the trigonometric interpolant of K (or one derivative) at scattered phases.

    Equations
    ---------
        value(t) = Re sum_{m1,m2} c_{m1 m2} f(m) exp(i (m1 theta1_t + m2 theta2_t))
    with c = fft2(K)/(n1 n2) and f(m) = 1, i m1 (derivative=0) or i m2
    (derivative=1).

    Inputs
    ------
    K          : (n1, n2, c) grid values
    theta1, theta2 : (t,) phases in radians
    derivative : None, 0 or 1

    Outputs
    -------
    (t, c) real array. The summation is the legacy normal.py audit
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
    """Largest coefficient modulus near the Nyquist edge of each axis.

    Inputs
    ------
    K                : (n1, n2, c) grid values
    margin1, margin2 : widths of the tail bands (legacy 2 and 1)

    Equations
    ---------
        tail1 = max |c_{m1,m2}| over |m1| >= n1//2 - margin1
        tail2 = max |c_{m1,m2}| over |m2| >= n2//2 - margin2
    with c = fft2(K)/(n1 n2) (all six coordinates).

    Outputs
    -------
    (tail1, tail2) floats. Defaults are the legacy ``torus.quality`` rule.
    """
    K = _check_field(K)
    n1, n2 = K.shape[:2]
    co = coefficients(K)
    a, b = modes(n1, n2)
    tail1 = float(np.max(np.abs(co[np.abs(a[:, 0]) >= n1 // 2 - margin1])))
    tail2 = float(np.max(np.abs(co[:, np.abs(b[0]) >= n2 // 2 - margin2])))
    return tail1, tail2


def shift_circulant(n, omega):
    """Real circulant matrix of the one-dimensional spectral shift by ``omega``.

    Inputs
    ------
    n     : grid size
    omega : shift in radians

    Outputs
    -------
    (n, n) real array S with (S v)_j = v(theta_j + omega) for grid data v.
    Legacy expression inside krylov.Operator / fast_krylov.RealOperator.

    Equations
    ---------
        S = circulant( Re ifft( exp(i fftfreq(n) n omega) ) )
    """
    require(int(n) >= 1, "rmsprop_dynamics:tori:BadGrid", f"n={n}")
    k = np.fft.fftfreq(int(n), 1 / int(n))
    return circulant(np.fft.ifft(np.exp(1j * k * omega)).real)
