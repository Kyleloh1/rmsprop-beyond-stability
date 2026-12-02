"""Loading circle pairs and tori saved by other scripts.

A circle pair file (.npz) holds K1, K2 of shape (M, 6) on theta_j = 2 pi j/M, omega in radians
with G(K1(theta)) = K2(theta + omega) and G(K2(theta)) = K1(theta + omega) (rho_P = omega/pi), and
the learning rate h. A torus file holds one P-invariant component K of shape (n1, n2, 6) on the
grid (2 pi i/n1, 2 pi j/n2), its rotation vector Omega (radians per P return) and optionally h.
State order X1, X2, X3, W1, W2, W3. Every loader records the file's SHA-256 and keeps the h stored
in the file (stored_h) next to the requested h, so that a caller can compare them: two
starting-guess files for h = 1.0514e-6 store h one ulp below H_COMMON. The stored value replaces
the requested one only if no h is requested.
"""

from dataclasses import dataclass

import numpy as np

from ..errors import require
from ..results import freeze
from .manifest import sha256_file


@dataclass(frozen=True)
class CirclePair:
    """Two closed curves K1, K2 that G maps to each other, sampled on a grid, with their phase shift omega.

    They satisfy G(K1(theta)) = K2(theta + omega) and G(K2(theta)) = K1(theta + omega).
    """

    k1: np.ndarray  # (M, 6) read-only grid values
    k2: np.ndarray
    omega: float  # phase shift of G in radians
    h: float  # learning rate attached to the pair
    label: str = ""  # name used in reports
    source: str = ""  # file it was loaded from, '' if computed
    source_sha256: str = ""  # SHA-256 of that file
    stored_h: object = None  # h found in the file, which may differ from h

    def __post_init__(self):
        """Check that K1 and K2 are both (M, 6) arrays and store read-only copies of them."""
        k1, k2 = freeze(self.k1), freeze(self.k2)
        require(k1.ndim == 2 and k1.shape[1] == 6 and k1.shape == k2.shape, "rmsprop_dynamics:io:WrongShape",
                f"K1 {k1.shape} and K2 {k2.shape} must both be (M,6)")
        object.__setattr__(self, "k1", k1)
        object.__setattr__(self, "k2", k2)

    @property
    def nodes(self):
        """Number M of grid points on each circle."""
        return self.k1.shape[0]

    @property
    def rho_p(self):
        """Rotation number omega/pi of each circle per return of P."""
        return self.omega / np.pi


def load_circle_pair(path, h=None, label=""):
    """Read a circle pair from an .npz file with keys K1, K2, omega and h, and return a ``CirclePair``.

    ``h`` is the learning rate attached to the pair; None takes the one stored in the file.
    """
    with np.load(path) as data:
        k1, k2 = data["K1"].copy(), data["K2"].copy()
        omega = float(data["omega"])
        stored_h = float(data["h"]) if "h" in data.files else None
    require(h is not None or stored_h is not None, "rmsprop_dynamics:io:MissingRate",
            f"{path} stores no h and none was requested")
    return CirclePair(k1, k2, omega, float(stored_h if h is None else h), label, str(path),
                      sha256_file(path), stored_h)


@dataclass(frozen=True)
class Torus:
    """One two-dimensional torus K(theta1, theta2) invariant under P, sampled on a grid.

    It satisfies P(K(theta)) = K(theta + omega) with the rotation vector ``omega``.
    """

    k: np.ndarray  # (n1, n2, 6) read-only grid values
    omega: np.ndarray  # (2,) rotation vector of P, radians per return
    h: float
    label: str = ""  # label, source, source_sha256 and stored_h as for CirclePair
    source: str = ""
    source_sha256: str = ""
    stored_h: object = None

    def __post_init__(self):
        """Check that K is an (n1, n2, 6) array and store read-only copies of K and omega."""
        k = freeze(self.k)
        require(k.ndim == 3 and k.shape[2] == 6, "rmsprop_dynamics:io:WrongShape", f"K {k.shape} must be (n1,n2,6)")
        object.__setattr__(self, "k", k)
        object.__setattr__(self, "omega", freeze(self.omega))


def load_torus(path, h=None, label=""):
    """Read a torus from an .npz file with keys K, Omega and optionally h, and return a ``Torus``.

    ``h`` is the learning rate attached to the torus; None takes the one stored in the file.
    """
    with np.load(path) as data:
        k = data["K"].copy()
        omega = data["Omega"].copy()
        stored_h = float(data["h"]) if "h" in data.files else None
    require(h is not None or stored_h is not None, "rmsprop_dynamics:io:MissingRate",
            f"{path} stores no h and none was requested")
    return Torus(k, omega, float(stored_h if h is None else h), label, str(path), sha256_file(path), stored_h)
