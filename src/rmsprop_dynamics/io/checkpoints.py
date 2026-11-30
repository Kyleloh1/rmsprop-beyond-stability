"""Loading circle pairs and tori saved by other scripts.

A circle pair file (.npz) holds K1, K2 of shape (M, 6) on theta_j = 2 pi j/M, omega in radians
with G(K1(theta)) = K2(theta + omega) and G(K2(theta)) = K1(theta + omega) (rho_P = omega/pi), and
the learning rate h. A torus file holds one P-invariant component K of shape (n1, n2, 6) on the
grid (2 pi i/n1, 2 pi j/n2), its rotation vector Omega (radians per P return) and optionally h.
State order X1, X2, X3, W1, W2, W3. Every loader records the file's SHA-256 and keeps the stored h
(stored_h) next to the requested h, so that a caller can check the difference (the h = 1.0514e-6
two starting-guess files store h one ulp below H_COMMON); it never substitutes the stored value silently.
"""

from dataclasses import dataclass

import numpy as np

from ..errors import require
from ..results import freeze
from .manifest import sha256_file


@dataclass(frozen=True)
class CirclePair:
    """A circle pair (K1, K2) exchanged by G."""

    k1: np.ndarray  # (M, 6) read-only grid values
    k2: np.ndarray
    omega: float  # phase shift of G in radians
    h: float  # learning rate attached to the pair
    label: str = ""  # name used in reports
    source: str = ""  # file it was loaded from, '' if computed
    source_sha256: str = ""  # SHA-256 of that file
    stored_h: object = None  # h found in the file, which may differ from h

    def __post_init__(self):
        k1, k2 = freeze(self.k1), freeze(self.k2)
        require(k1.ndim == 2 and k1.shape[1] == 6 and k1.shape == k2.shape, "rmsprop_dynamics:io:WrongShape",
                f"K1 {k1.shape} and K2 {k2.shape} must both be (M,6)")
        object.__setattr__(self, "k1", k1)
        object.__setattr__(self, "k2", k2)

    @property
    def nodes(self):
        """Number of grid nodes M."""
        return self.k1.shape[0]

    @property
    def rho_p(self):
        """Rotation number omega/pi per P return."""
        return self.omega / np.pi


def load_circle_pair(path, h=None, label=""):
    """Load a circle-pair .npz (keys K1, K2, omega, h); h=None attaches the stored h."""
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
    """One P-invariant torus component K(theta1, theta2)."""

    k: np.ndarray  # (n1, n2, 6) read-only grid values
    omega: np.ndarray  # (2,) rotation vector of P, radians per return
    h: float
    label: str = ""  # label, source, source_sha256 and stored_h as for CirclePair
    source: str = ""
    source_sha256: str = ""
    stored_h: object = None

    def __post_init__(self):
        k = freeze(self.k)
        require(k.ndim == 3 and k.shape[2] == 6, "rmsprop_dynamics:io:WrongShape", f"K {k.shape} must be (n1,n2,6)")
        object.__setattr__(self, "k", k)
        object.__setattr__(self, "omega", freeze(self.omega))


def load_torus(path, h=None, label=""):
    """Load a torus .npz (keys K, Omega and optionally h); h=None attaches the stored h."""
    with np.load(path) as data:
        k = data["K"].copy()
        omega = data["Omega"].copy()
        stored_h = float(data["h"]) if "h" in data.files else None
    require(h is not None or stored_h is not None, "rmsprop_dynamics:io:MissingRate",
            f"{path} stores no h and none was requested")
    return Torus(k, omega, float(stored_h if h is None else h), label, str(path), sha256_file(path), stored_h)
