"""Loading and saving circle pairs and tori (the data contracts between workflows).

Data contracts
--------------
Circle pair file (``.npz``)
    K1, K2 : (M, 6) float64 values on theta_j = 2 pi j / M
    omega  : float, radians; G(K1(theta)) = K2(theta + omega) and
             G(K2(theta)) = K1(theta + omega); rho_P = omega / pi
    h      : float, learning rate at which the pair solves the equations
Torus file (``.npz``)
    K      : (n1, n2, 6) float64 values on the product grid
             (2 pi i / n1, 2 pi j / n2); one P-invariant component
    Omega  : (2,) float64 rotation vector of P (radians per P return)
    h      : float

Every loader records the file's SHA-256 and keeps the h stored in the file
(``stored_h``) next to the requested h, so a caller can check and record the
difference (the h = 1.0514e-6 seed files store h one ulp below H_COMMON); it
never silently substitutes the stored value.

Conventions
-----------
As in the data contracts above; state order X1, X2, X3, W1, W2, W3.

Arithmetic
----------
No arithmetic; arrays are copied and frozen.

Not claimed
-----------
Loading a file says nothing about the invariance of the stored object.
"""

from dataclasses import dataclass

import numpy as np

from ..errors import require
from ..results import freeze
from .manifest import sha256_file


@dataclass(frozen=True)
class CirclePair:
    """A circle pair (K1, K2) exchanged by G (see module docstring).

    Fields
    ------
    k1, k2        (M,6) read-only grid values
    omega         phase shift of G (radians); rho_P = omega/pi
    h             learning rate attached to the pair
    label         name used in reports
    source        path of the file it was loaded from ('' if computed)
    source_sha256 SHA-256 of that file
    stored_h      h found in the source file (may differ from h)
    """

    k1: np.ndarray
    k2: np.ndarray
    omega: float
    h: float
    label: str = ""
    source: str = ""
    source_sha256: str = ""
    stored_h: object = None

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
        """Return rotation number omega / pi (per P return)."""
        return self.omega / np.pi


def load_circle_pair(path, h=None, label=""):
    """Load a circle-pair ``.npz`` (keys K1, K2, omega, h).

    Inputs
    ------
    path  : file path
    h     : learning rate to attach; None uses the stored h
    label : name recorded in the result

    Outputs
    -------
    CirclePair with ``stored_h`` = the file's h and ``h`` = the requested one.
    """
    with np.load(path) as data:
        k1, k2 = data["K1"].copy(), data["K2"].copy()
        omega = float(data["omega"])
        stored_h = float(data["h"]) if "h" in data.files else None
    require(h is not None or stored_h is not None, "rmsprop_dynamics:io:MissingRate",
            f"{path} stores no h and none was requested")
    return CirclePair(k1, k2, omega, float(stored_h if h is None else h), label, str(path),
                      sha256_file(path), stored_h)


def save_circle_pair(path, pair, **extra):
    """Save a CirclePair with the contract keys (plus any extra arrays).

    Inputs
    ------
    path  : destination (.npz)
    pair  : CirclePair
    extra : additional name=array entries

    Outputs
    -------
    ``path``. The file holds K1, K2, omega, h and the extra arrays.
    """
    np.savez_compressed(path, K1=pair.k1, K2=pair.k2, omega=np.float64(pair.omega), h=np.float64(pair.h),
                        **extra)
    return path


@dataclass(frozen=True)
class Torus:
    """One P-invariant torus component K(theta1, theta2) (see module docstring).

    Fields
    ------
    k             (n1, n2, 6) read-only grid values
    omega         (2,) rotation vector of P, radians per P return
    h             learning rate attached to the torus
    label, source, source_sha256, stored_h   as for CirclePair
    """

    k: np.ndarray
    omega: np.ndarray
    h: float
    label: str = ""
    source: str = ""
    source_sha256: str = ""
    stored_h: object = None

    def __post_init__(self):
        k = freeze(self.k)
        require(k.ndim == 3 and k.shape[2] == 6, "rmsprop_dynamics:io:WrongShape", f"K {k.shape} must be (n1,n2,6)")
        object.__setattr__(self, "k", k)
        object.__setattr__(self, "omega", freeze(self.omega))


def load_torus(path, h=None, label=""):
    """Load a torus ``.npz`` (keys K, Omega, and optionally h).

    Inputs
    ------
    path  : file path
    h     : learning rate to attach; None uses the stored h
    label : name recorded in the result

    Outputs
    -------
    Torus with ``stored_h`` = the file's h and ``h`` = the requested one.
    """
    with np.load(path) as data:
        k = data["K"].copy()
        omega = data["Omega"].copy()
        stored_h = float(data["h"]) if "h" in data.files else None
    require(h is not None or stored_h is not None, "rmsprop_dynamics:io:MissingRate",
            f"{path} stores no h and none was requested")
    return Torus(k, omega, float(stored_h if h is None else h), label, str(path), sha256_file(path), stored_h)


def save_torus(path, torus, **extra):
    """Save a Torus with the contract keys (plus any extra arrays).

    Inputs
    ------
    path  : destination (.npz);  torus : Torus;  extra : name=array entries

    Outputs
    -------
    ``path``. The file holds K, Omega, h and the extra arrays.
    """
    np.savez_compressed(path, K=torus.k, Omega=torus.omega, h=np.float64(torus.h), **extra)
    return path
