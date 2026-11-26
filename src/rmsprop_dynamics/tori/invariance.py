"""The return map on a torus grid, its Jacobians, and the torus invariance defect.

Equations
---------
For a torus component K on the (n1, n2) product grid with rotation vector
Omega (radians per P return):

    P(K)(theta)   = G(G(K(theta)))                     node by node
    DP(z)         = DG(G(z)) DG(z)                     (6 x 6 per node)
    E(theta)      = P(K(theta)) - K(theta + Omega)      invariance defect

with the shift K(theta + Omega) evaluated spectrally (``fourier2.spectral_shift``).

Conventions
-----------
State order X1, X2, X3, W1, W2, W3; code F == paper G; P = G o G; Omega and
all rates per P return. Fields are (n1, n2, 6) arrays on
(2 pi i/n1, 2 pi j/n2).

Arithmetic
----------
binary64. The map is ``model.maps.rmsprop_return`` (explicit left-to-right
sums A X, no BLAS). DP is ``model.maps.rmsprop_return_jacobian``, whose 6x6
product uses ``np.matmul`` (library BLAS); the legacy torus.DP used
``einsum('nij,njk->nik')``. The two differ by at most about 1e-15 per
entry, and the torus normal rates change by at most 4.4e-16 (checked on the
h = 1.0514e-6 tori).

Not claimed
-----------
Floating-point evaluation only; no interval enclosure of the map, its
Jacobian or the defect between grid nodes.

Legacy source
-------------
RMSProp-Dynamics/investigations/torus_downward_2026-09-05/code/torus.py:
P, DP (and the residual's first block).
"""

import numpy as np

from ..errors import require
from ..model.maps import rmsprop_return, rmsprop_return_jacobian
from ..model.spec import RMSPropMapSpec
from . import fourier2


def validate_torus(K, omega, h, spec):
    """Validate torus inputs and return them as float64 arrays.

    Inputs
    ------
    K     : (n1, n2, 6) torus component
    omega : (2,) rotation vector (radians per P return)
    h     : learning rate, > 0
    spec  : RMSPropMapSpec with d = 3 and placement 'outside'

    Outputs
    -------
    (K, omega) as float64 arrays; raises ``rmsprop_dynamics:tori:WrongShape``,
    ``BadH`` or ``BadSpec`` otherwise.
    """
    K = np.asarray(K, dtype=np.float64)
    require(K.ndim == 3 and K.shape[2] == 6, "rmsprop_dynamics:tori:WrongShape", f"K must be (n1,n2,6), got {K.shape}")
    omega = np.asarray(omega, dtype=np.float64)
    require(omega.shape == (2,), "rmsprop_dynamics:tori:WrongShape", f"Omega must be (2,), got {omega.shape}")
    require(h > 0, "rmsprop_dynamics:tori:BadH", f"h={h}")
    require(isinstance(spec, RMSPropMapSpec) and spec.dimension == 3 and spec.placement == "outside",
            "rmsprop_dynamics:tori:BadSpec", "spec must be a d=3 epsilon-outside RMSPropMapSpec")
    return K, omega


def torus_return(K, h, spec):
    """P = G o G applied to every node of a torus field.

    Inputs
    ------
    K    : (n1, n2, 6) grid values (any leading shape ending in 6 works)
    h    : learning rate
    spec : RMSPropMapSpec

    Outputs
    -------
    Array of the shape of K holding P(K). Legacy ``torus.P``.
    """
    K = np.asarray(K, dtype=np.float64)
    return rmsprop_return(K.reshape(-1, 6), h, spec).reshape(K.shape)


def torus_return_jacobians(z, h, spec):
    """Return-map Jacobians DP(z) for a batch of states.

    Inputs
    ------
    z    : (..., 6) states (flattened to (n, 6))
    h    : learning rate
    spec : RMSPropMapSpec

    Outputs
    -------
    (n, 6, 6) array from ``model.maps.rmsprop_return_jacobian`` (see the
    module docstring for the difference from the legacy einsum product).
    """
    return rmsprop_return_jacobian(np.asarray(z, dtype=np.float64).reshape(-1, 6), h, spec)


def invariance_defect(K, omega, h, spec):
    """Invariance defect E = P(K) - K(theta + Omega) on the grid of K.

    Inputs
    ------
    K     : (n1, n2, 6) torus component
    omega : (2,) rotation vector (radians per P return)
    h     : learning rate
    spec  : RMSPropMapSpec

    Outputs
    -------
    (n1, n2, 6) array E (module docstring).
    """
    return torus_return(K, h, spec) - fourier2.spectral_shift(K, np.asarray(omega, dtype=np.float64))
