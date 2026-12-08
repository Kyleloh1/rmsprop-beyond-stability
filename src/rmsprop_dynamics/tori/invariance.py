"""The second iterate P on a torus grid, its Jacobians, and the torus invariance defect.

A torus component K is an (n1, n2, 6) array on the grid of tori.fourier2, invariant under P = G o G with
rotation vector Omega (radians per P return):
    E(theta) = P(K(theta)) - K(theta + Omega) = 0,   P = G o G node by node,
with the shift evaluated spectrally. DP = DG(G(z)) DG(z) uses ``np.matmul`` for the 6x6 product, while the
saved tori used ``einsum('nij,njk->nik')``; entries differ by about 1e-15 and the torus normal rates by at most
4.4e-16 (checked on the h = 1.0514e-6 tori).
"""

import numpy as np

from ..errors import require
from ..model.maps import rmsprop_return, rmsprop_return_jacobian
from ..model.spec import RMSPropMapSpec
from . import fourier2


def validate_torus(K, omega, h, spec):
    """Check the data of a torus problem and return K and omega as float64 arrays.

    K must be (n1, n2, 6), omega (2,), h > 0 and ``spec`` an RMSPropMapSpec with d = 3 and the regularizer
    outside the root.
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
    """Return P = G o G at every node of an array whose last axis holds a state, with the same shape."""
    K = np.asarray(K, dtype=np.float64)
    return rmsprop_return(K.reshape(-1, 6), h, spec).reshape(K.shape)


def torus_return_jacobians(z, h, spec):
    """Return the Jacobians DP(z) of one return at (..., 6) states, flattened to shape (n, 6, 6)."""
    return rmsprop_return_jacobian(np.asarray(z, dtype=np.float64).reshape(-1, 6), h, spec)


def invariance_defect(K, omega, h, spec):
    """Return the invariance error E = P(K) - K(theta + Omega) on the grid of K, shape (n1, n2, 6)."""
    return torus_return(K, h, spec) - fourier2.spectral_shift(K, np.asarray(omega, dtype=np.float64))
