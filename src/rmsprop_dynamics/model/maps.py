"""The normalized RMSProp map G, its return map P = G o G, and Jacobians.

This is the single NumPy implementation used by every solver (circle, torus,
period-two Newton) in the package. The numba kernels in ``rmsprop_dynamics.kernels``
re-implement the same formulas in scalar form for speed; tests check that the
two agree bit for bit.

Equations (epsilon outside, the default)
----------------------------------------
    g   = A X                                   (explicit left-to-right sums)
    W'  = sqrt( (beta W) W + (q g) g )          componentwise, q = 1-beta
    den = W' + eps/h
    X'  = X - g / den
    G(X, W) = (X', W')

Epsilon inside (supplementary Fig. SM8)
--------------------------------------
    den = sqrt( W' W' + eps/(h h) )             (den = +inf when h = 0)

Jacobian (epsilon outside; same operation order as kernel.cpp)
--------------------------------------------------------------
    b_i = (q g_i)/W'_i,     c_i = (beta W_i)/W'_i
    dX'_i/dX_j = delta_ij - (1/den_i - (g_i b_i)/(den_i den_i)) A_ij
    dW'_i/dX_j = b_i A_ij
    dX'_i/dW_i = (g_i c_i)/(den_i den_i)
    dW'_i/dW_i = c_i

Conventions
-----------
* State z = (X_1..X_d, W_1..W_d); for d = 3 the order is X1,X2,X3,W1,W2,W3.
* The code name F (legacy) equals the paper's G; P = G o G.
* Inputs may be a single state (2d,) or a batch (m, 2d); outputs match.

Arithmetic
----------
binary64; A X is summed left to right, ``(a_i0 x_0 + a_i1 x_1) + a_i2 x_2``,
never through BLAS (BLAS results are not reproducible across machines).

Not claimed
-----------
Floating-point evaluation only; no interval enclosure.

Legacy source
-------------
learning_rate_bifurcation_timeline_2026-08-14/code/common/high_h_src/model.py
(F, F_many, jacobian, jac_many) and kernel.cpp step(); those used BLAS for
A X or hard-coded beta; here every parameter comes from the spec.
"""

import numpy as np

from ..errors import require
from .spec import RMSPropMapSpec


def matvec(a, x):
    """Return A x with explicit left-to-right sums over the last axis of ``x``.

    Inputs
    ------
    a : (d,d) float64
    x : (..., d) float64

    Outputs
    -------
    (..., d) float64 with out[..., i] = (a[i,0] x[...,0] + a[i,1] x[...,1]) + ...
    """
    x = np.asarray(x, dtype=np.float64)
    d = a.shape[0]
    g = a[:, 0] * x[..., 0:1]
    for j in range(1, d):
        g = g + a[:, j] * x[..., j:j + 1]
    return g


def _check_rate(h, spec):
    """Require h > 0 (h = 0 is allowed only for the epsilon-inside placement)."""
    require(isinstance(spec, RMSPropMapSpec), "rmsprop_dynamics:model:BadSpec", "spec must be RMSPropMapSpec")
    h = float(h)
    require(np.isfinite(h) and (h > 0 or (h == 0 and spec.placement == "inside")),
            "rmsprop_dynamics:model:BadRate", f"learning rate h={h!r} must be > 0 (0 only for placement 'inside')")
    return h


def _split(z, spec):
    z = np.asarray(z, dtype=np.float64)
    d = spec.dimension
    require(z.shape[-1] == 2 * d, "rmsprop_dynamics:model:WrongStateLength",
            f"state length {z.shape[-1]} != 2d = {2 * d}")
    return z[..., :d], z[..., d:]


def _denominator(w_new, h, spec):
    if spec.placement == "outside":
        return w_new + spec.epsilon / h
    if h == 0:
        return np.full_like(w_new, np.inf)
    return np.sqrt(w_new * w_new + spec.epsilon / (h * h))


def rmsprop_step(z, h, spec):
    """One step of the normalized RMSProp map G.

    Inputs
    ------
    z : (2d,) or (m, 2d) float64
        State(s) in the order (X_1..X_d, W_1..W_d).
    h : float
        Learning rate, h > 0 (h = 0 allowed only for placement 'inside').
    spec : RMSPropMapSpec

    Outputs
    -------
    Array of the same shape as ``z`` holding G(z).
    """
    h = _check_rate(h, spec)
    x, w = _split(z, spec)
    g = matvec(spec.a, x)
    w_new = np.sqrt(spec.beta * w * w + spec.q * g * g)
    den = _denominator(w_new, h, spec)
    return np.concatenate((x - g / den, w_new), axis=-1)


def rmsprop_return(z, h, spec):
    """Return map P = G o G.

    Inputs
    ------
    z : (2d,) or (m, 2d) states;  h : float > 0;  spec : RMSPropMapSpec

    Outputs
    -------
    Array shaped like ``z`` holding P(z) = G(G(z)).
    """
    return rmsprop_step(rmsprop_step(z, h, spec), h, spec)


def rmsprop_iterate(z, h, spec, steps):
    """Apply G ``steps`` times.

    Inputs
    ------
    z : (2d,) or (m, 2d) states;  h : float;  spec : RMSPropMapSpec;
    steps : int >= 0 number of G steps

    Outputs
    -------
    Array shaped like ``z`` holding G^steps(z) (a copy when steps = 0).
    """
    require(int(steps) >= 0, "rmsprop_dynamics:model:BadSteps", f"steps={steps}")
    _check_rate(h, spec)
    z = np.array(z, dtype=np.float64, copy=True)
    for _ in range(int(steps)):
        z = rmsprop_step(z, h, spec)
    return z


def rmsprop_jacobian(z, h, spec):
    """Jacobian DG(z) of the epsilon-outside map.

    Inputs
    ------
    z : (2d,) or (m, 2d) float64 with every W'_i > 0 after the step
    h : float > 0
    spec : RMSPropMapSpec with placement 'outside'

    Outputs
    -------
    (2d, 2d) or (m, 2d, 2d) float64, rows = outputs (X', W'), columns = inputs.
    Entries follow the kernel.cpp operation order (module docstring).
    """
    h = _check_rate(h, spec)
    require(spec.placement == "outside", "rmsprop_dynamics:model:InsideJacobian",
            "the analytic Jacobian is implemented for placement='outside' only")
    x, w = _split(z, spec)
    a = spec.a
    d = spec.dimension
    g = matvec(a, x)
    w_new = np.sqrt(spec.beta * w * w + spec.q * g * g)
    require(np.all(w_new > 0), "rmsprop_dynamics:model:ZeroMemory", "W' = 0: the Jacobian is undefined")
    den = w_new + spec.epsilon / h
    b = spec.q * g / w_new
    c = spec.beta * w / w_new
    coefficient = 1.0 / den - g * b / (den * den)
    batch_shape = x.shape[:-1]
    jac = np.zeros(batch_shape + (2 * d, 2 * d))
    eye = np.eye(d)
    jac[..., :d, :d] = eye - coefficient[..., :, None] * a
    jac[..., d:, :d] = b[..., :, None] * a
    idx = np.arange(d)
    jac[..., idx, d + idx] = g * c / (den * den)
    jac[..., d + idx, d + idx] = c
    return jac


def rmsprop_return_jacobian(z, h, spec):
    """Jacobian of the return map, DP(z) = DG(G(z)) DG(z).

    Inputs
    ------
    z : (2d,) or (m, 2d) states;  h : float > 0;  spec : RMSPropMapSpec ('outside')

    Outputs
    -------
    (2d, 2d) or (m, 2d, 2d) float64. The product of the two 6x6 Jacobians is
    formed with ``np.matmul`` (library BLAS); use this single function wherever
    DP is needed so that every module forms it the same way.
    """
    first = rmsprop_jacobian(z, h, spec)
    second = rmsprop_jacobian(rmsprop_step(z, h, spec), h, spec)
    return second @ first


def rmsprop_parameter_derivative_h(z, h, spec):
    """Derivative dG/dh at fixed z (epsilon outside).

    Equations
    ---------
    Only X' depends on h:  dX'/dh = -g eps / (h^2 den^2),  dW'/dh = 0.

    Inputs
    ------
    z : (2d,) or (m, 2d) states;  h : float > 0;  spec : RMSPropMapSpec ('outside')

    Outputs
    -------
    Array shaped like ``z``; the W part is zero.
    """
    h = _check_rate(h, spec)
    require(spec.placement == "outside", "rmsprop_dynamics:model:InsideJacobian",
            "implemented for placement='outside' only")
    x, w = _split(z, spec)
    g = matvec(spec.a, x)
    w_new = np.sqrt(spec.beta * w * w + spec.q * g * g)
    den = w_new + spec.epsilon / h
    dx = -g * spec.epsilon / (h * h * den * den)
    return np.concatenate((dx, np.zeros_like(w_new)), axis=-1)


def rmsprop_step_original(x, v, h, a, beta=0.98, one_minus_beta=0.02, epsilon=1e-7):
    """One RMSProp step in the original (unnormalized) coordinates.

    Equations
    ---------
        g  = A x
        v' = (beta v) + (q g) g            with q = one_minus_beta
        x' = x - (h g)/(sqrt(v') + eps)

    Inputs
    ------
    x, v : (d,) float64 parameters and second-moment estimate
    h : float learning rate
    a : (d,d) Hessian of the objective f(x) = x^T A x / 2

    Outputs
    -------
    (x', v') as a tuple of (d,) arrays.

    Conventions
    -----------
    The defaults (0.98, 0.02, 1e-7) are the literals of plot_asym_adaptive.py
    (Figs. 13-14). Relation to normalized coordinates: x = h X, v = h^2 W^2.
    """
    g = matvec(np.asarray(a, dtype=np.float64), x)
    v_new = beta * v + one_minus_beta * g * g
    return x - h * g / (np.sqrt(v_new) + epsilon), v_new
