"""The normalized RMSProp map G, its return map P = G o G, and their Jacobians.

For f(x) = x^T A x / 2, parameters x, second-moment estimate v and learning rate h,
the normalized variables are X = x/h, W = sqrt(v)/h and c = eps/h. Componentwise,

    g = A X,   W' = sqrt((beta W) W + (q g) g),   X' = X - g/(W' + c),   q = 1 - beta,

and G(X, W) = (X', W'). With epsilon inside the root (Figure SM8) the denominator
W' + c is replaced by sqrt(W' W' + eps/(h h)), which is +inf at h = 0.

The state is z = (X_1..X_d, W_1..W_d); every function takes one state (2d,) or a
batch (m, 2d). The code name F used elsewhere is the paper's G.
Binary64; A X is summed in index order, never through BLAS. The numba kernels in
``rmsprop_dynamics.kernels`` repeat these formulas, and tests check that the two
agree bit for bit.
"""

import numpy as np

from ..errors import require
from .spec import RMSPropMapSpec


def matvec(a, x):
    """Return A x for x of shape (..., d) and the (d, d) array ``a``.

    Each component is summed from left to right in the column index, without a linear-algebra
    library, so that the rounding is the same on every machine.
    """
    x = np.asarray(x, dtype=np.float64)
    d = a.shape[0]
    g = a[:, 0] * x[..., 0:1]
    for j in range(1, d):
        g = g + a[:, j] * x[..., j:j + 1]
    return g


def _check_rate(h, spec):
    """Return the learning rate h as a float after checking that ``spec`` and h are valid.

    h must be finite and positive; h = 0 is allowed only for the regularizer inside the root.
    """
    require(isinstance(spec, RMSPropMapSpec), "rmsprop_dynamics:model:BadSpec", "spec must be RMSPropMapSpec")
    h = float(h)
    require(np.isfinite(h) and (h > 0 or (h == 0 and spec.placement == "inside")),
            "rmsprop_dynamics:model:BadRate", f"learning rate h={h!r} must be > 0 (0 only for placement 'inside')")
    return h


def _split(z, spec):
    """Split a state z of shape (..., 2d) into its parts X and W, each of shape (..., d)."""
    z = np.asarray(z, dtype=np.float64)
    d = spec.dimension
    require(z.shape[-1] == 2 * d, "rmsprop_dynamics:model:WrongStateLength",
            f"state length {z.shape[-1]} != 2d = {2 * d}")
    return z[..., :d], z[..., d:]


def _denominator(w_new, h, spec):
    """Return the denominator of the X update, W' + eps/h or sqrt(W' W' + eps/h^2), from the new memory W'.

    Which of the two is used is set by ``spec.placement``; the second is +inf at h = 0.
    """
    if spec.placement == "outside":
        return w_new + spec.epsilon / h
    if h == 0:
        return np.full_like(w_new, np.inf)
    return np.sqrt(w_new * w_new + spec.epsilon / (h * h))


def rmsprop_step(z, h, spec):
    """Apply one step of G to the state z and return G(z), with the same shape as z.

    h is the learning rate and ``spec`` an ``RMSPropMapSpec``. The formulas are those at the top of
    this module; h = 0 is allowed only for the regularizer inside the root.
    """
    h = _check_rate(h, spec)
    x, w = _split(z, spec)
    g = matvec(spec.a, x)
    w_new = np.sqrt(spec.beta * w * w + spec.q * g * g)
    den = _denominator(w_new, h, spec)
    return np.concatenate((x - g / den, w_new), axis=-1)


def rmsprop_return(z, h, spec):
    """Return P(z) = G(G(z)), two steps of the map, with the same shape as z."""
    return rmsprop_step(rmsprop_step(z, h, spec), h, spec)


def rmsprop_iterate(z, h, spec, steps):
    """Return the state after ``steps`` steps of G from z (a copy of z when steps = 0)."""
    require(int(steps) >= 0, "rmsprop_dynamics:model:BadSteps", f"steps={steps}")
    _check_rate(h, spec)
    z = np.array(z, dtype=np.float64, copy=True)
    for _ in range(int(steps)):
        z = rmsprop_step(z, h, spec)
    return z


def rmsprop_jacobian(z, h, spec):
    """Return the Jacobian DG(z) for the regularizer outside the root, shape (2d, 2d) or (m, 2d, 2d).

    Rows are outputs (X', W'), columns inputs. With b_i = (q g_i)/W'_i, c_i = (beta W_i)/W'_i
    and den = W' + eps/h, in the operation order of ``kernels.trajectories``,
        dX'_i/dX_j = delta_ij - (1/den_i - (g_i b_i)/(den_i den_i)) A_ij,   dW'_i/dX_j = b_i A_ij,
        dX'_i/dW_i = (g_i c_i)/(den_i den_i),                                dW'_i/dW_i = c_i.
    Every W'_i must be positive.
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
    """Return the Jacobian of one return, DP(z) = DG(G(z)) DG(z), formed with ``np.matmul``.

    Shapes are those of ``rmsprop_jacobian``. Every module obtains DP from this function, so that
    the product is always formed in the same way.
    """
    first = rmsprop_jacobian(z, h, spec)
    second = rmsprop_jacobian(rmsprop_step(z, h, spec), h, spec)
    return second @ first


def rmsprop_parameter_derivative_h(z, h, spec):
    """Return dG/dh at a fixed state z, with the shape of z, for the regularizer outside the root.

    Only X' depends on h: dX'/dh = -g eps/(h^2 den^2) with den = W' + eps/h, and dW'/dh = 0.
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
    """Apply one RMSProp step in the original coordinates, (x, v) -> (x', v'), and return the pair.

        g = A x,   v' = (beta v) + (q g) g,   x' = x - (h g)/(sqrt(v') + eps),   q = one_minus_beta.

    x and v have shape (..., d); in normalized coordinates x = h X and v = h^2 W^2. The defaults
    are the values of Figures 13 and 14. Changing beta requires a matching one_minus_beta.
    """
    require(abs(one_minus_beta - (1.0 - beta)) <= 1e-12, "rmsprop_dynamics:model:BadOneMinusBeta",
            f"one_minus_beta={one_minus_beta!r} must be a binary64 value of 1-beta (beta={beta!r})")
    g = matvec(np.asarray(a, dtype=np.float64), x)
    v_new = beta * v + one_minus_beta * g * g
    return x - h * g / (np.sqrt(v_new) + epsilon), v_new
