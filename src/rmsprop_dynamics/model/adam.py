"""The autonomous Adam map G_{beta1} without bias correction, and its Jacobians (Section 9).

With X = x/h, M = m/h, W = sqrt(v)/h and c = eps/h, componentwise,

    g = A X,   M' = (beta1 M) + ((1 - beta1) g),   W' = sqrt((beta2 W) W + (q2 g) g),
    X' = X - M'/(W' + c),   q2 = 1 - beta2,

and G_{beta1}(X, M, W) = (X', M', W'). At beta1 = 0 eliminating M gives the RMSProp map
of ``model.maps`` with beta = beta2. P = G o G, and the code name F is the paper's G_{beta1}.

The state order is (X1, X2, X3, M1, M2, M3, W1, W2, W3); functions take one state (9,)
or a batch (m, 9). Binary64 in the operation order above, which is that of the paper's
Adam atlas and circle continuation; A X uses ``maps.matvec``. 1 - beta1 is evaluated at
run time, and 1 - beta2 defaults to the run-time value 1.0 - 0.98 used by both computations.
The numba kernels in ``rmsprop_dynamics.kernels.adam`` repeat these formulas; tests check
that one-step values agree bit for bit.
"""

from dataclasses import dataclass

import numpy as np

from ..constants import BETA, EPSILON, ONE_MINUS_BETA_LITERAL, ONE_MINUS_BETA_RUNTIME
from ..errors import require
from .maps import matvec

ADAM_MAP_CONVENTION = (
    "G_beta1(X,M,W): g=A X, M'=beta1 M+(1-beta1) g, W'=sqrt(beta2 W*W+(1-beta2) g*g), "
    "X'=X-M'/(W'+eps/h); P = G o G")


@dataclass(frozen=True)
class AdamMapSpec:
    """Parameters of the autonomous Adam map that stay fixed; h and beta1 are passed with each call."""

    a: np.ndarray  # (3,3) symmetric positive-definite Hessian
    beta2: float = BETA
    one_minus_beta2: float = ONE_MINUS_BETA_RUNTIME  # binary64 value used for 1-beta2; default 1.0-0.98 at run time
    epsilon: float = EPSILON
    label: str = "autonomous Adam"  # name recorded in receipts

    def __post_init__(self):
        """Check the parameters and replace ``a`` by a read-only float64 copy."""
        a = np.array(self.a, dtype=np.float64, copy=True)
        require(a.shape == (3, 3), "rmsprop_dynamics:adam:WrongShape", f"A must be 3x3, got {a.shape}")
        require(np.all(np.isfinite(a)) and np.array_equal(a, a.T), "rmsprop_dynamics:adam:BadMatrix",
                "A must be finite and symmetric")
        require(0.0 <= self.beta2 < 1.0, "rmsprop_dynamics:adam:BadBeta2", f"beta2={self.beta2}")
        require(self.one_minus_beta2 > 0 and abs(self.one_minus_beta2 - (1.0 - self.beta2)) <= 1e-12,
                "rmsprop_dynamics:adam:BadBeta2",
                f"one_minus_beta2={self.one_minus_beta2!r} must be a binary64 value of 1-beta2 (beta2={self.beta2!r})")
        require(self.epsilon > 0, "rmsprop_dynamics:adam:BadEpsilon", f"epsilon={self.epsilon}")
        a.setflags(write=False)
        object.__setattr__(self, "a", a)

    def describe(self):
        """Return a dict of all parameters for JSON receipts, with each float as a hex string."""
        return dict(label=self.label, map=ADAM_MAP_CONVENTION,
                    a_hex=[[float(v).hex() for v in row] for row in self.a],
                    beta2_hex=float(self.beta2).hex(), one_minus_beta2_hex=float(self.one_minus_beta2).hex(),
                    epsilon_hex=float(self.epsilon).hex(),
                    one_minus_beta1="1.0-beta1 evaluated at run time")


def adam_spec(model, one_minus_beta2="runtime"):
    """Return the ``AdamMapSpec`` of the paper's matrix A, with beta2 = 0.98 and eps = 1e-7.

    ``model`` is the ``ExactModelSpec`` of ``load_exact_model``. ``one_minus_beta2`` chooses the
    double-precision value of 1 - beta2: 'runtime' is 1.0-0.98 = 0x1.47ae147ae1480p-6, the value
    used for the paper's Adam arrays, and 'literal' is 0.02.
    """
    require(one_minus_beta2 in ("runtime", "literal"), "rmsprop_dynamics:adam:BadOneMinusBeta",
            f"one_minus_beta2={one_minus_beta2!r}")
    q2 = 1.0 - model.beta if one_minus_beta2 == "runtime" else ONE_MINUS_BETA_LITERAL
    return AdamMapSpec(a=model.a, beta2=model.beta, one_minus_beta2=q2, epsilon=model.epsilon,
                       label=f"autonomous Adam ({one_minus_beta2} 1-beta2, epsilon outside)")


def _split(z):
    """Split a state z of shape (..., 9) into X, M and W, each of shape (..., 3)."""
    z = np.asarray(z, dtype=np.float64)
    require(z.shape[-1] == 9, "rmsprop_dynamics:adam:WrongStateLength", f"state length {z.shape[-1]} != 9")
    return z[..., 0:3], z[..., 3:6], z[..., 6:9]


def _check(h, beta1, spec):
    """Check that ``spec`` is an ``AdamMapSpec``, h > 0 and -1 < beta1 < 1; raise ``RmspropError`` otherwise."""
    require(isinstance(spec, AdamMapSpec), "rmsprop_dynamics:adam:BadSpec", "spec must be an AdamMapSpec")
    require(h > 0, "rmsprop_dynamics:adam:BadRate", f"h={h}")
    # Pseudo-arclength trial points may probe slightly below beta1 = 0.
    require(-1.0 < beta1 < 1.0, "rmsprop_dynamics:adam:BadBeta1", f"beta1={beta1}")


def adam_step(z, h, beta1, spec):
    """Apply one step of G_{beta1} to the state z and return the image, with the same shape as z.

    h is the learning rate and beta1 the momentum parameter; beta1 may be slightly negative,
    because continuation in beta1 can evaluate trial points below 0.
    """
    _check(h, beta1, spec)
    x, m, w = _split(z)
    g = matvec(spec.a, x)
    m_new = beta1 * m + (1.0 - beta1) * g
    w_new = np.sqrt(spec.beta2 * w * w + spec.one_minus_beta2 * g * g)
    x_new = x - m_new / (w_new + spec.epsilon / h)
    return np.concatenate((x_new, m_new, w_new), axis=-1)


def adam_jacobian(z, h, beta1, spec):
    """Return the Jacobian DG_{beta1}(z) and the derivative dG/dbeta1 at z, as (jac, dbeta1).

    jac has shape (9,9) or (m,9,9), rows outputs (X', M', W') and columns inputs; dbeta1 has
    the shape of z. With den = W' + eps/h, b_i = (q2 g_i)/W'_i, c_i = (beta2 W_i)/W'_i and
    r_i = M'_i/(den_i den_i), in this operation order,
        dX'_i/dX_j = (delta_ij - (1/den_i)((1-beta1) A_ij)) + r_i (b_i A_ij),
        dX'_i/dM_i = -(1/den_i) beta1,   dX'_i/dW_i = r_i c_i,
        dM'_i/dX_j = (1-beta1) A_ij,     dM'_i/dM_i = beta1,
        dW'_i/dX_j = b_i A_ij,           dW'_i/dW_i = c_i,
        dM'/dbeta1 = M - g,   dX'/dbeta1 = -(M - g)/den,   dW'/dbeta1 = 0.
    Every W'_i must be positive.
    """
    _check(h, beta1, spec)
    x, m, w = _split(z)
    a = spec.a
    g = matvec(a, x)
    m_new = beta1 * m + (1.0 - beta1) * g
    w_new = np.sqrt(spec.beta2 * w * w + spec.one_minus_beta2 * g * g)
    require(np.all(w_new > 0), "rmsprop_dynamics:adam:ZeroMemory", "W' = 0: the Jacobian is undefined")
    den = w_new + spec.epsilon / h
    inv = 1.0 / den
    b = spec.one_minus_beta2 * g / w_new
    c = spec.beta2 * w / w_new
    r = m_new / (den * den)
    batch = x.shape[:-1]
    jac = np.zeros(batch + (9, 9))
    eye = np.eye(3)
    dpx = (1.0 - beta1) * a
    dwx = b[..., :, None] * a
    jac[..., 0:3, 0:3] = (eye - inv[..., :, None] * dpx) + r[..., :, None] * dwx
    idx = np.arange(3)
    jac[..., idx, 3 + idx] = -inv * beta1
    jac[..., idx, 6 + idx] = r * c
    jac[..., 3:6, 0:3] = dpx
    jac[..., 3 + idx, 3 + idx] = beta1
    jac[..., 6:9, 0:3] = dwx
    jac[..., 6 + idx, 6 + idx] = c
    dm = m - g
    dbeta1 = np.concatenate((-dm / den, dm, np.zeros_like(dm)), axis=-1)
    return jac, dbeta1


def adam_return_with_derivatives(z, h, beta1, spec):
    """Return P(z) = G(G(z)) with its Jacobian and its beta1 derivative, for states z of shape (m, 9).

    The result is (P(z), DP(z), dP/dbeta1) with shapes (m, 9), (m, 9, 9) and (m, 9), from
    DP = DG(G(z)) DG(z) and dP/dbeta1 = DG(G(z)) dG/dbeta1(z) + dG/dbeta1(G(z)).
    """
    z = np.atleast_2d(np.asarray(z, dtype=np.float64))
    j1, a1 = adam_jacobian(z, h, beta1, spec)
    z1 = adam_step(z, h, beta1, spec)
    j2, a2 = adam_jacobian(z1, h, beta1, spec)
    image = adam_step(z1, h, beta1, spec)
    jac = np.matmul(j2, j1)
    dbeta1 = np.einsum("mij,mj->mi", j2, a1) + a2
    return image, jac, dbeta1


def origin_threshold_beta1(h, lambda_max, epsilon=EPSILON):
    """Return the momentum beta1* for which h lies on the linear stability boundary of the origin.

    The boundary for Adam with the regularizer outside the root, derived in Section SM9.6 and
    drawn dashed in Figure 17, is h = 2 eps (1 + beta1)/((1 - beta1) lambda_max), where lambda_max
    is the largest eigenvalue of A. Solving for beta1 gives
    beta1* = (h lambda_max - 2 eps)/(h lambda_max + 2 eps). Bock and Weiss (Corollary III.5) prove
    local exponential convergence below the boundary for 0 < beta1 < 1.
    Figure SM17 prints 0.72203 at h = 1.05e-6.
    """
    require(h > 0 and lambda_max > 0, "rmsprop_dynamics:adam:BadThreshold", "h and lambda_max must be positive")
    product = h * lambda_max
    return (product - 2.0 * epsilon) / (product + 2.0 * epsilon)


def origin_threshold_h(beta1, lambda_max, epsilon=EPSILON):
    """Return the learning rate on the linear stability boundary of the origin, the dashed curve of Figure 17.

    ``beta1`` is a number or an array, and the result has its shape. Evaluated as
    ((2 eps)(1 + beta1))/((1 - beta1) lambda_max), the operation order of the figure, which uses
    lambda_max = 1.18.
    """
    beta1 = np.asarray(beta1, dtype=np.float64)
    return 2.0 * epsilon * (1 + beta1) / ((1 - beta1) * lambda_max)
