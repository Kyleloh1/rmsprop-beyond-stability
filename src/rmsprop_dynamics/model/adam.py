"""Autonomous Adam map G_{beta1} with the exact A_sym gradient (Section 9).

This is the single NumPy implementation of the scaled autonomous Adam map used
by the Adam circle solver (``rmsprop_dynamics.circles.adam_circle``). The numba
kernels in ``rmsprop_dynamics.kernels.adam`` re-implement the same formulas in
scalar form; tests check that the one-step values agree bit for bit.

Equations (main.tex Section 9, scaled variables X = x/h, M = m/h, W = sqrt(v)/h)
-----------------------------------------------------------------------------
    g   = A X                                       (explicit left-to-right sums)
    M'  = (beta1 M) + ((1-beta1) g)
    W'  = sqrt( ((beta2 W) W) + ((q2 g) g) )       componentwise, q2 = 1-beta2
    den = W' + eps/h
    X'  = X - M'/den
    G_{beta1}(X, M, W) = (X', M', W')

At beta1 = 0 the momentum update is M' = A X and eliminating M gives the
normalized RMSProp map G with beta = beta2 (``model.maps``).

Jacobian DG (rows = outputs (X', M', W'), columns = inputs (X, M, W))
--------------------------------------------------------------------
    b_i   = (q2 g_i)/W'_i          c_i = (beta2 W_i)/W'_i
    r_i   = M'_i/(den_i den_i)
    dX'_i/dX_j = (delta_ij - (1/den_i)((1-beta1) A_ij)) + r_i (b_i A_ij)
    dX'_i/dM_i = -(1/den_i) beta1
    dX'_i/dW_i = r_i c_i
    dM'_i/dX_j = (1-beta1) A_ij         dM'_i/dM_i = beta1
    dW'_i/dX_j = b_i A_ij               dW'_i/dW_i = c_i

Parameter derivative (the dG/dbeta1 column used by pseudo-arclength continuation)
-------------------------------------------------------------------------------
    dM'/dbeta1 = M - g,   dX'/dbeta1 = -(M - g)/den,   dW'/dbeta1 = 0

Return map P = G o G:  DP = DG(G(z)) DG(z),  dP/dbeta1 = DG(G(z)) dG/dbeta1(z) + dG/dbeta1(G(z)).

Conventions
-----------
* State order (X1, X2, X3, M1, M2, M3, W1, W2, W3); inputs may be one state
  (9,) or a batch (m, 9); outputs match.
* The code name F (legacy) equals the paper's G_{beta1}; P = G o G.
* Exponents, rotations and iteration counts in callers state whether they are
  per G step or per P return.

Arithmetic
----------
binary64; the operation order above is that of asym_adam_atlas.cpp ``step``
and continue_adam_circles.py ``adam_map``; A X is summed left to right
(``maps.matvec``), never through BLAS. 1-beta1 is evaluated at run time and
1-beta2 defaults to the run-time value 1.0-0.98 (both legacy programs).

Not claimed
-----------
Floating-point evaluation only; no interval enclosure.

Legacy source
-------------
remaining-experiments/adam/numerical/scripts/continue_adam_circles.py
(adam_map, adam_map_jacobian, return_map_with_derivatives) and
investigations/symmetric_routes_to_chaos_2026-09-27/code/asym_adam_atlas.cpp
(step). The legacy continuation script used the Euler-angle matrix A_old; here
the matrix is always passed explicitly (A_sym for every paper figure).
"""

from dataclasses import dataclass

import numpy as np

from ..constants import BETA, EPSILON, ONE_MINUS_BETA_LITERAL, ONE_MINUS_BETA_RUNTIME
from ..errors import require
from .maps import matvec

ADAM_MAP_CONVENTION = (
    "G_beta1(X,M,W): g=A X, M'=beta1 M+(1-beta1) g, W'=sqrt(beta2 W*W+(1-beta2) g*g), "
    "X'=X-M'/(W'+eps/h); code name F == paper name G_beta1; P = G o G")


@dataclass(frozen=True)
class AdamMapSpec:
    """Fixed parameters of the autonomous Adam map (h and beta1 are passed per call).

    Fields
    ------
    a                (3,3) float64 symmetric positive-definite Hessian
    beta2            second-moment decay (0.98)
    one_minus_beta2  binary64 value used for 1-beta2 (default: 1.0-0.98 at run
                     time, 0x1.47ae147ae1480p-6, as in both legacy programs)
    epsilon          regularizer (1e-7)
    label            human-readable name recorded in receipts
    """

    a: np.ndarray
    beta2: float = BETA
    one_minus_beta2: float = ONE_MINUS_BETA_RUNTIME
    epsilon: float = EPSILON
    label: str = "A_sym autonomous Adam"

    def __post_init__(self):
        a = np.array(self.a, dtype=np.float64, copy=True)
        require(a.shape == (3, 3), "rmsprop_dynamics:adam:WrongShape", f"A must be 3x3, got {a.shape}")
        require(np.all(np.isfinite(a)) and np.array_equal(a, a.T), "rmsprop_dynamics:adam:BadMatrix",
                "A must be finite and symmetric")
        require(0.0 <= self.beta2 < 1.0, "rmsprop_dynamics:adam:BadBeta2", f"beta2={self.beta2}")
        require(self.one_minus_beta2 > 0, "rmsprop_dynamics:adam:BadBeta2", f"1-beta2={self.one_minus_beta2}")
        require(self.epsilon > 0, "rmsprop_dynamics:adam:BadEpsilon", f"epsilon={self.epsilon}")
        a.setflags(write=False)
        object.__setattr__(self, "a", a)

    def describe(self):
        """JSON-friendly record of every parameter, with hex bit patterns."""
        return dict(label=self.label, map=ADAM_MAP_CONVENTION,
                    a_hex=[[float(v).hex() for v in row] for row in self.a],
                    beta2_hex=float(self.beta2).hex(), one_minus_beta2_hex=float(self.one_minus_beta2).hex(),
                    epsilon_hex=float(self.epsilon).hex(),
                    one_minus_beta1="1.0-beta1 evaluated at run time")


def adam_sym_spec(model, one_minus_beta2="runtime"):
    """The ``AdamMapSpec`` of A_sym (beta2 = 0.98, eps = 1e-7).

    Inputs
    ------
    model           : ExactModelSpec from ``model.spec.load_exact_model``
    one_minus_beta2 : 'runtime' (1.0-0.98 = 0x1.47ae147ae1480p-6, the value of both
                      legacy Adam programs; default) or 'literal' (the literal 0.02)

    Outputs
    -------
    AdamMapSpec with a = A_sym, beta2, one_minus_beta2 and epsilon of the model.
    """
    require(one_minus_beta2 in ("runtime", "literal"), "rmsprop_dynamics:adam:BadOneMinusBeta",
            f"one_minus_beta2={one_minus_beta2!r}")
    q2 = 1.0 - model.beta if one_minus_beta2 == "runtime" else ONE_MINUS_BETA_LITERAL
    return AdamMapSpec(a=model.a, beta2=model.beta, one_minus_beta2=q2, epsilon=model.epsilon,
                       label=f"A_sym autonomous Adam ({one_minus_beta2} 1-beta2, epsilon outside)")


def _split(z):
    z = np.asarray(z, dtype=np.float64)
    require(z.shape[-1] == 9, "rmsprop_dynamics:adam:WrongStateLength", f"state length {z.shape[-1]} != 9")
    return z[..., 0:3], z[..., 3:6], z[..., 6:9]


def _check(h, beta1, spec):
    require(isinstance(spec, AdamMapSpec), "rmsprop_dynamics:adam:BadSpec", "spec must be an AdamMapSpec")
    require(h > 0, "rmsprop_dynamics:adam:BadRate", f"h={h}")
    # Pseudo-arclength trial points may probe slightly below beta1 = 0 (legacy bound -0.02).
    require(-1.0 < beta1 < 1.0, "rmsprop_dynamics:adam:BadBeta1", f"beta1={beta1}")


def adam_step(z, h, beta1, spec):
    """One step of the autonomous Adam map G_{beta1}.

    Inputs
    ------
    z     : (9,) or (m, 9) float64 states (X1..X3, M1..M3, W1..W3)
    h     : float > 0, learning rate
    beta1 : float, momentum parameter (continuation may probe slightly below 0)
    spec  : AdamMapSpec

    Outputs
    -------
    Array shaped like ``z`` holding G_{beta1}(z) (module docstring equations).
    """
    _check(h, beta1, spec)
    x, m, w = _split(z)
    g = matvec(spec.a, x)
    m_new = beta1 * m + (1.0 - beta1) * g
    w_new = np.sqrt(spec.beta2 * w * w + spec.one_minus_beta2 * g * g)
    x_new = x - m_new / (w_new + spec.epsilon / h)
    return np.concatenate((x_new, m_new, w_new), axis=-1)


def adam_return(z, h, beta1, spec):
    """Return map P = G_{beta1} o G_{beta1}.

    Inputs
    ------
    z, h, beta1, spec : as in ``adam_step``

    Outputs
    -------
    Array shaped like ``z`` holding P(z).
    """
    return adam_step(adam_step(z, h, beta1, spec), h, beta1, spec)


def adam_iterate(z, h, beta1, spec, steps):
    """Apply G_{beta1} ``steps`` times to a state or a batch.

    Inputs
    ------
    z, h, beta1, spec : as in ``adam_step``
    steps             : int >= 0

    Outputs
    -------
    Array shaped like ``z`` holding G^steps(z).
    """
    require(int(steps) >= 0, "rmsprop_dynamics:adam:BadSteps", f"steps={steps}")
    z = np.array(z, dtype=np.float64, copy=True)
    for _ in range(int(steps)):
        z = adam_step(z, h, beta1, spec)
    return z


def adam_jacobian(z, h, beta1, spec):
    """Jacobian DG_{beta1}(z) and the parameter column dG/dbeta1.

    Inputs
    ------
    z, h, beta1, spec : as in ``adam_step``; every W'_i must be positive

    Outputs
    -------
    (jac, dbeta1) with jac of shape (9,9) or (m,9,9) (rows = outputs, columns =
    inputs, module docstring formulas and operation order) and dbeta1 shaped
    like ``z``.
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
    """P(z), DP(z) and dP/dbeta1 for a batch of states.

    Inputs
    ------
    z : (m, 9) float64 states; h, beta1, spec as in ``adam_step``

    Outputs
    -------
    (image (m,9), jac (m,9,9), dbeta1 (m,9)) with
    jac = DG(G(z)) DG(z) and dbeta1 = DG(G(z)) dG/dbeta1(z) + dG/dbeta1(G(z)).

    Legacy source
    -------------
    continue_adam_circles.py return_map_with_derivatives (per-point loop there).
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
    """Momentum at which h equals the linear stability boundary of the origin.

    Equations
    ---------
    The linear stability boundary of the origin for epsilon-outside Adam
    without bias correction (derived in supplement Section SM9.6 for
    0 <= beta1 < 1; the dashed curve of main.tex Figure 17) is

        h = 2 eps (1 + beta1) / ((1 - beta1) lambda_max).

    Bock and Weiss (Corollary III.5) prove local exponential convergence
    below this boundary for 0 < beta1 < 1.

    Solving for beta1 at fixed h gives

        beta1* = (h lambda_max - 2 eps) / (h lambda_max + 2 eps).

    Inputs
    ------
    h          : learning rate
    lambda_max : largest eigenvalue of A
    epsilon    : regularizer

    Outputs
    -------
    float beta1* (supplementary Fig. SM17 prints 0.72203 at h = 1.05e-6).
    """
    require(h > 0 and lambda_max > 0, "rmsprop_dynamics:adam:BadThreshold", "h and lambda_max must be positive")
    product = h * lambda_max
    return (product - 2.0 * epsilon) / (product + 2.0 * epsilon)


def origin_threshold_h(beta1, lambda_max, epsilon=EPSILON):
    """The linear stability boundary h(beta1) of the origin (Figure 17 dashed curve).

    Equations
    ---------
    h(beta1) = ((2 eps) (1 + beta1)) / ((1 - beta1) lambda_max), the operation
    order of the legacy plot ``2e-7*(1+beta1)/((1-beta1)*1.18)``.

    Inputs
    ------
    beta1      : scalar or array of momenta
    lambda_max : largest eigenvalue of A (the legacy plot used the literal 1.18)
    epsilon    : regularizer (1e-7)

    Outputs
    -------
    float64 array shaped like ``beta1``.
    """
    beta1 = np.asarray(beta1, dtype=np.float64)
    return 2.0 * epsilon * (1 + beta1) / ((1 - beta1) * lambda_max)
