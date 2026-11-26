"""Newton-Krylov correction of an invariant-torus component at fixed h.

Equations
---------
Unknowns: the grid values K (n1, n2, 6) and the rotation vector
Omega = (Omega_1, Omega_2) (radians per P return). With a fixed reference
field K_ref (the initial guess) the residual is

    R(K, Omega) = [ P(K) - S_Omega K ,  g (K - K_ref) ]       (n1 n2 6 + 2 rows)

where P = G o G acts node by node, S_Omega K(theta) = K(theta + Omega) is the
spectral shift, and the two gauge rows are

    g = [ D_1 K_ref / |D_1 K_ref|^2 ;  D_2 K_ref / |D_2 K_ref|^2 ]  (flattened),

which remove the two-parameter family of phase translations theta -> theta + c.

Newton step: solve  J [dK; dOmega] = -R  with the Jacobian action

    J [dK; dOmega] = [ DP(K) dK - S_Omega dK + B dOmega ,  g dK ],
    B = [ -S_Omega D_1 K , -S_Omega D_2 K ]

by restarted GMRES (scipy.sparse.linalg.gmres) with the approximate inverse
M ~ J^{-1} passed as its ``M`` argument:

* A0 = block-diagonal( mean over theta2 of DP(K(theta1_i, .)) ) - S_Omega
  is inverted exactly: an FFT along theta2 reduces it to one dense
  (6 n1) x (6 n1) complex system per theta2 mode k,
      ( mean_i DP  -  exp(i k Omega_2) kron(C(Omega_1), I_6) ) x_k = r_k,
  where C(Omega_1) is the real circulant of the theta1 spectral shift; these
  systems are LU-factored once (``real`` mode: only k = 0..n2//2, using the
  conjugate symmetry of real data, legacy fast_krylov.RealOperator;
  ``complex`` mode: all n2 modes, legacy krylov.Operator);
* the two Omega columns and gauge rows are eliminated with the 2x2 Schur
  complement g A0^{-1} B.

The factors are computed at the first Newton iteration and reused afterwards
(legacy ``reuse=pre``). Each step is damped by the first factor in
``damping`` for which all memories stay positive and the max-norm residual
decreases.

Inputs / outputs: see ``correct_torus``.

Conventions
-----------
State order X1..W3; code F == paper G; P = G o G; Omega in radians per P
return; product grid (2 pi i/n1, 2 pi j/n2); FFT mode order.

Arithmetic
----------
binary64 throughout. The map is ``model.maps.rmsprop_return`` (explicit
left-to-right sums, no BLAS in A X) and DP is
``model.maps.rmsprop_return_jacobian`` (6x6 product by np.matmul), both via
``tori.invariance``. FFTs, LU factorizations and GMRES use NumPy/SciPy
(LAPACK/BLAS), whose last bits are platform dependent. Matrix products that
can raise spurious Accelerate flags run inside ``numerics.fp_flags_silenced``
and are checked with ``numerics.require_finite``.

Not claimed
-----------
A converged Newton iterate is a floating-point solution of the collocation
equations. No existence, uniqueness, smoothness or normal hyperbolicity of
an invariant torus is established; the residual is not an enclosure.

Legacy source
-------------
RMSProp-Dynamics/investigations/torus_downward_2026-09-05/code/krylov.py
(Operator, correct_krylov), torus.py (gauge, residual) and
torus_upward_2026-09-05/code/fast_krylov.py (RealOperator). The map is now
passed explicitly as an RMSPropMapSpec instead of the legacy module global.
"""

import time
from dataclasses import dataclass

import numpy as np
from scipy.linalg import lu_factor, lu_solve, solve
from scipy.sparse.linalg import LinearOperator, gmres

from ..errors import require
from ..numerics import fp_flags_silenced, require_finite
from ..results import History, ResultBase, freeze
from . import fourier2
from .invariance import invariance_defect, torus_return_jacobians, validate_torus


def _product(a, b, what):
    """``a @ b`` inside ``numerics.fp_flags_silenced`` followed by ``require_finite``."""
    with fp_flags_silenced():
        out = a @ b
    return require_finite(out, "rmsprop_dynamics:tori:NonFinite", f"non-finite {what}")


def torus_gauge(K_ref):
    """Phase-gauge rows of a reference torus field.

    Inputs
    ------
    K_ref : (n1, n2, 6) reference field (the initial guess)

    Outputs
    -------
    (2, n1 n2 6) array g = [D_1 K_ref/|D_1 K_ref|^2 ; D_2 K_ref/|D_2 K_ref|^2]
    (flattened derivatives). Legacy ``torus.gauge``.
    """
    a = fourier2.spectral_derivative(K_ref, 0).ravel()
    b = fourier2.spectral_derivative(K_ref, 1).ravel()
    return np.stack([a / _product(a, a, "gauge norm"), b / _product(b, b, "gauge norm")])


def torus_residual(K, omega, h, spec, K_ref, gauge):
    """Residual vector of the torus invariance equation with the two gauge rows.

    Inputs
    ------
    K, omega : (n1, n2, 6) field and (2,) rotation vector (radians per P return)
    h, spec  : learning rate and RMSPropMapSpec
    K_ref    : (n1, n2, 6) reference field of the gauge
    gauge    : (2, n1 n2 6) rows from ``torus_gauge``

    Outputs
    -------
    (n1 n2 6 + 2,) array [ (P(K) - S_Omega K).ravel(), g (K - K_ref) ].
    Legacy ``torus.residual``.
    """
    return np.r_[invariance_defect(K, omega, h, spec).ravel(),
                 _product(gauge, (K - K_ref).ravel(), "gauge residual")]


class TorusNewtonOperator:
    """Jacobian action and block-Fourier preconditioner at one Newton iterate.

    Inputs
    ------
    K, omega, h, spec : current iterate and map
    gauge             : (2, m) gauge rows
    modes             : 'real' (store n2//2+1 factors) or 'complex' (all n2)
    reuse             : a previous TorusNewtonOperator whose LU factors are reused

    Attributes
    ----------
    jacobians (n1, n2, 6, 6) DP at the nodes; omega_columns (n1, n2, 6, 2);
    factors (list of LU factors); aib (m, 2) = A0^{-1} B; schur (2, 2).
    """

    def __init__(self, K, omega, h, spec, gauge, modes="real", reuse=None):
        require(modes in ("real", "complex"), "rmsprop_dynamics:tori:BadModes", f"modes={modes!r}")
        self.K, self.omega, self.gauge, self.modes = K, omega, gauge, modes
        self.m = K.size
        self.n1, self.n2 = K.shape[:2]
        self.jacobians = torus_return_jacobians(K, h, spec).reshape(self.n1, self.n2, 6, 6)
        self.omega_columns = np.stack([-fourier2.spectral_shift(fourier2.spectral_derivative(K, a), omega)
                                       for a in (0, 1)], axis=-1)
        if reuse is None:
            mean = self.jacobians.mean(axis=1)
            base = np.zeros((6 * self.n1, 6 * self.n1), complex)
            for i in range(self.n1):
                base[6 * i:6 * i + 6, 6 * i:6 * i + 6] = mean[i]
            shift = np.kron(fourier2.shift_circulant(self.n1, omega[0]), np.eye(6))
            wavenumbers = (range(self.n2 // 2 + 1) if modes == "real"
                           else np.fft.fftfreq(self.n2, 1 / self.n2))
            self.factors = [lu_factor(base - np.exp(1j * k * omega[1]) * shift, check_finite=False)
                            for k in wavenumbers]
        else:
            require(reuse.modes == modes and (reuse.n1, reuse.n2) == (self.n1, self.n2),
                    "rmsprop_dynamics:tori:BadReuse", "reused factors must have the same grid and mode set")
            self.factors = reuse.factors
        self.aib = self.apply_block_inverse(self.omega_columns).reshape(self.m, 2)
        self.schur = _product(gauge, self.aib, "Schur complement")

    def apply_block_inverse(self, r):
        """A0^{-1} r for r of shape (n1, n2, 6[, nrhs]) (real input)."""
        if self.modes == "real":
            require(not np.iscomplexobj(r), "rmsprop_dynamics:tori:ComplexInput",
                    "the real Fourier preconditioner requires real input")
            rhat = np.fft.rfft(r, axis=1)
        else:
            rhat = np.fft.fft(r, axis=1)
        x = np.empty_like(rhat)
        for k, factor in enumerate(self.factors):
            shape = rhat[:, k].shape
            x[:, k] = lu_solve(factor, rhat[:, k].reshape(6 * self.n1, -1), check_finite=False).reshape(shape)
        if self.modes == "real":
            return np.fft.irfft(x, n=self.n2, axis=1)
        return np.fft.ifft(x, axis=1).real

    def matvec(self, v):
        """Jacobian action J [dK; dOmega] (module docstring)."""
        dk = v[:self.m].reshape(self.K.shape)
        dw = v[self.m:]
        out = (np.einsum("abij,abj->abi", self.jacobians, dk) - fourier2.spectral_shift(dk, self.omega)
               + _product(self.omega_columns, dw, "Omega columns"))
        return np.r_[out.ravel(), _product(self.gauge, dk.ravel(), "gauge action")]

    def precondition(self, v):
        """Approximate inverse: A0^{-1} with the 2x2 Schur elimination of (Omega, gauge)."""
        x = self.apply_block_inverse(v[:self.m].reshape(self.K.shape)).ravel()
        dw = solve(self.schur, _product(self.gauge, x, "gauge action") - v[self.m:], check_finite=False)
        return np.r_[x - _product(self.aib, dw, "Schur correction"), dw]


@dataclass(frozen=True)
class TorusCorrectionOptions:
    """Options of ``correct_torus`` (defaults = legacy krylov.correct_krylov + fast_krylov).

    Fields
    ------
    max_iterations  Newton iterations (15)
    tolerance       stop when the max-norm residual is below this (1e-11; the
                    common-h legacy solve common_parameter.py used 1e-12)
    min_steps       Newton steps taken even when the initial residual is already
                    below ``tolerance`` (0 = legacy behaviour). A forced step is
                    accepted with the first damping factor whose residual stays
                    at or below max(tolerance, current residual).
    gmres_rtol, gmres_atol, gmres_restart, gmres_maxiter
                    scipy GMRES settings (1e-6, 1e-13, 100, 10)
    damping         line-search factors (1, 1/2, ..., 1/256)
    modes           'real' (fast_krylov.RealOperator, default) or 'complex'
                    (krylov.Operator) Fourier preconditioner
    reuse_factors   reuse the first iteration's LU factors (True, legacy)
    """

    max_iterations: int = 15
    tolerance: float = 1e-11
    min_steps: int = 0
    gmres_rtol: float = 1e-6
    gmres_atol: float = 1e-13
    gmres_restart: int = 100
    gmres_maxiter: int = 10
    damping: tuple = (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125, 0.00390625)
    modes: str = "real"
    reuse_factors: bool = True

    def __post_init__(self):
        require(self.max_iterations >= 1, "rmsprop_dynamics:tori:BadIterations", f"max_iterations={self.max_iterations}")
        require(self.tolerance > 0, "rmsprop_dynamics:tori:BadTolerance", f"tolerance={self.tolerance}")
        require(0 <= self.min_steps < self.max_iterations, "rmsprop_dynamics:tori:BadMinSteps",
                f"min_steps={self.min_steps} must be < max_iterations")
        require(self.gmres_rtol > 0 and self.gmres_atol >= 0 and self.gmres_restart >= 1 and self.gmres_maxiter >= 1,
                "rmsprop_dynamics:tori:BadGmres", "invalid GMRES settings")
        require(len(self.damping) >= 1 and all(0 < f <= 1 for f in self.damping),
                "rmsprop_dynamics:tori:BadDamping", f"damping={self.damping}")
        require(self.modes in ("real", "complex"), "rmsprop_dynamics:tori:BadModes", f"modes={self.modes!r}")


@dataclass(frozen=True)
class TorusCorrectionResult(ResultBase):
    """Output of ``correct_torus`` (schema 'rmsprop-torus-correction-v1').

    Fields (besides ResultBase: converged, residual = final max-norm residual,
    history = per-iteration residual / linear / step records)
    ------
    k                  (n1, n2, 6) corrected field (read-only)
    omega              (2,) corrected rotation vector, radians per P return
    h                  learning rate of the solve
    initial_residual   max-norm residual of the initial guess
    iterations         tuple of dicts, one per Newton iteration, with keys
                       iteration, residual, Omega, and after a step
                       linear_info, linear_iters, linear_relative, seconds,
                       correction, damping (or failure)
    max_change_k       max |K - K_initial|
    change_omega       Omega - Omega_initial
    failure            '' or the reason the corrector stopped
    """

    k: np.ndarray = None
    omega: np.ndarray = None
    h: float = 0.0
    initial_residual: float = 0.0
    iterations: tuple = ()
    max_change_k: float = 0.0
    change_omega: np.ndarray = None
    failure: str = ""


def correct_torus(K, omega, h, spec, options=TorusCorrectionOptions()):
    """Newton-Krylov correction of a torus component at fixed h.

    Inputs
    ------
    K       : (n1, n2, 6) initial field (for example an A_old torus used only
              as an initial guess)
    omega   : (2,) initial rotation vector (radians per P return)
    h       : learning rate held fixed during the solve
    spec    : RMSPropMapSpec of the map (A_sym for the paper), d = 3, eps outside
    options : TorusCorrectionOptions

    Outputs
    -------
    TorusCorrectionResult. ``converged`` is True when the max-norm residual is
    below ``options.tolerance`` after at least ``options.min_steps`` steps.
    The corrector never raises on non-convergence; it records the failure.

    Equations, conventions, arithmetic, not claimed: module docstring.
    Legacy source: krylov.correct_krylov with fast_krylov.RealOperator.
    """
    K0, omega0 = validate_torus(K, omega, h, spec)
    K = K0.copy()
    w = omega0.copy()
    gauge = torus_gauge(K0)
    rows, history, previous = [], History(), None
    failure = ""
    converged = False
    initial = None
    err = None
    for it in range(options.max_iterations):
        r = torus_residual(K, w, h, spec, K0, gauge)
        err = float(np.max(np.abs(r)))
        initial = err if initial is None else initial
        row = dict(iteration=it, residual=err, Omega=w.tolist())
        rows.append(row)
        history = history.append(it, "residual", err)
        forced = it < options.min_steps
        if err < options.tolerance and not forced:
            converged = True
            break
        op = TorusNewtonOperator(K, w, h, spec, gauge, options.modes,
                                 previous if options.reuse_factors else None)
        previous = op
        n = K.size + 2
        counts = []
        started = time.time()
        with fp_flags_silenced():
            dx, info = gmres(LinearOperator((n, n), matvec=op.matvec, dtype=float), -r,
                             M=LinearOperator((n, n), matvec=op.precondition, dtype=float),
                             rtol=options.gmres_rtol, atol=options.gmres_atol, restart=options.gmres_restart,
                             maxiter=options.gmres_maxiter, callback=lambda e: counts.append(float(e)),
                             callback_type="pr_norm")
        require_finite(dx, "rmsprop_dynamics:tori:NonFinite", "GMRES returned a non-finite step")
        with fp_flags_silenced():
            relative = float(np.linalg.norm(op.matvec(dx) + r) / np.linalg.norm(r))
        row.update(linear_info=int(info), linear_iters=len(counts), linear_relative=relative,
                   seconds=time.time() - started)
        history = history.append(it, "linear_relative", row["linear_relative"], f"gmres info={info}")
        dk = dx[:-2].reshape(K.shape)
        dw = dx[-2:]
        row["correction"] = float(np.max(np.abs(dk)))
        threshold = max(options.tolerance, err) if forced and err < options.tolerance else None
        accepted = False
        for factor in options.damping:
            trial = K + factor * dk
            if np.min(trial[:, :, 3:]) <= 0:
                continue
            new = float(np.max(np.abs(torus_residual(trial, w + factor * dw, h, spec, K0, gauge))))
            if (new <= threshold) if threshold is not None else (new < err):
                K = trial
                w = w + factor * dw
                row["damping"] = factor
                row["forced"] = bool(threshold is not None)
                history = history.append(it, "damping", factor)
                accepted = True
                break
        if not accepted:
            row["failure"] = "line_search"
            failure = "line_search"
            break
    else:
        r = torus_residual(K, w, h, spec, K0, gauge)
        err = float(np.max(np.abs(r)))
        rows.append(dict(iteration=options.max_iterations, residual=err, Omega=w.tolist()))
        history = history.append(options.max_iterations, "residual", err)
        converged = err < options.tolerance
        failure = "" if converged else "max_iterations"
    if failure == "line_search":
        # the iterate before the failed step is kept (legacy behaviour)
        err = rows[-1]["residual"]
        converged = False
    return TorusCorrectionResult(
        schema="rmsprop-torus-correction-v1", converged=converged, residual=err, history=history,
        k=freeze(K), omega=freeze(w), h=float(h), initial_residual=initial, iterations=tuple(rows),
        max_change_k=float(np.max(np.abs(K - K0))), change_omega=freeze(w - omega0), failure=failure)
