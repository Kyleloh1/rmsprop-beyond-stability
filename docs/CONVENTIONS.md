# Conventions

These conventions hold everywhere in the repository. Every function docstring restates the ones it relies on.

## The map

Normalized RMSProp with the regularizer outside the square root:

```
g   = A X                                     (A symmetric positive definite)
W'  = sqrt( beta W*W + (1-beta) g*g )         (componentwise)
X'  = X - g / (W' + eps/h)
```

- **Names.** The legacy code calls this one-step map `F`; the paper calls it `G`. The return map is `P = G o G`. Circles of `G` come in pairs `(K1, K2)` exchanged by `G`; each component is invariant under `P`.
- **Units.** Every exponent, rotation number and iteration count states whether it is per `G` step or per `P` return.
- **Variants.**
  - Epsilon inside (Fig. S5): `X' = X - g / sqrt(W'*W' + eps/h^2)`.
  - Original coordinates (Figs. 13–14): `x = h X`, `v = h^2 W^2`.
  - Autonomous Adam (Section 8): the state is `(X, M, W)`.

## Model

- **Matrix.** `A = A_sym = (A_old + A_old^T)/2` in exact rational arithmetic (`inputs/frozen/model/exact_model.json`, SHA-256 `1246b259...aa50`). Each entry is rounded once to binary64. Eigenvalues are 0.5, 0.8 and 1.18 up to about 1e-16.
- **Constants.** `beta = 0.98`, `eps = 1e-7`.
- **Separately specified matrices.** These are not A_sym:
  - the Euler-angle family (Fig. 9);
  - the d=2 matrix `A_2` (Fig. 11);
  - the d=4/5 block extensions (Fig. 12).
- **A_old.** A_old objects appear only as Newton initial guesses. Every plotted object is solved under A_sym.

## State order

- RMSProp: `(X1, X2, X3, W1, W2, W3)`.
- Adam: `(X1, X2, X3, M1, M2, M3, W1, W2, W3)`.
- States are row vectors inside arrays of shape `(..., 6)`.

## Fourier data

- **Grids.** Circle components are sampled on the endpoint-free grid `theta_j = 2 pi j / M`, `j = 0..M-1`, as `(M, 6)` arrays. Tori are sampled on `(n1, n2, 6)` product grids.
- **Coefficient order.**
  - Grid coefficients use NumPy FFT order (`np.fft.fftfreq`).
  - Centered coefficient arrays (the legacy MATLAB `Gamma` layout) run over modes `-N..N` with the zero mode in row `N`. Columns `0:6` are `K1` and `6:12` are `K2`.
- **Circle pair equations.**
  - `G(K1(theta)) = K2(theta + omega)` and `G(K2(theta)) = K1(theta + omega)`.
  - The return rotation number is `rho_P = omega/pi`.

## Arithmetic

- **Precision.** IEEE binary64 with round-to-nearest.
- **Summation.** Kernels sum `A X` left to right, `(a_i0 x_0 + a_i1 x_1) + a_i2 x_2`, without BLAS.
- **No FMA.** numba kernels use `fastmath=False`, and a test checks their assembly for fused multiply-add instructions.
- **Constants by bit pattern.** Constants whose binary64 value matters are pinned by bit pattern in `src/rmsprop_supp/constants.py`. For example, `1-0.98` and the literal `0.02` differ by 5 ulp, and different legacy programs used different ones. Each kernel states which it uses.

## Evidence

- **Label.** Every result is REPRODUCIBLE_FLOATING_POINT.
- **What is not claimed.** Nothing in this repository is an interval certificate. Residuals, Lyapunov exponents, normal rates and classifications are floating-point diagnostics. Chaos, invariant objects, bifurcations and attracting sets are neither proved nor validated here.

## Verification modes

Each workflow records checks in its `receipt.json`:

| Mode | Meaning |
|---|---|
| `config` | an option equals the value stated in the caption or text |
| `exact` | a deterministic, non-chaotic quantity (equality or a tight tolerance) |
| `bitwise` | the content hash equals that of the frozen legacy A_sym array |
| `tolerance` | `abs(value - reference) <= atol + rtol*abs(reference)` |
| `rounds_to` | the value, rounded to the printed digits, equals the number printed in the paper |
| `bound` | the value lies in a stated interval |
| `statistical` | a chaotic quantity, or one that depends on the legacy compiler flags, lies in an explicit band; the band comes from an independent source, never from the same run |
| `info` | recorded for the report, not judged |

Each check ends with one of four statuses:
- `pass`: the check holds.
- `fail`: a decisive check does not hold.
- `warn`: a non-decisive check does not hold. This happens in one of two cases:
  - another recorded check decides; for example, a bitwise comparison with an array produced by FMA-contracting legacy arithmetic, where a statistical check or a legacy-arithmetic-mode check decides;
  - the paper's wording disagrees with the computation, as listed in `docs/ISSUES_FOUND.md`.

  The check's note says which case applies.
- `info`: recorded only.

Checks made in an opt-in legacy-arithmetic mode (`fp_contract='legacy_clang'` and the like) are decisive.


## Zero-memory manuscript revision

For `reproduce.py paper`, the standard normalized RMSProp initial state is
`(0.3, 0.4, -0.3, 0, 0, 0)`. In the Adam ordering `(X, M, W)`, both
`M` and `W` start at zero. The dimension-four and dimension-five examples
also set every memory coordinate to zero. Workflows with their own
initial states, such as iteration on a computed invariant set or the
two-dimensional coexistence example, retain the protocol stated in
the manuscript. Non-paper workflow defaults reproduce the earlier
experiments.

The Figure SM16 reproduction uses the fused arithmetic of the manuscript
asset. At beta1 = 0.76 the stable trajectory has subnormal spatial and
momentum coordinates after burn-in. The measured rate is about -0.0404
with contraction and -0.13725 without it. The unfused replay agrees with
the spatial-momentum decay rate across all eight sampled stable momenta.
The Figure SM16 caption and the verification report flag the rounding-sensitive
sample. Its estimate remains negative and the point is shown in the regenerated figure.
