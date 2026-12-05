# Conventions

We follow these conventions everywhere in the repository, unless a docstring says otherwise.

## The map

On the loss $L(x)=\tfrac12 x^\top A x$ with $A$ symmetric positive definite, RMSProp with learning rate $h$, memory
decay $\beta$ and regularizer $\epsilon$ is

$$
v_{k+1}=\beta v_k+(1-\beta)(Ax_k)^{\odot 2},\qquad
x_{k+1}=x_k-h\,Ax_k\oslash\bigl(\sqrt[\odot]{v_{k+1}}+\epsilon\mathbf 1\bigr).
$$

We iterate it in the normalized variables $X=x/h$ and $W=\sqrt[\odot]{v}/h$, with the regularizer outside the square
root:

```
g   = A X                                     (A symmetric positive definite)
W'  = sqrt( beta W*W + (1-beta) g*g )         (componentwise)
X'  = X - g / (W' + eps/h)
```

- **Names.** We call this map `G`, as the paper does, and write `P = G o G` for the map over two steps
  and call one step of `P` a *return*. The circles of `G` come in pairs `(K1, K2)` that `G` maps to each other, so each
  circle of a pair is invariant under `P`.
- **Units.** Every exponent, rotation number and iteration count says whether it is per step of `G` or per return.
- **Variants.**
  - Regularizer inside the square root (Fig. SM8): `X' = X - g / sqrt(W'*W' + eps/h^2)`.
  - Original coordinates (Figs. 13–14): `x = h X`, `v = h^2 W^2`.
  - Autonomous Adam (Section 9): the state is `(X, M, W)`.

## Model

- **Matrix.** `A` is a symmetric 3x3 matrix with rational entries, given exactly in
  `inputs/saved/model/exact_model.json`. We round each entry once to double precision. The eigenvalues are 0.5, 0.8 and 1.18 up to
  about 1e-16.
- **Constants.** `beta = 0.98`, `eps = 1e-7`.
- **Other matrices.** These figures use their own matrices, not `A`:
  - the family of rotated Hessians (Fig. 9);
  - the two-dimensional matrix `A_2` (Fig. 11);
  - the four- and five-dimensional extensions (Fig. 12).
- **Saved circles and tori.** Most of those in `inputs/saved/` are starting guesses for Newton's method. Figure SM2
  plots four saved circles directly, after checking that `G` exchanges their components, and some rows of
  Table SM7 are checked from saved runs ([TABLE_SM7.md](TABLE_SM7.md)).

## State order

- RMSProp: `(X1, X2, X3, W1, W2, W3)`.
- Adam: `(X1, X2, X3, M1, M2, M3, W1, W2, W3)`.
- A state is a row of an array of shape `(..., 2d)` for RMSProp and `(..., 3d)` for Adam; `d = 3` except in
  Figures 11 and 12.

## Initial states

The RMSProp orbits start at `(0.3, 0.4, -0.3, 0, 0, 0)`, with the memory `W` at zero. For Adam, `M` and `W` both start
at zero, and in dimensions four and five every memory coordinate starts at zero. Scripts that start on a computed
invariant set, and the two-dimensional example of Fig. 11, use the initial states stated in the paper. Default options
of the library are those of the saved computations unless a docstring says otherwise.

## Fourier data

- **Grids.** We sample a circle at the `M` equally spaced angles `theta_j = 2 pi j / M`, `j = 0..M-1`, as an `(M, 6)`
  array. We sample a torus on an `(n1, n2, 6)` grid of angle pairs.
- **Coefficient order.**
  - Coefficients computed from a grid are in NumPy's FFT order (`np.fft.fftfreq`).
  - Centered coefficient arrays run over the modes `-N..N`, with the zero mode in row `N`. Columns `0:6` hold `K1` and
    columns `6:12` hold `K2`.
- **Equations of a circle pair.**
  - `G(K1(theta)) = K2(theta + omega)` and `G(K2(theta)) = K1(theta + omega)`.
  - The rotation number per return is `rho_P = omega/pi`.

## Arithmetic

- **Precision.** IEEE double precision (binary64) with rounding to nearest.
- **Summation order.** We sum `A X` from left to right, `(a_i0 x_0 + a_i1 x_1) + a_i2 x_2`, and do not call a
  linear-algebra library, whose summation order can vary.
- **No fused multiply-add.** A fused multiply-add computes `a*b + c` with a single rounding, so it can change the last
  digits of a result. Our compiled functions are built with `fastmath=False`, and tests check the machine code of the
  trajectory, sweep, survey and Adam kernels for fused multiply-add instructions.
- **Constants by bit pattern.** When the exact double-precision value of a constant matters, we fix its bits in
  `src/rmsprop_dynamics/constants.py`. For example, the double-precision values of `1-0.98` and `0.02` differ by five
  units in the last place, and different computations in the paper used different ones. Each function says which it
  uses.
- **Fused arithmetic.** Some arrays behind the paper's chaotic orbits were computed with fused multiply-adds.
  Optional modes such as `fp_contract='fma'` reproduce that arithmetic.

## Lyapunov exponents and saved runs

We find Lyapunov exponents with the standard QR method. Unless the paper says otherwise, an exponent is measured over
$10^7$ iterations of the map ($G$, $G_{\beta_1}$ for Adam, or $P$ for circles and tori) after discarding at least
100,000. Some scans in Table SM7 and Figure SM3 continue across hundreds of learning rates and take many hours. For
these the scripts read our saved results from `inputs/saved/` and compare them with the paper.
[TABLE_SM7.md](TABLE_SM7.md) says how each row of Table SM7 is checked, and
[`inputs/saved/PROVENANCE.md`](../inputs/saved/PROVENANCE.md) gives the source and checksum of each saved input.

## What the results are

Every result here is a floating-point computation that reproduces on the setup we tested. Nothing in this repository
is a computer-assisted proof. Residuals, Lyapunov exponents, normal rates and classes are floating-point estimates. We
do not prove chaos, invariant objects, bifurcations or attracting sets here.

## Kinds of check

Each script compares its results with the paper and lists the comparisons in its `receipt.json`.

| Kind | Meaning |
|---|---|
| `config` | an option equals the value stated in the caption or the text |
| `exact` | a quantity that does not depend sensitively on rounding equals its reference, exactly or to a tight tolerance |
| `bitwise` | a computed array equals our saved array exactly; we compare their SHA-256 checksums |
| `tolerance` | `abs(value - reference) <= atol + rtol*abs(reference)` |
| `rounds_to` | the value, rounded to the printed digits, equals the number printed in the paper |
| `bound` | the value lies in a stated interval |
| `statistical` | a quantity that is chaotic, or that depends on whether multiply-adds are fused, lies in a stated band; the band comes from an independent computation, never from the same run |
| `info` | recorded for the report and not judged |

Some comparisons require a computed array to match ours bit for bit. In particular, on a system other than a Mac
with Apple silicon, the math library can change the last digits of a computation. This may affect certain results,
including but not limited to those of algorithms with sensitive tolerances such as Newton's method.

Some checks decide whether a result agrees with the paper, and others do not. Each check ends with one of four
statuses:
- `pass`: the check holds.
- `fail`: a check that decides does not hold.
- `warn`: a check that does not decide does not hold. This happens in two cases:
  - another check decides. For example, an exact comparison with an array that was computed with fused multiply-adds
    is decided by a `statistical` check, or by a check in the matching arithmetic mode;
  - the wording of the paper disagrees with the computation.

  The note of the check says which case applies.
- `info`: recorded only.

Checks made in one of the optional arithmetic modes above decide.

## Figure SM17

Figure SM17 uses fused multiply-adds, as the computation behind the printed figure did. At beta1 = 0.76 the orbit
converges, and after the discarded iterations its `X` and `M` coordinates are subnormal numbers, smaller than about
1e-308. There the leading exponent per step of `G_beta1` is about -0.0202 with fused multiply-adds and -0.1372 without
them. Without them, the exponent agrees with the rate at which `X` and `M` decay, at all eight sampled values of beta1
where the orbit converges. The caption of Figure SM17 says that this value depends on the rounding. Both
estimates are negative, and the point is shown in the regenerated figure.
