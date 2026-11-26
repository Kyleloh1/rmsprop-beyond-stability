# Figure 12: coupled d = 4, 5 extensions A_d(eta) (Section 8.3)

- **Paper:** `main.tex`, Section 8.3, label `fig:higher-dimensional-bifurcations`, asset `Parameter-Survey/d4_d5_bifurcations.pdf`. Section SM7 gives the matrices and initial states, and Table SM3 the leading FTLEs at `h = 1.06e-6`.
- **Run:** `python reproduce.py run d4_d5`.

## Manuscript protocol (`reproduce.py run`)

`PAPER_SWEEP` starts every trajectory with `W = 0` (both the original and the added memory coordinates), discards 100,000 iterates of `G` and measures the leading FTLE over the next 10^7 iterates. The cloud is the final 150 values of `X_1` of that run. The full manuscript run also repeats the 24-start ensemble at `h = 1.06e-6` with the same window and compares the sweep and ensemble arrays bit for bit with the saved 10^7-iteration arrays. It takes about 35 minutes. The sections below describe the non-paper (v1) defaults, with 55,000 discarded and 20,000 measured steps.

## Computation (v1 defaults)

The matrices (`rmsprop_dynamics.model.matrices.block_extension_matrix`) contain the rounded A_sym as their leading block:

```
A_d(eta) = [[A_sym, eta B_d], [eta B_d^T, D_d]],   eta = 0.1
d = 4:  B_4 = (0.40, -0.70, 0.55)^T / norm,  D_4 = [0.15]
d = 5:  B_5 columns (0.50, -0.35, 0.60) / norm and (-0.20, 0.75, 0.45) / norm,  D_5 = diag(0.15, 0.12)
```

The Euclidean norms are summed left to right; the entries equal the legacy matrices bit for bit.

`rmsprop_dynamics.ensemble.block_extension.block_extension_sweep` advances all 621 learning rates together:
- `h = unique([linspace(0.05e-6, 1.4e-6, 620), 1.06e-6])`;
- the one-step map uses `beta = 0.98`, the literal `0.02` for `1 - beta` (as the legacy script) and `eps = 1e-7`;
- the start is `X_{1:3} = (0.3, 0.4, -0.3)`, `W_{1:3} = 0.2`, `X_perp = 1e-5` (d = 4) or `1e-5 (1, -1/2)` (d = 5), `W_perp = 1e-5`;
- 55,000 G steps are discarded and 20,000 measured;
- the FTLE per G step uses one normalized tangent vector, and the final 150 values of `X_1` form the cloud.

The state update equals `model.maps.rmsprop_step` (a one-step test). The dashed lines are `h_* = 2 eps / lambda_max(A_d)`.

**Two arithmetics.** The legacy script computed `A x` with `np.einsum('ij,kj->ki', A, x)`. NumPy 2.1's einsum on arm64 accumulates in two NEON lanes with fused multiply-adds and adds the lanes at the end:

```
lane_0 = fma(A_i4, x_4, fma(A_i2, x_2, fma(A_i0, x_0, 0)))   (even j)
lane_1 = fma(A_i3, x_3, fma(A_i1, x_1, 0))                   (odd j)
g_i    = lane_0 + lane_1
```

This pattern was identified for d = 3, 4 and 5 by testing against exact rational fma.

- **Figure (default `matvec='explicit'`).** Uses the FMA-free left-to-right sum. It agrees with the legacy arithmetic to rounding level on the regular range `h <= 0.7e-6`. In the chaotic range it is compared statistically with the legacy arrays.
- **`legacy_crosscheck`.** Repeats the sweep with `matvec='einsum_legacy'`, which evaluates the lane formula with explicit fused multiply-adds (`einsum_lane_matvec`, independent of the installed NumPy). That run reproduces the legacy arrays bit for bit and carries the printed FTLEs; its checks are decisive.
- **Ensemble.** A 24-start ensemble at `h = 1.06e-6` (`X_4` multiplied by `1 + 1e-9 j`, `j = 1..24`) records how much a single 20,000-step FTLE varies there. It is information only, because the band would come from the same run.

## Inputs and outputs

| | |
|---|---|
| Input | `inputs/frozen/model/exact_model.json` |
| Output | `data/A_sym_d4_bifurcation.npz`, `data/A_sym_d5_bifurcation.npz` (`h`, `X1`, `leading_ftle_per_G`, `A`; explicit sums) |
| Output | `data/einsum_legacy_d4.npz`, `data/einsum_legacy_d5.npz` (emulated legacy einsum) |
| Output | `data/ftle_ensemble_h106_d4.json`, `data/ftle_ensemble_h106_d5.json` |
| Output | `data/A_sym_d4_d5_figure.json` (legacy receipt fields) |
| Output | `figures/d4_d5_bifurcations.pdf` |
| Runtime | about 20-28 s (NumPy plus the emulation kernel; 19.6 s in the last receipt) |
| Runtime, quick mode | about 1 s (42 learning rates, 5,000 + 2,000 steps) |

## Verification

Last full run: 37 pass, 2 info (19.6 s). Last quick run: 13 pass (1.0 s).

| Check | Mode | Reference |
|---|---|---|
| `eta`, `beta`, `eps`, 50,000 + 5,000 / 20,000 steps, `h` of the printed FTLEs, transverse starts, 621 learning rates, 150 cloud values | config | 2026-09-30 Section 7.3.2; legacy receipt |
| `A_4`, `A_5` entries (hex), `h_*`, positive definiteness | exact / bound | legacy `.npz` and receipt |
| einsum_legacy `X1` and FTLE arrays; `h` grid; `A` | bitwise (decisive) | legacy `A_sym_d{4,5}_bifurcation.npz` |
| einsum_legacy FTLE at `h = 1.06e-6`: 6.74e-3 / 7.26e-3 | rounds_to; bitwise vs legacy receipt | 2026-09-30 Section 7.3.2; legacy receipt |
| explicit vs einsum_legacy on `h <= 0.7e-6` | tolerance (FTLE 1e-10, `X_1` 1e-9) | this workflow's two runs |
| explicit run: largest FTLE on `h <= 0.7e-6` below `1e-3` | bound | this workflow |
| explicit run on `h >= 0.9e-6`: mean FTLE, fraction of FTLE above `1e-3`, standard deviation of the `X_1` cloud | statistical (15%, 0.10, 5%) | legacy arrays |
| default-start FTLE and ensemble statistics at `h = 1.06e-6` | info | this run |

**Values at `h = 1.06e-6`.** The explicit (figure) run gives 8.16e-3 (d = 4) and 6.08e-3 (d = 5). The ensemble gives
- d = 4: mean 7.49e-3, sd 1.07e-3;
- d = 5: mean 6.35e-3, sd 1.01e-3.

The single-trajectory 20,000-step FTLE in this window varies by about 15% from start to start.

Evidence: REPRODUCIBLE_FLOATING_POINT. Positive finite-time exponents are not a proof of chaos.

**Legacy source:** `investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_asym_d4_d5.py`. The legacy receipt is `data/A_sym_d4_d5_figure.json`.

**Reference values:** built by `build_reference_values_survey.py` (a maintainer script, not distributed).
