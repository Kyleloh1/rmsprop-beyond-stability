# Figure 12: coupled d = 4, 5 extensions A_d(eta) (Section 8.3)

- **Paper:** `main.tex`, Section 8.3, label `fig:higher-dimensional-bifurcations`, asset `Parameter-Survey/d4_d5_bifurcations.pdf`. Section SM7 gives the matrices and initial states, and Table SM3 the leading FTLEs at `h = 1.06e-6`.
- **Run:** `python reproduce.py run fig12_d4_d5`.

## Computation

The matrices (`rmsprop_dynamics.model.matrices.block_extension_matrix`) contain the rounded A_sym as their leading block:

```
A_d(eta) = [[A_sym, eta B_d], [eta B_d^T, D_d]],   eta = 0.1
d = 4:  B_4 = (0.40, -0.70, 0.55)^T / norm,  D_4 = [0.15]
d = 5:  B_5 columns (0.50, -0.35, 0.60) / norm and (-0.20, 0.75, 0.45) / norm,  D_5 = diag(0.15, 0.12)
```

The Euclidean norms are summed left to right; the entries equal the legacy matrices bit for bit.

`rmsprop_dynamics.ensemble.block_extension.block_extension_sweep` advances all 621 learning rates together (`PAPER_SWEEP`):
- `h = unique([linspace(0.05e-6, 1.4e-6, 620), 1.06e-6])`;
- the one-step map uses `beta = 0.98`, the literal `0.02` for `1 - beta` (as the legacy script) and `eps = 1e-7`;
- the start is `X_{1:3} = (0.3, 0.4, -0.3)`, `X_perp = 1e-5` (d = 4) or `1e-5 (1, -1/2)` (d = 5), and `W = 0` in both the original and the added memory coordinates;
- 100,000 G steps are discarded and 10^7 measured;
- the FTLE per G step uses one normalized tangent vector, and the final 150 values of `X_1` form the cloud.

The state update equals `model.maps.rmsprop_step` (a one-step test), with `A x` summed left to right without fused multiply-adds (`matvec='explicit'`). The dashed lines are `h_* = 2 eps / lambda_max(A_d)`.

**Ensemble.** A full run also repeats a 24-start ensemble at `h = 1.06e-6` (`X_4` multiplied by `1 + 1e-9 j`, `j = 1..24`) with the same window. It takes about 35 minutes.

**Plot.** The geometry is that of `figure_repairs_2026-09-30/replot.py` (`PAPER_LAYOUT`: cloud marker size 0.12, alpha 0.50, tick pad 3 pt). The text is STIX and prints at 9 pt at the design width 468 pt (`style='paper'`).

## Inputs and outputs

| | |
|---|---|
| Input | `inputs/frozen/model/exact_model.json` |
| Output | `data/A_sym_d4_bifurcation.npz`, `data/A_sym_d5_bifurcation.npz` (`h`, `X1`, `leading_ftle_per_G`, `A`) |
| Output | `data/ftle_ensemble_h106_d4.npz`, `data/ftle_ensemble_h106_d5.npz` (ensemble starts and FTLEs) |
| Output | `data/A_sym_d4_d5_figure.json` (legacy receipt fields) |
| Output | `figures/d4_d5_bifurcations.pdf` |
| Runtime, quick mode | about 1 s (42 learning rates, 5,000 + 2,000 steps) |

## Verification

The checks and their results are listed in [`docs/VERIFICATION_REPORT.md`](../../../docs/VERIFICATION_REPORT.md).

| Check | Mode | Reference |
|---|---|---|
| `eta`, `beta`, `eps`, 100,000 / 10^7 steps, `h` of the printed FTLEs, transverse starts with `W_perp = 0`, 621 learning rates, 150 cloud values | config | Section SM7; legacy receipt |
| `A_4`, `A_5` entries (hex), `h_*`, positive definiteness | exact / bound | legacy `.npz` and receipt |
| sweep arrays and ensemble arrays | bitwise | saved 10^7-iteration arrays (`diagnostics.long_window_checks`) |
| leading FTLE at `h = 1.06e-6` positive and rounding to 7.60e-3 (d = 4) and 6.14e-3 (d = 5) | bound, rounds_to | Table SM3 |
| every ensemble start has a positive leading estimate at `h = 1.06e-6` | exact | Section SM7 |
| ensemble mean, sd, min and max | info | this run |

Evidence: REPRODUCIBLE_FLOATING_POINT. Positive finite-time exponents are not a proof of chaos.

**Legacy source:** `investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_asym_d4_d5.py`. The legacy receipt is `data/A_sym_d4_d5_figure.json`.

**Reference values:** built by `build_reference_values_survey.py` (a maintainer script, not distributed).
