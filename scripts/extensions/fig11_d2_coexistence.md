# Figure 11: d = 2 bifurcation diagram and coexisting chaotic set / period-two orbit (Section 8.3)

- **Paper:** `main.tex`, Section 8.3, label `fig:low-dimensional-bifurcation-clouds`, asset `Parameter-Survey/d2_bifurcation_coexistence.pdf`. Section SM3.4 gives the sampling, and Table SM3 the leading FTLE of the purple trajectory.
- **Run:** `python reproduce.py run fig11_d2_coexistence`.

## Computation

The matrix is the separately specified `A_2`, not A_sym (`rmsprop_dynamics.model.matrices.a2_matrix`, legacy literal form):

```
A_2 = [[(0.5 c) c + (0.8 s) s, (-0.3 c) s],
       [(-0.3 c) s,            (0.5 s) s + (0.8 c) c]],   c = cos 0.84975, s = sin 0.84975
```

The other parameters are `beta = 0.5`, `eps = 1e-7` and `h_* = 2.5e-7`. The legacy literal `h_* = 2.5e-7` is checked against `2 eps / lambda_max(A_2)`.

- **(a)** `rmsprop_dynamics.kernels.lowdim.rho_sweep` with `PAPER_SWEEP`:
  - `rho_k = 0.2 + 29.8 k / 2258` for `k = 0..2258`, and `h = 2.5e-7 rho`;
  - each value starts from `X_0 = (eps/h) A_2^{-1} (0.3, 0.4)`, `W_0 = (eps/h)(0.2, 0.2)` with tangent entries `1/2`;
  - 10,505,000 G steps, that is 505,000 discarded and 10^7 measured; the FTLE is the mean over the last 10^7 steps, and the final 160 values of `X_1` are plotted.
- **(b), purple.** `rmsprop_dynamics.kernels.lowdim.record_orbit` from the same start at `h = 3.75e-6` (`rho = 15`):
  - the denominator constant is `c = 1e-7/3.75e-6` (`constants.C_D2_PORTRAIT`);
  - 500,000 steps are discarded and 100,000 recorded (as the legacy CSV); the first 20,000 are displayed;
  - `lambda-hat_1` is the mean tangent log growth over the displayed steps.
- **Table SM3.** In a full run, the Table SM3 estimate for the purple start is the mean tangent log growth over the 10^7 iterates that follow its 500,000 discarded ones, saved to `data/d2_portrait_long.npz`.
- **(b), orange.** Starts from `(0.4, -0.4, 0.3, 0.3)` with `c = 1/37.5` (`constants.C_PERIOD2`, one ulp above `1e-7/3.75e-6`, as `period2.cpp`), for 520,000 steps.
  - The last two states are the period-two nodes `P_1`, `P_2`.
  - The Floquet radius is the spectral radius of `DP(P_1) = DG(P_2) DG(P_1)`. It comes from `model.maps.rmsprop_return_jacobian` with `eps = c`, `h = 1`, which gives `eps/h = c` exactly (`period_two_multipliers`).
- **d = 1 (text claim, option `d1_sweep`).** The same sweep, with the same window, with `A = [[0.8]]` and `beta = 0.98`.

The figure reproduces the layout of `reports/figure14_labels_2026-09-13/revise.py`, with the same absolute axes positions (the `PlotLayout` option). The text is STIX and prints at 9 pt at the design width 468 pt (`style='paper'`).

**Non-finite FTLEs (legacy too).** For 44 values of rho in [0.266, 0.833] (below the threshold), the orbit converges to the origin and its memory underflows to exact zero inside the measured window. The tangent step then gives NaN, so the FTLE is NaN.

The legacy `d2_xw.csv` contains the same 44 NaN values, and the published FTLE strip has a gap there. The sweep records them in a status column, and the full run checks that the count and the rho range equal the legacy ones.

## Inputs and outputs

| | |
|---|---|
| Input | none (A_2 is generated) |
| Output | `data/d2_sweep.npz`, `data/d1_sweep.npz` (`rho`, `h`, `lle`, `cloud`) |
| Output | `data/d2_portrait.npz`, `data/period2.npz` (`step`, `states`, `log_growth`) |
| Output | `data/d2_portrait_long.npz` (Table SM3 estimate and its ten block means) |
| Output | `data/audit.json` (fields of the legacy `audit.json`) |
| Output | `figures/d2_bifurcation_coexistence.pdf` |
| Runtime, quick mode | under 1 s |

## Verification

The checks and their results are listed in [`docs/VERIFICATION_REPORT.md`](../../../docs/VERIFICATION_REPORT.md).

| Check | Mode | Reference |
|---|---|---|
| rho count and range, `Delta rho = 0.01320`, `h_*`, `beta`, `theta`, 160 values, 500,000 / 20,000 steps, panel (b) `h`, `rho`, orange start | config / rounds_to | Section 8.3 and the 2026-09-30 caption |
| d = 2 sweep 10,505,000 G steps per rho, 10^7 measured | config | Section SM3.3 |
| legacy `h_* = 2.5e-7` vs `2 eps / lambda_max(A_2)`; `lambda_max(A_2) = 0.8` | exact (relative 1e-12, 1e-14) | Section 8.3 |
| `A_2` entries to 12 decimals | rounds_to | Section 8.3 |
| purple start `X_0`, `W_0` | tolerance (1e-15) | legacy `audit.json` |
| period-two nodes | tolerance (1e-12) | legacy `period2.csv` |
| period-two recurrence over the displayed window | bound (below 1e-12) | legacy `figure.py` assertion |
| Floquet radius (0.4999978548997758; below 1) | tolerance (1e-12) and bound | legacy `audit.json` |
| d = 2 and d = 1 table shapes; d = 2 sweep: 44 NaN FTLEs and their rho range; finite cloud | exact | legacy `d2_xw.csv`, `d1_xw.csv` |
| d = 2 sweep `rho`, `h` | bitwise | legacy `d2_xw.csv` |
| d = 2 and d = 1 sweeps, portrait, period-two orbit and Table SM3 run | bitwise | saved 10^7-iteration arrays (`diagnostics.long_window_checks`) |
| portrait states and log growth (100,000 steps); displayed 20,000 states | bitwise | legacy `d2_portrait_xw.csv` |
| `lambda-hat_1 = 0.04824` | rounds_to | 2026-09-30 caption |
| `lambda-hat_1` and the 100,000-step FTLE | tolerance (1e-15) | legacy `audit.json` (same bitwise log growths, summed in another order) |
| Table SM3: 500,000 discarded and 10^7 measured steps; leading FTLE `4.912e-2` | config, rounds_to | Table SM3 |
| period-two states | bitwise, **non-decisive** | legacy `period2.csv` |
| d = 1: no NaN; largest FTLE below 0 | exact, bound | Section 8.3 (d = 1 statement) |

**Why the period-two bitwise check is non-decisive.** The legacy `period2` binary contains 11 fused multiply-add instructions, so its build contracted some products. The FMA-free port converges to the same attracting nodes to within 2.2e-16, and the node tolerance check decides.

The legacy audit built `A_2` as the NumPy product `Q diag Q^T`, which rounds differently and is not symmetric. The port's Floquet radius therefore agrees with the audit only to within 2e-16.

Evidence: REPRODUCIBLE_FLOATING_POINT. The coexistence of a stable period-two orbit and a set with positive finite-time exponent is a numerical observation. Neither chaos nor stability is proved.

**Legacy source:**
- `a_current_draft_paper/reports/advisor_revision_2026-09-05/low_dimensional_xw.cpp`;
- `reports/figure14_coexistence_2026-09-12/period2.cpp`, `figure.py` and `audit.json`;
- `reports/figure14_labels_2026-09-13/revise.py`.

**Reference values:** built by `build_reference_values_survey.py` (a maintainer script, not distributed).
