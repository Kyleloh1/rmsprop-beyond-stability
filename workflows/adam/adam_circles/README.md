# Shared: autonomous-Adam circle continuations in beta1 (A_sym)

- **Used by:** Figure 15 (`fig:adam-small-circle`), Figure 16 (`fig:adam-continued-circles-visible`), Figure SM10 (`fig:adam-extra-continuation`) and Table SM9 (`tab:adam-last-circles`). In the 2026-09-30 manuscript these figures were Figures 15, 17 and S11.
- **Run:** `python reproduce.py run adam_circles`. It requires `primary_circles`.

## Owner model decision

In the legacy figures (2026-09-30 numbering), the Figure 17 and S11 nodes and the `beta1 = 0` panel of Figure 15 were A_old objects. Their seed momentum was lifted with the A_old matrix (legacy `read_seed`), and they were only rechecked under A_sym. Here every node is solved under A_sym. The workflow starts from the A_sym RMSProp pairs A-0011 (`h = 6.302610510821272e-7`) and A-0055 (`h = 7.808892030379195e-7`) corrected by `primary_circles`, and lifts them with A_sym.

## Computation

1. **Lift** (`circles.adam_circle.lift_rmsprop_pair`, 49 nodes): `Kt_1(theta) = (X_1(theta), A_sym X_2(theta - omega), W_1(theta))`, with `delta = 2 omega`.
2. **Continuation** (`continue_adam_circle`), with the unknowns `(K, delta)` and the equations `P_beta1(K(theta_j)) = K(theta_j + delta)` plus a phase condition:
   - Newton at `beta1 = 0`, then a bootstrap at 0.005;
   - pseudo-arclength steps with an initial `beta1` step of 0.01, growth 1.2 and halving on failure;
   - a stop when the X amplitude of a node falls below 1e-6.
3. **Figure 15 circles** (`correct_at_beta1`): at `beta1 = 0.01` and `0.02`, linear interpolation between neighbouring A-0055 nodes, then Newton.
4. **Diagnostics** per node:
   - invariance residual;
   - off-grid P defect at 151 shifted phases;
   - Fourier tail;
   - cocycle exponents per P return (6,000 returns).

## Inputs and outputs

| | |
|---|---|
| Input | `outputs/primary_circles/v1/data/A_0055.npz`, `A_0011.npz` (circle-pair contract) |
| Output | `data/adam_branch_A_0055.npz`, `data/adam_branch_A_0011.npz`: `h`, `K (n,49,9)`, `delta (n,)`, `beta1 (n,)`, `seed_K`, `seed_delta` |
| Output | `data/adam_small_momentum.npz`: `h`, `K0`, `delta0`, `K001`, `delta001`, `K002`, `delta002` |
| Output | `data/adam_circles.json`: per-node diagnostics, stop records, lift and small-momentum records |
| Runtime | 13.8 s, quick 0.2 s (latest receipts; wall time depends on machine load) (quick: no cocycle diagnostic) |

## Verification (full run)

| Check | Mode | Reference | Result |
|---|---|---|---|
| learning rates of the upstream pairs | exact | record h | pass |
| lifted-seed residual and lift identity < 1e-8 | bound | Section 9.1 | pass (1.6e-10 / 8.2e-11 for A-0055; 8e-15 / 9e-16 for A-0011) |
| node counts 15 and 8 | exact | legacy summaries | pass |
| endpoint `beta1` | tolerance 1e-8; rounds_to `0.21509` | legacy, text and caption | pass (0.21509401597625; 0.09147797857286) |
| every node residual < 2e-11 | bound | legacy TOL | pass (max 4.8e-12) |
| every off-grid P defect < 1e-8 | bound | legacy assertion | pass (max 6.3e-10 for A-0055, 4.4e-12 for A-0011) |
| per-node `beta1`, `delta`, rms X amplitude and the last non-degenerate `beta1` vs legacy | tolerance 1e-8 | legacy A_old branches | pass |
| Newton steps per node equal the legacy counts (same node sequence and step adaptation) | exact | legacy CSV | pass |
| max off-grid P defect within 1% of the legacy A_sym recheck of the legacy nodes | tolerance | legacy receipt | pass |
| small-momentum circles: h equals the legacy h | exact | legacy small-momentum circles | pass |
| nearest normal cocycle exponent vs legacy | tolerance 1e-6 | legacy CSV | pass |
| `beta1 = 0.01, 0.02` corrections converged, invariance defect < 2e-11, off-grid defect < 1e-8 | exact / bound | legacy receipt | pass (2 Newton steps each; defects 3.5e-10, 2.1e-10) |
| geometry and `delta` of the 0.01 and 0.02 circles vs legacy | tolerance 1e-8 | legacy small-momentum circles | pass |
| branch ended by a stop rule (`converged`: not a Newton/PALC failure) and the stop rule is the amplitude collapse | exact | legacy summaries | pass |
| beta1 = 0.01, 0.02: Newton steps equal the legacy counts (2, 2) and off-grid defects within 1% of the legacy receipt | exact / tolerance | legacy receipt | pass |

## Notes

- **Helpers.** The Fourier operations are those of `circles.fourier` (shift matrix, spectral derivative, interpolant). They agree with the legacy dense-exponential construction to about 1e-13, and the recomputed node sequence, including the Newton step counts, equals the legacy one.
- **`converged`.** `AdamCircleBranch.converged` means that the branch ended by a stop rule rather than a solver failure. `iterations` counts accepted Newton steps.
- **`one_minus_beta2`.** The option selects the binary64 1-beta2 of the map: 'runtime' (1.0-0.98, the legacy value; default) or 'literal' (0.02).
- **Reference values.** Built by `build_reference_values_adam.py` (a maintainer script, not distributed).

Evidence: REPRODUCIBLE_FLOATING_POINT. The results are collocation Newton solutions with sampled defects. The amplitude collapse near `beta1 = 0.21509` is a numerical stop rule. It is not a proof that the family ends or that it meets the period-two orbit.

**Legacy source:** `remaining-experiments/adam/numerical/scripts/continue_adam_circles.py` and `investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_asym_adam_circles.py`.
