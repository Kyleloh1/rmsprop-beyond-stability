# Figure 7: irregular orbit at h = 1.06e-6 (Section 7.2)

- **Paper:** `main.tex`, label `fig:chaotic-attractor-1.06`, asset `Bif-Analysis-Images/chaotic_attractor_x_w_h106.pdf`. The Section 6.4 text and the summary table of the 2026-09-30 manuscript quote a leading exponent of about `4.39e-3` per G step.
- **Run:** `python reproduce.py run chaotic_attractor_h1p06`.

## Computation

- **Orbit.** One P-orbit (`P = G o G`) of the epsilon-outside map with `A = A_sym`, `beta = 0.98`, `1-beta = 1.0-0.98` (`Options.one_minus_beta = 'runtime'`, the legacy kernel's choice), `eps = 1e-7` and `h = 1.06e-6`, from the canonical start. The library function is `kernels.trajectories.trajectory_windows`.
- **Plotted window.** The kernel samples P returns `last_return - window + stride, ..., last_return` (`sample_returns`). With the defaults these are returns 250,000 to 300,000 (50,001 states), shown as orthographic 3-D projections `X1-X2-X3` and `W1-W2-W3`.
- **Leading exponent.** The kernel runs a two-pass modified Gram-Schmidt QR over the final 10,000 P returns, after a 2,048-return warm-up, in 5 blocks of 2,000. Then `lambda-hat per G = mean(block rates per P)/2`.

## Inputs and outputs

| | |
|---|---|
| Input | `inputs/frozen/model/exact_model.json` |
| Output | `data/h106_orbit.npz`: `h`, `start`, `P_return`, `states` (50001,6), `rates_per_P` (5,), `terminal_state` (legacy keys) |
| Output | `data/h106_summary.json` |
| Output | `figures/chaotic_attractor_x_w_h106.pdf` |
| Runtime | under 1 s. Quick mode (`quick_last_return = 30,000`, `quick_window = 10,001`) takes 0.2 s. |

## Verification (latest full run: 14 pass, 0 warn, 0 info)

| Check | Mode | Reference |
|---|---|---|
| `h`, start | config | text |
| trajectory 1-beta `1.0-0.98`; QR warm-up/measure/blocks `(2048, 10000, 5)` | config | legacy `kernel.cpp` (source text checked by the builder); see D1 below |
| window stated in the text (10,000 since 2026-09-30) equals `qr_measure` | config | text; D1 |
| plotted returns 250,000 to 300,000 | config | caption |
| `states`, `rates_per_P`, `terminal_state`, `P_return` | bitwise | content SHA-256 of legacy `A_sym_h106_chaotic_orbit.npz` |
| exponent `4.39e-3` per G | rounds_to | 2026-09-30 Section 6.4 and table |
| exponent versus the legacy receipt, relative band 0.3 | statistical | plausibility band for a finite-time chaotic exponent |
| all five block rates positive | statistical | legacy assertion |

**Exponent window, resolved in the manuscript on 2026-09-30.** The text said the exponent is taken "over the final 50,000 P returns". The legacy kernel, and this port, average over the final 10,000 P returns; the 50,000 returns are the plotted window. The manuscript now states the 10,000-return average and the 50,001-return plotted window. This was a matter of paper wording, not a computation difference.

A test (`tests/test_sweeps.py`) checks `sample_returns` against the kernel for stride 1 and stride 3.

Reference values come from `reference_values.json`, built by `build_reference_values_sweeps.py` (a maintainer script, not distributed).

Evidence: REPRODUCIBLE_FLOATING_POINT. This is a positive finite-time exponent, not a proof of chaos. The regenerated PDF is pixel-identical to the published asset.

**Legacy source:** `investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_h106_chaos.py`.
