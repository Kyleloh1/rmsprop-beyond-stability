# Figure 7: irregular orbit at h = 1.06e-6 (Section 7.2)

- **Paper:** `main.tex`, label `fig:chaotic-attractor-1.06`, asset `Bif-Analysis-Images/chaotic_attractor_x_w_h106.pdf`.
- **Run:** `python reproduce.py run fig07_chaotic_attractor_h1p06`.

## Computation

- **Orbit.** One P-orbit (`P = G o G`) of the epsilon-outside map with `A = A_sym`, `beta = 0.98`, `1-beta = 1.0-0.98` (`Options.one_minus_beta = 'runtime'`, the legacy kernel's choice), `eps = 1e-7` and `h = 1.06e-6`, from `X = (0.3, 0.4, -0.3)`, `W = 0`. The library function is `kernels.trajectories.trajectory_windows`.
- **Plotted window.** The kernel samples P returns `last_return - window + stride, ..., last_return` (`sample_returns`). These are returns 250,000 to 300,000 (50,001 states), shown as orthographic 3-D projections `X1-X2-X3` and `W1-W2-W3`.
- **Leading exponent.** The kernel runs a two-pass modified Gram-Schmidt QR over the final 10,000 P returns, after a 2,048-return warm-up, in 5 blocks of 2,000. Then `lambda-hat per G = mean(block rates per P)/2`. The value is saved in `data/h106_summary.json`. Tables SM3 and SM7 quote the longer estimate of `tabSM03_individual_lyapunov`.

## Inputs and outputs

| | |
|---|---|
| Input | `inputs/frozen/model/exact_model.json` |
| Output | `data/h106_orbit.npz`: `h`, `start`, `P_return`, `states` (50001,6), `rates_per_P` (5,), `terminal_state` (legacy keys) |
| Output | `data/h106_summary.json` |
| Output | `figures/chaotic_attractor_x_w_h106.pdf` |
| Runtime | under 1 s. Quick mode (`quick_last_return = 30,000`, `quick_window = 10,001`) takes 0.2 s. |

## Checks

The plotted states must be finite. In a full run, the arrays of `data/h106_orbit.npz` are compared bit for bit with the content hashes of the independent zero-memory manuscript run of 2026-11-18 (`inputs/frozen/checksums/array_hashes_zero_memory.json`). The checks and their results are listed in [`docs/VERIFICATION_REPORT.md`](../../../docs/VERIFICATION_REPORT.md).

A test (`tests/test_sweeps.py`) checks `sample_returns` against the kernel for stride 1 and stride 3.

Evidence: REPRODUCIBLE_FLOATING_POINT. This is a positive finite-time exponent, not a proof of chaos. The plotted states are the manuscript's to the last bit, but the printed PDF was cropped separately (710 x 323 pt against 723 x 324 pt here), so the 3-D axes sit slightly differently.

**Legacy source:** `investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_h106_chaos.py`.
