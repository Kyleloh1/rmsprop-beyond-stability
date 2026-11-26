# Figure 3: sequential bifurcation diagram and FTLE strip (Section 7)

- **Paper:** `main.tex`, Section 7, label `fig:rmsprop-master-bifurcation-diagram`, asset `Bif-Analysis-Images/rmsprop_bifurcation_ftle.pdf`. Section SM3.4 ("Bifurcation diagram") gives the settings.
- **Run:** `python reproduce.py run fig03_master_bifurcation`. It requires `figSM01_lyapunov_protocols`.

## Computation

**Panels (a), (c), (d): carried sweep.** The library function is `kernels.sweeps.master_sweep`, a numba port of `asym_master_sweep.cpp`.
- **Grid.** The 9,000 learning rates are frozen in `inputs/frozen/master_sweep/master_sweep_h.npy`.
- **Jitter.** Per-row jitter is `1e-8 (U - 0.5)` with `U = np.random.default_rng(20260928).random((9000, 3))` (`master_sweep_input_table`). This reproduces the legacy input file byte for byte.
- **Carried state.** The sweep starts at `X_0 = 1e-8 (1, 1, 1)`, `W_0 = 0` and carries one state through the 9,000 rates. Before each row, `X += jitter`. Before every row after the first, `W = fmax(W, 1e-8)`; the first row has no memory floor. Then 50,150 steps are taken:

```
g = A X,   W = sqrt(0.98 W*W + 0.02 g*g),   X = X - g/(W + 1e-7/h)
```

  `1-beta` is the literal `0.02` of the C++ source (`sweep.one_minus_beta`). The 50,000 discarded steps are followed by 150 recorded values of `X_1`. A non-finite state raises `NonFiniteSweep`, where the C++ program exits.

**Panel (b).** The long-protocol curve of the upstream `figSM01_lyapunov_protocols` at the 336 rates `unique(linspace(0.1e-6, 3e-6, 320) U 16 event values)`. Each run starts from `X = (0.3, 0.4, -0.3)`, `W = 0`, discards 1.6e7 iterates of `P`, warms up the QR frame for 10^4 iterates of `P` and measures the leading FTLE over 10^7 iterates of `P` in ten blocks of 10^6, reported per iterate of `G`. No class markers are drawn.

The dashed line marks `h_* = 2e-7/1.18`.

## Inputs and outputs

| | |
|---|---|
| Input | `inputs/frozen/model/exact_model.json` |
| Input | `inputs/frozen/master_sweep/master_sweep_h.npy` (SHA-256 checked) |
| Input | `outputs/figSM01_lyapunov_protocols/data/protocols.npz` |
| Output | `data/A_sym_master_sweep_input.bin`: reconstructed input table (legacy layout) |
| Output | `data/master_sweep.npz`: `h`, `x1` (9000,150), `final_state` |
| Output | `figures/rmsprop_bifurcation_ftle.pdf` |

Quick mode computes the sweep prefix of `quick_rows = 400` rows.

## Checks

The workflow checks that panel (b) uses the 336 rates above and that the carried sweep has 150 values of `X_1` per row. In a full run it compares `h` and `x1` of `data/master_sweep.npz` bit for bit with the independent zero-memory manuscript run of 2026-11-18, and the plotted rates of panel (b) with the saved 10^7-iteration arrays. The checks and their results are listed in [`docs/VERIFICATION_REPORT.md`](../../docs/VERIFICATION_REPORT.md).

Reference values come from `reference/printed_values/fig03_master_bifurcation.json`, built by `build_reference_values_sweeps.py` (a maintainer script, not distributed); each entry names its source.

Evidence: REPRODUCIBLE_FLOATING_POINT. Finite-time exponents and labels are floating-point diagnostics, not proofs of chaos.

**Legacy sources:** `asym_master_sweep.cpp` and `plot_asym_master.py`, in `investigations/symmetric_routes_to_chaos_2026-09-27/code/`.
