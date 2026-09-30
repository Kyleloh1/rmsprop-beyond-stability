# Figure S3: q = 3, 6, 12, 24 circle-doubling sequence

- **Paper:** `supplemetary.tex`, label `fig:supp-second-locking-cascade`, asset `Second-crossing/q3_doubling_cascade.pdf`.
- **Run:** `python reproduce.py run figS03_q3_doubling_cascade [--quick]`

## Computation

- **Orbits.** For `h = 1.950, 1.953, 1.960, 1.96150` (times `1e-6`), one P-orbit of the epsilon-outside map with `A = A_sym`, `beta = 0.98`, `1-beta = 1.0-0.98` (`Options.one_minus_beta = 'runtime'`, the legacy kernel's choice) and `eps = 1e-7`, from the canonical start. The library function is `kernels.trajectories.trajectory_windows`.
- **Plotted returns.** 500,000 P returns are discarded and the next 262,144 are drawn in the `X1-X2` projection.
- **Insets.** Each inset magnifies the box `[1.0, 1.11] x [-0.72, -0.54]`.
- **Labels.** The labels `q = 3, 6, 12, 24` are the visible layer counts reported in the paper. They are not computed here.

## Inputs and outputs

| | |
|---|---|
| Input | `inputs/frozen/model/exact_model.json` |
| Output | `data/q3_doubling_orbits.npz`: `h`, `q`, `starts`, `points` (4,262144,6), `terminal_states` (legacy keys) |
| Output | `figures/q3_doubling_cascade.pdf` |
| Runtime | about 4 s. Quick mode (`quick_last_return = 40,000`, `quick_window = 16,384`) takes under 1 s. |

## Verification (latest full run: 8 pass)

| Check | Mode | Reference |
|---|---|---|
| `h` values and bit patterns, `q` labels | config | caption and legacy receipt |
| trajectory 1-beta `1.0-0.98` | config | legacy `kernel.cpp` |
| 500,000 discarded and 262,144 plotted returns | config | caption |
| `points`, `terminal_states` | bitwise | content SHA-256 of legacy `A_sym_q3_doubling_orbits.npz` |

Reference values come from `reference_values.json`, built by `inputs/reference_builders/build_reference_values_sweeps.py`.

Evidence: REPRODUCIBLE_FLOATING_POINT. These finite trajectories do not establish a bifurcation or a transition to chaos. The regenerated PDF is pixel-identical to the published asset.

**Legacy source:** `investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_q3_doubling_A_sym.py`.
