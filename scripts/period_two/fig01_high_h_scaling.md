# Figure 1 large-h radius scaling

- **Paper:** `main.tex`, label `fig:high-h-scaling`, asset `high-h/normalized_radius_scaling.pdf`.
- **Run:** `python reproduce.py run fig01_high_h_scaling`.

## Computation

For each of 47 learning rates, `np.unique(np.r_[np.logspace(-6, 0, 46), 8.7596e-6])`, one orbit of the epsilon-outside map with `A = A_sym`, `beta = 0.98`, `1-beta = 1.0-0.98` (`Options.one_minus_beta = 'runtime'`) and `eps = 1e-7` starts from `X = (0.3, 0.4, -0.3)`, `W = 0`:

```
g = A X,   W' = sqrt(beta W*W + (1-beta) g*g),   X' = X - g/(W' + eps/h)
```

- **Sampling.** The state-only kernel discards 100,000 iterates of the normalized one-step map G and keeps iterates 100,001 through 110,000 (Section SM3.4). Every iterate uses the same runtime value of `1 - beta`. The P convention is `P = G^2`.
- **Radii.** For `Y` in `{X, W}`, `R_Y = q_0.95(|Y_k - mean Y|_2)` (`kernels.sweeps.centered_radius`). The physical radii use `x = hX` and `v = h^2 W*W` before centering.
- **Relative range.** `(max R - min R)/mean R` over `h >= 1e-4`.

On `h >= 1e-4`, the log-log slopes of the original-coordinate radii are 1.0003 and 1.9997.

**Reference lines.** Panel (b) draws no reference lines. The submitted figure was drawn with slope-one and slope-two lines that were then deleted, so its panel (b) keeps the axis range of the lines (`reference_line_limits=True`). Each line is anchored at the middle sample of its curve and offset by `reference_line_offsets = (4, 0.25)`, so the slope-one line runs a factor 4 above `x = hX` and the slope-two line a factor 4 below `v`.

## Inputs and outputs

| | |
|---|---|
| Input | `inputs/frozen/model/exact_model.json` |
| Output | `data/high_h_scaling.npz`: `h` and the four radii (legacy keys) |
| Output | `data/relative_ranges.json` |
| Output | `figures/normalized_radius_scaling.pdf` |

## Verification

The checks and their results are listed in [`docs/VERIFICATION_REPORT.md`](../../docs/VERIFICATION_REPORT.md).

| Check | Mode | Reference |
|---|---|---|
| `q_0.95`, observation stride 1, 100,000 discarded iterates, 10,000 observations per `h` | config | Section SM3.4 |
| the same 1-beta for every G iterate | config | state-tail kernel |
| `h` grid | bitwise | legacy `A_sym_high_h_scaling.npz` |
| physical radii increase with `h` | statistical | caption |
| large-`h` log-log slopes of the physical radii equal 1 and 2 (`atol` 0.02) | statistical | caption |
| arrays of `high_h_scaling.npz` | bitwise | content SHA-256 of the zero-memory manuscript run of 2026-11-18 (`inputs/frozen/checksums/array_hashes_zero_memory.json`) |

The caption settings and legacy reference values are in `reference/printed_values/fig01_high_h_scaling.json`. The legacy values were extracted by `build_reference_values_sweeps.py` (a maintainer script, not distributed). Each entry names its source.

Evidence: REPRODUCIBLE_FLOATING_POINT.

**Legacy source:** `investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_asym_high_h_scaling.py`.
