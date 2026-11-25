# Figure 1 large-h radius scaling

- **Paper:** `main.tex`, label `fig:high-h-scaling`, asset `high-h/normalized_radius_scaling.pdf`.
- **Run:** `python reproduce.py run high_h_scaling [--quick]`

## Historical default computation

For each of 47 learning rates, `np.unique(np.r_[np.logspace(-6, 0, 46), 8.7596e-6])`, one orbit of the epsilon-outside map with `A = A_sym`, `beta = 0.98`, `1-beta = 1.0-0.98` (`Options.one_minus_beta = 'runtime'`, the legacy kernel's choice) and `eps = 1e-7` starts from the canonical state `X = (0.3, 0.4, -0.3)`, `W = (0.2, 0.2, 0.2)`:

```
g = A X,   W' = sqrt(beta W*W + (1-beta) g*g),   X' = X - g/(W' + eps/h)
```

- **Sampling.** `kernels.trajectories` records the state after every P return for P returns 50,001 to 75,000 (a 100,000-step transient, then 50,000 G steps).
- **Odd parity.** One more G step (`kernels.sweeps.odd_parity_states`) gives the other parity class. It uses the literals `.98` and `.02` of the legacy script, so the even and odd states use 1-beta values 5 ulp apart, as in the legacy script. By default `A X` is summed left to right (FMA-free).
- **Offset.** The interleaved states are G steps 100,002 to 150,001, one step after the caption's window, as in the legacy script.
- **Radii.** Every fifth state is kept (10,000 observations). For `Y` in `{X, W}`, `R_Y = q_0.95(|Y_k - mean Y|_2)` (`kernels.sweeps.centered_radius`). The physical radii use `x = hX` and `v = h^2 W*W` before centering.
- **Relative range.** `(max R - min R)/mean R` over `h >= 1e-4`.
- **Legacy-arithmetic tier (opt-in, on by default: `legacy_einsum_check`).** The radii are recomputed with the odd parity rounded as the legacy `np.einsum` did: `matvec_order='einsum_neon'`, that is `fma(a_i2, x_2, a_i0 x_0) + a_i1 x_1`.

## Inputs and outputs

| | |
|---|---|
| Input | `inputs/frozen/model/exact_model.json` |
| Output | `data/high_h_scaling.npz`: `h` and the four radii (FMA-free; legacy keys) |
| Output | `data/high_h_scaling_legacy_einsum.npz`: the same radii with the legacy rounding |
| Output | `data/relative_ranges.json` |
| Output | `figures/normalized_radius_scaling.pdf` |
| Runtime | about 1 s. Quick mode (`quick_log10_h_range = (-6, 0, 8)`, `quick_last_return = 13,000`, `quick_window = 2,000`) takes under 1 s. |

## Verification (latest full run, default options: 27 pass, 3 warn, 1 info; with `reference_lines=True`: 28 pass, 3 warn, 1 info)

| Check | Mode | Reference |
|---|---|---|
| 47 rates in `[1e-6, 1]`, 100,000-step transient, 50,000-step window, every 5th state, 10,000 observations, `q_0.95`, `h >= 1e-4` | config | caption |
| trajectory 1-beta `1.0-0.98`; odd-parity 1-beta `0.02` | config | legacy `kernel.cpp` and plot script (source text checked by the builder) |
| default: reference lines drawn as in the figure published before 2026-09-30 (none) | config | legacy asset; see below |
| with `reference_lines=True`: lines drawn as the caption states; their log-log slopes equal 1 and 2 (atol 1e-12) | config, exact | caption |
| caption statement on reference lines | info | D14 |
| `h` grid | bitwise | legacy `A_sym_high_h_scaling.npz` |
| four FMA-free radius arrays | bitwise, non-decisive (**warn** for X, W and x; v matches) | Decided by the next row and the legacy tier. |
| four FMA-free radius arrays versus the legacy values, `rtol = 1e-13` | tolerance (decisive) | observed differences are at most `3e-16` relative |
| relative ranges 1.41% (X) and 2.23% (W) | rounds_to | caption |
| relative ranges versus the legacy receipt, `rtol = 1e-13` | tolerance | `A_sym_high_h_scaling_figure.json` |
| physical radii increase with `h` | statistical | caption |
| four radius arrays with the legacy einsum rounding | bitwise (decisive, legacy-arithmetic tier) | legacy `A_sym_high_h_scaling.npz` |

**Reference lines (D14 in `docs/ISSUES_FOUND.md`).** The caption says reference lines indicate slopes one and two, but the figure published before 2026-09-30 drew none. The default reproduces that figure; `reference_lines=True` draws them. Each line is anchored at the middle sample of its curve and offset by `reference_line_offsets = (4, 0.25)`, so the slope-one line runs a factor 4 above `x = hX` and the slope-two line a factor 4 below `v`. Without the offset the lines lay under the curves and could not be seen. The paper figure of 2026-09-30 is drawn with `reference_lines=True` (`maintainers/history/paper_figures_2026_09_30.py`).

## Current manuscript computation

Run `python reproduce.py paper high_h_scaling` to draw Figure 1. At each of the same 47 learning rates, the state-only kernel discards 100,000 iterates of the normalized one-step map G and keeps iterates 100,001 through 110,000. Every iterate uses the same runtime value of `1 - beta`. The P convention is `P = G^2`.

The quantile and the figure typography are the same as in the historical run. On `h >= 1e-4`, the log-log slopes of the original-coordinate radii are 1.0003 and 1.9997. Across the full grid, the largest absolute relative change from the historical radii is 5.3%. The default workflow continues to support its historical window and arithmetic.

The caption settings and historical reference values are in `reference_values.json`. The legacy values were extracted by `maintainers/reference_builders/build_reference_values_sweeps.py`. Each entry names its source.

Evidence: REPRODUCIBLE_FLOATING_POINT. With the default options the regenerated PDF is pixel-identical to the asset published before 2026-09-30 at the comparison resolution (110 dpi).

**Legacy source:** `investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_asym_high_h_scaling.py`.
