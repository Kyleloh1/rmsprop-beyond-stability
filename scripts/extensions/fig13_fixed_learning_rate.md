# Figure 13: fixed-learning-rate trajectory (Section 8.4)

- **Paper:** `main.tex`, label `fig:learning-rate-loss`, asset `Adaptive-Learning-Rates/fixed_learning_rate_trajectory.pdf`.
- **Run:** `python reproduce.py run fig13_fixed_learning_rate`.

## Computation

Original-coordinate RMSProp with `A = A_sym`, `h = 0.1`, `beta = 0.98`, `eps = 1e-7`, `x0 = (400, -300, 200)` and `v0 = 0`, run for 50,000 updates:

```
g = A x,   v' = 0.98 v + 0.02 g*g,   x' = x - h g / (sqrt(v') + 1e-7)
```

The three panels show:
- (a) the first 6,000 states;
- (b) the final 20,000 states;
- (c) the loss `L(x_k) = x_k^T A x_k / 2` through `k = 7,700`.

The library function is `rmsprop_dynamics.ensemble.adaptive.fixed_rate_trajectory`.

## Inputs and outputs

| | |
|---|---|
| Input | `inputs/frozen/model/exact_model.json` |
| Output | `data/fixed_rate_trajectory.npz` with `x` (50001,3) and `loss` (50001,) |
| Output | `figures/fixed_learning_rate_trajectory.pdf` |
| Runtime | about 1 s (quick mode: 10,000 updates) |

## Options

Every number used is an `Options` field, with defaults set to the caption and legacy values: `h`, `steps` (and `quick_steps`), `x0`, `v0`, `one_minus_beta` (`'literal'` 0.02, as in the legacy script), `loss_rounding`, the panel windows (`first_states`, `last_states`, `loss_through`), `view`, `figsize` and `dpi`.

## Verification

The checks and their results are listed in [`docs/VERIFICATION_REPORT.md`](../../../docs/VERIFICATION_REPORT.md).

| Check | Mode | Reference |
|---|---|---|
| `h = 0.1`, `x0 = (400,-300,200)` | config | caption |
| panel windows 6,000 / 20,000 / 7,700 | config | caption (full run only) |
| trajectory `x` | bitwise, decisive | content SHA-256 of the legacy `A_sym_fixed_h01_trajectory.npz` |
| `loss` | bitwise, non-decisive by default | same file |

**Why the loss check is non-decisive by default.** The legacy loss went through NumPy's BLAS (Accelerate), whose rounding is platform-dependent, and a few values differ in the last bit from the portable left-to-right sum used here. With `loss_rounding='numpy_matmul'` the legacy expression is evaluated, and this check becomes decisive. On the legacy platform it then passes.

Evidence: REPRODUCIBLE_FLOATING_POINT.

**Legacy source:** `investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_asym_adaptive.py`, function `fixed()`.
