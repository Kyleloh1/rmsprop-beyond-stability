# Shared: autonomous-Adam (h, beta1) atlas

- **Used by:** Figure 18 (`fig:adam-h-beta1-diagram`, asset `Adam/h_beta1_atlas.pdf`) and the three exponents printed for Figure 16 (`fig:adam-small-chaos`).
- **Run:** `python reproduce.py run adam_atlas [--quick]`

## Computation

The autonomous Adam map `G_beta1` with `A = A_sym`, `beta2 = 0.98`, `eps = 1e-7` (state `(X, M, W)`):

```
g = A X,  M' = beta1 M + (1-beta1) g,  W' = sqrt(beta2 W*W + (1-beta2) g*g),  X' = X - M'/(W' + eps/h)
```

`kernels.adam.adam_atlas` samples a 195 x 181 grid:
- learning rates `(0.10 + 3.10 i/192) 1e-6`, `i = 0..192`, plus `1.92e-6` and `3.00e-6`;
- momenta `beta1 = 0.9 k/180`, `k = 0..180`.

Each sample starts at `X = (0.3, 0.4, -0.3)`, `M = 0`, `W = (0.2, 0.2, 0.2)`, discards 12,000 G steps and uses 8,000 more for the leading FTLE (per G step) and for the recurrence errors `e1`, `e2` of the final 128 states. The classes are those of main.tex eq. (two-parameter-classification): origin, period two, invariant circle or torus, chaotic, other.

## Inputs and outputs

| | |
|---|---|
| Input | `inputs/frozen/model/exact_model.json` |
| Output | `data/adam_atlas.npz`: `h_grid`, `beta1_grid`, and per row `h`, `beta1`, `ftle`, `e1`, `e2`, `kind`, `status` (legacy row order, outer loop beta1; `status` bit 1 = non-finite final state or tail, bit 2 = tangent reset) |
| Output | `data/atlas_counts.json` |
| Output | `data/adam_atlas_legacy_clang.npz`: the same arrays under `fp_contract='legacy_clang'` |
| Runtime | 8.8 s, quick 0.2 s (latest receipts; wall time depends on machine load) on 4 threads for both arithmetics (quick: 27 x 19 grid) |

## FMA and what is compared

The legacy `A_sym_adam_atlas.bin` came from a clang build with the default `-ffp-contract=on`, which fuses multiply-adds. Rebuilding the unmodified legacy source that way reproduces the legacy file byte for byte. Rebuilding it with `-ffp-contract=off` reproduces the output of this FMA-free kernel byte for byte. The FMA change alone moves 609 of the 35,295 cells between the circle/torus and chaotic classes, with a net count change of 7.

| Check | Mode | Reference | Full-run result |
|---|---|---|---|
| start, windows, thresholds, extra h, grid 195 x 181 | config | caption values in reference_values.json | pass |
| no diverged cell (all final states and tails finite) | exact | kernel status | pass (0 cells; 0 tangent resets) |
| cells with `h <= 0.95 h*(beta1)` are origin; none with `h >= 1.1 h*(beta1)` | exact | Bock-Weiss threshold | pass |
| class counts within max(1% of the printed count, 3 cells) of 6,867 / 1,975 / 7,074 / 19,348 / 31 | statistical | main.tex Section 8; bands in reference_values.json | pass (6,867 / 1,975 / 7,067 / 19,355 / 31) |
| counts equal the FMA-free rebuild counts | bitwise, non-decisive | rebuild counts | pass on arm64 |
| per-cell class agreement with the legacy map >= 97% | statistical | legacy `A_sym_adam_atlas.bin` | pass (98.27%) |
| bytes equal the legacy file | bitwise, non-decisive | legacy sha256 | warn (FMA) |
| bytes equal the FMA-free rebuild | bitwise, non-decisive | rebuild sha256 | pass on arm64 |
| `legacy_clang` bytes equal the legacy file | bitwise, decisive | legacy sha256 | pass |
| `legacy_clang` class counts equal 6,867 / 1,975 / 7,074 / 19,348 / 31 | exact | main.tex Section 8 | pass |
| `legacy_clang` exponents at `h = 1.92e-6`, `beta1 = 0, .01, .02` round to 0.00155, 0.00331, 0.00637 and equal the legacy rows | rounds_to, exact | main.tex Section 8; legacy atlas rows | pass |

## Legacy arithmetic tier (`fp_contract='legacy_clang'`)

The atlas is also computed with the fused multiply-adds that the legacy Apple clang build applied (see the `kernels/adam.py` docstring). This reproduces the legacy `A_sym_adam_atlas.bin` byte for byte, including the printed counts and exponents. The tier exists only to reproduce the published array. The FMA-free computation is the reference arithmetic and feeds Figure 18 by default. `Options.legacy_clang=False` skips the tier.

## Notes

- **Classification.** The kernel's five-class rule is identical to `diagnostics.survey.classify_two_parameter`, which `tests/test_adam.py` checks on atlas output.
- **Recurrence quirk.** As in the RMSProp (h, beta) atlas, both recurrence lags are formed for k = 2..127 only. Lag 1 therefore omits the pair (q_1, q_0), a legacy quirk kept for bitwise reproduction.
- **The 31 "other" cells.** They have exponents between -1e-3 and 0 without period-one or period-two recurrence. They are slowly contracting orbits, not diverged ones: the status check finds no non-finite state.
- **Reference values.** Built from the legacy data by `maintainers/reference_builders/build_reference_values_adam.py`.

Evidence: REPRODUCIBLE_FLOATING_POINT. The classes are finite-time floating-point diagnostics. They do not prove chaos, invariant tori or attraction.

**Legacy source:** `investigations/symmetric_routes_to_chaos_2026-09-27/code/asym_adam_atlas.cpp`; counts from `plot_asym_adam_atlas_gallery.py` (`atlas`).
