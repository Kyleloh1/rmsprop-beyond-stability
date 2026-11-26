# autonomous-Adam (h, beta1) atlas

- **Used by:** Figure 17 (`fig:adam-h-beta1-diagram`, asset `Adam/h_beta1_atlas.pdf`).
- **Run:** `python reproduce.py run compute_adam_atlas`.

## Computation

The autonomous Adam map `G_beta1` with `A = A_sym`, `beta2 = 0.98`, `eps = 1e-7` (state `(X, M, W)`):

```
g = A X,  M' = beta1 M + (1-beta1) g,  W' = sqrt(beta2 W*W + (1-beta2) g*g),  X' = X - M'/(W' + eps/h)
```

The workflow recomputes the survey of Section 9 with `diagnostics.paper_survey` on the 195 x 181 grid of Table SM2, read from `inputs/frozen/surveys/A_standard_grid.npz`:
- learning rates `(0.10 + 3.10 i/192) 1e-6`, `i = 0..192`, plus `1.92e-6` and `3.00e-6`;
- momenta `beta1 = 0.9 k/180`, `k = 0..180`.

Each grid point starts at `X = (0.3, 0.4, -0.3)`, `M = W = 0`, discards 100,000 iterates of `G_beta1` and measures the leading FTLE over the next 10^7 iterates, recording the running log sum every 10^6 measured iterates. The map uses the fused multiply-adds of the legacy Apple clang build (`fp_contract='legacy_clang'`, see the `kernels/adam.py` docstring). The return errors use the final 128 states, and the classes follow `eq:survey-classification` (FTLE cutoff `2e-4`, return cutoff `1e-6`). The manuscript counts are 6,868 / 1,999 / 8,422 / 18,006 (origin, period two, torus, chaotic).

As in the RMSProp (h, beta) atlas, both recurrence lags are formed for k = 2..127 only. Lag 1 therefore omits the pair (q_1, q_0), a legacy quirk kept for bitwise reproduction.

## Inputs and outputs

| | |
|---|---|
| Input | `inputs/frozen/model/exact_model.json` |
| Input | `inputs/frozen/surveys/A_standard_grid.npz` |
| Output | `data/paper_survey.npz`: `h`, `beta1`, `standard_ftle`, `standard_e1`, `standard_e2`, `z0`, `state_status`, `ftle_status`, `selected_kind`, `cumulative_log_sums`, `measured_ends` and the block diagnostics |
| Quick mode | 3,000 discarded and 2,000 measured iterates, with the log sum recorded every 1,000 |

## Checks

Every trajectory must stay finite, and the last recorded log sum divided by the window must equal the FTLE. A full run also checks the following.
- The FTLE, return errors, classes and recorded log sums equal the saved arrays of the 10^7-iteration survey bit for bit (`inputs/frozen/checksums/survey_array_hashes.json`).
- The class counts are 6,868 / 1,999 / 8,422 / 18,006 / 0.
- When the discard grows from 50,000 to 100,000, 60 samples change class, all from chaotic to torus.
- 702 chaotic samples have their last five block FTLEs within `2e-5` of zero, and each of them has an FTLE above `4e-4` over the first five blocks.
- 8 torus samples have every block FTLE above `2e-5` and 1 has every block FTLE below `-2e-5`.

The checks and their results are listed in [`docs/VERIFICATION_REPORT.md`](../../../docs/VERIFICATION_REPORT.md).

Evidence: REPRODUCIBLE_FLOATING_POINT. The classes are finite-time floating-point diagnostics. They do not prove chaos, invariant tori or attraction.

**Legacy source:** `investigations/symmetric_routes_to_chaos_2026-09-27/code/asym_adam_atlas.cpp`; the survey protocol follows `a_current_draft_paper/reports/survey_rule_optimization_2026-10-07/optimize.py` (`adam_warmed`).
