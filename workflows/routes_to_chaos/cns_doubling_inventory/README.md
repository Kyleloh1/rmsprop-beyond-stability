# Table SM7, primary-circle normal sign brackets

Checks the sampled normal sign brackets for the second through sixth doubling candidates of `C_NS`, and, with the saved evidence, the first sign change of its leading normal Lyapunov exponent. Estimates are per `P = G²`.

Run `python reproduce.py run cns_doubling_inventory` for the manuscript settings. The receipt records input hashes and verification results.

## Saved runs

The runs of 2026-11-24 recompute every published endpoint trial (same circle, phase, frame seed and cocycle grid) after a 100,000 P pull, measured over 10^7 P, from `inputs/frozen/routes_to_chaos/cns_brackets_10m.json`. The first sign change uses the eight stored `C_NS` circles between `0.99245` and `0.9930` and three Newton-corrected secant circles (`cns_first_crossing_10m.json`, `cns_first_sampled_10m.json`).
## Checks

- Each endpoint rounds to Table SM7: `[0.997750, 0.997752]`, `[1.0013690, 1.0013695]`, `[1.00175, 1.00180]`, `[1.001839, 1.0018425]`, `[1.001845, 1.0018475]`; the bracket midpoints round to the main-text values `0.99775`, `1.00137`, `1.0018`, `1.00184`.
- Every trial used a 100,000 P pull and 10^7 measured P, the leading estimates have opposite signs across all trials at the two endpoints, and every archived endpoint keeps its sign.
- First sign change: one sign change among the sampled circles, in `[0.99245, 0.99246]`; every secant circle converged and passes the residual gate `1e-10`; the secant zero recomputed from the refined bracket equals the saved zero and rounds to `0.99245872` (Table SM7) and `0.99246` (main Section 7.1).
- A fresh zero-memory trajectory at `h = 1.001845e-6` is projected onto `C0` (median distance `5e-15`).

## Evidence

The estimates are REPRODUCIBLE_FLOATING_POINT; a sampled sign change is a NUMERICAL_DIAGNOSTIC, not a validated bifurcation.
