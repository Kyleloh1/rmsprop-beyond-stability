# Figure S14: leading FTLE versus beta1 at h = 1.05e-6

- **Paper:** supplement Figure S14, label `fig:supp-adam_fixed_h1p05_beta1_ftle`, asset `Adam/adam_fixed_h1p05_beta1_ftle.pdf`. The caption places the origin-stability boundary at `beta1 ~ 0.72203`.
- **Run:** `python reproduce.py run adam_h1p05_ftle [--quick]`. It requires `adam_gallery`.

## Computation

- **Exponents.** The FTLE scan of `workflows/shared/adam_gallery`: `beta1 = 0, .01, ..., .80`, 30,000 discarded and 20,000 measured G steps, with the gallery program's norm guard.
- **Dashed line.** Computed, not typed in. Solving the Bock-Weiss threshold `h = 2 eps (1+beta1)/((1-beta1) lambda_max)` for `beta1` gives

  ```
  beta1* = (h lambda_max - 2 eps)/(h lambda_max + 2 eps) = 0.7220291869...   (h = 1.05e-6, lambda_max of A_sym)
  ```

## Verification (full run)

| Check | Mode | Result |
|---|---|---|
| `h`, grid, burn, measure | config | pass |
| `beta1*` rounds to `0.72203` | rounds_to (analytic) | pass |
| FTLE < 0 for every `beta1 > beta1*` | exact | pass |
| scan grid equals the legacy grid (checked before any momentum-wise comparison) | exact | pass |
| those exponents equal the legacy values | tolerance 1e-10 | pass |
| number of momenta below `beta1*` with FTLE > 1e-3 within 4 of legacy (19) | statistical | pass (17; the `beta1 = 0.04` and `0.27` orbits settle differently without FMA) |

With `fp_contract='legacy_clang'` the workflow plots the scan recomputed with the fused multiply-adds of the legacy clang build. That regenerates the published curve exactly (decisive bitwise check against the legacy file hash; verified). The default `'off'` is the FMA-free reference arithmetic.

| | |
|---|---|
| Input | `outputs/adam_gallery/v1/data/adam_ftle_scan.npz` (or `adam_ftle_scan_legacy_clang.npz`) |
| Output | `figures/adam_fixed_h1p05_beta1_ftle.pdf` |
| Runtime | 0.1 s, quick 0.1 s (latest receipts; wall time depends on machine load) |

Evidence: REPRODUCIBLE_FLOATING_POINT (finite-time exponents).

**Legacy source:** `plot_asym_adam_atlas_gallery.py` (`ftle`), where `0.72203` was hard-coded, and `asym_adam_gallery.cpp`.
