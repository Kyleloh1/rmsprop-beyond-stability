# Figure SM17: leading FTLE versus beta1 at h = 1.05e-6

- **Paper:** supplement Figure SM17 (Figure S14 of the 2026-09-30 manuscript), label `fig:supp-adam_fixed_h1p05_beta1_ftle`, asset `Adam/adam_fixed_h1p05_beta1_ftle.pdf`. The caption places the linear stability boundary of the origin at `beta1 ~ 0.72203` and flags the rounding-sensitive estimate at `beta1 = 0.76`.
- **Run:** `python reproduce.py run adam_h1p05_ftle`. It requires `adam_gallery`.

## Manuscript protocol (`reproduce.py run`)

The scan of `adam_gallery` in paper mode (`PAPER_FTLE_SCAN`) starts each sample at `X = (0.3, 0.4, -0.3)`, `M = W = 0`, discards 100,000 iterates of `G_beta1` and measures the leading FTLE over the next 10^7 iterates, for `beta1 = 0, .01, ..., .80` (Section SM8.2). This workflow checks that window against `reference_values.json` (`paper_caption`). At `beta1 = 0.76` the spatial and momentum coordinates are subnormal after the discard, and the estimate depends on whether multiply-adds are fused (see `docs/CONVENTIONS.md`). The workflow records this point as a warn. The computation section below describes the non-paper (v1) defaults.

## Computation

- **Exponents.** The v1 FTLE scan of `workflows/adam/adam_gallery`: `beta1 = 0, .01, ..., .80`, 30,000 discarded and 20,000 measured G steps, with the gallery program's norm guard.
- **Dashed line.** Computed, not typed in. Solving the linear stability boundary of the origin, `h = 2 eps (1+beta1)/((1-beta1) lambda_max)` (Section SM9.6), for `beta1` gives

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
