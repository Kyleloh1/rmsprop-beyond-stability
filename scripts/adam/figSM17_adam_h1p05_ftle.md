# Figure SM17: leading FTLE versus beta1 at h = 1.05e-6

- **Paper:** supplement Figure SM17, label `fig:supp-adam_fixed_h1p05_beta1_ftle`, asset `Adam/adam_fixed_h1p05_beta1_ftle.pdf`. The caption places the linear stability boundary of the origin at `beta1 ~ 0.72203` and flags the rounding-sensitive estimate at `beta1 = 0.76`.
- **Run:** `python reproduce.py run figSM17_adam_h1p05_ftle`. It requires `compute_adam_gallery`.

## Computation

- **Exponents.** The FTLE scan of `compute_adam_gallery` (`PAPER_FTLE_SCAN`) starts each sample at `X = (0.3, 0.4, -0.3)`, `M = W = 0`, discards 100,000 iterates of `G_beta1` and measures the leading FTLE over the next 10^7 iterates, for `beta1 = 0, .01, ..., .80` (Section SM8.2). The figure draws the scan computed with the fused multiply-adds of the legacy clang build (`fp_contract='legacy_clang'`), with math-text tick labels and STIX text (`style='paper'`, design width 468 pt).
- **Dashed line.** Computed, not typed in. Solving the linear stability boundary of the origin, `h = 2 eps (1+beta1)/((1-beta1) lambda_max)` (Section SM9.6), for `beta1` gives

  ```
  beta1* = (h lambda_max - 2 eps)/(h lambda_max + 2 eps) = 0.7220291869...   (h = 1.05e-6, lambda_max of A_sym)
  ```

At `beta1 = 0.76` the spatial and momentum coordinates are subnormal after the discard, and the estimate depends on whether multiply-adds are fused (see `docs/CONVENTIONS.md`). The workflow records this point as a warn.

## Inputs and outputs

| | |
|---|---|
| Input | `outputs/compute_adam_gallery/data/adam_ftle_scan_legacy_clang.npz` (plotted) and `adam_ftle_scan.npz` (FMA-free, used by the checks) |
| Input | `inputs/frozen/model/exact_model.json` |
| Output | `figures/adam_fixed_h1p05_beta1_ftle.pdf` |

## Checks

| Check | Mode | Reference |
|---|---|---|
| `h`, scan grid (count, first, last) | config | caption |
| `beta1*` rounds to `0.72203` | rounds_to (analytic) | caption |
| FTLE < 0 for every `beta1 > beta1*` | exact | origin stability above `beta1*` |
| burn / measure (full run) | config | `reference/printed_values/figSM17_adam_h1p05_ftle.json` `paper_caption` |
| at the sampled momenta above `beta1*`, the spatial-momentum eigenvalues of the origin linearization are conjugate pairs (full run) | exact | Adam origin linearization |
| the FMA-free FTLE above `beta1*` agrees with `0.5 log(beta1)` within `4e-5` (full run) | tolerance | Adam origin linearization |
| plotted and FMA-free estimates above `beta1*` agree within `1e-9`; momenta where they differ are recorded as a warn (full run) | tolerance | Figure SM17 |

The checks and their results are listed in [`docs/VERIFICATION_REPORT.md`](../../docs/VERIFICATION_REPORT.md).

Evidence: REPRODUCIBLE_FLOATING_POINT (finite-time exponents).

**Legacy source:** `plot_asym_adam_atlas_gallery.py` (`ftle`), where `0.72203` was hard-coded, and `asym_adam_gallery.cpp`.
