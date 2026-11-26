# Figure SM16: autonomous-Adam orbit clouds at h = 1.05e-6

- **Paper:** supplement Figure SM16, label `fig:supp-adam_fixed_h1p05_beta1_near_0p3_attractors`, asset `Adam/adam_fixed_h1p05_beta1_near_0p3_attractors.pdf`.
- **Run:** `python reproduce.py run figSM16_adam_h1p05_near_0p3`. It requires `compute_adam_gallery`.

## Computation

A thin call of `plotting.adam.run_gallery`. The panels are the `h = 1.05e-6` orbits of `scripts/adam/compute_adam_gallery` at `beta1 = 0.27, 0.272, 0.274, 0.276, 0.278, 0.28`:
- map: `G_beta1` with `A = A_sym`, `beta2 = 0.98`, `eps = 1e-7`;
- start: `X = (0.3, 0.4, -0.3)`, `M = W = 0`;
- window: 100,000 discarded G steps, then 50,000 more.

The orbits are those computed with the fused multiply-adds of the legacy Apple clang build (`fp_contract='legacy_clang'`, `data/adam_gallery_legacy_clang.npz` of `adam_gallery`). `fp_contract='off'` draws the FMA-free orbits of `data/adam_gallery.npz` instead.

Each panel draws the X1-X2 projection of the final 50,000 states. Every fourth G step of each parity class is shown (G steps 0, 4, 8, ... and 1, 5, 9, ...). The panels are in 3 columns on a figure 8.2 in wide with rows of 2.257 in, with STIX text (`style='paper'`, design width 468.0 pt), math-text tick labels and 300 dpi rasterized scatter.

The published PDFs were rendered by Matplotlib 3.11.0, the pinned environment has 3.9.2, so only text glyph placement differs.

## Inputs and outputs

| | |
|---|---|
| Input | `outputs/compute_adam_gallery/data/adam_gallery_legacy_clang.npz` |
| Output | `figures/adam_fixed_h1p05_beta1_near_0p3_attractors.pdf` |

## Checks

| Check | Mode | Reference |
|---|---|---|
| `h`, `beta1` list, plotted stride 4 | config | caption (reference/printed_values/figSM16_adam_h1p05_near_0p3.json `caption`) |
| upstream burn 100,000 / measure 50,000 / kept 50,000 (full run) | config | caption |

The checks and their results are listed in [`docs/VERIFICATION_REPORT.md`](../../docs/VERIFICATION_REPORT.md).

The reference values are built by `build_reference_values_adam.py` (a maintainer script, not distributed).

Evidence: REPRODUCIBLE_FLOATING_POINT. The panels are post-transient floating-point orbit clouds, not validated attractors.

**Legacy source:** `investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_asym_adam_atlas_gallery.py` (`gallery`) and `asym_adam_gallery.cpp`.

## Colouring

The orbit points of both parity classes are drawn in one colour, `#145a87`. `Options(coloring='parity')` draws even G steps in blue and odd G steps in orange instead.
