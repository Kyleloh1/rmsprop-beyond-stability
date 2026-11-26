# Shared: autonomous-Adam orbit galleries and the h = 1.05e-6 FTLE scan

- **Used by:** Figures SM11-SM16 (orbits), Figure SM17 (FTLE scan) and the v1 panels A-E of Figure 17. In the 2026-09-30 manuscript these were Figures S7-S10, S12 and S13, Figure S14 and the portraits A-E of Figure 18. The orbits also feed the extras workflows `adam_small_momentum_attractors` (2026-09-30 Figure 16) and `adam_h1p92_small_beta1` (2026-09-30 Figure S15).
- **Run:** `python reproduce.py run adam_gallery`.

## Manuscript protocol (`reproduce.py run`)

Every orbit starts at `X = (0.3, 0.4, -0.3)`, `M = W = 0`. The orbit windows are those of Table SM10: 100,000 discarded iterates of `G_beta1`, then 240,000 more (50,000 at `h = 1.05e-6`). The FTLE scan (`PAPER_FTLE_SCAN`) measures the leading FTLE at each of `beta1 = 0, .01, ..., .80` over 10^7 iterates of `G_beta1` after 100,000 discarded ones, in both arithmetic tiers. The full manuscript run checks both scans bit for bit against the saved 10^7-iteration arrays. The sections below describe the non-paper (v1) defaults.

## Computation

- **Orbits** (`kernels.adam.adam_gallery`). There are 46 orbits of `G_beta1` with `A = A_sym`:
  - `h = 1.92e-6` with `beta1 = 0, .01, .02, .025, .05, .10, .15, .20, .25, .30, .4, .5, .6, .7, .8, .9`;
  - `h = 3e-6` with the same list without `.025`;
  - `h = 1.05e-6` with `beta1 = 0, .02, .10, .30, .50, .65, .70, .72, .73, .270, .272, .274, .276, .278, .280`.

  Each orbit starts at `X = (0.3, 0.4, -0.3)`, `M = 0`, `W = (0.2, 0.2, 0.2)` and discards 100,000 G steps. It then runs 240,000 more (50,000 at `h = 1.05e-6`) and stores `(X1, X2)` of the final 50,000.
- **FTLE scan** (`kernels.adam.adam_ftle_scan`). In the v1 defaults, at `h = 1.05e-6`, `beta1 = 0, .01, ..., .80`, the leading FTLE per G step is measured over 20,000 steps after 30,000 discarded ones, with the gallery program's norm guard.

## Inputs and outputs

| | |
|---|---|
| Input | `inputs/frozen/model/exact_model.json` |
| Output | `data/adam_gallery.npz`: `h`, `beta1`, `burn`, `measure`, `kept`, `xy (46, 50000, 2)` (read with `kernels.adam.load_gallery`) |
| Output | `data/adam_ftle_scan.npz`: `beta1 (81,)`, `ftle (81,)`, `h`, `burn`, `measure` |
| Output | `data/panel_statistics.json` |
| Output | `data/adam_gallery_legacy_clang.npz`, `data/adam_ftle_scan_legacy_clang.npz`: the same under `fp_contract='legacy_clang'` |
| Runtime | 1.9 s, quick 0.2 s (latest receipts; wall time depends on machine load) on 4 threads for both arithmetics (quick: 2,000 + 6,000 steps) |

## Verification

| Check | Mode | Full-run result |
|---|---|---|
| groups, start, windows, scan grid | config (caption values in reference_values.json) | pass |
| FTLE < 0 for every `beta1 > beta1*` (0.72203, analytic) | exact | pass |
| exponents above `beta1*` equal the legacy values to 1e-10 | tolerance | pass |
| scan grid equals the legacy grid (required before the momentum-wise comparisons) | exact | pass |
| number of chaotic scan momenta below `beta1*` within 4 of the legacy 19 | statistical | pass (17) |
| per orbit: mean and std of X1, X2 within 2% of the legacy scale | statistical | pass (worst 0.34%) |
| per orbit: occupied cells of a 200 x 200 grid over the legacy box within a factor 1.33 | statistical | pass for 38 non-trivial orbits; **warn** (non-decisive) for the rounding-sensitive `h = 1.05e-6`, `beta1 = 0` (ratio 1.75) and `beta1 = 0.272` (ratio 1.79) |
| bytes equal the legacy `.bin` files | bitwise, non-decisive | warn (FMA) |
| bytes equal the FMA-free rebuild of the legacy source | bitwise, non-decisive | pass |
| `legacy_clang` orbit bytes equal `A_sym_adam_gallery.bin` | bitwise, decisive | pass |
| `legacy_clang` scan bytes equal `A_sym_adam_h105_ftle.bin` | bitwise, decisive | pass |
| `legacy_clang` orbits at `h = 1.05e-6`, `beta1 = 0, 0.272` equal the legacy orbits (content SHA-256) | bitwise, decisive | pass |

The legacy files came from an FMA-contracted build (see `workflows/adam/adam_atlas/README.md`). The two warned orbits are not transients. From the caption's start, the FMA-contracted and FMA-free computations settle on different coexisting attractors, and each stays on its own attractor for at least 20 million steps. At `beta1 = 0` the legacy orbit is a thin invariant curve (median nearest-neighbour spacing 3.2e-4) and the FMA-free orbit a thicker band (1.8e-3). Both have near-zero exponents. The 2026-09-30 panels (Figure 18 A, S12 at `beta1 = 0`, S13 at `beta1 = 0.272`, now Figure 17 A, SM15 and SM16) therefore show one of two rounding-dependent outcomes.

## Legacy arithmetic tier (`fp_contract='legacy_clang'`)

The orbits and the scan are also computed with the fused multiply-adds that the legacy Apple clang build applied (see the `kernels/adam.py` docstring). The result reproduces both legacy files byte for byte, including the two rounding-sensitive orbits. The tier exists only to reproduce the published arrays. The FMA-free arrays are the reference arithmetic and feed the figures by default. The figure workflows take `Options(fp_contract='legacy_clang')` to regenerate the published panels exactly. The figure workflows of the 2026-09-30 Figures 16 and 18, S12 and S13 also draw a `*_legacy_clang.pdf` companion by default. `Options.legacy_clang=False` skips the tier.

The panel statistics and their calibration are implemented in `diagnostics/clouds.py`. The reference values are built from the legacy data by `build_reference_values_adam.py` (a maintainer script, not distributed).

Evidence: REPRODUCIBLE_FLOATING_POINT. The data are floating-point orbits and finite-time exponents.

**Legacy source:** `investigations/symmetric_routes_to_chaos_2026-09-27/code/asym_adam_gallery.cpp`.
