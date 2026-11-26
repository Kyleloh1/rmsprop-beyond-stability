# autonomous-Adam orbit galleries and the h = 1.05e-6 FTLE scan

- **Used by:** Figures SM11-SM16 (orbits) and Figure SM17 (FTLE scan).
- **Run:** `python reproduce.py run compute_adam_gallery`.

## Computation

- **Orbits** (`kernels.adam.adam_gallery`). There are 46 orbits of `G_beta1` with `A = A_sym`:
  - `h = 1.92e-6` with `beta1 = 0, .01, .02, .025, .05, .10, .15, .20, .25, .30, .4, .5, .6, .7, .8, .9`;
  - `h = 3e-6` with the same list without `.025`;
  - `h = 1.05e-6` with `beta1 = 0, .02, .10, .30, .50, .65, .70, .72, .73, .270, .272, .274, .276, .278, .280`.

  Each orbit starts at `X = (0.3, 0.4, -0.3)`, `M = W = 0` and discards 100,000 iterates of `G_beta1`. It then runs 240,000 more (50,000 at `h = 1.05e-6`) and stores `(X1, X2)` of the final 50,000. These are the windows of Table SM10.
- **FTLE scan** (`kernels.adam.adam_ftle_scan`, `PAPER_FTLE_SCAN`). At `h = 1.05e-6` and `beta1 = 0, .01, ..., .80`, each sample starts at the same state, discards 100,000 iterates of `G_beta1` and measures the leading FTLE per G step over the next 10^7, with the gallery program's norm guard.

## Legacy arithmetic tier (`fp_contract='legacy_clang'`)

The orbits and the scan are computed twice, once in the FMA-free arithmetic and once with the fused multiply-adds that the legacy Apple clang build applied (see the `kernels/adam.py` docstring). The figure workflows draw the `legacy_clang` arrays. `Options.legacy_clang=False` skips the tier.

## Inputs and outputs

| | |
|---|---|
| Input | `inputs/frozen/model/exact_model.json` |
| Output | `data/adam_gallery.npz`: `h`, `beta1`, `burn`, `measure`, `kept`, `xy (46, 50000, 2)` (read with `kernels.adam.load_gallery`) |
| Output | `data/adam_ftle_scan.npz`: `beta1 (81,)`, `ftle (81,)`, `h`, `burn`, `measure` |
| Output | `data/adam_gallery_legacy_clang.npz`, `data/adam_ftle_scan_legacy_clang.npz`: the same under `fp_contract='legacy_clang'` |
| Quick mode | orbits discard 2,000 steps, run 6,000 more (4,000 at `h = 1.05e-6`) and keep 4,000; the scan discards 3,000 and measures 2,000 |

## Checks

| Check | Mode | Reference |
|---|---|---|
| groups, start, scan grid; in a full run also the orbit windows and the scan window | config | caption values in `reference/printed_values/compute_adam_gallery.json`; Section 6.1 for the start |
| FTLE < 0 for every `beta1 > beta1*` (0.72203, analytic) | exact | origin stability above `beta1*` |
| orbit arrays in both arithmetics (full run) | bitwise | content hashes of the independent zero-memory manuscript run of 2026-11-18 |
| both FTLE scans (full run) | bitwise | saved 10^7-iteration arrays |

The checks and their results are listed in [`docs/VERIFICATION_REPORT.md`](../../docs/VERIFICATION_REPORT.md).

The reference values are built by `build_reference_values_adam.py` (a maintainer script, not distributed).

Evidence: REPRODUCIBLE_FLOATING_POINT. The data are floating-point orbits and finite-time exponents.

**Legacy source:** `investigations/symmetric_routes_to_chaos_2026-09-27/code/asym_adam_gallery.cpp`.
