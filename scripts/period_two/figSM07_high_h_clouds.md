# Figure SM7: normalized orbit clouds at large h

- **Paper:** `supplement.tex`, label `fig:high-h-clouds`, asset `high-h/high_h_normalized_clouds.pdf`.
- **Run:** `python reproduce.py run figSM07_high_h_clouds`.

## Computation

- **Orbits.** For `h` in `{2.4e-6, 6.654e-6, 1e-5, 1e-4, 1e-2, 1}`, one orbit of the epsilon-outside map (`A = A_sym`, `1-beta = 1.0-0.98`, `Options.one_minus_beta = 'runtime'`) from `X = (0.3, 0.4, -0.3)`, `W = 0` is sampled after every P return for P returns 50,001 to 75,000: a 100,000-step transient and a 50,000-step window. The library function is `kernels.trajectories`.
- **Plotted states.** The legacy script completed the odd parity, interleaved both classes and plotted every fourth of the last 20,000 G states. Because 4 and 20,000 are even, every plotted state is a P-sampled (even-parity) state: `even[-10000::2]`. The odd parity never enters the figure, so it is not computed. For an odd stride (not used by the paper), the odd parity is completed with the FMA-free step and the legacy literal `0.02`.
- **Saturation check.** A supplementary check quantifies the caption's "approximately saturated spatial scale". The relative range of the centered 95% radius of the plotted X states over `h` in `{1e-4, 1e-2, 1}` (`kernels.sweeps.centered_radius`) must be at most 5%. It is 3.4%.

## Inputs and outputs

| | |
|---|---|
| Input | `inputs/frozen/model/exact_model.json` |
| Output | `data/high_h_clouds.npz`: `h`, `even` (6,25000,6), `plotted` (6,5000,3), `plotted_radius` |
| Output | `figures/high_h_normalized_clouds.pdf` |
| Runtime | under 1 s. Quick mode (`quick_last_return = 16,000`, `quick_window = 4,000`, `quick_plotted_last = 4,000`) takes under 1 s. |

## Verification

The checks and their results are listed in [`docs/VERIFICATION_REPORT.md`](../../docs/VERIFICATION_REPORT.md).

| Check | Mode | Reference |
|---|---|---|
| six `h` values; every 4th of the last 20,000 G states; 50,000-step window; 100,000-step transient | config | caption |
| trajectory 1-beta `1.0-0.98` | config | legacy `kernel.cpp` |
| only P-sampled (even-parity) states are drawn | config | depends only on the stride and window options |
| the saturation check uses all three requested `h` | exact | |
| saturation of the plotted radius at large `h` | statistical | caption |
| even-parity samples | info | The legacy script saved no arrays for this figure. |
| arrays of `high_h_clouds.npz` | bitwise | content SHA-256 of the zero-memory manuscript run of 2026-11-18 (`inputs/frozen/checksums/array_hashes_zero_memory.json`) |
| page size of the figure; every plotted state inside `plot_window` | tolerance, exact | submitted asset |

**Figure.** The layout reproduces `a_current_draft_paper/reports/figure_fixes_2026-11-18/sm6_sm10/make_sm6.py`:
- the canvas is the printed size, 0.95 x 6.151 in = 420.73 pt by 3.27 in, with 9 pt STIX text, saved uncropped (`fixed_page=True`, `plotting.paper_rmsprop.pin_page`), rasterized at 600 dpi;
- one window `[-2, 2]^2` for all panels (`plot_window`; the plotted states reach `|X_2| = 1.803`), ticks `-1, 0, 1`, shared axes with labels on the outer panels only;
- darker clouds: marker area 0.5 pt^2, alpha 0.6, colour `#145a87`;
- titles `h = 2.4x10^-6, 6.654x10^-6, 10^-5, 10^-4, 10^-2, 1` (`title_style='power_of_ten'`);
- axes and tick widths 0.6 pt, tick length 2.5 pt, tick pad 2 pt, title pad 3 pt, label pad 1.5 pt (`rc_overrides`, `tick_params`).

The regenerated PDF has the page size of the submitted asset (420.73 x 235.44 pt) and is pixel-identical to it at 110 dpi.

Reference values come from `reference/printed_values/figSM07_high_h_clouds.json`, built by `build_reference_values_sweeps.py` (a maintainer script, not distributed).

Evidence: REPRODUCIBLE_FLOATING_POINT.

**Legacy source:** `investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_asym_supplement_nonadam.py`, function `high_h`.
