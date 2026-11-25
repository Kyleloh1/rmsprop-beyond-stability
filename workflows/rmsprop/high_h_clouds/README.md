# Figure S4: normalized orbit clouds at large h

- **Paper:** `supplemetary.tex`, label `fig:high-h-clouds`, asset `high-h/high_h_normalized_clouds.pdf`.
- **Run:** `python reproduce.py run high_h_clouds [--quick]`

## Computation

- **Orbits.** For `h` in `{2.4e-6, 6.654e-6, 1e-5, 1e-4, 1e-2, 1}`, one orbit of the epsilon-outside map (`A = A_sym`, `1-beta = 1.0-0.98`, `Options.one_minus_beta = 'runtime'`) from the canonical start is sampled after every P return for P returns 50,001 to 75,000: a 100,000-step transient and a 50,000-step window. The library function is `kernels.trajectories`.
- **Plotted states.** The legacy script completed the odd parity, interleaved both classes and plotted every fourth of the last 20,000 G states. Because 4 and 20,000 are even, every plotted state is a P-sampled (even-parity) state: `even[-10000::2]`. The odd parity never enters the published figure, so it is not computed. For an odd stride (not used by the paper), the odd parity is completed with the FMA-free step and the legacy literal `0.02`.
- **Saturation check.** A supplementary check quantifies the caption's "approximately saturated spatial scale". The relative range of the centered 95% radius of the plotted X states over `h` in `{1e-4, 1e-2, 1}` (`kernels.sweeps.centered_radius`) must be at most 5%. It is 1.35%.

## Inputs and outputs

| | |
|---|---|
| Input | `inputs/frozen/model/exact_model.json` |
| Output | `data/high_h_clouds.npz`: `h`, `even` (6,25000,6), `plotted` (6,5000,3), `plotted_radius` |
| Output | `figures/high_h_normalized_clouds.pdf` |
| Runtime | under 1 s. Quick mode (`quick_last_return = 16,000`, `quick_window = 4,000`, `quick_plotted_last = 4,000`) takes under 1 s. |

## Verification (latest full run: 9 pass, 1 info)

| Check | Mode | Reference |
|---|---|---|
| six `h` values; every 4th of the last 20,000 G states; 50,000-step window; 100,000-step transient | config | caption |
| trajectory 1-beta `1.0-0.98` | config | legacy `kernel.cpp` |
| only P-sampled (even-parity) states are drawn, as published | config | depends only on the stride and window options |
| the saturation check uses all three requested `h` | exact | |
| saturation of the plotted radius at large `h` | statistical | caption |
| even-parity samples | info | The legacy script saved no arrays for this figure. |
| plotted states | bitwise | content SHA-256 of the array drawn in the submitted figure (`outputs/figS04_high_h_clouds/v1/data/high_h_clouds.npz` at tag `pre-release-2026-11-18`) |
| page size of the paper figure; every plotted state inside `plot_window` (only with `style='paper'`) | tolerance, exact | submitted asset |

The paper run records 12 pass, 1 info.

**Figure.** The published PDF was written by Matplotlib 3.11.0 (`/opt/anaconda3`); this workflow uses the pinned 3.9.2, and the small pixel differences come from that. Drawing this workflow's arrays with the legacy plotting code under Matplotlib 3.11.0 reproduces the published PDF pixel for pixel at the comparison resolution.

**Submitted manuscript (`python reproduce.py paper high_h_clouds`).** `PAPER_OPTIONS` reproduces `a_current_draft_paper/reports/figure_fixes_2026-11-18/sm6_sm10/make_sm6.py`, with the same plotted states:
- the canvas is the printed size, 0.95 x 6.151 in = 420.73 pt by 3.27 in, with 9 pt STIX text, saved uncropped (`fixed_page=True`, `plotting.paper_rmsprop.pin_page`), rasterized at 600 dpi;
- one window `[-2, 2]^2` for all panels (`plot_window`; the states reach `|X_2| = 1.862`), ticks `-1, 0, 1`, shared axes with labels on the outer panels only;
- darker clouds: marker area 0.5 pt^2, alpha 0.6, colour `#145a87`;
- titles `h = 2.4x10^-6, 6.654x10^-6, 10^-5, 10^-4, 10^-2, 1` (`title_style='power_of_ten'`);
- axes and tick widths 0.6 pt, tick length 2.5 pt, tick pad 2 pt, title pad 3 pt, label pad 1.5 pt (`rc_overrides`, `tick_params`).

The regenerated PDF has the page size of the submitted asset (420.73 x 235.44 pt) and is pixel-identical to it at 110 dpi.

Reference values come from `reference_values.json`, built by `maintainers/reference_builders/build_reference_values_sweeps.py`.

Evidence: REPRODUCIBLE_FLOATING_POINT.

**Legacy source:** `investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_asym_supplement_nonadam.py`, function `high_h`.
