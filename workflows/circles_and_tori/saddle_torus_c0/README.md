# Figure SM6: the saddle torus and the circle C0 (Section SM5)

- **Paper:** `supplement.tex`, label `fig:saddle-torus-c0`, asset `Multistability/saddle_torus_c0.pdf`.
- **Requires:** `tori_h1p0514`, `circles_h1p0514`.
- **Run:** `python reproduce.py run saddle_torus_c0`.

## Computation

All objects are A_sym solutions at `h = H_COMMON`, with `P = G o G` (`1 - beta` from `Options.one_minus_beta = 'runtime'`).

**(a) Saddle torus.** The saddle torus of `tori_h1p0514`, resampled to 512 x 192, is drawn in `Options.coordinates` (W1, W2, W3), with theta1 lines every 32 theta2 nodes.

**(b) Circle C0.** Component `K1` of the circle `C0` from `circles_h1p0514`, resampled to 4096 nodes with `circles.fourier.resample`.

**Insets.** Both insets show the local section `X1 = cut` in `Options.inset_coordinates` (W1, W3).
- The torus inset shows the torus section curve, taken from `tori_h1p0514` `data/sections.npz`.
- The circle inset shows the section of `K1`, computed by `tori.section.circle_section` with `circles.fourier.evaluate_grid`. Sign changes are bracketed on 2049 nodes in either direction, refined by Brent's method, and filtered to `X2 > -0.5`.

**Figure gate (legacy).** The torus off-grid defect and the C0 off-grid defect (`circles.quality.circle_quality`) must both be below 1e-10 (quick: 1e-4).

Every number of the legacy drawing code is a documented `Options` field. This includes the 3-D and inset rectangles, `box_zoom` (0.93, the zoom of `set_box_aspect`) and `inset_margin` (0.12, the relative padding of the inset limits). The font preset is `serif_9` with 10 pt titles.

### Published inset versus caption

The caption says "the circle gives two section points". `K1` indeed has two filtered crossings (checked, mode `exact`). The published inset, however, draws only the filtered point nearest the mean of the torus section.

| Option | Behaviour |
|---|---|
| `circle_section_points='nearest'` (default) | reproduces the published figure |
| `circle_section_points='all_filtered'` | draws both filtered points, as the caption describes |

With `'all_filtered'`, the inset limits include the second point, near `(W1, W3) = (0.3348, 0.2431)`, and the torus section shrinks accordingly. Neither the caption nor the figure was changed here.

## Inputs and outputs

| | |
|---|---|
| Inputs | `outputs/tori_h1p0514/v1/data/{saddle_torus.npz, sections.npz}`, `outputs/circles_h1p0514/v1/data/C0.npz` |
| Output | `figures/saddle_torus_c0.pdf` |
| Output | `data/figure_data.npz` (saddle section, all filtered circle section points, drawn indices, cut) |
| Runtime | about 0.7 s (quick: about 0.5 s) |

## Verification

The reference values are written by `build_reference_values_tori.py` (a maintainer script, not distributed).

| Check | Mode | Reference |
|---|---|---|
| torus and C0 off-grid defects < 1e-10 | bound | legacy figure gate |
| `h` hex of torus, sections and C0 | config | caption |
| drawn inset coordinates = W1-W3 | config | caption, `main.tex` line 1584 |
| number of filtered C0 section points = 2 | exact | caption, `main.tex` line 1585 |
| C0 section plane error < 1e-12 | bound | brentq tolerance |
| section cut rounds to 0.18905212 (full only) | rounds_to | caption |
| nearest C0 section point within 1e-8 of the legacy point (full only) | tolerance | `A_sym_h10514_saddle_torus_c0_figure.json` |

The last run gives 8 pass and 2 info (quick: 6 pass).

**Visual comparison.** `reproduce.py figures-compare` gives a normalized pixel RMSE of 0 against the published PDF.

Evidence: REPRODUCIBLE_FLOATING_POINT.

**Legacy source:** `investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_h10514_saddle_torus_c0.py`.
