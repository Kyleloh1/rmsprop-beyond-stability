# Figure SM6: the saddle torus and the circle C0 (Section SM5)

- **Paper:** `supplement.tex`, label `fig:saddle-torus-c0`, asset `Multistability/saddle_torus_c0.pdf`.
- **Requires:** `compute_tori_h1p0514`, `compute_circles_h1p0514`.
- **Run:** `python reproduce.py run figSM06_saddle_torus_c0`.

## Computation

All objects are A_sym solutions at `h = H_COMMON`, with `P = G o G` (`1 - beta` from `Options.one_minus_beta = 'runtime'`).

**(a) Saddle torus.** The saddle torus of `compute_tori_h1p0514`, resampled to 512 x 192, is drawn in `Options.coordinates` (W1, W2, W3), with theta1 lines every 32 theta2 nodes.

**(b) Circle C0.** Component `K1` of the circle `C0` from `compute_circles_h1p0514`, resampled to 4096 nodes with `circles.fourier.resample`.

**Insets.** Both insets show the same window of the local section `X1 = cut` in `Options.inset_coordinates` (W1, W3). The window is the extent of the torus section curve, padded by `inset_margin` (0.12) on each side.
- The torus inset shows the torus section curve, taken from `compute_tori_h1p0514` `data/sections.npz`.
- The circle inset shows the section of `K1`, computed by `tori.section.circle_section` with `circles.fourier.evaluate_grid`. Sign changes are bracketed on 2049 nodes in either direction, refined by Brent's method, and filtered to `X2 > -0.5`.

**Figure gate (legacy).** The torus off-grid defect and the C0 off-grid defect (`circles.quality.circle_quality`) must both be below 1e-10 (quick: 1e-4).

Every number of the legacy drawing code is a documented `Options` field. This includes the 3-D and inset rectangles and `box_zoom` (0.93, the zoom of `set_box_aspect`). The text is STIX and prints at 9 pt at the design width 468 pt (`style='paper'`).

### Section points of C0

`K1` crosses the section at two filtered points. The caption says that C0 crosses the section at one point inside the window, and inside the torus section curve. The workflow checks that exactly one of the two points lies in the window, that it lies inside the torus section curve, and that it is the point of the legacy figure. The other point lies near `(W1, W3) = (0.3348, 0.2431)`, outside the window.

The printed figure was drawn in MATLAB with STIX text (2026-11-23). This workflow draws the same data with Matplotlib, so its fonts, 3-D view and tick positions differ slightly from the printed figure.

## Inputs and outputs

| | |
|---|---|
| Inputs | `outputs/compute_tori_h1p0514/data/{saddle_torus.npz, sections.npz}`, `outputs/compute_circles_h1p0514/data/C0.npz` |
| Output | `figures/saddle_torus_c0.pdf` |
| Output | `data/figure_data.npz` (saddle section, all filtered circle section points, drawn index, cut) |
| Runtime | about 0.7 s (quick: about 0.5 s) |

## Verification

The checks and their results are listed in [`docs/VERIFICATION_REPORT.md`](../../docs/VERIFICATION_REPORT.md). The reference values are written by `build_reference_values_tori.py` (a maintainer script, not distributed).

| Check | Mode | Reference |
|---|---|---|
| torus and C0 off-grid defects < 1e-10 | bound | legacy figure gate |
| `h` hex of torus, sections and C0 | config | caption |
| drawn inset coordinates = W1-W3 | config | Figure SM6 caption |
| exactly one C0 section point in the common window | exact | Figure SM6 caption |
| that point lies inside the torus section curve | exact | Figure SM6 caption |
| C0 section plane error < 1e-12 | bound | brentq tolerance |
| section cut rounds to 0.18905212 (full only) | rounds_to | caption |
| nearest C0 section point within 1e-8 of the legacy point (full only) | tolerance | `A_sym_h10514_saddle_torus_c0_figure.json` |

Evidence: REPRODUCIBLE_FLOATING_POINT.

**Legacy source:** `investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_h10514_saddle_torus_c0.py`.
