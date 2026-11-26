# Figure 6: attracting and saddle two-tori with a common section (Section 7.2)

- **Paper:** `main.tex`, label `fig:c0-candidate-torus`, asset `Multistability/attracting_saddle_tori.pdf`.
- **Requires:** `tori_h1p0514`.
- **Run:** `python reproduce.py run attracting_saddle_tori`.

## Computation

The workflow draws the two A_sym tori of `tori_h1p0514`. They were Newton-Krylov corrected under A_sym at `h = H_COMMON`; the legacy figure drew the A_old fields.

Before drawing, the legacy figure gate is re-evaluated for both tori (`tori.quality.torus_quality`, with `1 - beta` from `Options.one_minus_beta = 'runtime'`):
- nodal residual < 1e-11;
- off-grid defect < 1e-10;
- min tangent singular value > 1e-5.

The panels are:
- **(a), (b):** one P-invariant component of each torus, resampled to 384 x 128 and drawn as a surface in `Options.surface_coordinates` (X1, X2, X3). Each panel has theta1 lines every 16 theta2 nodes and theta2 lines every 32 theta1 nodes. The two panels share box limits (4% padding), with orthographic view `(25, -60)`.
- **(c):** the two closed 257-point sections `X1 = cut`, selecting `X2 > -0.5` and increasing `X1` in theta1, drawn in `Options.section_coordinates` (W1, W3).

Every number of the legacy drawing code is a documented `Options` field: grids, line steps and widths, colours, view, padding, grid ratios and spacing, subplot margins, tick counts and formats, legend size and figure size. The figure has one row of three panels, 6.2 x 1.75 in, with STIX text that prints at 9 pt at the design width 468 pt (`style='paper'`).

## Inputs and outputs

| | |
|---|---|
| Inputs | `outputs/tori_h1p0514/paper/data/{attracting_torus.npz, saddle_torus.npz, sections.npz}` |
| Output | `figures/attracting_saddle_tori.pdf` |
| Output | `data/figure_data.npz` (the drawn section curves, cut and surface bounding box) |
| Runtime | about 1 s (quick mode: about 0.6 s, on the quick tori) |

## Verification

The checks and their results are listed in [`docs/VERIFICATION_REPORT.md`](../../../docs/VERIFICATION_REPORT.md). The reference values are written by `build_reference_values_tori.py` (a maintainer script, not distributed).

| Check | Mode | Reference |
|---|---|---|
| nodal residual < 1e-11, off-grid < 1e-10, min tangent > 1e-5 (both tori; quick: 1e-10 / 1e-4) | bound | legacy figure gate |
| `h` hex of tori and sections | config | caption, `main.tex` line 1574 |
| drawn coordinates of panels (a,b) = X1-X2-X3 | config | caption |
| drawn coordinates of panel (c) = W1-W3 | config | legacy script (the caption does not name them) |
| section cut rounds to 0.18905212 (full only) | rounds_to | caption |

The A_sym correction moves the tori by about 1e-11.

Evidence: REPRODUCIBLE_FLOATING_POINT.

**Legacy source:** `investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_h10514_torus_pair.py`.
