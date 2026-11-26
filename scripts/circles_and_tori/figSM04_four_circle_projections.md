# Figure SM4: six projections of the four circle pairs at h = 1.0514e-6

- **Paper:** `supplement.tex`, label `fig:same-plot-circles`, asset `Multistability/four_circles_projections.pdf`.
- **Run:** `python reproduce.py run figSM04_four_circle_projections`.

## Computation

This workflow does no new numerics. It uses the A_sym circle pairs from `scripts/circles_and_tori/compute_circles_h1p0514`. Each exchanged component is FFT-resampled to `max(8192, 8M)` points and drawn in six projections (`plotting.projections.SIX_PROJECTIONS`):

| Row | Projections |
|---|---|
| upper | X1-X2, X1-X3, X2-X3 |
| lower | W1-W2, W1-W3, W2-W3 |

- **Labels.** Axis labels come from `plotting.projections.label_projection_axes`, shared with Figure SM5. The figure has one shared legend and no panel letters.
- **Layout.** The submitted asset was drawn by `a_current_draft_paper/reports/figure_fixes_2026-11-18/sm3_sm4/replot_sm3_sm4.py`. This workflow draws the same figure with `style='paper'`: the 8.0 x 4.25 in geometry of `plotting.paper_projections.SixProjectionPaperLayout`, the circles drawn in the order C2 (alpha 0.65), C1, C0, C_NS, fixed ticks with mathtext labels, the legend lowered by 38 pt and the fixed 573.817 x 280.425 pt page box. The text prints at 9 pt at 0.95 of the SIAM supplement text width (420.73 pt).

## Inputs and outputs

| | |
|---|---|
| Input | upstream `compute_circles_h1p0514`: circle pairs, `normal_rates.json`, `basin_screen.json` |
| Output | `figures/four_circles_projections.pdf` |
| Runtime | under 1 s (full and quick) |

## Verification

The checks and their results are listed in [`docs/VERIFICATION_REPORT.md`](../../docs/VERIFICATION_REPORT.md).

| Check | Mode | Reference |
|---|---|---|
| each circle file has `h = H_COMMON` | config | caption |
| the six projections (validated as six index pairs in `Options`) | config | `reference/printed_values/figSM04_four_circle_projections.json` `caption.projections` |
| legend labels | config | `reference/printed_values/figSM04_four_circle_projections.json` `caption.legend_labels` |
| C0, C1, C2: sign counts (0+, 5-) in every trial and basin starts tracked | exact | caption (`supplement.tex` line 75) |
| C_NS: sign counts (1+, 4-) in every trial (a saddle) | exact | caption |
| autoscaled axis limits | tolerance | limits of the submitted asset |

**Evidence:** REPRODUCIBLE_FLOATING_POINT.

**Legacy source:** `symmetric_routes_to_chaos_2026-09-27/code/plot_h10514_four_projections.py`.
