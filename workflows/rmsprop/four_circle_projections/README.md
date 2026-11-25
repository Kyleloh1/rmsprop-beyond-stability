# Figure S1: six projections of the four circle pairs at h = 1.0514e-6

- **Paper:** `supplemetary.tex`, label `fig:same-plot-circles`, asset `Multistability/four_circles_projections.pdf`.
- **Run:** `python reproduce.py run four_circle_projections [--quick]` (runs `circles_h10514` first when needed).

## Computation

This workflow does no new numerics. It uses the A_sym circle pairs from `workflows/shared/circles_h10514`. Each exchanged component is FFT-resampled to `max(8192, 8M)` points and drawn in six projections (`plotting.projections.SIX_PROJECTIONS`):

| Row | Projections |
|---|---|
| upper | X1-X2, X1-X3, X2-X3 |
| lower | W1-W2, W1-W3, W2-W3 |

- **Labels.** Panel letters and axis labels come from `plotting.projections.label_projection_axes`, shared with Figure S2. The figure has one shared legend.
- **Style.** DejaVu Serif 8 pt with 9 pt axis labels (preset `serif_dejavu_8`; `style='stix_uniform'` switches to STIX).

## Inputs and outputs

| | |
|---|---|
| Input | upstream `circles_h10514`: circle pairs, `normal_rates.json`, `basin_screen.json` |
| Output | `figures/four_circles_projections.pdf` |
| Runtime | under 1 s (full and quick) |

## Verification (latest receipts: full and quick 10 pass, 2 info)

| Check | Mode | Reference |
|---|---|---|
| each circle file has `h = H_COMMON` | config | caption |
| the six projections (validated as six index pairs in `Options`) | config | `reference_values.json` `caption.projections` |
| legend labels | config | `reference_values.json` `caption.legend_labels` |
| C0, C1, C2: sign counts (0+, 5-) in every trial and basin starts tracked | exact | caption (`supplemetary.tex` line 75) |
| C_NS: sign counts (1+, 4-) in every trial (a saddle) | exact | caption |

**Visual comparison.** `reproduce.py figures-compare` gives a normalized pixel RMSE of 0 against the paper asset, which is the unedited legacy output.

**Evidence:** REPRODUCIBLE_FLOATING_POINT.

**Legacy source:** `symmetric_routes_to_chaos_2026-09-27/code/plot_h10514_four_projections.py`.
