# Figure SM5: four circle pairs and two tori coexisting at h = 1.0514e-6

- **Paper:** `supplement.tex`, label `fig:six-coexisting-sets`, asset `Multistability/six_sets_projections.pdf`.
- **Requires:** `compute_tori_h1p0514`, `compute_circles_h1p0514`.
- **Run:** `python reproduce.py run figSM05_six_coexisting_sets`.

## Computation

The figure draws six projections: `(X1,X2)`, `(X1,X3)`, `(X2,X3)`, `(W1,W2)`, `(W1,W3)` and `(W2,W3)`. All objects are A_sym solutions at `h = H_COMMON`.

- **Circle pairs.** `C_NS`, `C0`, `C1` and `C2` from `compute_circles_h1p0514`, both components, each resampled with `circles.fourier.resample` to `max(8192, 8M)` nodes.
- **Attracting and saddle tori.** From `compute_tori_h1p0514`. Every grid node is drawn as a small translucent point, together with the theta1 lines at every 8th theta2 node.

Axis labels come from `rmsprop_dynamics.plotting.projections.label_projection_axes`, the helper shared with Figure SM4. Every number of the legacy drawing code is a documented `Options` field, including the legend labels, handle widths, anchor, font sizes, margins and spacing.

### Both components of each torus

The caption says "Both components exchanged by G_h are shown for every family". The workflow draws both components of each circle pair and, for each torus, the stored P-invariant component `K` together with `G(K)` (`torus_components='both'`). `G(K)` is evaluated node by node with `model.maps.rmsprop_step` (`Options.one_minus_beta = 'runtime'`), so the tori also appear on the second lobe of panels (a)-(c). The nodal P-invariance defect of `G(K)` is checked against `Options.other_component_defect_bound = 1e-10`; it was 1.7e-13 (attracting) and 6.3e-13 (saddle) in the development run. The legacy figure drew only `K` (`torus_components='one'`).

The caption also says that the bounds "match Figure SM4". As in the legacy script, the axis limits are matplotlib's automatic limits. They are recorded in `data/figure_data.npz`.

### Layout

The submitted asset was drawn by `a_current_draft_paper/reports/figure_fixes_2026-11-18/sm3_sm4/replot_sm3_sm4_v2.py`. This workflow draws the same figure with `style='paper'`:
- the geometry of `plotting.paper_projections.SixProjectionPaperLayout`, shared with Figure SM4;
- the circles in the Figure SM4 order (C2 at alpha 0.65, then C1, C0, C_NS);
- both torus components drawn between C1 and C0 (attracting #56B4E9, saddle #D55E00 above it, points at alpha 0.20 and theta1 lines at alpha 0.25);
- no panel letters;
- legend swatches of the tori in the median colour of each torus band as drawn, measured from a 200 dpi render of that torus alone, as the producing script did.

The text prints at 9 pt at the design width 420.73 pt.

**Quick mode.** The quick tori are coarse, so the nodal P-invariance defect of `G(K)` is recorded as info; the full run checks it against `other_component_defect_bound`.

## Inputs and outputs

| | |
|---|---|
| Inputs | `outputs/compute_tori_h1p0514/data/{attracting,saddle}_torus.npz`, `outputs/compute_circles_h1p0514/data/{C_NS,C0,C1,C2}.npz` |
| Output | `figures/six_sets_projections.pdf` |
| Output | `data/figure_data.npz` (axis limits of the six panels) |
| Runtime | about 0.5 s (quick: about 0.2 s) |

## Verification

The checks and their results are listed in [`docs/VERIFICATION_REPORT.md`](../../docs/VERIFICATION_REPORT.md). The reference values are written by `build_reference_values_tori.py` (a maintainer script, not distributed).

| Check | Mode | Reference |
|---|---|---|
| `h` hex of all six sets | config | caption, `supplement.tex` line 82 |
| four circle pairs and two torus families drawn | config | caption, `supplement.tex` line 82 |
| the six projections | config | captions, `supplement.tex` lines 82 and 75 |
| P-invariance defect of `G(K)` < 1e-10 | bound | torus contract |
| autoscaled axis limits and torus swatch colours | tolerance | submitted asset |

Evidence: REPRODUCIBLE_FLOATING_POINT. Coexistence of invariant sets is observed numerically. Basins are not measured here.

**Legacy source:** `investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_h10514_six_sets.py`.
