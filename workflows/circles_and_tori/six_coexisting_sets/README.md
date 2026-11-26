# Figure SM5: four circle pairs and two tori coexisting at h = 1.0514e-6

- **Paper:** `supplement.tex`, label `fig:six-coexisting-sets`, asset `Multistability/six_sets_projections.pdf`.
- **Requires:** `tori_h1p0514`, `circles_h1p0514`.
- **Run:** `python reproduce.py run six_coexisting_sets`.

## Computation

The figure draws six projections: `(X1,X2)`, `(X1,X3)`, `(X2,X3)`, `(W1,W2)`, `(W1,W3)` and `(W2,W3)`. All objects are A_sym solutions at `h = H_COMMON`.

- **Circle pairs.** `C_NS`, `C0`, `C1` and `C2` from `circles_h1p0514`, both components, each resampled with `circles.fourier.resample` to `max(8192, 8M)` nodes.
- **Attracting and saddle tori.** From `tori_h1p0514`. Every grid node is drawn as a small translucent point, together with the theta1 lines at every 8th theta2 node.

Panel letters and axis labels come from `rmsprop_dynamics.plotting.projections.label_projection_axes`, the helper shared with Figure SM4. Every number of the legacy drawing code is a documented `Options` field, including the legend labels, handle widths, anchor, font sizes, margins and spacing. The font preset is `serif_9` at 8 pt, with 9 pt axis labels.

### Published figure versus caption

The caption says "Both components exchanged by G_h are shown for every family". The published figure draws both components of each circle pair, but only the stored P-invariant component `K` of each torus.

| Option | Behaviour |
|---|---|
| `torus_components='one'` (default) | reproduces the published figure |
| `torus_components='both'` | also draws `G(K)`, evaluated node by node with `model.maps.rmsprop_step` (`Options.one_minus_beta = 'runtime'`), as the caption describes |

With `'both'`, the tori also appear on the second lobe of panels (a)-(c). The nodal P-invariance defect of `G(K)` is checked against `Options.other_component_defect_bound = 1e-10`; it was 1.7e-13 (attracting) and 6.3e-13 (saddle) in the development run. Neither the caption nor the figure was changed here.

The caption also says that the bounds "match Figure SM4". As in the legacy script, the axis limits are matplotlib's automatic limits. They are recorded in `data/figure_data.npz`.

## Inputs and outputs

| | |
|---|---|
| Inputs | `outputs/tori_h1p0514/v1/data/{attracting,saddle}_torus.npz`, `outputs/circles_h1p0514/v1/data/{C_NS,C0,C1,C2}.npz` |
| Output | `figures/six_sets_projections.pdf` |
| Output | `data/figure_data.npz` (axis limits of the six panels) |
| Runtime | about 0.5 s (quick: about 0.2 s) |

## Verification

The reference values are written by `build_reference_values_tori.py` (a maintainer script, not distributed).

| Check | Mode | Reference |
|---|---|---|
| `h` hex of all six sets | config | caption, `supplement.tex` line 82 |
| four circle pairs and two torus families drawn | config | caption, `supplement.tex` line 82 |
| the six projections | config | captions, `supplement.tex` lines 82 and 75 |
| with `'both'`: P-invariance defect of `G(K)` < 1e-10 | bound | torus contract |

The last run gives 3 pass and 2 info (quick: 3 pass).

**Visual comparison.** `reproduce.py figures-compare` gives a normalized pixel RMSE of 0 against the published PDF.

Evidence: REPRODUCIBLE_FLOATING_POINT. Coexistence of invariant sets is observed numerically. Basins are not measured here.

**Legacy source:** `investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_h10514_six_sets.py`.
