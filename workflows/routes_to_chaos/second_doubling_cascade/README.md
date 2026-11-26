# Figure 8: q = 3, 6, 12, 24 circle-doubling sequence (Section 7.3)

- **Paper:** `main.tex`, Section 7.3, label `fig:second-locking-cascade`, asset `Second-crossing/q3_doubling_cascade.pdf`. Section SM3.4 ("Sampling for individual figures") gives the start, the 500,000 discarded P returns and the 262,144 plotted returns. In the 2026-09-30 manuscript this was supplementary Figure S3, label `fig:supp-second-locking-cascade`.
- **Run:** `python reproduce.py run second_doubling_cascade`.

## Computation

- **Orbits.** For `h = 1.950, 1.953, 1.960, 1.96150` (times `1e-6`), one P-orbit of the epsilon-outside map with `A = A_sym`, `beta = 0.98`, `1-beta = 1.0-0.98` (`Options.one_minus_beta = 'runtime'`, the legacy kernel's choice) and `eps = 1e-7`, from the canonical start. The library function is `kernels.trajectories.trajectory_windows`.
- **Plotted returns.** 500,000 P returns are discarded and the next 262,144 are drawn in the `X1-X2` projection.
- **Insets.** Each inset magnifies the box `[1.0, 1.11] x [-0.72, -0.54]`.
- **Labels.** The labels `q = 3, 6, 12, 24` are the visible layer counts reported in the paper. They are not computed here.

## Submitted manuscript (`python reproduce.py run second_doubling_cascade`)

`PAPER_OPTIONS` reproduces the layout of `a_current_draft_paper/reports/figure_fixes_2026-11-18/fig8/replot_fig8.py`, with the same plotted returns:
- the canvas is the printed size, 0.95 x 6.151 in = 420.73 pt by 3.55 in, with 9 pt STIX text, saved uncropped (`fixed_page=True`, `plotting.paper_rmsprop.pin_page`; `design_width_pt` equals the canvas width, so the text stays at 9 pt), rasterized at 500 dpi;
- shared axes (`shared_axes=True`): `X_1` labels only on the bottom row, `X_2` labels only on the left column; ticks `-1, 0, 1` and `-1.2, -0.6, 0` with a 2 pt pad; title pad 3 pt;
- darker colours `#00689D`, `#B74600`, `#007853`, `#63458F`, opaque markers of 0.085 (main) and 0.12 (inset) pt^2, `X_1` up to 1.15;
- each inset in the empty lower-left corner (axes fraction `0.035, 0.035, 0.36, 0.43`), drawing only the states inside the magnified box (`inset_box_points_only=True`); box and inset frame in grey `.2`.

An extra check compares the page size with the submitted asset (420.73 x 255.6 pt, within 1 pt). The regenerated PDF is pixel-identical to the submitted asset at 110 dpi.

## Inputs and outputs

| | |
|---|---|
| Input | `inputs/frozen/model/exact_model.json` |
| Output | `data/q3_doubling_orbits.npz`: `h`, `q`, `starts`, `points` (4,262144,6), `terminal_states` (legacy keys) |
| Output | `figures/second_doubling_cascade.pdf` |
| Runtime | about 4 s. Quick mode (`quick_last_return = 40,000`, `quick_window = 16,384`) takes under 1 s. |

## Verification (latest full run: 8 pass)

| Check | Mode | Reference |
|---|---|---|
| `h` values and bit patterns, `q` labels | config | caption and legacy receipt |
| trajectory 1-beta `1.0-0.98` | config | legacy `kernel.cpp` |
| 500,000 discarded and 262,144 plotted returns | config | caption |
| `points`, `terminal_states` | bitwise | content SHA-256 of legacy `A_sym_q3_doubling_orbits.npz` |
| page size of the paper figure (only with `style='paper'`; 9 pass in the paper run) | tolerance | submitted asset |

Reference values come from `reference_values.json`, built by `build_reference_values_sweeps.py` (a maintainer script, not distributed).

Evidence: REPRODUCIBLE_FLOATING_POINT. These finite trajectories do not establish a bifurcation or a transition to chaos. The regenerated PDF is pixel-identical to the published asset.

**Legacy source:** `investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_q3_doubling_A_sym.py`.
