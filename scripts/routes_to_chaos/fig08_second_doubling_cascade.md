# Figure 8: q = 3, 6, 12, 24 circle-doubling sequence (Section 7.3)

- **Paper:** `main.tex`, Section 7.3, label `fig:second-locking-cascade`, asset `Second-crossing/q3_doubling_cascade.pdf`. Section SM3.4 ("Sampling for individual figures") gives the start, the 500,000 discarded P returns and the 262,144 plotted returns.
- **Run:** `python reproduce.py run fig08_second_doubling_cascade`.

## Computation

- **Orbits.** For `h = 1.950, 1.953, 1.960, 1.96150` (times `1e-6`), one P-orbit of the epsilon-outside map with `A = A_sym`, `beta = 0.98`, `1-beta = 1.0-0.98` (`Options.one_minus_beta = 'runtime'`, the legacy kernel's choice) and `eps = 1e-7`, from `X = (0.3, 0.4, -0.3)`, `W = 0`. The library function is `kernels.trajectories.trajectory_windows`.
- **Plotted states.** 500,000 P returns are discarded and the next 262,144 are sampled. The figure draws, in the `X1-X2` projection, the state one G step after each sampled return (`kernels.sweeps.odd_parity_states`, with the constants of the trajectory).
- **Insets.** Each inset magnifies the box `[1.0, 1.11] x [-0.72, -0.54]`.
- **Labels.** The labels `q = 3, 6, 12, 24` are the visible layer counts reported in the paper. They are not computed here.

The layout is that of `a_current_draft_paper/reports/figure_fixes_2026-11-18/fig8/replot_fig8.py`:
- the canvas is the printed size, 0.95 x 6.151 in = 420.73 pt by 3.55 in, with 9 pt STIX text, saved uncropped (`fixed_page=True`, `plotting.paper_rmsprop.pin_page`; `design_width_pt` equals the canvas width, so the text stays at 9 pt), rasterized at 500 dpi;
- shared axes (`shared_axes=True`): `X_1` labels only on the bottom row, `X_2` labels only on the left column; ticks `-1, 0, 1` and `-1.2, -0.6, 0` with a 2 pt pad; title pad 3 pt;
- darker colours `#00689D`, `#B74600`, `#007853`, `#63458F`, opaque markers of 0.085 (main) and 0.12 (inset) pt^2, `X_1` up to 1.15;
- each inset in the empty lower-left corner (axes fraction `0.035, 0.035, 0.36, 0.43`), drawing only the states inside the magnified box (`inset_box_points_only=True`); box and inset frame in grey `.2`.

## Inputs and outputs

| | |
|---|---|
| Input | `inputs/frozen/model/exact_model.json` |
| Output | `data/q3_doubling_orbits.npz`: `h`, `q`, `starts`, `points` (4,262144,6), `terminal_states` (legacy keys) |
| Output | `data/q3_odd_orbits.npz`: `h`, `z0`, `odd` (4,262144,6), `returns` |
| Output | `figures/second_doubling_cascade.pdf` |
| Runtime | about 4 s. Quick mode (`quick_last_return = 40,000`, `quick_window = 16,384`) takes under 1 s. |

## Checks

In a full run, `h`, `z0`, `odd` and `returns` of `data/q3_odd_orbits.npz` are compared bit for bit with the content hashes of the independent zero-memory manuscript run of 2026-11-18. The checks and their results are listed in [`docs/VERIFICATION_REPORT.md`](../../../docs/VERIFICATION_REPORT.md).

Evidence: REPRODUCIBLE_FLOATING_POINT. These finite trajectories do not establish a bifurcation or a transition to chaos. The regenerated PDF is pixel-identical to the published asset.

**Legacy source:** `investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_q3_doubling_A_sym.py`.
