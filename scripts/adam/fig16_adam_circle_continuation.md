# Figure 16: Adam circle continuation in beta1 at h = 7.8089e-7 (Section 9.1)

- **Paper:** `main.tex`, Section 9.1, label `fig:adam-continued-circles-visible`, asset `Adam/circle_continuation_x1x3_m1m3.pdf`. The caption and text place the last computed period-two circle near `beta1 = 0.21550`, at `h = 7.80889203e-7`.
- **Run:** `python reproduce.py run fig16_adam_circle_continuation`.

## Computation

The plot reads the A_sym pseudo-arclength path at the higher learning rate (branch 1) from `inputs/frozen/adam/adam_continuation.npz`, the saved run of 2026-10-07 (`circles.paper_adam.paper_adam_branch`). The coloured circles have the source indices 0, 4, 8, 11 and 13. Index 0 is the first point of the path, and the others are the circles solved where the path crosses the `beta1` of those nodes of the secant branch. Each circle is drawn as X1-X3 and M1-M3 projections of `K` and `G_beta1(K)` at 1,000 phases, coloured by `beta1`. Black diamonds mark phase 0 of the last circle on the path, and the legend gives its `beta1` to five decimals.

## Inputs and outputs

| | |
|---|---|
| Input | `inputs/frozen/adam/adam_continuation.npz` |
| Output | `figures/circle_continuation_x1x3_m1m3.pdf` |

## Checks

For each drawn circle and for the last circle on the path, the return defect under `P = G_beta1²` on a shifted grid (`offsets=(0.371,)` of `circles.adam_palc.offgrid_defect`) must be below `1e-10`. The learning rate and the `beta1` of the last circle must round to the caption values `7.80889203e-7` and `0.21550`. The checks and their results are listed in [`docs/VERIFICATION_REPORT.md`](../../../docs/VERIFICATION_REPORT.md).

Evidence: REPRODUCIBLE_FLOATING_POINT. The end of the path near the period-two orbit is a numerical stop rule, and the limiting bifurcation is not resolved.

**Legacy source:** `plot_asym_adam_circles.py` (`plot_continuation`).
