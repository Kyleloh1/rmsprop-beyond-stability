# Figure SM10: X and M projections of two Adam circle continuations

- **Paper:** supplement Figure SM10, label `fig:adam-extra-continuation`, asset `Adam/adam_continued_circles_xm.pdf`, with learning rates `h = 6.3026e-7` and `7.8089e-7`. The caption says that black diamonds mark the last period-two circle on each branch, near `beta1 = 0.08591` and `0.21550`.
- **Run:** `python reproduce.py run figSM10_adam_continued_circles`.

## Computation

- **Columns.** The A_sym pseudo-arclength paths at the lower (branch 0) and higher (branch 1) learning rate, read from `inputs/frozen/adam/adam_continuation.npz`, the saved run of 2026-10-07 (`circles.paper_adam.paper_adam_branch`).
- **Rows.** X1-X3 and M1-M3 projections.
- **Circles.** Source indices 0, 2, 4, 6 on branch 0 and 0, 4, 8, 11, 13 on branch 1, as in Figure 16. Each circle is drawn as `K` and `G_beta1(K)` at 1,000 phases. Black diamonds mark phase 0 of the last circle on each path. The colour of a circle is a function of `beta1` with the Figure 16 circles as knots (`plotting.paper_adam_circles.beta1_colour`).

The figure is drawn at the printed size by `plotting.paper_adam_circles.continued_circles_figure_paper`.

## Inputs and outputs

| | |
|---|---|
| Input | `inputs/frozen/adam/adam_continuation.npz` |
| Output | `figures/adam_continued_circles_xm.pdf` |

## Checks

For each drawn circle and for the last circle on each path, the return defect under `P = G_beta1²` on a shifted grid (`offsets=(0.371,)` of `circles.adam_palc.offgrid_defect`) must be below `1e-10`. Both learning rates and the `beta1` of both last circles must round to the caption values. The checks and their results are listed in [`docs/VERIFICATION_REPORT.md`](../../../docs/VERIFICATION_REPORT.md).

Evidence: REPRODUCIBLE_FLOATING_POINT.

**Legacy source:** `plot_asym_adam_circles.py` (`plot_supplement`).
