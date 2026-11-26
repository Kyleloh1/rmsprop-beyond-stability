# Table SM6: higher-period orbits refined by multiple shooting (Section SM3.7)

- **Paper:** `supplement.tex`, Section SM3.7 (`sec:higher-period-motion`), Table SM6 (`tab:survey-periodic-shooting`).
- **Run:** `python reproduce.py run tabSM06_periodic_orbits`

## Computation

The table lists five periodic orbits found in the parameter surveys. The first two are RMSProp orbits at the magenta samples of Figure 10 (periods 108 and 1,814), the third is a further RMSProp orbit (period 4,706), and the last two are Adam orbits (periods 6,455 and 7,077). Each row is a cell of the RMSProp (h, beta) survey grid or of the Adam (h, beta1) survey grid, named `R-<index>` or `A-<index>`.

- **Seed.** From `X = (0.3, 0.4, -0.3)`, `M = W = 0`, the workflow iterates `G` (RMSProp, A_sym, `eps = 1e-7`, `1 - beta` evaluated at run time) or `G_beta1` (Adam, `beta2 = 0.98`). It discards 400,000 iterates for the first two rows and 10^7 for the others, then keeps 12,256 states (`diagnostics.shooting.forward_seed`). It compares the last state with the 12,000 states before it, and then the last 256 states with the states one lag earlier, with the max-norm tolerance `1e-6 max(1, max |z|)`. The smallest matching lag must equal the period `p`, and the final `p` states are the seed.
- **Refinement.** Newton's method on the cyclic multiple-shooting equations `eq:multiple-shooting-residual` refines all `p` states together (`diagnostics.shooting.refine_cycle`), with at least one and at most six corrections.
- **Table.** The error column is `||R_p||_inf` of the refined cycle. The workflow also forms the separations `S_d = max_j |z_{j+d} - z_j|_inf` for every proper divisor `d` of `p`.

The survey cell `R-29375` held a period-214 orbit in an earlier version of the table. From zero memory its orbit after 10^7 iterates has no return lag up to 12,000, and the cell is no longer a table row.

## Inputs and outputs

| | |
|---|---|
| Input | `inputs/frozen/model/exact_model.json` |
| Output | `data/periodic_orbits.npz` (refined states `<id>` and seeds `<id>_seed`) |
| Output | `data/table_sm6.csv` (id, map, h, parameter, period, burn, residual, seed closure, largest correction, smallest divisor separation) |
| Output | `data/table_sm6.tex` (the table body in the layout of Table SM6) |
| Output | `data/shooting_summary.json` (residual histories and divisor separations) |
| Quick mode | the first two rows only (periods 108 and 1,814) |

## Verification

The checks and their results are listed in [`docs/VERIFICATION_REPORT.md`](../../../docs/VERIFICATION_REPORT.md).

| Check | Mode | Reference |
|---|---|---|
| `(h, parameter)` of every cell, `R-29375` included, equals the survey grid cell | exact | survey grids (`kernels.atlases.h_beta_grid`, `kernels.adam.AdamAtlasOptions`) |
| the smallest return lag of the seed states equals `p` | config | Table SM6 |
| map, period, `h/1e-6` and `beta` or `beta1` | config, rounds_to | Table SM6 |
| `||R_p||_inf <= 2e-15` after refinement | tolerance | Table SM6 (printed errors 3.89e-16 to 8.88e-16) |
| `S_d >= 1e-6` for every proper divisor `d` of `p` | tolerance | recurrence threshold of `eq:survey-classification` |
| total Newton correction from the seed `<= 1e-8` | tolerance | seed closure |
| cycle means of `W` and maxima of `|X_i|` agree with the private refined cycles within `1e-10` | tolerance | private multiple-shooting records |
| `R-29375` has no return lag up to 12,000 after 10^7 iterates (full run) | exact | zero-memory follow-up |

The statistics compared with the private cycles do not change under a phase shift or under the symmetry `(X, M, W) -> (-X, -M, W)` of both maps.

Evidence: REPRODUCIBLE_FLOATING_POINT. The refined cycles are floating-point solutions with small residuals. They are not validated periodic orbits.

**Legacy source:** `a_current_draft_paper/reports/atlas_sync_2026-10-13_1858_EDT/check_multiple_shooting.py`. Its seeds were decimal cycles that are no longer in the project tree; the seeds are recomputed here.
