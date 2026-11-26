# Figure SM10: X and M projections of two Adam circle continuations

- **Paper:** supplement Figure SM10 (Figure S11 of the 2026-09-30 manuscript), label `fig:adam-extra-continuation`, asset `Adam/adam_continued_circles_xm.pdf`, with learning rates `h = 6.3026e-7` and `7.8089e-7`.
- **Run:** `python reproduce.py run adam_continued_circles`. It requires `adam_circles`, which requires `primary_circles`.

## Computation

- **Columns.** The A_sym branches A-0011 and A-0055 of `workflows/adam/adam_circles`.
- **Rows.** X1-X3 and M1-M3 projections.
- **Nodes.** Four per branch, `np.unique(np.linspace(0, n-2, 4, dtype=int))`; the collapsed last node is omitted, as in the legacy plot. Each node is drawn as `K` and `G_beta1(K)` at 1,000 phases, coloured by `beta1`.

The legacy branches were A_old continuations. Here both branches are solved under A_sym.

## Verification (full run)

| Check | Mode | Result |
|---|---|---|
| `h` rounds to `6.3026e-7` and `7.8089e-7` | rounds_to | pass |
| node counts 8 and 15 | exact | pass |
| plotted node `beta1` vs legacy | tolerance 1e-8 | pass |
| plotted nodes: on-grid invariance defect < 2e-11, off-grid P defect < 1e-8 (`node_quality`) | bound | pass |

| | |
|---|---|
| Inputs | `outputs/adam_circles/v1/data/adam_branch_A_0011.npz`, `adam_branch_A_0055.npz` |
| Output | `figures/adam_continued_circles_xm.pdf` |
| Runtime | 0.1 s, quick 0.1 s (latest receipts; wall time depends on machine load) |

Evidence: REPRODUCIBLE_FLOATING_POINT.

**Legacy source:** `plot_asym_adam_circles.py` (`plot_supplement`).
