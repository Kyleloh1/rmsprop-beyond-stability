# Figure 16: Adam circle continuation in beta1 at h = 7.8089e-7 (Section 9.1)

- **Paper:** `main.tex`, Section 9.1, label `fig:adam-continued-circles-visible`, asset `Adam/circle_continuation_x1x3_m1m3.pdf`. The current caption and text place the last computed period-two circle near `beta1 = 0.21550`, and `python reproduce.py run adam_circle_continuation` draws that pseudo-arclength branch. The default options reproduce Figure 17 of the 2026-09-30 manuscript, whose caption and text put the last computed node near `beta1 = 0.21509` and describe a decreasing circle radius.
- **Run:** `python reproduce.py run adam_circle_continuation`. It requires `adam_circles`, which requires `primary_circles`.

## Computation

The plot uses the A_sym A-0055 branch of `workflows/adam/adam_circles`. Node selection: the legacy indices 0, 4, 8, 11 and 13 of the 15-node branch are drawn (every index must lie below the last node, otherwise the workflow stops rather than dropping nodes); as X1-X3 and M1-M3 projections of `K` and `G_beta1(K)` at 1,000 phases, coloured by `beta1` (viridis). Black diamonds mark phase 0 of the last node, whose X amplitude is below 1e-6.

In the legacy figure these nodes were A_old solutions. Here they are A_sym solutions.

## Verification (full run)

| Check | Mode | Reference | Result |
|---|---|---|---|
| `h` rounds to `7.8089e-7` | rounds_to | caption | pass |
| 15 nodes | exact | legacy branch | pass |
| last node `beta1` rounds to `0.21509` | rounds_to | caption and text | pass (0.21509401597625) |
| plotted node `beta1` vs legacy | tolerance 1e-8 | legacy CSV | pass |
| spatial rms amplitude strictly decreasing along the branch | exact | text ("decreasing circle radius") | pass |
| plotted nodes: on-grid invariance defect < 2e-11, off-grid P defect < 1e-8 | bound | legacy | pass |
| last node X amplitude (max_i ptp X_i) below the collapse threshold 1e-6 | bound | legacy stop rule | pass (2.9e-9) |

| | |
|---|---|
| Input | `outputs/adam_circles/v1/data/adam_branch_A_0055.npz` |
| Output | `figures/circle_continuation_x1x3_m1m3.pdf` |
| Runtime | 0.1 s, quick 0.1 s (latest receipts; wall time depends on machine load) |

Evidence: REPRODUCIBLE_FLOATING_POINT. The stop at amplitude collapse is a numerical stop rule, and the limiting bifurcation is not resolved.

**Legacy source:** `plot_asym_adam_circles.py` (`plot_continuation`).
