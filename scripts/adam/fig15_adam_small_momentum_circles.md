# Figure 15: an RMSProp circle pair lifted to autonomous Adam (Section 9.1)

- **Paper:** `main.tex`, label `fig:adam-small-circle`, asset `Adam/small_momentum_circles.pdf`.
- **Run:** `python reproduce.py run fig15_adam_small_momentum_circles`. It requires `compute_adam_circles`, which requires `compute_primary_circles`.

## Computation

The three panels show `beta1 = 0, 0.01, 0.02` at `h = 7.808892030379195e-7`:
- `beta1 = 0`: node 0 of the A_sym A-0055 branch of `scripts/adam/compute_adam_circles`, the lifted A_sym RMSProp pair corrected at `beta1 = 0`;
- `beta1 = 0.01, 0.02`: the corrections at those momenta.

Each panel draws X1-X3 of the circle `K` at 1,000 phases (blue) and of its image `G_beta1(K)`, the partner component (orange).

Every plotted circle is an A_sym solution. The saved reference circle at `beta1 = 0` is an A_old node.

## Inputs and outputs

| | |
|---|---|
| Input | `outputs/compute_adam_circles/data/adam_small_momentum.npz` |
| Output | `figures/small_momentum_circles.pdf` |

## Checks

| Check | Mode | Reference |
|---|---|---|
| `h` rounds to `7.80889203e-7` | rounds_to | caption |
| panels `beta1 = 0, 0.01, 0.02` | config | caption |
| on-grid invariance defect < 2e-11, off-grid P defect < 1e-8 (recomputed with `circles.adam_circle.node_quality`) | bound | saved tolerance and assertion |
| off-grid P defects of the beta1 = 0.01, 0.02 circles within 1% of the saved receipt | tolerance | saved receipt |
| phase-invariant geometry (`geometry_summary`: zero mode and rms per coordinate) and `delta` vs the saved circles | tolerance 1e-8 | saved small-momentum circles |

The checks and their results are listed in [`docs/VERIFICATION_REPORT.md`](../../docs/VERIFICATION_REPORT.md).

Evidence: REPRODUCIBLE_FLOATING_POINT. These are numerical collocation solutions. Persistence of the circle is observed, not proved.
