# Figure 15: an RMSProp circle pair lifted to autonomous Adam (Section 8)

- **Paper:** `main.tex`, label `fig:adam-small-circle`, asset `Adam/small_momentum_circles.pdf`.
- **Run:** `python reproduce.py run adam_small_momentum_circles [--quick]`. It requires `adam_circles`, which requires `cns_primary`.

## Computation

The three panels show `beta1 = 0, 0.01, 0.02` at `h = 7.808892030379195e-7`:
- `beta1 = 0`: node 0 of the A_sym A-0055 branch of `workflows/shared/adam_circles`, the lifted A_sym RMSProp pair corrected at `beta1 = 0`;
- `beta1 = 0.01, 0.02`: the corrections at those momenta.

Each panel draws X1-X3 of the circle `K` at 1,000 phases (blue) and of its image `G_beta1(K)`, the partner component (orange).

In the legacy figure the `beta1 = 0` panel was an A_old node. Here every plotted circle is an A_sym solution.

## Inputs and outputs

| | |
|---|---|
| Input | `outputs/adam_circles/v1/data/adam_small_momentum.npz` |
| Output | `figures/small_momentum_circles.pdf` |
| Runtime | 0.3 s, quick 0.3 s (latest receipts; wall time depends on machine load) |

## Verification (full run)

| Check | Mode | Reference | Result |
|---|---|---|---|
| `h` rounds to `7.80889203e-7` | rounds_to | caption | pass |
| panels `beta1 = 0, 0.01, 0.02` | config | caption | pass |
| on-grid invariance defect < 2e-11, off-grid P defect < 1e-8 (recomputed with `circles.adam_circle.node_quality`) | bound | legacy TOL and assertion | pass (defects 6.3e-10, 3.5e-10, 2.1e-10) |
| off-grid P defects of the beta1 = 0.01, 0.02 circles within 1% of the legacy receipt | tolerance | legacy `A_sym_adam_circle_figure.json` | pass |
| phase-invariant geometry (`geometry_summary`: zero mode and rms per coordinate) and `delta` vs legacy | tolerance 1e-8 | legacy `A_sym_adam_small_momentum_circles.npz` | pass |

Evidence: REPRODUCIBLE_FLOATING_POINT. These are numerical collocation solutions. Persistence of the circle is observed, not proved.

**Legacy source:** `plot_asym_adam_circles.py` (`plot_small`).
