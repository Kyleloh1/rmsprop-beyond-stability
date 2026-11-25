# Table SM7 reproduction coverage

[Table SM7 in the paper map](../paper_map.toml) lists the required workflows.
Run them with `python reproduce.py paper` or pass individual workflow names.
The results use the exact symmetric `A_sym` matrix. In the manuscript,
`G` is one iteration and `P = G²` is the return map.

| Row (learning rates in units of 10⁻⁶) | Workflow | Computation in this package |
|---|---|---|
| Primary period-two orbit and `C_NS`, 0.55222246 | `primary_circle_birth`, `cns_primary` | Recompute the multiplier crossing and primary-circle calculation. |
| First `C_NS` doubling, near 0.99245872 | `sm7_saved_evidence` | Read the two archived normal-rate signs and sampled line holonomy, then replay the saved 2-fold circle at 0.9950 against the map. |
| Second through sixth `C_NS` doublings | `cns_doubling_inventory`, `cns_additional_doubling` | Replay archived endpoint signs. Figure SM2 draws the saved higher-strand centers. `cns_perturbation_table` reports the separate archived 32-fold-circle checks in Table SM8. |
| Coexisting circle pairs, 1.0514 | `circles_h10514` | Recompute and check the four circle pairs and their sampled normal stability. |
| `C0` and two-tori, 1.0514 and [1.05147230, 1.05147240] | `tori_h10514`, `c0_secondary_bracket` | Recompute the two-torus solutions and the normal-rate checks at the bracket endpoints. |
| Doublings of `C2`, 1.0516963 to 1.0530926 | `c2_doubling_route` | Replay the archived event spacings and onset diagnostics. |
| Selected trajectories, 1.0536 and 1.0539 | `individual_lyapunov_table`, `sm7_saved_evidence` | Recompute all 20 blocks from the current zero-memory start. Separately, check archived blocks at the 100-million and 200-million additional-return checkpoints for the selected ray starts and replay their last two saved orbit links. |
| Eight period-two circles, 1.055 | `sm7_saved_evidence` | Replay both components of every saved circle, check sampled pairwise separation, and compare the `C2` and `C2_x2` return rotations. The continuation searches that produced the fold-partner labels are outside this workflow. |
| Irregular trajectory and long-window rates, 1.06 | `chaotic_attractor_h106`, `individual_lyapunov_table` | Regenerate the figure trajectory, the four-start estimates in Table SM3, and the 20 long-run blocks in Table SM7. |
| Later torus doublings, 1.950 to 1.961926 | `q3_doubling_cascade`, `sm7_saved_evidence` | Recompute the zero-memory portraits in Figure 8. Recalculate the spectral summaries from the saved QR blocks of the original carried scan, which used an earlier nonzero-memory base trajectory. |

The new archived inputs are in [`inputs/frozen/paper_sm7/`](../inputs/frozen/paper_sm7/),
with original source paths and hashes in the [provenance inventory](../inputs/frozen/PROVENANCE.json).
The workflows read the bundled files directly. The archived ray evidence
consists of sampled windows. For the first doubling
and the later spectral brackets, the checks start from saved rates or QR blocks.
