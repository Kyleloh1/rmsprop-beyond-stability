# Table SM7 reproduction coverage

[Table SM7 in the paper map](../paper_map.toml) lists the required workflows.
Run them with `python reproduce.py run` or pass individual workflow names.
The results use the exact matrix `A` of the paper (`A_sym` in the code). In the manuscript,
`G` is one iteration and `P = G²` is the return map.

| Row (learning rates in units of 10⁻⁶) | Workflow | Computation in this package |
|---|---|---|
| Primary period-two orbit and `C_NS`, 0.55222246 | `fig04_primary_circle_birth`, `compute_primary_circles` | Recompute the multiplier crossing and primary-circle calculation. |
| First `C_NS` doubling, near 0.99245872 | `tabSM07_cns_brackets`, `tabSM07_saved_runs` | `tabSM07_cns_brackets` reads the saved leading normal estimates of the eight stored `C_NS` circles between 0.99245 and 0.9930 and of three Newton-corrected secant circles, each measured over 10^7 P after a 100,000 P pull. It finds the single sampled sign change in [0.99245, 0.99246] and recomputes the secant zero. `tabSM07_saved_runs` reads the archived normal-rate signs and sampled line holonomy, then replays the saved 2-fold circle at 0.9950 against the map. |
| Second through sixth `C_NS` doublings | `tabSM07_cns_brackets`, `figSM02_cns_higher_strands`, `tabSM08_cns_perturbation` | Compare the saved bracket endpoints with Table SM7. Every published endpoint trial was recomputed on the same circle, phase, frame seed and cocycle grid with a 100,000 P pull and 10^7 measured P. Figure SM2 draws the saved higher-strand centers. `tabSM08_cns_perturbation` takes the q = 32 trials of the same record for the leading normal estimates of Table SM8 and the archived distances of the selected starts. |
| Coexisting circle pairs, 1.0514 | `compute_circles_h1p0514` | Recompute and check the four circle pairs and their sampled normal stability. |
| `C0` and two-tori, 1.0514 and [1.05147230, 1.05147240] | `compute_tori_h1p0514`, `text_c0_secondary_bracket` | Recompute the two-torus solutions and the normal-rate checks at the bracket endpoints. |
| Doublings of `C2`, 1.0516963 to 1.0530926 | `tabSM07_c2_doublings` | Read the saved carried chains S1-S4 and S7 (3 or 5 million P discarded, 10,000 P of QR warm-up, 10^7 P measured). Refit the seven doublings and the spacing ratios from the saved chain rates and locate the onset, where the leading FTLE first exceeds 2e-5 per P at 1.05309285. Figure SM3 (`figSM03_c2_onset_sections`) draws the saved sections of chain S4 on both sides of the onset. |
| Multi-start census, [1.050, 1.056] | `tabSM07_c2_doublings` | Read the saved census of 40 starts at each of 101 rates (2 x 10^6 P discarded, 10,000 P of QR warm-up, 10^7 P measured). Recompute the classes from the saved full-window rates and check the first rates above the cutoff, three runs at 1.05290 and 37 runs at 1.05312. |
| Selected trajectories, 1.0536 and 1.0539 | `tabSM03_individual_lyapunov`, `tabSM07_saved_runs` | Recompute all 20 blocks from the current zero-memory start. Separately, check archived blocks at the 100-million and 200-million additional-return checkpoints for the selected ray starts and replay their last two saved orbit links. |
| Eight period-two circles, 1.055 | `tabSM07_saved_runs` | Replay both components of every saved circle, check sampled pairwise separation, and compare the `C2` and `C2_x2` return rotations. The continuation searches that produced the fold-partner labels are outside this workflow. |
| Irregular trajectory and long-window rates, 1.06 | `fig07_chaotic_attractor_h1p06`, `tabSM03_individual_lyapunov` | Regenerate the figure trajectory, the four-start estimates in Table SM3, and the 20 long-run blocks in Table SM7. |
| Later torus doublings, 1.950 to 1.961928 | `fig08_second_doubling_cascade`, `tabSM07_saved_runs` | Recompute the zero-memory portraits in Figure 8. `tabSM07_saved_runs` reads the saved U, R and OU chains (10^6, 4 x 10^6 or 7 x 10^6 P discarded, 10,000 P of QR warm-up, 10^7 P measured), recomputes the strand counts from the saved section cluster counts, and checks the four brackets and the first exceedance of 2e-5 per G at 1.961928. |

The saved inputs are in [`inputs/frozen/routes_to_chaos/`](../inputs/frozen/routes_to_chaos/),
with their original source paths and hashes in the [provenance inventory](../inputs/frozen/PROVENANCE.md).
The workflows read the bundled files directly. The archived ray evidence
consists of sampled windows. For the first doubling
and the later spectral brackets, the checks start from saved rates or QR blocks.
