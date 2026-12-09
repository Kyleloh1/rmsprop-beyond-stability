# Table SM7 reproduction coverage

[Table SM7 in the paper map](../paper_map.toml) lists the required scripts.
Run them with `python reproduce.py run` or pass individual script names.
The results use the exact matrix `A` of the paper. `G` is one iteration and `P = G²` is the map over two steps.

| Row (learning rates in units of 10⁻⁶) | Script | Computation in this package |
|---|---|---|
| Period-two orbit on the branch `s4` and `C_NS`, 0.55222246 | `fig04_primary_circle_birth`, `compute_primary_circles` | Recompute the multiplier crossing and the calculation of `C_NS`. |
| First torus doubling of `C_NS`, near 0.99245872 | `tabSM07_cns_brackets`, `tabSM07_saved_runs` | `tabSM07_cns_brackets` reads the saved leading normal estimates of the eight stored `C_NS` circles between 0.99245 and 0.9930 and of three Newton-corrected secant circles, each measured over 10^7 P after 100,000 discarded P. It finds the single sampled sign change in [0.99245, 0.99246] and recomputes the secant zero. `tabSM07_saved_runs` reads the saved normal-rate signs and sampled line holonomy, then evaluates the map on the saved 2-fold circle at 0.9950. |
| Second through suggested sixth doublings of `C_NS` | `tabSM07_cns_brackets`, `figSM02_cns_higher_strands`, `tabSM08_cns_perturbation` | Compare the saved bracket endpoints with Table SM7. Each endpoint has one or two trials, whose phase, frame seed and cocycle grid are recorded in `cns_brackets_10m.json`, each with 100,000 discarded P and 10^7 measured P. Figure SM2 draws the saved higher-strand centers. `tabSM08_cns_perturbation` takes the q = 32 trials of the same record for the leading normal estimates of Table SM8 and the saved distances of the selected starts. |
| Coexisting period-two circles, 1.0514 | `compute_circles_h1p0514` | Recompute and check the four circle pairs and their sampled normal stability. |
| `C0` and two-tori, 1.0514 and [1.05147230, 1.05147240] | `compute_tori_h1p0514`, `text_c0_secondary_bracket` | Recompute the two-torus solutions and the normal-rate checks at the bracket endpoints. |
| Torus doublings of `C2`, 1.0516963 to 1.0530926 | `tabSM07_c2_doublings` | Read the five saved scans along the branch (3 or 5 million P discarded, 10,000 P of QR warm-up, 10^7 P measured). Refit the seven doublings and the spacing ratios from the saved chain rates and locate the onset, where the leading FTLE first exceeds 2e-5 per P at 1.05309285. Figure SM3 (`figSM03_c2_onset_sections`) draws saved sections from one of these scans on both sides of the onset. |
| Multiple starts, [1.050, 1.056] | `tabSM07_c2_doublings` | Read the saved classification of 40 starts at each of 101 rates (2 x 10^6 P discarded, 10,000 P of QR warm-up, 10^7 P measured). Recompute the classes from the saved full-window rates and check the first rates with an FTLE above 2 x 10^-5 per P, three runs at 1.05290 and 37 runs at 1.05312. |
| Chaotic trajectories, 1.0536 and 1.0539 | `tabSM03_individual_lyapunov`, `tabSM07_saved_runs` | Recompute all 20 blocks from the paper's initial state. Separately, check the saved blocks at the 100-million and 200-million additional-return checkpoints for the selected starts and iterate the map along their last two saved orbit links. |
| Additional period-two circles, 1.055 | `tabSM07_saved_runs` | Evaluate the map on both components of every saved circle, check sampled pairwise separation, and compare the `C2` and `C2_x2` return rotations. The fold-partner labels are read from the saved circles. |
| Chaotic trajectories, 1.06 | `fig07_chaotic_attractor_h1p06`, `tabSM03_individual_lyapunov` | Regenerate the figure trajectory, the four-start estimates in Table SM3, and the 20 long-run blocks in Table SM7. |
| Second torus-doubling sequence, 1.950 to 1.96150 | `fig08_second_doubling_cascade`, `tabSM07_saved_runs` | Recompute the portraits in Figure 8. `tabSM07_saved_runs` reads the two saved scans and three restarted intervals (10^6, 4 x 10^6 or 7 x 10^6 P discarded, 10,000 P of QR warm-up, 10^7 P measured), recomputes the strand counts from the saved section cluster counts, and checks the four brackets and the first exceedance of 2e-5 per G at 1.961928. |

The saved inputs are in [`inputs/saved/routes_to_chaos/`](../inputs/saved/routes_to_chaos/),
described with their checksums in [PROVENANCE.md](../inputs/saved/PROVENANCE.md). The saved long runs
consist of sampled windows. For the first doubling
and the later spectral brackets, the checks start from saved rates or QR blocks.
