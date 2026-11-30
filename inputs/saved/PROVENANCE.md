# Saved inputs

This folder holds the data that the scripts read rather than compute. It has the exact matrix, starting guesses for
Newton's method, the results of runs that take many hours, and checksums of our results. Below we list each file with
what it contains, the scripts that read it, and the first 16 digits of its SHA-256 checksum.
[PROVENANCE.json](PROVENANCE.json) gives, for each file, the full checksum, the size and the name of the original file
in our working project. [MANIFEST.sha256](MANIFEST.sha256) lists the checksums that `tests/test_framework.py` checks.

The matrix $A$ of the paper is the symmetric part of a matrix $A_{\mathrm{old}}$ that we used in early computations,
$A=(A_{\mathrm{old}}+A_{\mathrm{old}}^\top)/2$. Some starting guesses below were computed with $A_{\mathrm{old}}$. We
use them only as starting points, and every object in the paper is computed again with $A$. File names containing
`A_sym` refer to $A$.

A *return* is one step of $P=G^2$, and rates "per return" are per step of $P$.

## `model/`

| File | Contents | Read by | SHA-256 |
|---|---|---|---|
| `exact_model.json` | the matrix $A$ and the constants $\beta$ and $\epsilon$ as exact fractions | every script with the fixed $3\times3$ matrix | `1246b259d022ae16` |

## `master_sweep/`

| File | Contents | Read by | SHA-256 |
|---|---|---|---|
| `master_sweep_h.npy` | the 9,000 learning rates of the bifurcation diagram | `fig03_master_bifurcation` | `d527ed618cf975e9` |

## `primary_circles/`

| File | Contents | Read by | SHA-256 |
|---|---|---|---|
| `palc_records.npz` | Fourier coefficients of four circles from an earlier continuation with $A_{\mathrm{old}}$; the starting guesses for the primary circles and for the first Adam circles | `compute_primary_circles` | `f1ac07eb5416ee0f` |

## `circles_h1p0514/`

Starting guesses for the four circle pairs at $h=1.0514\times10^{-6}$, all computed with $A_{\mathrm{old}}$. Two of
them were computed at the double-precision number just below $1.0514\times10^{-6}$.

| File | Contents | Read by | SHA-256 |
|---|---|---|---|
| `C0_1.05140000.npz` | circle $C_0$ (computed just below $1.0514\times10^{-6}$) | `compute_circles_h1p0514` | `35c1f84c6107de3b` |
| `C1_1.05140000.npz` | circle $C_1$ | `compute_circles_h1p0514` | `17ce4f4186d9a13f` |
| `C2_1.05140000.npz` | circle $C_2$ | `compute_circles_h1p0514` | `3300521ba8c78b99` |
| `C_NS_filled_1.051400000000_accepted.npz` | circle $C_{\mathrm{NS}}$ (computed just below $1.0514\times10^{-6}$) | `compute_circles_h1p0514` | `4ac2e9e8d6728542` |

## `tori_h1p0514/`

| File | Contents | Read by | SHA-256 |
|---|---|---|---|
| `attracting_common.npz` | the attracting torus at $h=1.0514\times10^{-6}$, computed with $A_{\mathrm{old}}$ just below that learning rate; a starting guess | `compute_tori_h1p0514` | `8ab6438d494ece28` |
| `saddle_common.npz` | the saddle torus, computed with $A_{\mathrm{old}}$; a starting guess | `compute_tori_h1p0514` | `8e2d231616f833c2` |

## `c0_bracket/`

Circles $C_0$ near the learning rate where its two leading normal rates change sign (Section 7.2).

| File | Contents | Read by | SHA-256 |
|---|---|---|---|
| `A_sym_C0_h10537_invariance_seed.npz` | $C_0$ computed with $A$ at $h=1.0537\times10^{-6}$; the starting guess from above | `text_c0_secondary_bracket` | `b0de6a303bda7150` |
| `C0_1.05144000.npz` | $C_0$ computed with $A_{\mathrm{old}}$ at $h=1.05144\times10^{-6}$ | `text_c0_secondary_bracket` | `b4f296a5347ed2e8` |
| `C0_1.05146000.npz` | the same at $h=1.05146\times10^{-6}$ | `text_c0_secondary_bracket` | `c470967b136f6313` |
| `C0_1.05147000.npz` | the same at $h=1.05147\times10^{-6}$ | `text_c0_secondary_bracket` | `1b24486fea230f9f` |
| `C0_1.05148000.npz` | the same at $h=1.05148\times10^{-6}$ | `text_c0_secondary_bracket` | `fc892130c82a51b1` |
| `C0_1.05150000.npz` | the same at $h=1.0515\times10^{-6}$ | `text_c0_secondary_bracket` | `7ae2f64065327d90` |

## `routes_to_chaos/`

Results behind Tables SM7 and SM8 and Figures SM1, SM2 and SM3, all computed with $A$. Most of these runs take many
hours, so the scripts read the saved results and compare them with the paper. Several are *scans* in the learning
rate, in which each learning rate starts from the final state at the previous one.

| File | Contents | Read by | SHA-256 |
|---|---|---|---|
| `fig3b_corrected.npz` | Lyapunov exponents at 336 learning rates, computed with the earlier and the current protocol | `figSM01_lyapunov_protocols` | `216584e306eb166a` |
| `A_sym_CNS_x4_x8_h1001845_invariance.npz` | Fourier data of the $q=4$ and $q=8$ circles from the torus doublings of $C_{\mathrm{NS}}$ at $h=1.001845\times10^{-6}$ | `figSM02_cns_higher_strands` | `455f09235f186b8a` |
| `A_sym_CNS_x16_h1001845_4096_refinement.npz` | the same for $q=16$ | `figSM02_cns_higher_strands` | `c808fcbd2bb870d7` |
| `A_sym_CNS_x32_h1001845_6144.npz` | the same for $q=32$ | `figSM02_cns_higher_strands` | `d77755c9634a7f66` |
| `A_sym_CNS_x32_local_visibility_multiphase.npz` | distances from perturbed orbits to the $q=32$ circle after 65,536 and 131,072 returns, at the two learning rates of Table SM8 | `tabSM08_cns_perturbation` | `83762c32b1f12b35` |
| `cns_perturbation.json` | the perturbed starting points of Table SM8 and their normal rates | `tabSM08_cns_perturbation` | `cd8ccfc102c36b7b` |
| `c0_at_h1001845.npz` | circle $C_0$ at $h=1.001845\times10^{-6}$, the reference for projections | `tabSM07_cns_brackets` | `d8fddf886982570b` |
| `cns_first_crossing.json` | the two learning rates around the first sign change of the normal rate of $C_{\mathrm{NS}}$, the rates there, and the holonomy | `tabSM07_saved_runs` | `4695c7cb7ac0f183` |
| `cns_sampled_circles.npz` | stored circles $C_{\mathrm{NS}}$, $C_0$, $C_1$ and others from twelve earlier runs, used to recompute normal rates | `tabSM07_saved_runs` | `0045ab234caf13a1` |
| `selected_200m.npz` | two orbits started near a circle and followed for $10^8$ and $2\times10^8$ returns: their rates over four blocks and their last states | `tabSM07_saved_runs` | `5db304fcd6669156` |
| `c2_carried_chains_10m.npz` | five scans S1–S4 and S7 following $C_2$: learning rates, exponents over $10^7$ returns, the exponents over each quarter of that window, and a flag for each run that passed its checks | `tabSM07_c2_doublings` | `2873bb939f302afc` |
| `c2_carried_receipt.json` | the settings of these scans (iterations discarded, QR warm-up, returns measured) and the checksums of their source files | `tabSM07_c2_doublings` | `bb714d327ce2f578` |
| `c2_census_10m.json` | the settings of the classification of orbits from 40 starting points per learning rate near $C_2$, and the number in each class | `tabSM07_c2_doublings` | `3ab8c3fc4f69429f` |
| `c2_census_10m.npz` | the same classification, start by start: labels, exponents and block exponents | `tabSM07_c2_doublings` | `dc458d055b401518` |
| `c2_doublings_10m.json` | the doubling learning rates of $C_2$ estimated from the five scans | `tabSM07_c2_doublings` | `efa5cc75442e31c3` |
| `c2_first_crossing_10m.json` | the first sign change of the normal rate of $C_2$, from stored 1,024-point circles at $h=1.05168\times10^{-6}$ and $1.0517\times10^{-6}$ | `tabSM07_c2_doublings` | `f72dbed3c5854243` |
| `c2_onset_sections_S4.npz` | points of scan S4 on the section $X_1=0.18905212$ at four learning rates | `figSM03_c2_onset_sections` | `c9300e193fe03a32` |
| `cns_brackets_10m.json` | runs at the ends of the intervals that contain the second to sixth doublings of $C_{\mathrm{NS}}$, measured over $10^6$ and $10^7$ returns after 100,000 discarded returns | `tabSM07_cns_brackets`, `tabSM08_cns_perturbation` | `66179757cedbba4b` |
| `cns_first_crossing_10m.json` | the first sign change of the normal rate of $C_{\mathrm{NS}}$: sampled circles and a secant refinement, measured over $10^7$ returns | `tabSM07_cns_brackets` | `af2d6d2e4bb0f143` |
| `cns_first_sampled_10m.json` | the eight stored circles sampled for that sign change | `tabSM07_cns_brackets` | `d23725dc3c5a46c9` |
| `route_inputs_provenance.json` | the original sources and checksums of the files in this folder | none; a record only | `7f574ce841157fa4` |
| `second_cascade_10m.npz` | scans U and OU and three restarted intervals of the second torus-doubling sequence, with exponents over ten windows, and an earlier coarse scan | `tabSM07_saved_runs` | `fcec42fefe8e0742` |
| `second_cascade_summary.json` | where the attractor of the second sequence changes, the restarted intervals, and the onset | `tabSM07_saved_runs` | `45aeef8da29afcfa` |

## `surveys/`

The parameter grids of the three surveys, and the classes from runs that discard fewer iterations, for the comparison
in Section SM3.4.

| File | Contents | Read by | SHA-256 |
|---|---|---|---|
| `R_standard_grid.npz` | the $(h,\beta)$ grid of the RMSProp survey, with exponents and classes from an earlier run (50,000 iterations discarded and 50,000 measured) | `fig10_h_beta_atlas` | `c729275bc9a36966` |
| `A_standard_grid.npz` | the same for the Adam survey over $(h,\beta_1)$ | `compute_adam_atlas` | `123169e2aa74847e` |
| `E_standard_grid.npz` | the same for the survey over Hessian orientations | `fig09_hessian_orientation_atlas` | `724821530c7d5220` |
| `survey_prior_discard_kinds.npz` | the classes of all three surveys with 50,000 iterations discarded instead of 100,000 and the same $10^7$ measured | `fig09_hessian_orientation_atlas`, `fig10_h_beta_atlas`, `compute_adam_atlas` | `1be5e97537a10d2b` |

## `adam/`

| File | Contents | Read by | SHA-256 |
|---|---|---|---|
| `adam_continuation.npz` | the two continuation paths of Adam circles and the Fourier data of the last circle on each | `fig16_adam_circle_continuation`, `figSM10_adam_continued_circles`, `tabSM09_adam_last_circles` | `e6537d85ddd02f49` |
| `adam_terminations.json` | quality checks of the last circle on each path | `tabSM09_adam_last_circles` | `3062ecb4190cabaa` |

## `checksums/`

SHA-256 checksums of the manuscript, its figures and the arrays of our full runs. A script whose result must equal ours
exactly compares the checksum of its result with one of these.

| File | Contents | Read by | SHA-256 |
|---|---|---|---|
| `array_hashes_zero_memory.json` | checksums of the arrays from our run of 2026-11-18, with the memory variables started at zero | the scripts of Figures 1, 3, 7, 8, 10, SM7, SM8 and SM9, and the Adam gallery | `96f029010fafe0ef` |
| `array_hashes_nonsurvey.json` | checksums of the Lyapunov arrays of our $10^7$-iteration runs outside the surveys (Figures 3, 11, 12, SM1, SM9, SM17; Tables 1, SM3–SM5; the $C_0$ bracket) | the scripts of those items | `ebac95244a51afbe` |
| `figure_sha256.json` | checksums of the 34 figure files in `reference/paper_figures/` | `tests/test_framework.py` | `d2975d3cf30cb81f` |
| `manuscript_sha256.json` | checksums of `main.tex`, `supplement.tex` and the PDFs of the manuscript of 2026-11-25 | none; a record only | `09cb0bc941568326` |
| `survey_array_hashes.json` | checksums of the survey arrays of our $10^7$-iteration runs: exponents, recurrence errors, classes and block sums | the three survey scripts | `2e1c9fa3ca9e00c4` |
