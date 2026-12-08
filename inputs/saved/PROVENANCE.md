# Saved inputs

This folder holds the data that the scripts read rather than compute: the exact matrix, starting guesses for
Newton's method, the results of runs that take many hours, and checksums of the arrays behind the paper. A
starting guess only starts Newton's method. Below we list each
file with what it contains, the scripts that read it, and the first 16 digits of its SHA-256 checksum.
[PROVENANCE.json](PROVENANCE.json) has the same records with the full checksums and sizes, and
[MANIFEST.sha256](MANIFEST.sha256) lists the checksums that `tests/test_framework.py` checks.

A *return* is one step of $P=G^2$, and rates "per return" are per step of $P$.

## `model/`

| File | Contents | Read by | SHA-256 |
|---|---|---|---|
| `exact_model.json` | the matrix $A$ and the constants $\beta$ and $\epsilon$ as exact fractions | `compute_adam_atlas`, `compute_adam_circles`, `compute_adam_gallery`, `compute_circles_h1p0514`, `compute_primary_circles`, `compute_tori_h1p0514`, `fig01_high_h_scaling`, `fig02_corner_continuation`, `fig03_master_bifurcation`, `fig04_primary_circle_birth`, `fig05_four_circles`, `fig06_attracting_saddle_tori`, `fig07_chaotic_attractor_h1p06`, `fig08_second_doubling_cascade`, `fig10_h_beta_atlas`, `fig12_d4_d5`, `fig13_fixed_learning_rate`, `fig14_loss_triggered_schedule`, `fig15_adam_small_momentum_circles`, `fig16_adam_circle_continuation`, `fig17_adam_h_beta1_atlas`, `figSM01_lyapunov_protocols`, `figSM02_cns_higher_strands`, `figSM04_four_circle_projections`, `figSM05_six_coexisting_sets`, `figSM06_saddle_torus_c0`, `figSM07_high_h_clouds`, `figSM08_epsilon_inside_atlas`, `figSM09_strange_attractor_gallery`, `figSM10_adam_continued_circles`, `figSM11_adam_h1p92_node_gallery`, `figSM12_adam_h1p92_high_gallery`, `figSM13_adam_h3p00_node_gallery`, `figSM14_adam_h3p00_high_gallery`, `figSM15_adam_h1p05_attractors`, `figSM16_adam_h1p05_near_0p3`, `figSM17_adam_h1p05_ftle`, `tab01_common_circles`, `tabSM01_fourier_settings`, `tabSM03_individual_lyapunov`, `tabSM04_SM05_normal_lyapunov`, `tabSM06_periodic_orbits`, `tabSM07_c2_doublings`, `tabSM07_cns_brackets`, `tabSM07_saved_runs`, `tabSM08_cns_perturbation`, `tabSM09_adam_last_circles`, `text_c0_secondary_bracket` | `0ee99ea5bdbbd13f` |

## `master_sweep/`

| File | Contents | Read by | SHA-256 |
|---|---|---|---|
| `master_sweep_h.npy` | the 9,000 learning rates of the bifurcation diagram | `fig03_master_bifurcation` | `d527ed618cf975e9` |

## `primary_circles/`

| File | Contents | Read by | SHA-256 |
|---|---|---|---|
| `palc_records.npz` | Fourier coefficients of four circles, named by their learning rate ($h\approx0.5579$, $0.6043$, $0.6303$ and $0.7809\times10^{-6}$); the starting guesses for the circle $C_{\mathrm{NS}}$ and for the first Adam circles | `compute_primary_circles` | `9061602bbfb4b355` |

## `circles_h1p0514/`

Starting guesses for the four circle pairs at $h=1.0514\times10^{-6}$. Two of them store $h$ as the double-precision number just below $1.0514\times10^{-6}$.

| File | Contents | Read by | SHA-256 |
|---|---|---|---|
| `C0_1.05140000.npz` | circle $C_0$ | `compute_circles_h1p0514` | `35c1f84c6107de3b` |
| `C1_1.05140000.npz` | circle $C_1$ | `compute_circles_h1p0514` | `17ce4f4186d9a13f` |
| `C2_1.05140000.npz` | circle $C_2$ | `compute_circles_h1p0514` | `3300521ba8c78b99` |
| `C_NS_1.05140000.npz` | circle $C_{\mathrm{NS}}$ | `compute_circles_h1p0514` | `4ac2e9e8d6728542` |

## `tori_h1p0514/`

| File | Contents | Read by | SHA-256 |
|---|---|---|---|
| `attracting_common.npz` | starting guess for the attracting torus at $h=1.0514\times10^{-6}$ | `compute_tori_h1p0514` | `8ab6438d494ece28` |
| `saddle_common.npz` | starting guess for the saddle torus at $h=1.0514\times10^{-6}$ | `compute_tori_h1p0514` | `8e2d231616f833c2` |

## `c0_bracket/`

Circles $C_0$ near the learning rate where the mean of its two leading normal rates changes sign (Section 7.2); starting guesses for the computation there.

| File | Contents | Read by | SHA-256 |
|---|---|---|---|
| `C0_h10537_invariance_seed.npz` | $C_0$ at $h=1.0537\times10^{-6}$ | `text_c0_secondary_bracket` | `b0de6a303bda7150` |
| `C0_1.05144000.npz` | $C_0$ at $h=1.05144\times10^{-6}$ | `text_c0_secondary_bracket` | `b4f296a5347ed2e8` |
| `C0_1.05146000.npz` | $C_0$ at $h=1.05146\times10^{-6}$ | `text_c0_secondary_bracket` | `c470967b136f6313` |
| `C0_1.05147000.npz` | $C_0$ at $h=1.05147\times10^{-6}$ | `text_c0_secondary_bracket` | `1b24486fea230f9f` |
| `C0_1.05148000.npz` | $C_0$ at $h=1.05148\times10^{-6}$ | `text_c0_secondary_bracket` | `fc892130c82a51b1` |
| `C0_1.05150000.npz` | $C_0$ at $h=1.0515\times10^{-6}$ | `text_c0_secondary_bracket` | `7ae2f64065327d90` |

## `routes_to_chaos/`

Results behind Tables SM7 and SM8 and Figures SM1, SM2 and SM3. Most of these runs take many hours, so the scripts read the saved results and compare them with the paper. Several are *scans* in the learning rate, in which each learning rate starts from the final state at the previous one.

| File | Contents | Read by | SHA-256 |
|---|---|---|---|
| `fig3b_protocols.npz` | Lyapunov exponents at 336 learning rates with the two protocols compared in Figure SM1 | `figSM01_lyapunov_protocols` | `f1957c7228130b3a` |
| `CNS_x4_x8_h1001845_invariance.npz` | Fourier data of the $q=4$ and $q=8$ circles from the torus doublings of $C_{\mathrm{NS}}$ at $h=1.001845\times10^{-6}$ | `figSM02_cns_higher_strands` | `455f09235f186b8a` |
| `CNS_x16_h1001845_4096_refinement.npz` | the same for $q=16$ | `figSM02_cns_higher_strands` | `c808fcbd2bb870d7` |
| `CNS_x32_h1001845_6144.npz` | the same for $q=32$ | `figSM02_cns_higher_strands` | `d77755c9634a7f66` |
| `CNS_x32_local_visibility_multiphase.npz` | distances from perturbed orbits to the $q=32$ circle after four numbers of returns, found with 65,536 and 131,072 angular grid points per component, at the two learning rates of Table SM8 | `tabSM08_cns_perturbation` | `83762c32b1f12b35` |
| `cns_perturbation.json` | the perturbed starting points of Table SM8 and their normal rates | `tabSM08_cns_perturbation` | `cd8ccfc102c36b7b` |
| `c0_at_h1001845.npz` | circle $C_0$ at $h=1.001845\times10^{-6}$, the reference for projections | `tabSM07_cns_brackets` | `d8fddf886982570b` |
| `cns_first_crossing.json` | the two learning rates around the first sign change of the normal rate of $C_{\mathrm{NS}}$, the rates there, and the holonomy | `tabSM07_saved_runs` | `4695c7cb7ac0f183` |
| `cns_sampled_circles.npz` | stored circles $C_{\mathrm{NS}}$, $C_0$, $C_1$ and others, used to recompute normal rates | `tabSM07_saved_runs` | `0045ab234caf13a1` |
| `selected_200m.npz` | two orbits, at $h=1.0536$ and $1.0539\times10^{-6}$, each followed for $2\times10^8$ returns: their leading rates over four blocks after $10^8$ and after $2\times10^8$ returns, and their last three states, 32 returns apart | `tabSM07_saved_runs` | `5db304fcd6669156` |
| `c2_carried_chains_10m.npz` | five scans in $h$ that carry the attractor from $C_2$, named S1–S4 (at increasing $h$) and S7 (a finer scan near the onset): learning rates, exponents over $10^7$ returns, the exponents over each quarter of that window, and a flag for each run that passed its checks | `tabSM07_c2_doublings` | `2873bb939f302afc` |
| `c2_carried_runs.json` | the settings of these scans (iterations discarded, QR warm-up, returns measured) | `tabSM07_c2_doublings` | `5a149dd6863ea3e0` |
| `c2_census_10m.json` | the settings of the classification of orbits from 40 starting points per learning rate near $C_2$, and the number in each class | `tabSM07_c2_doublings` | `50f5f52e5b0bf2a2` |
| `c2_census_10m.npz` | the same classification, start by start: labels, exponents and block exponents | `tabSM07_c2_doublings` | `dc458d055b401518` |
| `c2_doublings_10m.json` | the doubling learning rates of $C_2$ estimated from the five scans | `tabSM07_c2_doublings` | `d91d338dcb189609` |
| `c2_first_crossing_10m.json` | the first sign change of the normal rate of $C_2$, from stored 1,024-point circles at $h=1.05168\times10^{-6}$ and $1.0517\times10^{-6}$ | `tabSM07_c2_doublings` | `f72dbed3c5854243` |
| `c2_onset_sections_S4.npz` | points of scan S4 on the section $X_1=0.18905212$ at four learning rates | `figSM03_c2_onset_sections` | `c9300e193fe03a32` |
| `cns_brackets_10m.json` | runs at the ends of the intervals that contain the second to sixth doublings of $C_{\mathrm{NS}}$, measured over $10^6$ and $10^7$ returns after 100,000 discarded returns | `tabSM07_cns_brackets`, `tabSM08_cns_perturbation` | `85ba02d6ce8cd2fb` |
| `cns_first_crossing_10m.json` | the first sign change of the normal rate of $C_{\mathrm{NS}}$: sampled circles and a secant refinement, measured over $10^7$ returns | `tabSM07_cns_brackets` | `deb02cf1cf8f5dc9` |
| `cns_first_sampled_10m.json` | the eight stored circles sampled for that sign change: learning rate, label, and weighted and ordinary normal rates | `tabSM07_cns_brackets` | `fef6652cb125be61` |
| `second_cascade_10m.npz` | an ascending scan U, a finer scan OU and three restarted intervals of the second torus-doubling sequence, with exponents over ten windows, and the cluster counts of the three-strand attractor from which the strand counts are scaled | `tabSM07_saved_runs` | `fcec42fefe8e0742` |
| `second_cascade_summary.json` | where the attractor of the second sequence changes, the restarted intervals, and the onset | `tabSM07_saved_runs` | `23c27ef7e72a03d2` |

## `surveys/`

The parameter grids of the three surveys, and the classes with a shorter discard for the comparison in Section SM3.4.

| File | Contents | Read by | SHA-256 |
|---|---|---|---|
| `R_grid.npz` | the $(h,\beta)$ grid of the RMSProp survey | `fig10_h_beta_atlas` | `894c9fd272297db0` |
| `A_grid.npz` | the $(h,\beta_1)$ grid of the Adam survey | `compute_adam_atlas` | `3c1ab2808c46c326` |
| `E_grid.npz` | the rotation angles of the survey over Hessian orientations | `fig09_hessian_orientation_atlas` | `8c530f939f959619` |
| `survey_short_discard_kinds.npz` | the classes of all three surveys with 50,000 iterations discarded instead of 100,000 and the same $10^7$ measured | `compute_adam_atlas`, `fig09_hessian_orientation_atlas`, `fig10_h_beta_atlas` | `b440054bef2eaaf1` |

## `adam/`

| File | Contents | Read by | SHA-256 |
|---|---|---|---|
| `adam_continuation.npz` | the two continuation paths of Adam circles with every node, the circles plotted in Figures 16 and SM10, and the Fourier data of the last circle on each path | `fig16_adam_circle_continuation`, `figSM10_adam_continued_circles`, `tabSM09_adam_last_circles` | `e6537d85ddd02f49` |
| `adam_terminations.json` | quality checks of the last circle on each path | `tabSM09_adam_last_circles` | `3062ecb4190cabaa` |

## `checksums/`

SHA-256 checksums of the manuscript, its figures and the arrays behind the paper. A script whose result must equal ours exactly compares the checksum of its result with one of these.

| File | Contents | Read by | SHA-256 |
|---|---|---|---|
| `array_hashes_paper_runs.json` | checksums of arrays behind Figures 1, 3, 7, 8, 10, SM7, SM8 and SM9 and the Adam gallery | `compute_adam_gallery`, `fig01_high_h_scaling`, `fig03_master_bifurcation`, `fig07_chaotic_attractor_h1p06`, `fig08_second_doubling_cascade`, `fig10_h_beta_atlas`, `figSM07_high_h_clouds`, `figSM08_epsilon_inside_atlas`, `figSM09_strange_attractor_gallery` | `ec5b0d632bd5464b` |
| `array_hashes_nonsurvey.json` | checksums of arrays outside the surveys: Lyapunov and normal-rate estimates, mostly measured over $10^7$ iterations, and the orbit, circle and torus arrays of the same scripts (Figures 3, 11, 12, SM1, SM9, SM17; Tables 1, SM3–SM5; the $C_0$ bracket) | `compute_adam_gallery`, `compute_circles_h1p0514`, `compute_tori_h1p0514`, `fig03_master_bifurcation`, `fig11_d2_coexistence`, `fig12_d4_d5`, `figSM01_lyapunov_protocols`, `figSM09_strange_attractor_gallery`, `tabSM03_individual_lyapunov`, `text_c0_secondary_bracket` | `14dc940fa2cfd26b` |
| `figure_sha256.json` | checksums of the 34 figure files in `reference/paper_figures/` | `tests` | `c4536e6d4b476fce` |
| `manuscript_sha256.json` | checksums identifying the manuscript and the supplement | none | `1bdfddce4518ff95` |
| `survey_array_hashes.json` | checksums of the survey arrays: exponents, recurrence errors, classes and block sums | `compute_adam_atlas`, `fig09_hessian_orientation_atlas`, `fig10_h_beta_atlas` | `ea4952d645281d1f` |
