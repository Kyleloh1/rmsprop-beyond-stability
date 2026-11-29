# Scripts

One script per figure, table or shared computation of the paper. Scripts whose
names start with `compute_` produce data that several figures or tables use.
Each script lists the files it reads in `INPUTS` and the files it writes in
`OUTPUTS`; reading or writing any other file is an error. The printed numbers
a script is checked against are in `reference/printed_values/<script>.json`.

Run one script, and the scripts whose outputs it reads, with
`python reproduce.py run <script>` (a unique prefix such as `fig05` is enough).

This page is written by `python reproduce.py index`.

## `period_two/`

| Script | Paper | Reads | Writes |
|---|---|---|---|
| [`fig01_high_h_scaling`](period_two/fig01_high_h_scaling.py) | Fig. 1 | `inputs/frozen/checksums/array_hashes_zero_memory.json`<br>`inputs/frozen/model/exact_model.json` | `data/high_h_scaling.npz`<br>`data/relative_ranges.json`<br>`figures/normalized_radius_scaling.pdf` |
| [`fig02_corner_continuation`](period_two/fig02_corner_continuation.py) | Fig. 2 | `inputs/frozen/model/exact_model.json` | `data/corner_path_points.csv`<br>`data/corner_paths.npz`<br>`data/corner_summary.json`<br>`data/requalification.json`<br>`figures/corner_seeded_continuation.pdf` |
| [`figSM07_high_h_clouds`](period_two/figSM07_high_h_clouds.py) | Fig. SM7 | `inputs/frozen/checksums/array_hashes_zero_memory.json`<br>`inputs/frozen/model/exact_model.json` | `data/high_h_clouds.npz`<br>`figures/high_h_normalized_clouds.pdf` |

## `circles_and_tori/`

| Script | Paper | Reads | Writes |
|---|---|---|---|
| [`compute_circles_h1p0514`](circles_and_tori/compute_circles_h1p0514.py) | Table SM7 | `inputs/frozen/checksums/array_hashes_nonsurvey.json`<br>`inputs/frozen/circles_h1p0514/C0_1.05140000.npz`<br>`inputs/frozen/circles_h1p0514/C1_1.05140000.npz`<br>`inputs/frozen/circles_h1p0514/C2_1.05140000.npz`<br>`inputs/frozen/circles_h1p0514/C_NS_filled_1.051400000000_accepted.npz`<br>`inputs/frozen/model/exact_model.json` | `data/C0.npz`<br>`data/C1.npz`<br>`data/C2.npz`<br>`data/C_NS.npz`<br>`data/basin_screen.json`<br>`data/basin_screen_orbits.npz`<br>`data/invariance.json`<br>`data/normal_rates.json` |
| [`compute_primary_circles`](circles_and_tori/compute_primary_circles.py) | shared data | `inputs/frozen/model/exact_model.json`<br>`inputs/frozen/primary_circles/palc_records.npz` | `data/A_0009.npz`<br>`data/A_0011.npz`<br>`data/A_0055.npz`<br>`data/D_0003.npz`<br>`data/D_0003_route_B.npz`<br>`data/primary_circles.json` |
| [`compute_tori_h1p0514`](circles_and_tori/compute_tori_h1p0514.py) | Table SM7 | `inputs/frozen/checksums/array_hashes_nonsurvey.json`<br>`inputs/frozen/model/exact_model.json`<br>`inputs/frozen/tori_h1p0514/attracting_common.npz`<br>`inputs/frozen/tori_h1p0514/saddle_common.npz` | `data/attracting_torus.npz`<br>`data/correction.json`<br>`data/normal_rates.json`<br>`data/quality.json`<br>`data/saddle_torus.npz`<br>`data/sections.npz` |
| [`fig04_primary_circle_birth`](circles_and_tori/fig04_primary_circle_birth.py) | Fig. 4, Table SM7 | `inputs/frozen/model/exact_model.json`<br>`outputs/compute_primary_circles/data/A_0009.npz`<br>`outputs/compute_primary_circles/data/D_0003.npz` | `data/circle_checks.json`<br>`data/primary_crossing.json`<br>`data/primary_orbits.npz`<br>`figures/primary_circle_birth.pdf` |
| [`fig05_four_circles`](circles_and_tori/fig05_four_circles.py) | Fig. 5 | `inputs/frozen/model/exact_model.json`<br>`outputs/compute_circles_h1p0514/data/C0.npz`<br>`outputs/compute_circles_h1p0514/data/C1.npz`<br>`outputs/compute_circles_h1p0514/data/C2.npz`<br>`outputs/compute_circles_h1p0514/data/C_NS.npz`<br>`outputs/compute_circles_h1p0514/data/basin_screen.json`<br>`outputs/compute_circles_h1p0514/data/normal_rates.json` | `figures/four_circles_h10514.pdf` |
| [`fig06_attracting_saddle_tori`](circles_and_tori/fig06_attracting_saddle_tori.py) | Fig. 6 | `inputs/frozen/model/exact_model.json`<br>`outputs/compute_tori_h1p0514/data/attracting_torus.npz`<br>`outputs/compute_tori_h1p0514/data/saddle_torus.npz`<br>`outputs/compute_tori_h1p0514/data/sections.npz` | `data/figure_data.npz`<br>`figures/attracting_saddle_tori.pdf` |
| [`figSM04_four_circle_projections`](circles_and_tori/figSM04_four_circle_projections.py) | Fig. SM4 | `inputs/frozen/model/exact_model.json`<br>`outputs/compute_circles_h1p0514/data/C0.npz`<br>`outputs/compute_circles_h1p0514/data/C1.npz`<br>`outputs/compute_circles_h1p0514/data/C2.npz`<br>`outputs/compute_circles_h1p0514/data/C_NS.npz`<br>`outputs/compute_circles_h1p0514/data/basin_screen.json`<br>`outputs/compute_circles_h1p0514/data/normal_rates.json` | `figures/four_circles_projections.pdf` |
| [`figSM05_six_coexisting_sets`](circles_and_tori/figSM05_six_coexisting_sets.py) | Fig. SM5 | `inputs/frozen/model/exact_model.json`<br>`outputs/compute_circles_h1p0514/data/C0.npz`<br>`outputs/compute_circles_h1p0514/data/C1.npz`<br>`outputs/compute_circles_h1p0514/data/C2.npz`<br>`outputs/compute_circles_h1p0514/data/C_NS.npz`<br>`outputs/compute_tori_h1p0514/data/attracting_torus.npz`<br>`outputs/compute_tori_h1p0514/data/saddle_torus.npz` | `data/figure_data.npz`<br>`figures/six_sets_projections.pdf` |
| [`figSM06_saddle_torus_c0`](circles_and_tori/figSM06_saddle_torus_c0.py) | Fig. SM6 | `inputs/frozen/model/exact_model.json`<br>`outputs/compute_circles_h1p0514/data/C0.npz`<br>`outputs/compute_tori_h1p0514/data/saddle_torus.npz`<br>`outputs/compute_tori_h1p0514/data/sections.npz` | `data/figure_data.npz`<br>`figures/saddle_torus_c0.pdf` |
| [`tab01_common_circles`](circles_and_tori/tab01_common_circles.py) | Table 1 | `inputs/frozen/model/exact_model.json`<br>`outputs/compute_circles_h1p0514/data/C0.npz`<br>`outputs/compute_circles_h1p0514/data/C1.npz`<br>`outputs/compute_circles_h1p0514/data/C2.npz`<br>`outputs/compute_circles_h1p0514/data/C_NS.npz`<br>`outputs/compute_circles_h1p0514/data/normal_rates.json` | `data/table01.csv`<br>`data/table01.tex` |
| [`tabSM01_fourier_settings`](circles_and_tori/tabSM01_fourier_settings.py) | Table SM1 | `inputs/frozen/model/exact_model.json`<br>`outputs/compute_circles_h1p0514/data/invariance.json`<br>`outputs/compute_tori_h1p0514/data/quality.json` | `data/fourier_settings.json` |
| [`tabSM04_SM05_normal_lyapunov`](circles_and_tori/tabSM04_SM05_normal_lyapunov.py) | Table SM4, Table SM5 | `inputs/frozen/model/exact_model.json`<br>`outputs/compute_circles_h1p0514/data/normal_rates.json`<br>`outputs/compute_tori_h1p0514/data/normal_rates.json` | `data/normal_lyapunov_ranges.json` |
| [`text_c0_secondary_bracket`](circles_and_tori/text_c0_secondary_bracket.py) | Table SM7 | `inputs/frozen/c0_bracket/A_sym_C0_h10537_invariance_seed.npz`<br>`inputs/frozen/c0_bracket/C0_1.05144000.npz`<br>`inputs/frozen/c0_bracket/C0_1.05146000.npz`<br>`inputs/frozen/c0_bracket/C0_1.05147000.npz`<br>`inputs/frozen/c0_bracket/C0_1.05148000.npz`<br>`inputs/frozen/c0_bracket/C0_1.05150000.npz`<br>`inputs/frozen/checksums/array_hashes_nonsurvey.json`<br>`inputs/frozen/model/exact_model.json`<br>`outputs/compute_circles_h1p0514/data/C0.npz` | `data/c0_bracket.json`<br>`data/c0_bracket_centers.npz` |

## `routes_to_chaos/`

| Script | Paper | Reads | Writes |
|---|---|---|---|
| [`fig03_master_bifurcation`](routes_to_chaos/fig03_master_bifurcation.py) | Fig. 3 | `inputs/frozen/checksums/array_hashes_nonsurvey.json`<br>`inputs/frozen/checksums/array_hashes_zero_memory.json`<br>`inputs/frozen/master_sweep/master_sweep_h.npy`<br>`inputs/frozen/model/exact_model.json`<br>`outputs/figSM01_lyapunov_protocols/data/protocols.npz` | `data/A_sym_master_sweep_input.bin`<br>`data/master_sweep.npz`<br>`figures/rmsprop_bifurcation_ftle.pdf` |
| [`fig07_chaotic_attractor_h1p06`](routes_to_chaos/fig07_chaotic_attractor_h1p06.py) | Fig. 7, Table SM7 | `inputs/frozen/checksums/array_hashes_zero_memory.json`<br>`inputs/frozen/model/exact_model.json` | `data/h106_orbit.npz`<br>`data/h106_summary.json`<br>`figures/chaotic_attractor_x_w_h106.pdf` |
| [`fig08_second_doubling_cascade`](routes_to_chaos/fig08_second_doubling_cascade.py) | Fig. 8, Table SM7 | `inputs/frozen/checksums/array_hashes_zero_memory.json`<br>`inputs/frozen/model/exact_model.json` | `data/q3_doubling_orbits.npz`<br>`data/q3_odd_orbits.npz`<br>`figures/second_doubling_cascade.pdf` |
| [`figSM01_lyapunov_protocols`](routes_to_chaos/figSM01_lyapunov_protocols.py) | Fig. SM1 | `inputs/frozen/checksums/array_hashes_nonsurvey.json`<br>`inputs/frozen/model/exact_model.json`<br>`inputs/frozen/routes_to_chaos/fig3b_corrected.npz` | `data/long_blocks.npz`<br>`data/protocols.npz`<br>`figures/fig3b_protocols.pdf` |
| [`figSM02_cns_higher_strands`](routes_to_chaos/figSM02_cns_higher_strands.py) | Fig. SM2 | `inputs/frozen/model/exact_model.json`<br>`inputs/frozen/routes_to_chaos/A_sym_CNS_x16_h1001845_4096_refinement.npz`<br>`inputs/frozen/routes_to_chaos/A_sym_CNS_x32_h1001845_6144.npz`<br>`inputs/frozen/routes_to_chaos/A_sym_CNS_x4_x8_h1001845_invariance.npz` | `figures/cns_higher_strands.pdf` |
| [`figSM03_c2_onset_sections`](routes_to_chaos/figSM03_c2_onset_sections.py) | Fig. SM3 | `inputs/frozen/routes_to_chaos/c2_onset_sections_S4.npz` | `data/c2_onset_sections.npz`<br>`figures/c2_onset_sections.pdf` |
| [`figSM08_epsilon_inside_atlas`](routes_to_chaos/figSM08_epsilon_inside_atlas.py) | Fig. SM8 | `inputs/frozen/checksums/array_hashes_zero_memory.json`<br>`inputs/frozen/model/exact_model.json` | `data/A_sym_inside_sweep.bin`<br>`data/inside_ftle.npz`<br>`data/inside_summary.json`<br>`data/inside_sweep.npz`<br>`data/inside_sweep_legacy_clang.npz`<br>`figures/epsilon_inside_bifurcation_atlas.pdf` |
| [`figSM09_strange_attractor_gallery`](routes_to_chaos/figSM09_strange_attractor_gallery.py) | Fig. SM9 | `inputs/frozen/checksums/array_hashes_nonsurvey.json`<br>`inputs/frozen/checksums/array_hashes_zero_memory.json`<br>`inputs/frozen/model/exact_model.json` | `data/chaotic_gallery_orbits.npz`<br>`data/gallery_exponents.npz`<br>`data/gallery_rates.json`<br>`figures/strange_attractor_gallery.pdf` |
| [`tabSM03_individual_lyapunov`](routes_to_chaos/tabSM03_individual_lyapunov.py) | Table SM3, Table SM7 | `inputs/frozen/checksums/array_hashes_nonsurvey.json`<br>`inputs/frozen/model/exact_model.json`<br>`outputs/fig11_d2_coexistence/data/audit.json`<br>`outputs/fig11_d2_coexistence/data/d2_portrait_long.npz`<br>`outputs/fig12_d4_d5/data/A_sym_d4_bifurcation.npz`<br>`outputs/fig12_d4_d5/data/A_sym_d4_d5_figure.json`<br>`outputs/fig12_d4_d5/data/A_sym_d5_bifurcation.npz` | `data/adam_individual.npz`<br>`data/h106_exponents.npz`<br>`data/individual_lyapunov.json`<br>`data/rmsprop_persistence.npz` |
| [`tabSM07_c2_doublings`](routes_to_chaos/tabSM07_c2_doublings.py) | Table SM7 | `inputs/frozen/model/exact_model.json`<br>`inputs/frozen/routes_to_chaos/c2_carried_chains_10m.npz`<br>`inputs/frozen/routes_to_chaos/c2_carried_receipt.json`<br>`inputs/frozen/routes_to_chaos/c2_census_10m.json`<br>`inputs/frozen/routes_to_chaos/c2_census_10m.npz`<br>`inputs/frozen/routes_to_chaos/c2_doublings_10m.json`<br>`inputs/frozen/routes_to_chaos/c2_first_crossing_10m.json` | `data/c2_census.json`<br>`data/c2_doublings.json`<br>`data/c2_onset.json` |
| [`tabSM07_cns_brackets`](routes_to_chaos/tabSM07_cns_brackets.py) | Table SM7 | `inputs/frozen/model/exact_model.json`<br>`inputs/frozen/routes_to_chaos/c0_at_h1001845.npz`<br>`inputs/frozen/routes_to_chaos/cns_brackets_10m.json`<br>`inputs/frozen/routes_to_chaos/cns_first_crossing_10m.json`<br>`inputs/frozen/routes_to_chaos/cns_first_sampled_10m.json` | `data/c0_zero_start.npz`<br>`data/first_sign_change.json`<br>`data/normal_sign_brackets.json` |
| [`tabSM07_saved_runs`](routes_to_chaos/tabSM07_saved_runs.py) | Table SM7 | `inputs/frozen/model/exact_model.json`<br>`inputs/frozen/routes_to_chaos/cns_first_crossing.json`<br>`inputs/frozen/routes_to_chaos/cns_sampled_circles.npz`<br>`inputs/frozen/routes_to_chaos/second_cascade_10m.npz`<br>`inputs/frozen/routes_to_chaos/second_cascade_summary.json`<br>`inputs/frozen/routes_to_chaos/selected_200m.npz` | `data/circle_evidence.json`<br>`data/ray_checkpoint_spectra.npz`<br>`data/second_cascade_brackets.json` |
| [`tabSM08_cns_perturbation`](routes_to_chaos/tabSM08_cns_perturbation.py) | Table SM8 | `inputs/frozen/model/exact_model.json`<br>`inputs/frozen/routes_to_chaos/A_sym_CNS_x32_local_visibility_multiphase.npz`<br>`inputs/frozen/routes_to_chaos/cns_brackets_10m.json`<br>`inputs/frozen/routes_to_chaos/cns_perturbation.json` | `data/selected_perturbations.json` |

## `surveys/`

| Script | Paper | Reads | Writes |
|---|---|---|---|
| [`fig09_hessian_orientation_atlas`](surveys/fig09_hessian_orientation_atlas.py) | Fig. 9, Table SM2 | `inputs/frozen/checksums/survey_array_hashes.json`<br>`inputs/frozen/surveys/E_standard_grid.npz`<br>`inputs/frozen/surveys/survey_prior_discard_kinds.npz` | `data/paper_survey.npz`<br>`figures/hessian_orientation_atlas.pdf` |
| [`fig10_h_beta_atlas`](surveys/fig10_h_beta_atlas.py) | Fig. 10, Table SM2 | `inputs/frozen/checksums/array_hashes_zero_memory.json`<br>`inputs/frozen/checksums/survey_array_hashes.json`<br>`inputs/frozen/model/exact_model.json`<br>`inputs/frozen/surveys/R_standard_grid.npz`<br>`inputs/frozen/surveys/survey_prior_discard_kinds.npz` | `data/A_sym_h_beta_portraits.npz`<br>`data/paper_survey.npz`<br>`figures/rmsprop_h_beta_atlas.pdf` |
| [`tabSM06_periodic_orbits`](surveys/tabSM06_periodic_orbits.py) | Table SM6 | `inputs/frozen/model/exact_model.json` | `data/periodic_orbits.npz`<br>`data/shooting_summary.json`<br>`data/table_sm6.csv`<br>`data/table_sm6.tex` |

## `extensions/`

| Script | Paper | Reads | Writes |
|---|---|---|---|
| [`fig11_d2_coexistence`](extensions/fig11_d2_coexistence.py) | Fig. 11 | `inputs/frozen/checksums/array_hashes_nonsurvey.json` | `data/audit.json`<br>`data/d1_sweep.npz`<br>`data/d2_portrait.npz`<br>`data/d2_portrait_long.npz`<br>`data/d2_sweep.npz`<br>`data/period2.npz`<br>`figures/d2_bifurcation_coexistence.pdf` |
| [`fig12_d4_d5`](extensions/fig12_d4_d5.py) | Fig. 12 | `inputs/frozen/checksums/array_hashes_nonsurvey.json`<br>`inputs/frozen/model/exact_model.json` | `data/A_sym_d4_bifurcation.npz`<br>`data/A_sym_d4_d5_figure.json`<br>`data/A_sym_d5_bifurcation.npz`<br>`data/ftle_ensemble_h106_d4.npz`<br>`data/ftle_ensemble_h106_d5.npz`<br>`figures/d4_d5_bifurcations.pdf` |
| [`fig13_fixed_learning_rate`](extensions/fig13_fixed_learning_rate.py) | Fig. 13 | `inputs/frozen/model/exact_model.json` | `data/fixed_rate_trajectory.npz`<br>`figures/fixed_learning_rate_trajectory.pdf` |
| [`fig14_loss_triggered_schedule`](extensions/fig14_loss_triggered_schedule.py) | Fig. 14 | `inputs/frozen/model/exact_model.json` | `data/loss_triggered_schedule.npz`<br>`figures/loss_triggered_schedule.pdf` |

## `adam/`

| Script | Paper | Reads | Writes |
|---|---|---|---|
| [`compute_adam_atlas`](adam/compute_adam_atlas.py) | shared data | `inputs/frozen/checksums/survey_array_hashes.json`<br>`inputs/frozen/model/exact_model.json`<br>`inputs/frozen/surveys/A_standard_grid.npz`<br>`inputs/frozen/surveys/survey_prior_discard_kinds.npz` | `data/paper_survey.npz` |
| [`compute_adam_circles`](adam/compute_adam_circles.py) | shared data | `inputs/frozen/model/exact_model.json`<br>`outputs/compute_primary_circles/data/A_0011.npz`<br>`outputs/compute_primary_circles/data/A_0055.npz` | `data/adam_branch_A_0011.npz`<br>`data/adam_branch_A_0055.npz`<br>`data/adam_circles.json`<br>`data/adam_small_momentum.npz` |
| [`compute_adam_gallery`](adam/compute_adam_gallery.py) | shared data | `inputs/frozen/checksums/array_hashes_nonsurvey.json`<br>`inputs/frozen/checksums/array_hashes_zero_memory.json`<br>`inputs/frozen/model/exact_model.json` | `data/adam_ftle_scan.npz`<br>`data/adam_ftle_scan_legacy_clang.npz`<br>`data/adam_gallery.npz`<br>`data/adam_gallery_legacy_clang.npz` |
| [`fig15_adam_small_momentum_circles`](adam/fig15_adam_small_momentum_circles.py) | Fig. 15 | `inputs/frozen/model/exact_model.json`<br>`outputs/compute_adam_circles/data/adam_small_momentum.npz` | `figures/small_momentum_circles.pdf` |
| [`fig16_adam_circle_continuation`](adam/fig16_adam_circle_continuation.py) | Fig. 16 | `inputs/frozen/adam/adam_continuation.npz`<br>`inputs/frozen/model/exact_model.json` | `figures/circle_continuation_x1x3_m1m3.pdf` |
| [`fig17_adam_h_beta1_atlas`](adam/fig17_adam_h_beta1_atlas.py) | Fig. 17, Table SM2 | `inputs/frozen/model/exact_model.json`<br>`outputs/compute_adam_atlas/data/paper_survey.npz` | `figures/h_beta1_atlas.pdf` |
| [`figSM10_adam_continued_circles`](adam/figSM10_adam_continued_circles.py) | Fig. SM10 | `inputs/frozen/adam/adam_continuation.npz`<br>`inputs/frozen/model/exact_model.json` | `figures/adam_continued_circles_xm.pdf` |
| [`figSM11_adam_h1p92_node_gallery`](adam/figSM11_adam_h1p92_node_gallery.py) | Fig. SM11, Table SM10 | `inputs/frozen/model/exact_model.json`<br>`outputs/compute_adam_gallery/data/adam_gallery_legacy_clang.npz` | `figures/adam_fixed_h1p92_beta1_node_gallery.pdf` |
| [`figSM12_adam_h1p92_high_gallery`](adam/figSM12_adam_h1p92_high_gallery.py) | Fig. SM12 | `inputs/frozen/model/exact_model.json`<br>`outputs/compute_adam_gallery/data/adam_gallery_legacy_clang.npz` | `figures/adam_fixed_h1p92_beta1_high_gallery.pdf` |
| [`figSM13_adam_h3p00_node_gallery`](adam/figSM13_adam_h3p00_node_gallery.py) | Fig. SM13 | `inputs/frozen/model/exact_model.json`<br>`outputs/compute_adam_gallery/data/adam_gallery_legacy_clang.npz` | `figures/adam_fixed_h3p00_beta1_node_gallery.pdf` |
| [`figSM14_adam_h3p00_high_gallery`](adam/figSM14_adam_h3p00_high_gallery.py) | Fig. SM14 | `inputs/frozen/model/exact_model.json`<br>`outputs/compute_adam_gallery/data/adam_gallery_legacy_clang.npz` | `figures/adam_fixed_h3p00_beta1_high_gallery.pdf` |
| [`figSM15_adam_h1p05_attractors`](adam/figSM15_adam_h1p05_attractors.py) | Fig. SM15, Table SM10 | `inputs/frozen/model/exact_model.json`<br>`outputs/compute_adam_gallery/data/adam_gallery_legacy_clang.npz` | `figures/adam_fixed_h1p05_beta1_attractors.pdf` |
| [`figSM16_adam_h1p05_near_0p3`](adam/figSM16_adam_h1p05_near_0p3.py) | Fig. SM16 | `inputs/frozen/model/exact_model.json`<br>`outputs/compute_adam_gallery/data/adam_gallery_legacy_clang.npz` | `figures/adam_fixed_h1p05_beta1_near_0p3_attractors.pdf` |
| [`figSM17_adam_h1p05_ftle`](adam/figSM17_adam_h1p05_ftle.py) | Fig. SM17 | `inputs/frozen/model/exact_model.json`<br>`outputs/compute_adam_gallery/data/adam_ftle_scan.npz`<br>`outputs/compute_adam_gallery/data/adam_ftle_scan_legacy_clang.npz` | `figures/adam_fixed_h1p05_beta1_ftle.pdf` |
| [`tabSM09_adam_last_circles`](adam/tabSM09_adam_last_circles.py) | Table SM9 | `inputs/frozen/adam/adam_continuation.npz`<br>`inputs/frozen/adam/adam_terminations.json`<br>`inputs/frozen/model/exact_model.json` | `data/adam_last_circles.json` |

Paths under Writes are relative to `outputs/<script>/`. Every script also writes
`receipt.json` (inputs and outputs with their SHA-256, options, checks, environment) and
`MANIFEST.sha256` there. A quick run (`--quick`) writes to `outputs/quick/<script>/`.
