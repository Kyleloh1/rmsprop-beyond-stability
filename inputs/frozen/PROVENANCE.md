# Saved inputs

Every file in this folder is listed below with its origin in the authors' working project, the model it belongs to,
its role and its SHA-256 hash. [PROVENANCE.json](PROVENANCE.json) has the same records with full hashes and sizes, and
[MANIFEST.sha256](MANIFEST.sha256) lists the hashes that `tests/test_framework.py` checks.

Some initial guesses were computed with an earlier rounding of the matrix A (marked "A_old" below). They are used only
as starting points: every object in the paper is recomputed with the exact matrix ("A_sym").

## `model/`

The exact model: the matrix A and the constants, as exact rationals.

| File | Source | Model | Role | SHA-256 |
|---|---|---|---|---|
| `exact_model.json` | `CAP_results/d3/source_bundle/exact_model.json` | A_sym exact rational specification | defines the map of every fixed-matrix figure; removed the original machine-local filename | `1246b259d022ae16...` |

## `master_sweep/`

The learning-rate grid of the sequential bifurcation diagram (Figure 3).

| File | Source | Model | Role | SHA-256 |
|---|---|---|---|---|
| `master_sweep_h.npy` | `investigations/symmetric_routes_to_chaos_2026-09-27/data/A_sym_master_sweep_input.bin` | parameter grid (model independent) | 9000 learning rates of the Fig. 3 sequential sweep (column 0 of the legacy input) | `d527ed618cf975e9...` |

## `primary_circles/`

Fourier records of the primary invariant circle, used as Newton initial guesses.

| File | Source | Model | Role | SHA-256 |
|---|---|---|---|---|
| `palc_records.npz` | `investigations/learning_rate_bifurcation_timeline_2026-08-14/data/common/first_transition/component_palc_circles.mat` | A_old PALC circle records (Fourier, modes -N..N, columns K1|K2) | initial guesses for the A_sym primary circles (D-0003, A-0009) and the Adam seed circles (A-0011, A-0055); extracted records only | `f1ac07eb5416ee0f...` |

## `circles_h1p0514/`

Initial guesses for the four circle pairs at h = 1.0514e-6.

| File | Source | Model | Role | SHA-256 |
|---|---|---|---|---|
| `C0_1.05140000.npz` | `investigations/empirical_stages_A_F_2026-09-05/data/C0_1.05140000.npz` | A_old solution (h stored one ulp below H) | Newton initial guess for the A_sym circle C0 | `35c1f84c6107de3b...` |
| `C1_1.05140000.npz` | `investigations/empirical_stages_A_F_2026-09-05/data/C1_1.05140000.npz` | A_old solution | Newton initial guess for the A_sym circle C1 | `17ce4f4186d9a13f...` |
| `C2_1.05140000.npz` | `investigations/empirical_stages_A_F_2026-09-05/data/C2_1.05140000.npz` | A_old solution | Newton initial guess for the A_sym circle C2 | `3300521ba8c78b99...` |
| `C_NS_filled_1.051400000000_accepted.npz` | `investigations/routes_to_chaos_2026-09-27/data/C_NS_filled_1.051400000000_accepted.npz` | A_old solution (h stored one ulp below H) | Newton initial guess for the A_sym circle C_NS | `4ac2e9e8d6728542...` |

## `tori_h1p0514/`

Initial guesses for the attracting and saddle tori at h = 1.0514e-6.

| File | Source | Model | Role | SHA-256 |
|---|---|---|---|---|
| `attracting_common.npz` | `investigations/torus_upward_2026-09-05/data/attracting_common.npz` | A_old torus (solved one ulp below H) | Newton-Krylov initial guess for the A_sym attracting torus | `8ab6438d494ece28...` |
| `saddle_common.npz` | `investigations/torus_upward_2026-09-05/data/saddle_common.npz` | A_old torus | Newton-Krylov initial guess for the A_sym saddle torus | `8e2d231616f833c2...` |

## `c0_bracket/`

Circles near the secondary normal crossing of C0.

| File | Source | Model | Role | SHA-256 |
|---|---|---|---|---|
| `A_sym_C0_h10537_invariance_seed.npz` | `investigations/symmetric_routes_to_chaos_2026-09-27/data/A_sym_C0_h10537_invariance_seed.npz` | A_sym solution | upper anchor of the C0 secondary-normal bracket (Section 6.3 text) | `b0de6a303bda7150...` |
| `C0_1.05144000.npz` | `investigations/empirical_revision_2026-09-05/data/C0_1.05144000.npz` | A_old solution | initial guess for C0 continuation near the secondary crossing | `b4f296a5347ed2e8...` |
| `C0_1.05146000.npz` | `investigations/empirical_revision_2026-09-05/data/C0_1.05146000.npz` | A_old solution | initial guess for C0 continuation near the secondary crossing | `c470967b136f6313...` |
| `C0_1.05147000.npz` | `investigations/empirical_revision_2026-09-05/data/C0_1.05147000.npz` | A_old solution | initial guess for C0 continuation near the secondary crossing | `1b24486fea230f9f...` |
| `C0_1.05148000.npz` | `investigations/empirical_revision_2026-09-05/data/C0_1.05148000.npz` | A_old solution | initial guess for C0 continuation near the secondary crossing | `fc892130c82a51b1...` |
| `C0_1.05150000.npz` | `investigations/empirical_revision_2026-09-05/data/C0_1.05150000.npz` | A_old solution | initial guess for C0 continuation near the secondary crossing | `7ae2f64065327d90...` |

## `routes_to_chaos/`

Saved circles, carried chains and long runs behind Tables SM7 and SM8 and Figures SM1, SM2 and SM3. These runs take many hours, so the workflows replay them and check them against the paper.

| File | Source | Model | Role | SHA-256 |
|---|---|---|---|---|
| `fig3b_corrected.npz` | `Section 7 protocol comparison, 2026-11-18, original complete exponent array` | A_sym | Figure or table replay | `216584e306eb166a...` |
| `A_sym_CNS_x4_x8_h1001845_invariance.npz` | `Primary-circle branch qualification, h=1.001845e-6, original q=4 and q=8 Fourier centers` | A_sym | Figure or table replay | `455f09235f186b8a...` |
| `A_sym_CNS_x16_h1001845_4096_refinement.npz` | `Primary-circle branch qualification, h=1.001845e-6, original q=16 Fourier centers` | A_sym | Figure or table replay | `c808fcbd2bb870d7...` |
| `A_sym_CNS_x32_h1001845_6144.npz` | `Primary-circle branch qualification, h=1.001845e-6, original q=32 Fourier centers` | A_sym | Figure or table replay | `d77755c9634a7f66...` |
| `A_sym_CNS_x32_local_visibility_multiphase.npz` | `Primary-circle perturbations, original multiphase distance arrays` | A_sym | Figure or table replay | `83762c32b1f12b35...` |
| `cns_perturbation.json` | `Primary-circle perturbations, selected start labels and normal replays at the two learning rates` | A_sym | Figure or table replay | `cd8ccfc102c36b7b...` |
| `c0_at_h1001845.npz` | `cns_thirtytwofold_endpoint_2026-09-27/data/default_C0.npz` | A_sym unless the paper varies the Hessian | A_sym numerical circle used as the projection reference at h=1.001845e-6 | `d8fddf886982570b...` |
| `cns_first_crossing.json` | `investigations/parameter_persistence_neural_2026-09-28/data/BD3_CNS_beta_0p98_v2.json` | A_sym | selected BD3 normal-rate crossing and sampled holonomy | `4695c7cb7ac0f183...` |
| `cns_sampled_circles.npz` | `12 original A_sym evidence files` | A_sym | selected circle grids for off-grid replay on A_sym | `0045ab234caf13a1...` |
| `selected_200m.npz` | `3 original A_sym evidence files` | A_sym | selected ray starts: archived 100m and 200m block rates and final 32-return links | `5db304fcd6669156...` |
| `c2_carried_chains_10m.npz` | `investigations/lyapunov_uniform_10m_2026-11-24/data/carry_S1.npz; investigations/lyapunov_uniform_10m_2026-11-24/data/carry_S2.npz; investigations/lyapunov_uniform_10m_2026-11-24/data/carry_S3.npz; investigations/lyapunov_uniform_10m_2026-11-24/data/carry_S4.npz; investigations/lyapunov_uniform_10m_2026-11-24/data/carry_S7.npz` | A_sym saved evidence | C2 carried chains S1-S4, S7: h, C2_rates (per P), C2_blocks[:, :, 0] (four quarter windows, per P), C2_seccnt, C2_ok | `2873bb939f302afc...` |
| `c2_carried_receipt.json` | `investigations/lyapunov_uniform_10m_2026-11-24/data/c2_carried_receipt.json` | A_sym saved evidence | C2 carried chain protocol receipt (discard, QR warm-up, measured P, source hashes) | `bb714d327ce2f578...` |
| `c2_census_10m.json` | `investigations/lyapunov_uniform_10m_2026-11-24/data/census.json` | A_sym saved evidence | 40-start C2 census protocol receipt and per-rate class counts | `3ab8c3fc4f69429f...` |
| `c2_census_10m.npz` | `investigations/lyapunov_uniform_10m_2026-11-24/data/census.npz` | A_sym saved evidence | C2 census: h, h_grid, start_index, labels, rates[:, :2] (per P), blocks[:, :, 0] (per P), kind, ok | `dc458d055b401518...` |
| `c2_doublings_10m.json` | `investigations/lyapunov_uniform_10m_2026-11-24/data/doublings.json` | A_sym saved evidence | C2 cascade local fits and late grid peaks from the 10^7 P carried chains S1-S4, S7 | `efa5cc75442e31c3...` |
| `c2_first_crossing_10m.json` | `investigations/lyapunov_uniform_10m_2026-11-24/data/c2_first_crossing_10m.json` | A_sym saved evidence | first C2 normal sign change from the stored 1024-node circles at 1.05168e-6 and 1.0517e-6 | `f72dbed3c5854243...` |
| `c2_onset_sections_S4.npz` | `investigations/lyapunov_uniform_10m_2026-11-24/data/carry_S4.npz` | A_sym saved evidence | Figure SM3: h of chain S4 and C2_secs rows 0, 64, 90, 200 (section X1 = 0.18905212; columns 3 and 5 are W1 and W3) | `c9300e193fe03a32...` |
| `cns_brackets_10m.json` | `investigations/lyapunov_uniform_10m_2026-11-24/data/cns_brackets_10m.json` | A_sym saved evidence | C_NS second to sixth doubling endpoint trials at 10^6 and 10^7 P after a 100,000 P pull (Table SM7 C_NS rows, Table SM8 leading estimates) | `66179757cedbba4b...` |
| `cns_first_crossing_10m.json` | `investigations/lyapunov_uniform_10m_2026-11-24/data/cns_first_crossing_10m.json` | A_sym saved evidence | first C_NS sign change: sampled circles and Newton-corrected secant refinement at 10^7 P | `af2d6d2e4bb0f143...` |
| `cns_first_sampled_10m.json` | `investigations/lyapunov_uniform_10m_2026-11-24/data/cns_first_sampled_10m.json` | A_sym saved evidence | first C_NS sign change: the eight sampled stored circles at 10^7 P | `d23725dc3c5a46c9...` |
| `route_inputs_provenance.json` | `see file` | provenance record | per-file sources, hashes and array content hashes of the Table SM7/SM8/Figure SM3 inputs | `7f574ce841157fa4...` |
| `second_cascade_10m.npz` | `investigations/lyapunov_uniform_10m_2026-11-24/data/second_cascade_U.npz; investigations/lyapunov_uniform_10m_2026-11-24/data/second_cascade_OU.npz; investigations/lyapunov_uniform_10m_2026-11-24/data/second_cascade_bracket1_R.npz; investigations/lyapunov_uniform_10m_2026-11-24/data/second_cascade_bracket2_R.npz; investigations/lyapunov_uniform_10m_2026-11-24/data/second_cascade_bracket3_R.npz; investigations/section7_lyapunov_2026-11-18/data/expA_A.npz` | A_sym saved evidence | second sequence chains U, OU, bracket1_R..bracket3_R: h, rates (per P), blocks[:, :, 0] (ten windows, per P), meta, nclus, discrete; base_nclus and q_base of the archived coarse scan expA_A.npz | `fcec42fefe8e0742...` |
| `second_cascade_summary.json` | `investigations/lyapunov_uniform_10m_2026-11-24/data/second_cascade_summary.json` | A_sym saved evidence | second torus-doubling sequence: strand changes, bracket restarts and onset receipt | `45aeef8da29afcfa...` |

## `surveys/`

The parameter grids of the three surveys, and the classes obtained with the earlier 50,000-iterate discard (Section SM3.4).

| File | Source | Model | Role | SHA-256 |
|---|---|---|---|---|
| `R_standard_grid.npz` | `RMSProp standard survey, archived 50000 + 50000 diagnostics` | A_sym | Survey reproduction input | `c729275bc9a36966...` |
| `A_standard_grid.npz` | `Autonomous Adam standard survey, archived 50000 + 50000 diagnostics` | A_sym | Survey reproduction input | `123169e2aa74847e...` |
| `E_standard_grid.npz` | `Euler orientation standard survey, archived 50000 + 50000 diagnostics` | Euler rotated Hessian family | Survey reproduction input | `724821530c7d5220...` |
| `survey_prior_discard_kinds.npz` | `investigations/lyapunov_uniform_10m_2026-11-24/data/round51_uniform_10m/runs/{R,A,E}_assembled.npz (prior_50000_discard_10m_kind, ftle_status)` | survey classes with the earlier 50,000-iterate discard | classes with a 50,000-iterate discard and the same 10^7 window, for the Section SM3.4 discard comparison | `1be5e97537a10d2b...` |

## `adam/`

Adam circle continuations and Lyapunov estimates.

| File | Source | Model | Role | SHA-256 |
|---|---|---|---|---|
| `adam_continuation.npz` | `October 7 pseudo-arclength archive, both accepted Adam paths and terminal Fourier circles` | A_sym | Figure or table replay | `e6537d85ddd02f49...` |
| `adam_terminations.json` | `October 7 pseudo-arclength archive, endpoint quality checks` | A_sym | Figure or table replay | `3062ecb4190cabaa...` |

## `checksums/`

SHA-256 hashes of the manuscript, its figures and the arrays of the full runs. The workflows compare their results with these hashes bit for bit.

| File | Source | Model | Role | SHA-256 |
|---|---|---|---|---|
| `array_hashes_zero_memory.json` | `independent local zero-memory numerical run, 2026-11-18` | A_sym unless the paper varies the Hessian | reference content hashes for computed outputs | `96f029010fafe0ef...` |
| `array_hashes_nonsurvey.json` | `investigations/lyapunov_10m_2026-11-23/data, investigations/lyapunov_uniform_10m_2026-11-24/data` | targets of the 10^7-iteration runs | content hashes of the non-survey Lyapunov arrays (Figures 3, 11, 12, SM1, SM9, SM17; Tables 1, SM3-SM5; C0 bracket) | `ebac95244a51afbe...` |
| `figure_sha256.json` | `a_current_draft_paper/SIADS-version/journal/figures` | manuscript figure fingerprints | SHA-256 of the 34 mapped manuscript figure files in reference/paper_figures | `d2975d3cf30cb81f...` |
| `manuscript_sha256.json` | `a_current_draft_paper/SIADS-version/journal` | manuscript fingerprints | main.tex, supplement.tex and PDFs of the 2026-11-25 manuscript reproduced here | `ba6b4871092daa58...` |
| `survey_array_hashes.json` | `investigations/lyapunov_uniform_10m_2026-11-24/data/round51_uniform_10m/runs/{R,A,E}_assembled.npz` | survey arrays of the 10^7-iteration runs (R, A, E) | content hashes of the recomputed survey FTLE, recurrence errors, classes and block sums (100,000 + 10^7 iterates) | `2e1c9fa3ca9e00c4...` |
