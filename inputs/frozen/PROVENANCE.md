# Historical frozen inputs

The [current frozen input inventory](PROVENANCE.json) includes the manuscript
fingerprints and Table SM7 inputs. The table below records the inputs copied
by the historical builder. The older A_old circle and torus data supply Newton
initial guesses for solutions under A_sym.

| File | Source | Model | Role | SHA-256 |
|---|---|---|---|---|
| `model/exact_model.json` | `CAP_results/d3/source_bundle/exact_model.json` | A_sym exact rational specification | defines the map of every fixed-matrix figure | `1246b259d022ae16...` |
| `circles_h10514/C0_1.05140000.npz` | `investigations/empirical_stages_A_F_2026-09-05/data/C0_1.05140000.npz` | A_old solution (h stored one ulp below H) | Newton initial guess for the A_sym circle C0 | `35c1f84c6107de3b...` |
| `circles_h10514/C1_1.05140000.npz` | `investigations/empirical_stages_A_F_2026-09-05/data/C1_1.05140000.npz` | A_old solution | Newton initial guess for the A_sym circle C1 | `17ce4f4186d9a13f...` |
| `circles_h10514/C2_1.05140000.npz` | `investigations/empirical_stages_A_F_2026-09-05/data/C2_1.05140000.npz` | A_old solution | Newton initial guess for the A_sym circle C2 | `3300521ba8c78b99...` |
| `circles_h10514/C_NS_filled_1.051400000000_accepted.npz` | `investigations/routes_to_chaos_2026-09-27/data/C_NS_filled_1.051400000000_accepted.npz` | A_old solution (h stored one ulp below H) | Newton initial guess for the A_sym circle C_NS | `4ac2e9e8d6728542...` |
| `tori_h10514/attracting_common.npz` | `investigations/torus_upward_2026-09-05/data/attracting_common.npz` | A_old torus (solved one ulp below H) | Newton-Krylov initial guess for the A_sym attracting torus | `8ab6438d494ece28...` |
| `tori_h10514/saddle_common.npz` | `investigations/torus_upward_2026-09-05/data/saddle_common.npz` | A_old torus | Newton-Krylov initial guess for the A_sym saddle torus | `8e2d231616f833c2...` |
| `c0_bracket/A_sym_C0_h10537_invariance_seed.npz` | `investigations/symmetric_routes_to_chaos_2026-09-27/data/A_sym_C0_h10537_invariance_seed.npz` | A_sym solution | upper anchor of the C0 secondary-normal bracket (Section 6.3 text) | `b0de6a303bda7150...` |
| `c0_bracket/C0_1.05144000.npz` | `investigations/empirical_revision_2026-09-05/data/C0_1.05144000.npz` | A_old solution | initial guess for C0 continuation near the secondary crossing | `b4f296a5347ed2e8...` |
| `c0_bracket/C0_1.05146000.npz` | `investigations/empirical_revision_2026-09-05/data/C0_1.05146000.npz` | A_old solution | initial guess for C0 continuation near the secondary crossing | `c470967b136f6313...` |
| `c0_bracket/C0_1.05147000.npz` | `investigations/empirical_revision_2026-09-05/data/C0_1.05147000.npz` | A_old solution | initial guess for C0 continuation near the secondary crossing | `1b24486fea230f9f...` |
| `c0_bracket/C0_1.05148000.npz` | `investigations/empirical_revision_2026-09-05/data/C0_1.05148000.npz` | A_old solution | initial guess for C0 continuation near the secondary crossing | `fc892130c82a51b1...` |
| `c0_bracket/C0_1.05150000.npz` | `investigations/empirical_revision_2026-09-05/data/C0_1.05150000.npz` | A_old solution | initial guess for C0 continuation near the secondary crossing | `7ae2f64065327d90...` |
| `cns_primary/palc_records.npz` | `investigations/learning_rate_bifurcation_timeline_2026-08-14/data/common/first_transition/component_palc_circles.mat` | A_old PALC circle records (Fourier, modes -N..N, columns K1|K2) | initial guesses for the A_sym primary circles (D-0003, A-0009) and the Adam seed circles (A-0011, A-0055); extracted records only | `f1ac07eb5416ee0f...` |
| `master_sweep/master_sweep_h.npy` | `investigations/symmetric_routes_to_chaos_2026-09-27/data/A_sym_master_sweep_input.bin` | parameter grid (model independent) | 9000 learning rates of the Fig. 3 sequential sweep (column 0 of the legacy input) | `d527ed618cf975e9...` |


## Paper mode with zero initial memory

`paper_zero_memory/` contains the comparison hashes of the independent
rerun, the fixed sample indices for both longer survey windows, and the
computed C0 projection reference. The original survey archives supply the
grid coordinates and the Figure SM1 archive supplies the learning-rate
grid. Paper mode recomputes their diagnostics and does not substitute
saved exponent, recurrence, or trajectory arrays for the zero-memory runs.
`manuscript_sha256.json` records the manuscript snapshot used to update the
reference assets.
