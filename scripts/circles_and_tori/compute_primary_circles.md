# the primary circle C_NS under A_sym at four PALC-record learning rates

- **Used by:** the Figure 4 panels (b, c) (`fig:primary-crossing-composite`, Section 7.1; records D-0003 and A-0009) and the seeds of the autonomous-Adam continuation (Section 9.1; records A-0011 and A-0055).
- **Run:** `python reproduce.py run compute_primary_circles`.

## Why this workflow exists

The legacy figure script `plot_asym_primary_birth.py` only evaluated the A_old PALC records under A_sym. It did not solve them. Here every record is Newton-corrected under A_sym at its own `h`. An independent second route (route B) re-derives D-0003 from the period-two orbit.

## Route A: the four records

`circles.quality.solve_and_verify` runs with Newton tolerance 1e-14 instead of the legacy 2e-11, followed by `circles.cocycle.normal_rate_trials`.

| Record | h | Record modes | Nodes M | Newton steps | omega after correction | max distance to the A_old guess |
|---|---|---|---|---|---|---|
| D-0003 | 5.579260172307548e-7 | -20..20 | 64 | 1 | 0.14645416092746316 | 5.3e-12 |
| A-0009 | 6.043069398690025e-7 | -20..20 | 64 | 0 | 0.14513793192849164 | 0 |
| A-0011 | 6.302610510821272e-7 | -20..20 | 64 | 1 | 0.14408211051943826 | 9.3e-14 |
| A-0055 | 7.808892030379195e-7 | -24..24 | 96 | 1 | 0.13403202234343914 | 5.6e-10 |

- **Tolerance.** Every record already meets 2e-11 under A_sym, so the legacy tolerance would return each A_old record unchanged. The rounding floor on these grids is 3e-16 to 5e-16. A-0009 already has an A_sym residual of 2.0e-15, so it takes no step.
- **Grids.** The grid is justified by three measurements:
  - Fourier tail below 1e-27 (recorded as info);
  - FFT off-grid defects of 1e-15 to 3e-15;
  - a changed-resolution control, in which the record is solved independently on 2M nodes and differs from the M-node solution by at most 6.0e-14 (bound 1e-12).

  A-0055 needs 96 nodes. At 64 its off-grid defect is 2.3e-12, and the record itself has a 7e-10 truncation defect.
- **Checks.**
  - the legacy gate;
  - the Figure 4 caption bound: exchange defect at 512 phases `2 pi (j + 0.213)/512` below `5e-14`. The corrected D-0003 gives 8.9e-16; the unsolved record gave 4.35e-14;
  - all five normal rates negative in every trial (phases 0 and 0.713, horizons 65536 and 131072, threshold `1e-7` per P return, stored in every trial).

## Route B: independent cross-check of D-0003

1. **Crossing and orbit.** `h_c` and the period-two orbit at `h_c` come from `period_two.crossing.primary_crossing`, the single `h_c` of the repository, shared with Figure 4: **h_c = 5.522224596855483e-7**. This agrees with the audit value 5.52222459685552e-7 (legacy `MANUSCRIPT_NUMERICAL_AUDIT_2026-09-28.md` line 21) to 6.7e-15 relative. The 2026-09-30 Section 6.1 moduli come from `period_two.crossing.primary_orbits`.
2. **Seed.** Take the eigenpair `(mu, v)` with `Im mu > 0` of `DP(z) = model.maps.rmsprop_return_jacobian(z, h_c)` at the orbit node `z`. Then set `K1 = z + r Re(v e^{i theta})`, `omega = arg(mu)/2`, `K2 = S_{-omega} G(K1)`.
3. **Amplitude-anchored Newton.** `circles.continuation.correct_circle_pair_amplitude` solves with `h` as an unknown at amplitudes `1e-3` and `2e-3`. At fixed `h`, Newton near the birth slides to the collapsed period-two solution.
4. **Continuation to D-0003's h.** First continue with the amplitude as parameter (`continue_in_amplitude`, factor 1.25 per step, 18 solutions in total) until `h - h_c` exceeds a quarter of `hD - h_c`. Then take 8 natural-continuation steps in `h` with a secant predictor (`continue_in_h`).
5. **Comparison.** Phase-align and match components (`circles.fourier.align_pair_phase`), then compare with route A.

Result:
- omega differs from route A by 4.7e-16;
- the maximum node distance after alignment is 2.5e-14 (target below 1e-10);
- re-solving with route A's phase condition needs 0 Newton steps;
- the projection set distance is 2.9e-14.

## Outputs (data contract)

| File | Contents |
|---|---|
| `data/D_0003.npz`, `data/A_0009.npz`, `data/A_0011.npz`, `data/A_0055.npz` | circle pairs `K1`, `K2`, `omega`, `h` (the record's own `h`) |
| `data/D_0003_route_B.npz` | the route-B circle at D-0003's `h` |
| `data/primary_circles.json` | records, gates, Figure 4 defects, resolution controls, normal-rate trials, route-B chain and comparison, and the `omega` and `max_distance_to_A_old_guess` summaries |

## Runtime

About 4 s in full mode. Quick mode takes about 1 s and uses horizons 8192/16384, pull 1024 and grid 4096 (`Options.quick_settings`).

## Verification

The checks and their results are listed in [`docs/VERIFICATION_REPORT.md`](../../docs/VERIFICATION_REPORT.md).

| Check | Mode | Reference |
|---|---|---|
| invariance gate, resolution control (`Options.resolution_bound`) | exact / bound | legacy gate; node-count justification |
| Newton convergence, iterations, residuals, omega, tail, distance to guess | info | recorded only; the corrector raises on failure |
| Figure 4 exchange defect `< 5e-14` (D-0003, A-0009) | bound | `main.tex` line 1505; audit line 22 |
| A_old record evaluated under A_sym (4.35e-14, 2.44e-15) | tolerance 1e-15 | `A_sym_primary_birth_figure.json` |
| all normal rates negative | exact | `main.tex` line 1493 |
| period-two modulus rounds to 0.9991767 and 1.0016684; exchange defect `< 2e-14` | rounds_to / bound | `main.tex` lines 1492-1493; legacy assertion |
| `h_c` rounds to 5.5222246e-7 and matches 5.52222459685552e-7 (rel 1e-12) | rounds_to / tolerance | `main.tex` line 1491; audit line 21 |
| moduli vs legacy receipt | tolerance 1e-13 | `A_sym_primary_birth_figure.json` |
| route B: omega vs route A; aligned distance `< 1e-10` | tolerance / bound | cross-check target |
| route B: final `h`, convergence, re-solved and projection distances | info | continuation ends at the target by construction and raises on failure |

**Reference values:** `reference/printed_values/compute_primary_circles.json` is written by `build_reference_values_circles.py` (a maintainer script, not distributed).

**Evidence:** REPRODUCIBLE_FLOATING_POINT. The multiplier crossing is a floating-point eigenvalue computation. It is not a validated Neimark-Sacker bifurcation.

## Legacy sources

- `RMSProp-Dynamics/investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_asym_primary_birth.py`: record evaluation, period-two roots, multipliers.
- PALC records: `learning_rate_bifurcation_timeline_2026-08-14/data/common/first_transition/component_palc_circles.mat`, through the frozen extract.
