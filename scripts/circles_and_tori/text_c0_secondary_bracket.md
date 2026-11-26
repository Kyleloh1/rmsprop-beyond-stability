# Section 7.2 text: the C0 secondary normal-rate bracket

- **Paper:** `main.tex`, Section 7.2 (`sec:c0-secondary-response`, line 1768). The text reads: "Our computations indicate a secondary Neimark--Sacker bifurcation of C0 near h_NS = 1.05147235e-6. The mean of the leading pair of normal Lyapunov exponents changes sign between h = 1.05147230e-6 and h = 1.05147240e-6." There is no figure.
- **Run:** `python reproduce.py run text_c0_secondary_bracket`.

## Normal-rate windows

In addition to the trials described under Computation, each bracket anchor is measured with the uniform normal-rate window of Table SM7 (`window_pull`, `window_horizons`): 100,000 iterates of `P` are discarded and the normal Lyapunov exponents are measured over 10^6 and 10^7 iterates of `P`, with the phase and spline grid of the anchor's trial and chunks of 2^17 returns (`diagnostics.streamed_normal_rates`). The bracket signs are read from those windows: the mean of the two leading estimates must be negative at `1.05147230e-6` and positive at `1.05147240e-6`. The full run compares the six centers and every weighted and ordinary rate vector of these windows bit for bit with the saved 10^7-iteration runs (`diagnostics.long_window_checks`).

## Computation

**Two anchors.** Two independent C0 centers go through `circles.quality.solve_and_verify` (legacy corrector, tolerance 2e-11, 384 nodes, FFT check on 4096 points, legacy gate) at each of three exact binary64 learning rates:
- `0x1.1a409f714a58cp-20` (1.05147225e-6, probe);
- `0x1.1a40a052786c0p-20` (1.05147230e-6);
- `0x1.1a40a214d4929p-20` (1.05147240e-6).

The lower anchor is C0 at `h = 1.0514e-6` from `scripts/circles_and_tori/compute_circles_h1p0514`. The upper anchor is the frozen A_sym C0 at `h = 1.0537e-6`.

**Normal pair.** The rank-two mean (the log-modulus of the conjugate normal pair per P return) is sampled with `circles.cocycle.normal_rate_trials` on both anchors:

| Anchor | Phase | Spline grid | Horizon |
|---|---|---|---|
| lower | 0 | 16384 | 131072 |
| upper | 0.713 | 32768 | 262144 |

Sign counts use a zero threshold (`Options.sign_threshold`), because the rates are of order 1e-9 per P return. The counts therefore agree with the signs: at 1.05147240e-6 both anchors count two positive rates.

**Independent checks.**
- the two-anchor rotation difference and the k-d-tree set distance;
- an explicit-map replay of each center at 64 random phases (`default_rng(105472 + i)`), using `circles.quality.direct_point_defects` for the exchange and return defects;
- a continuation cross-check. The five A_old C0 records at `h = 1.05144, 1.05146, 1.05147, 1.05148, 1.05150` (x 1e-6, stored `h`) are corrected under A_sym. Their rank-two means (lower-anchor trial) must be negative below the bracket and positive above it.

## Results of the trials

| h | lower-anchor rank-two mean | upper-anchor (changed trial) | legacy (lower, upper) |
|---|---|---|---|
| 1.05147225e-6 | -1.7349e-9 | -1.7348e-9 | -1.73485e-9, -1.73480e-9 |
| 1.05147230e-6 | -8.8911e-10 | -8.8915e-10 | -8.89126e-10, -8.89147e-10 |
| 1.05147240e-6 | +8.0223e-10 | +8.0213e-10 | +8.02234e-10, +8.02127e-10 |

- **Two-anchor agreement.** Rotation differences are at most 4.6e-17 in `rho_P`. Set distances are 1.3262e-6, 1.3262e-6 and 1.3261e-6, equal to legacy to 7 digits.
- **Defects.** Independent return defects are at most 4.2e-15. The direct replay defect is at most 8.4e-15.
- **Continuation cross-check.** The rank-two means are -5.47e-7, -2.09e-7, -3.98e-8, +1.29e-7 and +4.68e-7 per P return at the five records.

## Outputs

| File | Contents |
|---|---|
| `data/c0_bracket.json` | anchors, gates, rates (with `sign_threshold`), replay and continuation cross-check |
| `data/c0_bracket_centers.npz` | six corrected centers, with keys `{i}_{lower,upper}_{K1,K2,omega}` as in the legacy center file |

**Quick mode** (`Options.quick_settings`) uses short horizons, reports the rates as info, and skips the continuation cross-check.

## Verification

The checks and their results are listed in [`docs/VERIFICATION_REPORT.md`](../../docs/VERIFICATION_REPORT.md).

| Check | Mode | Reference |
|---|---|---|
| bracket `h` values equal 1.0514723e-6 and 1.0514724e-6 | config | Section 7.2 text |
| gates, replay defect `< 1e-10` | exact / bound | legacy gate and verifier |
| rank-two sign agreement at each `h`; negative at the lower and positive at the upper endpoint | exact | Section 7.2 text; audit line 25 |
| midpoint rounds to 1.05147235e-6 | rounds_to | Section 7.2 text |
| rank-two means vs legacy (atol 1e-13), rho_P (atol 1e-14), set distance (rel 1e-6) | tolerance | `A_sym_C0_secondary_normal_crossing_bracket.json` |
| rotation difference `< 1e-12`, return defects `< 1e-14` | bound | legacy report |
| continuation cross-check signs | exact | A_old C0 records corrected under A_sym |

All tolerances and bounds are documented `Options` fields. `reference/printed_values/text_c0_secondary_bracket.json` is written by `build_reference_values_circles.py` (a maintainer script, not distributed).

**Evidence:** REPRODUCIBLE_FLOATING_POINT. The sign change of finite-horizon rates is numerical evidence consistent with a Neimark--Sacker-type normal crossing. It is not a validated bifurcation, a torus, or a claim of branch uniqueness.

## Legacy sources

- `symmetric_routes_to_chaos_2026-09-27/code/bracket_asym_c0_secondary_normal_crossing.py`
- `verify_asym_c0_secondary_normal_crossing.py`
- report `A_SYM_C0_SECONDARY_NORMAL_CROSSING.md`
