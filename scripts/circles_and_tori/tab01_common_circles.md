# Table 1: return rotations and leading normal rates at h = 1.0514e-6 (Sections 7.1 and 7.2)

- **Paper:** `main.tex`, label `tab:asym-common-circles` (rows at lines 1745-1748).
- **Run:** `python reproduce.py run tab01_common_circles`.

## Computation

This workflow does no new numerics. It reads the circle pairs and `normal_rates.json` of `scripts/circles_and_tori/compute_circles_h1p0514`.

| Column | Definition |
|---|---|
| `rho_P = omega/pi` | from the corrected pair, 8 decimals |
| leading normal rate per P return | the upstream `table_leading_rate`: the first weighted QR rate of the trial that discards 100,000 P returns and measures 10^7 P returns from phase 0, frame seed 2, spline grid 16384, 4 significant digits with explicit sign |

The tabulated trial is defined once, by the upstream options `table_horizon` and `table_phase`.

## Outputs

| File | Contents |
|---|---|
| `data/table01.csv` | circle, omega, rho_P, leading rate, rank-two mean of the same trial, horizon, phase, spread of the leading rate over the four trials, classification |
| `data/table01.tex` | the LaTeX table in the layout of `main.tex` |

The generated rows equal the printed rows character for character:

| Circle | rho_P | printed leading rate |
|---|---|---|
| C_NS | 0.03369893684335309 | +6.086e-2 |
| C0 | -0.012267175493732182 | -1.224e-6 |
| C1 | 0.002449577318683519 | -2.698e-5 |
| C2 | 0.002756429158431143 | -4.071e-4 |

For C0 and C1 the two leading rates form a conjugate normal pair.

**Runtime:** under 1 s. The quick run checks only rho_P and records the short-horizon rates as info.

## Verification

The checks and their results are listed in [`docs/VERIFICATION_REPORT.md`](../../docs/VERIFICATION_REPORT.md).

| Check | Mode | Reference |
|---|---|---|
| `h` of each circle file equals H_COMMON | config | Table 1 caption |
| tabulated trial: 100,000 discarded and 10^7 measured P returns, phase 0 | config | Table 1 and Table SM4 |
| rho_P rounds to the printed 8 decimals | rounds_to | Table 1 |
| leading rate rounds to the printed value | rounds_to | Table 1 |
| generated LaTeX row equals the printed row | exact | `main.tex` lines 1745-1748 |
| only C_NS has a positive leading rate | exact | Section 7.2 |
| tabulated trial, rank-two means | info | upstream `table_leading_rate` |

**Options:** `one_minus_beta` ('runtime'), `rho_decimals` (8), `rate_digits` (3). `reference/printed_values/tab01_common_circles.json` is written by `build_reference_values_circles.py` (a maintainer script, not distributed).

**Evidence:** REPRODUCIBLE_FLOATING_POINT.

**Legacy source:** the values were typed into `main.tex` from these files:
- `A_sym_h10514_three_circle_invariance.json`;
- `A_sym_h10514_three_circle_normal_rates.json`;
- `A_sym_h10514_four_circle_figure.json`;
- an unsaved heredoc that produced the C_NS rate. That computation is now saved in `scripts/circles_and_tori/compute_circles_h1p0514`.
