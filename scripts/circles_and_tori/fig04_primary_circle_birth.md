# Figure 4: primary circle birth from the period-two orbit (Section 7.1)

- **Paper:** `main.tex`, label `fig:primary-crossing-composite`, asset `Bif-Analysis-Images/primary_circle_birth.pdf`.
- **Run:** `python reproduce.py run fig04_primary_circle_birth`.

## Computation

The map is `G` with `A = A_sym`, `beta = 0.98` (`1-beta` evaluated at run time) and `eps = 1e-7`.

1. **Period-two nodes.** At `h = 5.4946134739e-7`, `5.579260172307548e-7` and `6.043069398690025e-7`, `X` solves `A X = 2 c X / (1 - 2|X|)` with `c = eps/h`. The solver is `scipy.optimize.root` (hybr, tol 1e-12). The first solve starts from `X0 = (0.2756, -0.3633, -0.2570)`, and each later solve starts from the previous solution. The nodes are `z = (X, |AX|)` and `p = (-X, |AX|)`. The leading modulus is `max|eig(DG(p) DG(z))|` per `P = G o G` return.
2. **Crossing.** `h_c` is the root of `brentq(z -> mu_max(z 1e-7) - 1, 5.494, 5.58, xtol = 1e-13)`, and every orbit solve restarts from `X0`. This is the saved form of the unsaved legacy heredoc (`rmsprop_dynamics.period_two.crossing.primary_crossing`).
   - Convergence is never assumed. `crossing.converged` is true only when every hybr solve succeeded and every multiplier set was finite, at the bracket ends, the brentq iterates and `h_c` itself.
3. **Circles.** The circle pairs D-0003 (`h = 5.579260172307548e-7`) and A-0009 (`h = 6.043069398690025e-7`) are solved under A_sym by `scripts/circles_and_tori/compute_primary_circles` on 64 nodes. They are drawn by trigonometric interpolation on 2048 phases, `K1` in blue and `K2` in orange.
   - Their off-grid exchange defect is `max |G(K1(t)) - K2(t+omega)|, |G(K2(t)) - K1(t+omega)|` at `t = 2 pi (j + 0.213)/512` (`circles.quality.exchange_defect_at_phases`).
4. **Plot.** The plot code is the legacy `plot_asym_primary_birth.py`, with a 6.9 x 2.5 in figure. The text is STIX and prints at 9 pt at the design width 468 pt (`style='paper'`).

**1-beta.** `Options.one_minus_beta = 'runtime'` (1.0-0.98, legacy `model.py`); `'literal'` uses 0.02.

## Inputs and outputs

| | |
|---|---|
| Input | `inputs/frozen/model/exact_model.json` |
| Input | upstream `outputs/compute_primary_circles/data/D_0003.npz` and `A_0009.npz` |
| Output | `data/primary_orbits.npz`: `h`, `X`, nodes, multipliers and leading modulus at the three panel values |
| Output | `data/primary_crossing.json`: `h_c`, bracket moduli, critical pair and brentq history |
| Output | `data/circle_checks.json`: `h`, `omega` and exchange defect of both circles |
| Output | `figures/primary_circle_birth.pdf` |
| Runtime | under 1 s, after `compute_primary_circles`; quick mode is identical and uses the quick upstream circles |

## Verification

The checks and their results are listed in [`docs/VERIFICATION_REPORT.md`](../../docs/VERIFICATION_REPORT.md). All reference values and check tolerances are in `reference/printed_values/fig04_primary_circle_birth.json`, rebuilt by `build_reference_values_period_two.py` (a maintainer script, not distributed) (which needs `RMSPROP_LEGACY_ROOT`).

| Check | Mode | Reference |
|---|---|---|
| panel `h` and orbit initial guess `X0` | config | legacy `plot_asym_primary_birth.py` |
| panel `h` = 5.4946, 5.5793, 6.0431 (x 1e-7); 5.4946135e-7, 5.5792602e-7 | rounds_to | 2026-09-30 caption and Section 6.1 |
| all orbit solves converged | exact | hybr success |
| gradient and exchange residuals of the nodes `< 2e-14` | bound | legacy asserts |
| leading moduli 0.9991767 and 1.0016684 | rounds_to | 2026-09-30 Section 6.1 |
| leading moduli vs legacy receipt (`rtol` 1e-12) | tolerance | `A_sym_primary_birth_figure.json` |
| `h_c = 5.5222246e-7` and 0.55222246 (units 1e-6) | rounds_to | Section 7.1, Table SM7 |
| every crossing evaluation converged | exact | hybr success, finite multipliers |
| `h_c` vs 5.52222459685552e-7 (`rtol` 1e-11) | tolerance | legacy audit `MANUSCRIPT_NUMERICAL_AUDIT_2026-09-28.md` line 21 |
| complex-conjugate critical pair, `mu_max(h_c) = 1` to 1e-12 | exact, bound | Section 7.1 |
| circle exchange defects `< 5e-14` (and the legacy gate `< 1e-11`) | bound | caption |
| circle `omega` vs the legacy A_old records (`atol` 1e-11) | tolerance | legacy receipt |

**Provenance of `h_c`.** The digits 5.52222459685552e-7 are printed in the legacy audit, line 21: "Solving modulus = 1 on the A_sym branch gives h_c = 5.52222459685552e-7". They are therefore independent of this repository's code, which only reconstructs the heredoc that produced them. The heredoc's own printed output is not in the transcript. This repository computes `h_c = 5.522224596855483e-7`, a relative difference of 7e-15.

Evidence: REPRODUCIBLE_FLOATING_POINT. The crossing is a numerical complex-multiplier crossing, consistent with a Neimark-Sacker-type crossing. It is not a validated Neimark-Sacker bifurcation.

## Legacy source

- `investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_asym_primary_birth.py`, with receipt `data/A_sym_primary_birth_figure.json`.
- The `h_c` heredoc in `.specstory/history/2026-09-28_02-27-26Z-can-you-conduct-a.md`, about line 6480.
- The legacy figure evaluated the uncorrected A_old PALC records under A_sym. Here the circles are the A_sym-corrected pairs from `scripts/circles_and_tori/compute_primary_circles`.
- The reference values are extracted by `build_reference_values_period_two.py` (a maintainer script, not distributed).
