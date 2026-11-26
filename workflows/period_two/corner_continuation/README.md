# Figure 2: period-two branches continued from the asymptotic corners (Section 6.4.2)

- **Paper:** `main.tex`, label `fig:period_two_case_A_corner_paths`, asset `Per-2-Images/corner_seeded_continuation.pdf`.
- **Run:** `python reproduce.py run corner_continuation`.

## Computation

Symmetric period-two orbits of `G` with `A = A_sym`, `beta = 0.98` (`1-beta` evaluated at run time) and `eps = 1e-7`. The two nodes are `z_even = (X, |AX|)` and `z_odd = (-X, |AX|)`, where

```
A X = 2 c X / (1 - 2|X|),   c = eps/h,   rho = h/h_*,   h_* = 2 eps / lambda_max(A) = 1.6949e-7
```

For each corner class `s1=(+++)`, `s2=(++-)`, `s3=(+-+)`, `s4=(+--)`:

1. **Seed.** The analytic corner seed `s/2 - c s/|As|` is corrected by bounded least squares at `kappa = 1/rho = 4e-4, 2e-4, 1e-4`. The seed error falls by a factor of 4 each time `kappa` halves.
2. **Continuation.** The `kappa = 1e-4` seed (`rho = 1e4`) is followed toward smaller `h` by pseudo-arclength continuation in `y = (X/0.5, kappa)`. The step control is the legacy one:
   - `ds0 = 0.012`, `ds_max = 0.035`, `ds_min = 2e-6`, 5000 steps;
   - grow by 1.25 and shrink by 0.65;
   - caps near support boundaries, folds and the unit circle;
   - landing at `kappa_min = 1e-4`, origin landing at `rho = 1`, and the closed-isola rule.
3. **Stability.** The Floquet multipliers are `eig(DG(z_odd) DG(z_even))`, per `P = G o G` return.
   - A node is attracting when no `|mu| > 1 + 1e-6`.
   - A node is undefined when the Jacobian is undefined (`W' = 0`) or when the strict (`1e-6`) and loose (`1e-4`) unstable counts differ.
4. **Events.**
   - Folds, where the tangent's `kappa` component changes sign, are refined by Levenberg-Marquardt on `[r ; det D_X r] = 0`.
   - A change of the strict unstable count to or from zero on one sheet (the unit-circle crossing on `s4`) is refined by brentq on `max|mu| - 1` at fixed-`rho` corrections.
   - Count changes across a fold, or between two nonzero counts, are recorded with a reason and are not refined. A failed correction is also recorded with a reason.

The library is `rmsprop_dynamics.period_two` (`symmetric`, `continuation`, `corners`, `requalify`).

**Legacy-faithful details, kept on purpose.**
- The PALC corrector tests convergence at the start of each of its 18 iterations only, so the last Newton update is never tested.
- The `kappa_min` landing accepts a least-squares cost `< 1e-18`, while corner seeds accept `<= 1e-18`.
- A step-control multiplier evaluation that raises counts as "near the unit circle". Only `RmspropError` and `LinAlgError` are caught, and such nodes are listed in `PalcPath.near_unit_fallbacks`; there are none for Figure 2.

**1-beta.** `Options.one_minus_beta = 'runtime'` (1.0-0.98, the convention of the legacy `period_two_core.map_step`); `'literal'` uses 0.02.

### One documented departure from the legacy step control

After the `s1` fold, the legacy curvature rule (shrink `ds` by 0.65 whenever `|dt|/ds > 10`) drives `ds` down to `ds_min`. The corner traversal then stalls: legacy arc `A-B01` has 5002 nodes and stopped on `max_steps`. The published `s1` arc (`A-B05`) came from a support-multistart seed instead.

Here the curvature shrink stops at `PalcOptions.curvature_ds_floor = 1e-3`.
- This changes no node of `s2`, `s3` or `s4`, whose steps never fall below `4e-3`.
- It changes no node of `s1` through the first node past its fold.
- The full run also reruns `s1` with the floor disabled (`curvature_ds_floor = 0`, the library default) and checks that it reproduces `A-B01` exactly.

### Plot

The published PDF was a MATLAB plot followed by five PDF edits. This workflow reproduces the final appearance in one matplotlib render, placing every element at the published position in PDF points:
- 2x3 panels of `X_j` and `W_j` against `rho` on a log axis `[1, 1e4]`;
- solid attracting, dashed unstable and dotted undefined runs, drawn with the MATLAB run overlap;
- markers for folds (circle), corners (diamond), the origin threshold (square) and numerical endpoints (x);
- one colour per corner;
- STIX fonts and the title "Continuation from asymptotic corners";
- the framed inset of `s1` `X2` near its fold, with the `s_1` label and a black arrow 15% short of the freshly refined `s1` fold;
- no hidden text.

**Fold markers.**
- `fold_marker='as_published'` (default) puts the fold symbol at the continuation node nearest the refined fold, as in the paper.
- `fold_marker='refined'` puts it at the refined fold.

**Submitted manuscript (`python reproduce.py run corner_continuation`).** `PAPER_OPTIONS` sets `style='paper'` (STIX text that prints at 9 pt at the design width 444.6 pt, tight bounding box), `fold_marker='refined'` and the presentation changes made on 2026-09-30 by `a_current_draft_paper/reports/figure_repairs_2026-09-30/replot.py` and `figure_followup_2026-09-30/prepare.py`:
- `marker_contrast=True`: fold, threshold and inset dots filled, 5.5 pt, edge width 1 (`contrast_filled`); unresolved crosses black, 3.5 pt, edge width 0.7 (`contrast_cross`);
- `unicode_minus=True`: true minus signs in the y tick labels;
- `legend_layout='figure_legend'`: one figure legend in four columns, 1.7 pt lines, centred 25 pt below the top of the page (`figure_legend_style`);
- `axes_style[1] = 3.0`: tick label pad 3 pt;
- the SIADS title "Continuation from large learning rates".

The regenerated PDF has the page size of the submitted asset (495.4 x 367.2 pt) and is pixel-identical to it at 110 dpi.

## Inputs and outputs

| | |
|---|---|
| Input | `inputs/frozen/model/exact_model.json` (no A_old input) |
| Output | `data/corner_paths.npz`: per corner `rho`, `kappa`, `h`, `X`, `X_plot`, `W`, multipliers, unstable counts, status, sheet, residuals, markers |
| Output | `data/corner_path_points.csv`: one row per node, in the legacy `corner_path_points.csv` layout |
| Output | `data/corner_summary.json`: seeds, folds, crossing, endpoints, gates |
| Output | `data/requalification.json`: the legacy receipt numbers, or the recomputed requalification when `RMSPROP_LEGACY_ROOT` is set |
| Output | `figures/corner_seeded_continuation.pdf` |
| Runtime | about 1.5 s; quick mode about 1 s (skips the stall rerun and the crossing refinement) |

## Verification

All reference values and check tolerances are in `reference_values.json`. They are rebuilt from the legacy project by `build_reference_values_period_two.py` (a maintainer script, not distributed), which needs `RMSPROP_LEGACY_ROOT`. The workflow never reads the legacy project, except for the optional requalification described below.

| Check | Mode | Reference |
|---|---|---|
| corner-seed `kappa` (4e-4, 2e-4, 1e-4) and PALC `ds0`, `ds_max`, `ds_min`, `max_steps`, `kappa_min` | config | legacy `period_two_synthesis.py` and `period_two_core.py` (`legacy_settings`) |
| `h_*` = 1.6949e-7 | rounds_to | Section 6.1 text |
| four admissible corners | exact | text |
| admissibility margins (`rtol` 1e-12) and seed errors at `kappa = 4e-4` (`rtol` 1e-6) vs legacy A_old | tolerance | legacy `corner_admissibility.csv` |
| seed error ratio when `kappa` halves, in [3.9, 4.1] | bound | `O(c^2)` asymptotics |
| fold `rho` of `s1`, `s2`, `s3` = 2.18839, 13.35115, 4.41042 | rounds_to | Section 6.4.2 text |
| one accepted fold each on `s1`-`s3`, none on `s4` | exact | text |
| refined folds vs legacy A_old (`rho` to `rtol` 1e-12, `X` to 1e-10) | tolerance | legacy `event_table.csv` |
| `s1`-`s3` end at the `kappa_min` landing; `s4` ends at the origin threshold (stop reasons) | exact | caption, text |
| step-control multiplier evaluations that raised (near-unit fallbacks) | info | expected 0 |
| reduced and one-step full-map residuals `< 2e-10` per corner | bound | legacy `residual_gate`, `full_map_gate` |
| two-step residual | info | see note below |
| no attracting node on `s1`-`s3`; `s4` unstable above and attracting below its unit-circle crossing | exact | caption |
| type of the multiplier nearest the unit circle at the `s4` crossing | info | the crossing is selected as a refined change of the unstable count to or from zero, not by type |
| `s4` crossing `h = rho h_*` vs `h_c = 5.52222459685552e-7` (`rtol` 1e-9) | tolerance | legacy audit `MANUSCRIPT_NUMERICAL_AUDIT_2026-09-28.md` line 21 (printed there, so independent of this code) |
| `s4` crossing `h` rounds to the printed `5.5222246e-7` | rounds_to | Section 7.1 |
| `s4` crossing `rho` vs the legacy interpolated 3.258118 (`atol` 2e-5) | tolerance | legacy `corner_stability_transitions.csv` |
| end `X` of each path (`atol` 1e-9), max `W` (`atol` 1e-7) and presence of attracting nodes vs the published legacy arcs | tolerance, exact | legacy `corner_path_points.csv` |
| node counts, fold-marker node `rho` and unstable-type counts vs the published legacy arcs | info | legacy `corner_path_points.csv` |
| legacy step control reproduces `A-B01` (5002 nodes, `max_steps`, `rho_min`); the floor leaves `s1` unchanged through its fold (full mode) | exact, tolerance | legacy `branch_graph.csv` |
| requalification of the legacy table | info; exact/tolerance when `RMSPROP_LEGACY_ROOT` is set | legacy receipt `A_sym_period_two_figure_requalification.json`, audit line 18 |

**Two-step residual note.** The two-step residual `||G^2(z) - z||` is amplified by `||DG||` near `kappa_min`, and reaches about 1.4e-9 on `s3`. The legacy published arcs reach 1.5e-9, and the legacy gated only the reduced and one-step residuals.

**Requalification.** When the environment variable `RMSPROP_LEGACY_ROOT` is set, the workflow reads `<RMSPROP_LEGACY_ROOT>/<legacy_branch_table_relpath>` (the 28 MB `all_branch_points.csv`). It re-evaluates the legacy A_old Case-A points under A_sym and compares the result with the legacy receipt: 5954 rows, max gradient residual 5.700494520866073e-10, p99 7.647493263651661e-12, max radius change 1.41e-4, p99 7.889866537880731e-13.

The stability sign-flip counts (none at 1e-3, 1e-5 or 1e-7) are this port's own output. The legacy heredoc printed them but did not save them, so they are reported as info only. Without the variable, the receipt numbers are reported as info.

Evidence: REPRODUCIBLE_FLOATING_POINT. Folds and the unit-circle crossing are numerical diagnostics, not interval theorems. The `s1`-`s3` endpoints at `rho = 1e4` are numerical continuation endpoints.

## Legacy source

- `paper_empirical_bifurcation/scripts/experiments/period_two/period_two_core.py`, `period_two_synthesis.py` and `focused_revision.py`. Legacy Case A used the A_old Euler matrix; here the branches are recomputed under A_sym from analytic seeds.
- The MATLAB plot `plot_focused_period_two_revision.m`.
- The PDF edits `compose.py`, `normalize.py`, `figure_labels.py`, `recolor.py`, `period2-methods/generate.py` and `remove_hidden_label.py`.
- The requalification is the saved form of an unsaved heredoc in `.specstory/history/2026-09-28_02-27-26Z-can-you-conduct-a.md`, about line 4411.
- The reference values are extracted by `build_reference_values_period_two.py` (a maintainer script, not distributed).
