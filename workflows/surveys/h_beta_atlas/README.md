# Figure 10: (h, beta) atlas of RMSProp with A_sym (Section 8.2)

- **Paper:** `main.tex`, Section 8.2, label `fig:rmsprop-h-beta-diagram`, asset `Parameter-Survey/rmsprop_h_beta_atlas.pdf`.
- **Run:** `python reproduce.py run h_beta_atlas`.

## Manuscript protocol (`reproduce.py run`)

The workflow recomputes the survey of Section 8.2 with `diagnostics.paper_survey`. Each of the 196 x 161 cells starts at `X = (0.3, 0.4, -0.3)`, `W = 0`, discards 100,000 iterates of `G` and measures the leading FTLE over the next 10^7 iterates, recording the running log sum every 10^6 measured iterates. The final 128 states give the return errors, and the classes follow `eq:survey-classification` with `tau = 2e-4` and `delta = 1e-6`. The manuscript counts are 805 / 28,157 / 1,821 / 771 (origin, period two, torus, chaotic), with 2 samples outside these classes. `reference_values.json` records them under `paper_printed`. Panels A-F show 20,000 states after 50,000 discarded iterates from the same start. The sections below describe the non-paper (v1) defaults, which reproduce the 2026-09-30 figure.

## Computation (v1 defaults)

The grid (`rmsprop_dynamics.kernels.atlases.h_beta_grid`) is

```
h    = unique([linspace(0.1e-6, 3e-6, 193), 1e-6, 1.06e-6, 1.92e-6])    196 values
beta = linspace(0, 0.999, 161)                                            161 values
cells (h, beta) in beta-major order (cell k = i_beta * 196 + i_h)
```

The legacy input file was written by an unsaved heredoc; these formulas reproduce its bytes exactly.

For each cell, `rmsprop_dynamics.kernels.atlases.h_beta_atlas` runs the one-step map G with A_sym (exact rational, rounded once), `eps = 1e-7` and `1 - beta` evaluated at run time. It starts from `X = (0.3, 0.4, -0.3)`, `W = (0.2, 0.2, 0.2)` with one normalized tangent vector:

- 12,000 discarded steps and 8,000 measured steps;
- the FTLE per G step is the mean log growth of the tangent over the measured steps;
- the final 128 states give `e1`, `e2` (label `eq:recurrence-error`, divided by `max(1, max |Z_k|)`).

**Legacy quirk (kept).** Both lag medians use `k = 2..127`, so lag 1 omits the pair `(Z_1, Z_0)`. Option `atlas.recurrence_first_index = 1` gives the `eq:recurrence-error` set instead.

Kinds 0..4 follow the 2026-09-30 rule `eq:two-parameter-classification` with `tau = 1e-3`, `delta = 1e-6`: origin, period two, invariant circles / tori, chaotic dynamics, other. The kernel's rule equals `diagnostics.survey.classify_two_parameter`, which a test checks.

**Stopped cells and status.** The legacy kernel stopped a cell ('bad') when the tangent norm was not finite or was zero, or the state was not finite. It then wrote `FTLE = e1 = e2 = 0` and kind 4. The port writes the same values, so the legacy output file is reproduced byte for byte. It also records a status per cell:
- 0: finished;
- 1: tangent underflow, where every tangent component reached exactly 0 on an origin orbit;
- 2: non-finite.

**Relabelling (`legacy_relabel_other = True`, default).** The printed counts come from `plot_asym_h_beta_atlas.py` after it relabelled kind-4 cells:
- a tangent-underflow cell becomes origin (the legacy script tested `FTLE == 0`, which selects the same 58 cells);
- otherwise a finished cell with `e2 <= 1e-6` becomes period two.

Non-finite cells stay 'other', and a decisive check requires that there are none. Both the raw and the relabelled counts are reported.

Panels A-F (`rmsprop_dynamics.kernels.atlases.portrait_orbit`, via `model.maps.rmsprop_step`) show 20,000 post-transient points `(X1, X2)` after 12,000 discarded steps at the listed `(h, beta)`.

## Inputs and outputs

| | |
|---|---|
| Input | `inputs/frozen/model/exact_model.json` |
| Output | `data/h_beta_grid.npz` (`h`, `beta`, `cells`) and `data/A_sym_h_beta_atlas_input.bin` (legacy raw layout) |
| Output | `data/A_sym_h_beta_atlas_output.bin` (legacy struct layout `{h, beta, ftle, e1, e2: f8; kind: i4; 4 zero pad bytes}`; status is not part of it) |
| Output | `data/h_beta_atlas.npz` (`ftle`, `e1`, `e2`, `kind_raw`, `status`, `kind` per cell) |
| Output | `data/A_sym_h_beta_portraits.npz` (panels A-F), `data/A_sym_h_beta_atlas_figure.json` (counts, underflow and non-finite cells, settings) |
| Output | `figures/rmsprop_h_beta_atlas.pdf` |
| Runtime | about 6-9 s with 4 threads (31,556 cells x 20,000 steps; 9.1 s in the last receipt, under load) |
| Runtime, quick mode | about 1.3 s (28 x 21 grid, 3,000 + 2,000 steps) |

## Verification

Last full run: 41 pass, 0 fail, 0 warn (9.1 s). Last quick run: 12 pass (1.3 s).

| Check | Mode | Reference |
|---|---|---|
| grid shape and definition, burn/measure/m, thresholds, start state, panel parameters | config | 2026-09-30 text, caption and Section 5.3; legacy receipt |
| dashed line `2e-7/1.18` equals `2 eps / lambda_max(A_sym)` to 1e-12 relative | exact | 2026-09-30 main.tex line 1343 |
| input grid bytes, `h` and `beta` arrays | bitwise | legacy `A_sym_h_beta_atlas_input.bin` and `_grid.npz` |
| non-finite cells = 0 | exact | kernel status |
| per-cell `ftle`, `e1`, `e2`, raw and relabelled `kind`; the whole legacy `output.bin` | bitwise, **non-decisive** | legacy `A_sym_h_beta_atlas_output.bin` |
| counts, relabelled and raw (see below) | statistical, per-class relative bands | 2026-09-30 Section 7.2; legacy output |
| tangent-underflow cells (58, all relabelled to origin) | statistical (5%) | legacy output (kind 4 with FTLE exactly 0) |
| panels A-F | bitwise, non-decisive | legacy `A_sym_h_beta_portraits.npz` |
| panels A-F extent (min/max of X1, X2) | statistical (0.05) | legacy portraits |

**Counts checked (v1).**
- Relabelled: 800 / 28,045 / 1,910 / 799 / 2.
- Raw: 742 / 27,999 / 1,910 / 799 / 106.

**Count bands.** The per-class relative bands are in `reference_values.json` (`count_bands`):
- relabelled: origin 0.5%, period two 0.1%, circles/tori 1.26%, chaotic 3.01%, other 50% (±1 cell);
- raw: the same, except other 2%.

They come from a one-ulp start-perturbation experiment described in `build_reference_values_survey.py` (a maintainer script, not distributed). The largest change was 8 cells for circles/tori and for chaotic, 0 elsewhere. The bands are 3 times that change, or about one cell for the insensitive classes.

**Why the bitwise checks are non-decisive.** The legacy `asym_h_beta_atlas.cpp` build flags were not recorded and no binary was kept. On this machine the FMA-free port nevertheless reproduces the legacy output file byte for byte, and every count matches exactly.

**Portraits.** The legacy portraits used NumPy `A @ x` (BLAS). The port uses `model.maps.rmsprop_step`, which gives the same bits here.

Evidence: REPRODUCIBLE_FLOATING_POINT (finite-window classes). The classes do not establish attractors, basins or long-time behaviour.

**Legacy source:** `investigations/symmetric_routes_to_chaos_2026-09-27/code/asym_h_beta_atlas.cpp` and `plot_asym_h_beta_atlas.py`. The legacy receipt is `data/A_sym_h_beta_atlas_figure.json`.

**Reference values:** built by `build_reference_values_survey.py` (a maintainer script, not distributed), with `RMSPROP_LEGACY_ROOT` set.

## Colouring

The orbit points are drawn in one colour, `#145a87`. The published figure coloured the two parity classes of the period-two alternation differently: blue for even G steps, orange for odd. Where the two classes overlap, those colours mixed into brown.

The plotted points are the same in both styles, so only the colouring differs. `Options(layout=PlotLayout(portrait_coloring='parity'))` restores the published colouring. This change was requested on 2026-09-30.
