# Figure SM3: sections of the attractor followed from C2 across the onset

- **Paper:** `supplement.tex`, label `fig:c2-onset-sections`, asset `Bif-Analysis-Images/c2_onset_sections.pdf`.
- **Run:** `python reproduce.py run c2_onset_sections`.

## Computation

The figure shows an enlarged window of the section `X1 = 0.18905212` (`X1` increasing) of the attractor carried along the `C2` branch, in the `(W1, W3)` plane, at `h = 1.05306`, `1.053092` (below the onset near `1.05309`) and `1.053105`, `1.05316` (above it), times `1e-6`. The section points come from round 51 chain S4, recorded after the measured window: 3,000,000 returns of `P = G o G` are discarded, the QR frame is propagated for 10,000 more, 10^7 returns are measured, and then up to 1000 section crossings of the orbit of `G` are stored. Only the points strictly inside `W1 in (0.28095, 0.28170)`, `W3 in (0.288845, 0.289255)` are drawn (111 per panel).

The workflow does not iterate the map. It reads the four stored sections and draws them as `round51_draw_c2.py` did: a 2 x 2 grid of 5.4 x 3.9 in with shared axes, black `.` markers of size 2.2 without edges, ticks `0.2810, 0.2813, 0.2816` and `0.2889, 0.2891`. With `PAPER_OPTIONS` (`style='paper'`, `design_width_pt = 0.85 x 6.151 in = 376.44 pt`), the text is STIX and prints at 9 pt at the `\includegraphics` width.

## Inputs and outputs

| | |
|---|---|
| Input | `inputs/frozen/routes_to_chaos/c2_onset_sections_S4.npz`: `h` (201 learning rates of S4), `picks` = (0, 64, 90, 200), `C2_secs` (4, 1000, 7) float32 and `C2_seccnt` of those rows, extracted unchanged from saved `carry_S4.npz` by `maintainers/build_round51_route_inputs.py` (source SHA-256 `989bef9e...6cb66e35d`) |
| Output | `figures/c2_onset_sections.pdf` |
| Output | `data/c2_onset_sections.npz`: `h` of the four panels and the drawn points `W1_k`, `W3_k` |
| Runtime | a few seconds; quick mode is the same |

## Checks

- The extract holds rows 0, 64, 90 and 200, its section content hash equals the extraction record, and every stored point lies on `X1 = 0.18905212` (float32).
- The panel titles equal those of the journal figure, and two panels lie below and two above `1.05309e-6`.
- 111 points are drawn in each panel.
- With the paper style, the PDF SHA-256 is compared with the journal asset (non-decisive, because PDF bytes depend on the Matplotlib and font versions; `reproduce.py figures-compare` compares the rendering).

## Evidence

REPRODUCIBLE_FLOATING_POINT section points. The distinction between separated groups below the onset and filled curve segments above it is a visual OBSERVATION.

## Legacy source

`investigations/lyapunov_uniform_10m_2026-11-24/scripts/round51_draw_c2.py` applied to `data/carry_S4.npz` (a link to `investigations/lyapunov_10m_2026-11-23/carried_route/data/carry_S4.npz`), produced by `round51_routes.py` with the carried kernels of `route_to_first_chaos_2026-11-18`.
