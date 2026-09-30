# Figure 5: four circle pairs at h = 1.0514e-6 (Section 6.2)

- **Paper:** `main.tex`, label `fig:four-panel-circles`, asset `Multistability/four_circles_h10514.pdf`.
- **Run:** `python reproduce.py run fig05_four_circles_h10514 [--quick]` (runs `circles_h10514` first when needed).

## Computation

This workflow does no new numerics. It uses the A_sym circle pairs C_NS, C0, C1 and C2 from `shared/circles_h10514`.
- **Drawing.** Each exchanged component is FFT-resampled to `max(8192, 8M)` points and drawn in the X1-X2 projection, one panel per circle.
- **Axes.** Limits are X1 in [-1.25, 1.30] and X2 in [-0.90, 0.92], with ticks (-1, 0, 1) and (-0.8, 0, 0.8).
- **Style.** Serif 9 pt, Okabe-Ito colours, and panel labels from `Options.labels`, checked against `reference_values.json` (C_NS, never "Primary saddle").

## Inputs and outputs

| | |
|---|---|
| Input | upstream `circles_h10514`: `C_NS.npz`, `C0.npz`, `C1.npz`, `C2.npz`, `normal_rates.json`, `basin_screen.json` |
| Output | `figures/four_circles_h10514.pdf` |
| Runtime | under 1 s (full and quick) |

## Verification (latest receipts: full and quick 10 pass, 2 info)

| Check | Mode | Reference |
|---|---|---|
| each circle file has `h = H_COMMON` | config | caption |
| panel labels | config | `reference_values.json` `caption.panel_labels` |
| C0, C1, C2: sign counts (0+, 5-) in every normal-rate trial, and nearby basin starts tracked | exact | caption "attract nearby trajectories" (`main.tex` line 1543) |
| C_NS: sign counts (1+, 4-) in every trial | exact | caption "has one unstable normal direction" |
| every plotted component inside the fixed limits | exact | layout |

The expected sign counts are stored in `reference_values.json`, and the upstream sign threshold (1e-7 per P) is quoted in each check note.

**Visual comparison.** `reproduce.py figures-compare` gives a normalized pixel RMSE of 0 against the paper asset at 110 dpi. The paper asset is the unedited legacy output (its SHA-256 equals the legacy receipt's `figure_sha256`).

**Evidence:** REPRODUCIBLE_FLOATING_POINT.

**Legacy source:** `symmetric_routes_to_chaos_2026-09-27/code/plot_h10514_four_circles.py`.
