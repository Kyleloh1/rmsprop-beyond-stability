# Figure 14: loss-triggered learning-rate schedule (Section 8.4)

- **Paper:** `main.tex`, label `fig:adaptive-learning-rate-schedule`, asset `Adaptive-Learning-Rates/loss_triggered_schedule.pdf`.
- **Run:** `python reproduce.py run fig14_loss_triggered_schedule`.

## Computation

The setup is that of Figure 13, but `h` starts at 0.1 and is divided by 10 at each loss plateau.

- **Plateau test.** A plateau is declared when the mean of the latest 300 losses and the mean of the preceding 300 differ by at most `0.10 max(means)` for 300 consecutive updates.
- **After a reduction.** The rule waits 600 updates before testing again.
- **Stopping.** Reductions stop once `h = 1e-5`. The run then continues for another 3,000 updates.

The library function is `rmsprop_dynamics.ensemble.adaptive.loss_triggered_schedule`, with options in `ScheduleOptions`.

## Inputs and outputs

| | |
|---|---|
| Input | `inputs/frozen/model/exact_model.json` |
| Output | `data/loss_triggered_schedule.npz` with `x`, `loss`, `h`, `cuts` and `mean` (300-step trailing mean) |
| Output | `figures/loss_triggered_schedule.pdf` |
| Runtime | under 1 s |

## Verification

The checks and their results are listed in [`docs/VERIFICATION_REPORT.md`](../../../docs/VERIFICATION_REPORT.md).

| Check | Mode | Reference |
|---|---|---|
| reductions at `k = 5474, 6764, 8048, 9326` | exact | Section 8.4 text |
| final step 12326 | exact | legacy receipt; computed here, where the legacy receipt hard-coded it |
| final `h` equals the floor `1e-5` | exact | text |
| trajectory `x` | bitwise, decisive | legacy `A_sym_loss_triggered_schedule.npz` |
| `loss` | bitwise, non-decisive by default | same file |

The loss check is non-decisive by default for the same reason as in Figure 13. The reduction steps are identical with both loss roundings.

Evidence: REPRODUCIBLE_FLOATING_POINT.

**Legacy source:** `plot_asym_adaptive.py`, function `scheduled()`.
