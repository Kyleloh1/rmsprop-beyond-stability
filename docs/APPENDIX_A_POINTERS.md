# Appendix A (numerical inventory for A_sym): where each row comes from

By owner decision, this repository reproduces:
- all 33 figures;
- Table 1;
- the numbers in Sections 3.4 and 5–8 that come from the figure pipelines.

The rows of Appendix A Table `tab:asym-numerical-inventory` that rest on longer investigations get pointers here instead. Those pointers lead into the original project. Unless noted otherwise, paths are relative to `RMSProp-Dynamics/investigations/symmetric_routes_to_chaos_2026-09-27/`, where each report links its scripts, data files and SHA-256 hashes.

| Row (`10^6 h`) | Reproduced here | Original report |
|---|---|---|
| Primary period-two orbit and `C_NS`, 0.55222246 | yes: `sections/s06_numerical_bifurcation/fig04_primary_circle_birth` computes `h_c` | `MANUSCRIPT_NUMERICAL_AUDIT_2026-09-28.md` |
| First `C_NS` doubling candidate, near 0.99245872 | no | `A_SYM_CNS_X2_DOWNWARD_PROVENANCE.md` |
| Second doubling candidate, [0.997750, 0.997752] | no | `A_SYM_CNS_X2_SECOND_DOUBLING.md` |
| Third doubling candidate, [1.0013690, 1.0013695] | no | `A_SYM_CNS_X4_THIRD_CROSSING.md` |
| Fourth doubling candidate, [1.00175, 1.00180] | no | `A_SYM_CNS_X8_FOURTH_CROSSING.md` |
| Fifth doubling candidate, [1.001839, 1.0018425] | no | `A_SYM_CNS_X16_DOWNWARD_RUN.md` |
| Sixth normal-loss candidate, [1.001845, 1.0018475] | no | `A_SYM_CNS_X32_SIXTH_CROSSING.md` |
| Coexisting circle pairs, 1.0514 | yes: `shared/circles_h10514`, `tab01_common_circles_h10514`, `fig05_four_circles_h10514` | `PORT_REPORT.md` |
| `C_0` and two-tori, 1.0514; [1.05147230, 1.05147240] | yes: `shared/tori_h10514` and `txt_c0_secondary_normal_bracket` | `A_SYM_C0_SECONDARY_NORMAL_CROSSING.md`, `A_SYM_C0_SMALL_TORUS_BRACKET.md` |
| Selected finite-growth trajectories, 1.0536 and 1.0539 | no | `A_SYM_H10537_C0_RAY_PARAMETER_MESH.md` |
| Additional circle candidates, 1.055 | no | `A_SYM_H1055_C2_X2_EIGHT_CENTER_GRAPH.md` |
| Finite-window irregular orbit, 1.06 | yes: `fig08_chaotic_attractor_h106` | see note below |
| Later locking sequence, 1.950–1.96150 | yes: `supplement/figS03_q3_doubling_cascade` | — |

**Note on the 1.06 row.** The text says the exponent at `h = 1.06e-6` is measured "over the final 50,000 P returns". The kernel actually averages its QR rates over the final 10,000 P returns, in five blocks of 2,000, after a 2,048-return warm-up; the plotted window is the final 50,001 P returns. This is recorded in `docs/ISSUES_FOUND.md`.
